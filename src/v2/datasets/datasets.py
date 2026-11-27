import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data import DistributedSampler
from torchvision.datasets import VisionDataset
from torchvision.transforms import v2
import random
from PIL import Image
import os
import glob
from src.v2.utils.distributed_system import is_main_process, rank0_print
from src.v2.datasets.utils import im_transform, inv_im_transform, DistributedRandomSampler
from dotenv import load_dotenv

# Load environment varible
load_dotenv()

__DATASETS__ = {}


def register_datasets(name:str):
    def wrapper(cls):
        if __DATASETS__.get(name.lower(), None):
            raise NameError(f"Name {name.lower()} is already registered.")
        __DATASETS__[name.lower()] = cls
        return cls
    return wrapper

def get_datasets(cfg, subset_data:str):
    name = cfg.data.name
    if any(k in name.lower() for k in ["ffhq", "flickrface/images1024x1024", "lsdir", "4klsdb" , "imagenet", "lsun", "div2k", "afhq", "mixed","hq-50k"]):
        name = "general"
    if __DATASETS__.get(name.lower(), None) is None:
        raise NameError(f"Name {name.lower()} is not defined.")
    return __DATASETS__[name.lower()](cfg, subset_data)


# Keep DICOM-specific loading separate from the RGB image-folder pipeline.
from src.v2.datasets.lidc_idri import LidcIdriDataset
register_datasets("LIDC-IDRI")(LidcIdriDataset)

def get_dataloader(dataset: VisionDataset, cfg, subset_data="train", sampler_distributed=None):
    sampler = None

    if subset_data == "train" and cfg.data.is_random_sampler:
        if cfg.setup.distributed:
            sampler = DistributedRandomSampler(
                dataset,
                num_samples=cfg.data.number_sample_per_epoch,
                num_replicas=cfg.setup.world_size,
                rank=cfg.setup.rank,
                replacement=False,
                seed=cfg.setup.seed,
            )
        else:
            sampler = RandomSampler(
                dataset,
                num_samples=cfg.data.number_sample_per_epoch,
                replacement=False
            )
    elif sampler_distributed is not None and cfg.setup.distributed:
        sampler = sampler_distributed
    
    # set random seed for reproductivity
    if subset_data!="train":
        from src.v2.utils.utils import set_seed
        set_seed(1234)

    dataloader = DataLoader(
        dataset, 
        batch_size = cfg.data.train_batch_size if subset_data=="train" else cfg.data.test_batch_size, 
        shuffle =  False, 
        num_workers = cfg.data.num_workers,
        sampler = sampler,
        pin_memory=True
    )
    return dataloader

class FixedCrop:
    """
    Deterministic HxW crop with a preferred starting pixel ``(top, left)``.

    The supplied coordinates are the requested crop origin. For each image,
    they are shifted only when necessary so that the complete crop remains
    inside the original image:

        effective_top  = min(top,  max(0, image_height - crop_height))
        effective_left = min(left, max(0, image_width  - crop_width))

    Therefore, if ``top + crop_height`` or ``left + crop_width`` exceeds the
    image boundary, the crop origin moves upward/leftward to the largest valid
    coordinate not greater than the requested one.

    If the original image itself is smaller than the crop size, no offset can
    make the crop fit. In that case the effective offset is 0 for that axis and
    only the missing right/bottom extent is padded.
    """

    def __init__(self, size, top: int, left: int):
        if isinstance(size, int):
            size = (size, size)
        self.height = int(size[0])
        self.width = int(size[1])
        self.top = int(top)
        self.left = int(left)

        if self.top < 0 or self.left < 0:
            raise ValueError(
                f"FixedCrop coordinates must be non-negative, got "
                f"top={self.top}, left={self.left}."
            )

    def __call__(self, image):
        # Works for PIL images as well as tensors / tv_tensors.
        if isinstance(image, Image.Image):
            width, height = image.size
        else:
            height, width = image.shape[-2:]

        # Largest valid crop origin inside the ORIGINAL image.
        max_top = max(0, height - self.height)
        max_left = max(0, width - self.width)

        # Never move beyond the requested offset; only shift upward/leftward
        # when the requested crop would cross the image boundary.
        effective_top = min(self.top, max_top)
        effective_left = min(self.left, max_left)

        # Padding is needed only when the image itself is smaller than the crop.
        required_h = effective_top + self.height
        required_w = effective_left + self.width
        pad_bottom = max(0, required_h - height)
        pad_right = max(0, required_w - width)

        if pad_right > 0 or pad_bottom > 0:
            image = v2.functional.pad(
                image,
                [0, 0, pad_right, pad_bottom],
            )

        return v2.functional.crop(
            image,
            top=effective_top,
            left=effective_left,
            height=self.height,
            width=self.width,
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(size=({self.height}, {self.width}), "
            f"requested_top={self.top}, requested_left={self.left})"
        )


@register_datasets(name="general")
class Datasets(VisionDataset):
    def __init__(self, cfg, subset_data: str = None, transform=None):
        self.cfg = cfg

        if subset_data is None or subset_data not in ["train", "test"]:
            raise ValueError("subset_data must be either 'train' or 'test'")

        # Public API uses "test"; many datasets on disk use "val".
        # load_images also falls back to an automatic split if the split folder is absent.
        self.requested_subset_data = subset_data
        self.subset_data = "val" if subset_data == "test" else "train"

        if transform is None:
            # DIV2K/LSDIR/4KLSDB images are high-resolution and should not be resized to
            # cfg.data.im_size.  Instead, sample random HR crops of the target
            # training/evaluation size.  For the other datasets we keep the
            # previous resize-based behavior.
            im_size = int(self.cfg.data.im_size)
            if any(k in str(self.cfg.data.name).lower() for k in ["lsdir", "div2k", "4klsdb","mixed","hq-50k"]):
                # By default keep the historical random-crop behavior.
                # Sampling scripts can set cfg.data.crop_top / crop_left to
                # force an identical deterministic crop across BAM and RAM.
                crop_top = self.cfg.data.get("crop_top", None)
                crop_left = self.cfg.data.get("crop_left", None)

                if (crop_top is None) != (crop_left is None):
                    raise ValueError(
                        "cfg.data.crop_top and cfg.data.crop_left must either both "
                        "be set or both be None."
                    )

                if crop_top is None:
                    crop_transform = v2.RandomCrop(
                        (im_size, im_size),
                        pad_if_needed=True,
                    )
                    crop_description = "random"
                else:
                    crop_transform = FixedCrop(
                        (im_size, im_size),
                        top=int(crop_top),
                        left=int(crop_left),
                    )
                    crop_description = (
                        f"fixed(top={int(crop_top)}, left={int(crop_left)})"
                    )

                self.transform = v2.Compose([
                    crop_transform,
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                ])

                if is_main_process():
                    rank0_print(
                        f"High-resolution crop policy: {crop_description}, "
                        f"size={im_size}x{im_size}"
                    )
            else:
                self.transform = v2.Compose([
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Resize((im_size, im_size)),
                ])
        else:
            self.transform = transform

        if is_main_process():
            rank0_print(f"Loading {subset_data} dataset from split {self.subset_data}...")
        self.images, self.labels = self.load_images(os.path.join(os.getenv("DATASETS_PATH"), self.cfg.data.name))
        
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        label = self.labels[idx]
        im = Image.open(self.images[idx])
        if im.mode != "RGB":
            im = im.convert("RGB")
        im_tensor= self.transform(im)

        if self.cfg.data.im_transform:
            im_tensor = im_transform(im_tensor)

        return im_tensor, label
    
    def load_images(self, im_paths: str):
        assert os.path.exists(im_paths), f"images path {im_paths} does not exist."

        images = []
        labels = []

        exts = ["png", "jpg", "jpeg", "JPG", "JPEG", "PNG", "webp"]

        def list_images(folder):
            out = []
            for ext in exts:
                out += glob.glob(os.path.join(folder, f"*.{ext}"))
            return sorted(out)

        def existing_child_dir(root: str, candidates):
            """Return the first existing child directory, with a case-insensitive fallback."""
            for cname in candidates:
                cpath = os.path.join(root, cname)
                if os.path.isdir(cpath):
                    return cpath

            try:
                children = {d.lower(): d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}
            except FileNotFoundError:
                children = {}

            for cname in candidates:
                match = children.get(str(cname).lower())
                if match is not None:
                    return os.path.join(root, match)

            return None

        # --------------------------------------------------
        # Case A: explicit split folder exists.
        # Standard layout: root/train and root/val.
        # DIV2K official HR layout: root/High_Resolution_Images/DIV2K_train_HR and root/High_Resolution_Images/DIV2K_valid_HR.
        # --------------------------------------------------
        if any(k in str(self.cfg.data.name).lower() for k in ["div2k", "4klsdb", "mixed","ffhq","hq-50k","afhq","lsun","imagenet"]):
            if self.subset_data == "train":
                split_candidates = ["train"]
            else:
                split_candidates = ["val", "valid", "test"]
        else:
            split_candidates = [self.subset_data]

        split_dir = existing_child_dir(im_paths, split_candidates)
        if split_dir is not None:
            subdirs = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]

            if len(subdirs) > 0:
                # split/class_name/image.xxx
                for dname in sorted(subdirs):
                    class_dir = os.path.join(split_dir, dname)
                    fnames = list_images(class_dir)
                    for fname in fnames:
                        images.append(fname)
                        labels.append(dname)
            else:
                # split/image.xxx
                fnames = list_images(split_dir)
                for fname in fnames:
                    images.append(fname)
                    labels.append(0)

        # --------------------------------------------------
        # Case B: flat folder root/image.xxx
        # automatic split, useful for FFHQ
        # --------------------------------------------------
        else:
            fnames = list_images(im_paths)

            assert len(fnames) > 0, f"Empty directory {im_paths}. Please check your dataset directory."

            split_seed = int(self.cfg.data.get("split_seed", 1234))
            test_ratio = float(self.cfg.data.get("test_ratio", 0.1))
            n_test = self.cfg.data.get("n_test", None)

            rng = random.Random(split_seed)
            shuffled = fnames[:]
            rng.shuffle(shuffled)

            if n_test is None:
                n_test = max(1, int(len(shuffled) * test_ratio))
            else:
                n_test = int(n_test)

            test_files = shuffled[:n_test]
            train_files = shuffled[n_test:]

            selected = train_files if self.subset_data == "train" else test_files

            images.extend(selected)
            labels.extend([0] * len(selected))

        assert len(images) > 0, f"Empty directory for split {self.subset_data}."

        if is_main_process():
            rank0_print(f"Found {len(images)} images in the {self.subset_data} dataset.")

        if self.cfg.data.max_data is not None:
            images = images[:self.cfg.data.max_data]
            labels = labels[:self.cfg.data.max_data]

        return images, labels

@register_datasets(name='MNIST')
class MNISTDataset(VisionDataset):
    def __init__(self, cfg, subset_data:str = "train"):
        self.cfg = cfg
        self.images, self.labels = self.load_images(subset_data=subset_data)
        
        self.transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((self.cfg.data.im_size, self.cfg.data.im_size)),
            v2.Pad(2),
        ])

    def load_images(self, subset_data:str):
        from torchvision.datasets import MNIST
        im_paths = os.path.join(os.getenv("DATASETS_PATH"))
        sup_set = MNIST(root=im_paths, train = bool(subset_data.lower()=="train"), download=True)
        images = sup_set.data
        labels = sup_set.targets

        if self.cfg.data.max_data is not None:
            images = images[:self.cfg.data.max_data]
            labels = labels[:self.cfg.data.max_data]
        
        return images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.images[idx].unsqueeze(0)
        label = self.labels[idx]
        if self.transforms is not None:
            im_tensor = self.transforms(im)
        if self.cfg.data.im_transform:
            im_tensor = im_transform(im_tensor)
        return im_tensor, label
