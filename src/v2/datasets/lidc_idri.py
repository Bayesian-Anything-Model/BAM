"""LIDC-IDRI adapter: native DICOM -> HU -> lung window -> BCHW grayscale."""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from deepinv.datasets import LidcIdriSliceDataset


class LidcIdriDataset(Dataset):
    def __init__(self, cfg, subset_data="train"):
        self.cfg = cfg
        if int(cfg.data.im_channels) != 1:
            raise ValueError("LIDC-IDRI requires data.im_channels=1.")
        if subset_data not in ("train", "val", "test"):
            raise ValueError("LIDC-IDRI split must be train, val, or test.")
        root = cfg.data.get("root") or os.path.join(
            os.getenv("DATASETS_PATH", "./data"), "LIDC-IDRI"
        )
        self.dataset = LidcIdriSliceDataset(root=root, hounsfield_units=True)
        ratios = np.asarray(cfg.data.get("split_ratios", [0.95, 0.04, 0.01]), dtype=float)
        if ratios.shape != (3,) or not np.isfinite(ratios).all() or (ratios <= 0).any() or not np.isclose(ratios.sum(), 1):
            raise ValueError("data.split_ratios must contain three positive fractions summing to 1.")
        # Appendix A specifies a random split of slices (not patients). Local RNG
        # keeps membership identical across processes and independent of training.
        indices = np.random.default_rng(int(cfg.data.get("split_seed", 1234))).permutation(len(self.dataset))
        boundaries = (np.cumsum(ratios)[:2] * len(indices)).astype(int)
        self.indices = np.split(indices, boundaries)[("train", "val", "test").index(subset_data)]
        max_data = cfg.data.get("max_data")
        if max_data is not None:
            if int(max_data) < 1:
                raise ValueError("data.max_data must be positive or null.")
            self.indices = self.indices[:int(max_data)]
        if not len(self.indices):
            raise ValueError(f"Empty LIDC-IDRI {subset_data} split; download more CT series.")
        size = int(cfg.data.im_size)
        self.crop = v2.RandomCrop(size) if subset_data == "train" else v2.CenterCrop(size)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        hu = self.dataset[int(self.indices[index])]
        image = torch.as_tensor(np.asarray(hu).copy(), dtype=torch.float32).unsqueeze(0)
        image = (image.clamp(-1200, 800) + 1200) / 2000
        if min(image.shape[-2:]) < int(self.cfg.data.im_size):
            raise ValueError("data.im_size exceeds the native CT slice size; use crops <=512.")
        image = self.crop(image)
        if self.cfg.data.im_transform:
            image = 2 * image - 1
        return image, 0
