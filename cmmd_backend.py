"""CMMD with OpenAI CLIP ViT-L/14@336px, implemented using PyTorch/OpenCLIP.

Protocol: https://github.com/google-research/google-research/tree/master/cmmd
Paper: https://arxiv.org/abs/2401.09603v1

Matches the released model, square-center-crop then PIL bicubic resize, CLIP
normalization, L2-normalized embeddings, and Gaussian kernel (sigma=10).
The default biased MMD-squared estimator matches the released distance.py;
the optional unbiased estimator matches Eq. 4 in the v1 paper. Neither takes
a square root. Both are multiplied by 1000. Unbiased estimates can be negative.

Unlike the reference TPU loader, retain the last incomplete batch. Evaluate all
saved images. Features use float32; kernel sums use float64 to reduce cancellation.
This is a PyTorch implementation of the protocol, not a bitwise JAX reproduction.
"""

from importlib.metadata import version
from pathlib import Path


MODEL_NAME = "ViT-L-14-336"
IMAGE_SIZE = 336
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIGMA = 10.0
SCALE = 1000.0


def cmmd_distance(reference, reconstructed, estimator="biased", block_size=1024):
    """Compute scaled Gaussian MMD² without allocating a full N-by-N matrix."""
    import numpy as np

    if estimator not in ("biased", "unbiased"):
        raise ValueError("CMMD estimator must be biased or unbiased")
    if block_size < 1:
        raise ValueError("CMMD block_size must be positive")
    x, y = (np.asarray(features, dtype=np.float64) for features in (reference, reconstructed))
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]
            or x.shape[1] == 0 or min(len(x), len(y)) < 2
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("CMMD requires finite 2D embeddings with >=2 samples and equal feature dimensions")

    def kernel_sum(a, b, exclude_diagonal=False):
        a_norm, b_norm = np.sum(a * a, axis=1), np.sum(b * b, axis=1)
        total = 0.0
        for i in range(0, len(a), block_size):
            for j in range(0, len(b), block_size):
                squared = a_norm[i:i+block_size, None] + b_norm[None, j:j+block_size]
                squared -= 2.0 * (a[i:i+block_size] @ b[j:j+block_size].T)
                np.maximum(squared, 0.0, out=squared)
                kernel = np.exp(squared * (-0.5 / SIGMA**2))
                if exclude_diagonal and i == j:
                    np.fill_diagonal(kernel, 0.0)
                total += kernel.sum(dtype=np.float64)
        return total

    off_diagonal = estimator == "unbiased"
    n, m = len(x), len(y)
    xx = kernel_sum(x, x, off_diagonal) / (n * (n - int(off_diagonal)))
    yy = kernel_sum(y, y, off_diagonal) / (m * (m - int(off_diagonal)))
    xy = kernel_sum(x, y) / (n * m)
    score = float(SCALE * (xx + yy - 2.0 * xy))
    if not np.isfinite(score) or (not off_diagonal and score < -1e-8):
        raise ValueError(f"Invalid CMMD: {score}")
    return score if off_diagonal else max(0.0, score)


class CMMDImages:
    """Picklable DataLoader dataset with the reference CMMD preprocessing."""

    def __init__(self, images):
        self.files = [entry[1] for entry in images]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image

        with Image.open(self.files[index]) as source:
            image = source.convert("RGB")
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
            pixels = np.asarray(image).astype(np.float32) / 255.0
        pixels = (pixels - np.asarray(CLIP_MEAN, dtype=np.float32)) / np.asarray(CLIP_STD, dtype=np.float32)
        return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


class CMMDBackend:
    """Reuse CLIP across runs and extract each run's clean embeddings once."""

    metric_name = "cmmd"

    def __init__(self, device, batch_size, num_workers, estimator="biased"):
        try:
            import torch
            import open_clip
            from open_clip.pretrained import download_pretrained, get_pretrained_cfg
        except ImportError as exc:
            raise RuntimeError(
                "CMMD requires open_clip_torch: python -m pip install open_clip_torch==3.3.0 "
                f"(import error: {exc})"
            ) from exc
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use a GPU allocation or --device cpu")
        self.batch_size, self.num_workers, self.estimator = batch_size, num_workers, estimator
        self.version = version("open_clip_torch")
        print("[CMMD] Loading OpenAI CLIP ViT-L/14@336px (first use downloads weights to ~/.cache/clip)",
              flush=True)
        # Fetch the original, checksum-verified OpenAI checkpoint used by Scenic.
        # Do not substitute the 224px model or OpenCLIP-trained weights.
        weights = download_pretrained(get_pretrained_cfg(MODEL_NAME, "openai"), prefer_hf_hub=False)
        self.model = open_clip.create_model(
            MODEL_NAME, pretrained=weights, device=self.device, precision="fp32",
            # The checksum-verified OpenAI .pt file is a TorchScript archive.
            force_quick_gelu=True, require_pretrained=True, weights_only=False,
        ).eval()
        self.metadata = {
            "protocol": "CMMD", "backend": "open_clip_torch", "backend_version": self.version,
            "backbone": "CLIP-ViT-L/14@336px", "pretrained": "openai",
            "checkpoint": Path(weights).name, "dims": 768,
            "resize": "square_center_crop_then_pil_bicubic_336x336",
            "input_normalization": {"mean": CLIP_MEAN, "std": CLIP_STD},
            "embedding_l2_normalized": True, "feature_dtype": "float32", "kernel_dtype": "float64",
            "image_unit": "full_image", "drop_last": False,
            "kernel": "gaussian_rbf", "sigma": SIGMA, "scale": SCALE,
            "estimator": estimator, "squared_mmd": True,
            "reference": "https://github.com/google-research/google-research/tree/master/cmmd",
        }

    def statistics(self, images):
        import numpy as np
        import torch
        from torch.utils.data import DataLoader

        loader = DataLoader(CMMDImages(images), batch_size=self.batch_size,
                            num_workers=self.num_workers, shuffle=False, drop_last=False)
        features = []
        with torch.inference_mode():
            for batch in loader:
                embedding = self.model.encode_image(batch.to(self.device), normalize=True)
                features.append(embedding.float().cpu().numpy())
        embeddings = np.concatenate(features, axis=0)
        if (embeddings.shape != (len(images), 768) or not np.isfinite(embeddings).all()
                or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)):
            raise ValueError(f"Invalid normalized CLIP embeddings: {embeddings.shape}")
        return embeddings

    def distance(self, reference, reconstructed):
        return cmmd_distance(reference, reconstructed, self.estimator)
