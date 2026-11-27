#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import inspect
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image
from torchvision.transforms import v2
from PIL import Image
from omegaconf import OmegaConf
from dotenv import load_dotenv


# -------------------------------------------------------------------------
# Make sure the script can be launched from anywhere inside the repo.
# -------------------------------------------------------------------------
def add_repo_to_path(repo_root: Optional[str] = None):
    if repo_root is None:
        repo_root = os.getcwd()
    repo_root = os.path.abspath(repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


# -------------------------------------------------------------------------
# Basic tensor utilities.
# -------------------------------------------------------------------------
def to_01(x: torch.Tensor) -> torch.Tensor:
    return x.detach().clamp(-1.0, 1.0).add(1.0).div(2.0)


def make_time(value: float, ref: torch.Tensor) -> torch.Tensor:
    return torch.full(
        (ref.shape[0], 1, 1, 1),
        float(value),
        device=ref.device,
        dtype=ref.dtype,
    )


def expand_time_like(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    t = t.to(device=ref.device, dtype=ref.dtype)
    while t.ndim < ref.ndim:
        t = t.unsqueeze(-1)
    if t.shape[0] == 1 and ref.shape[0] != 1:
        t = t.repeat(ref.shape[0], *[1] * (ref.ndim - 1))
    return t


def repeat_first_dim(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.repeat(n, *[1] * (x.ndim - 1))


def load_external_image(
    image_path: str,
    cfg,
    device: torch.device,
    keep_native_size: bool = False,
) -> torch.Tensor:
    """
    Load an external image as a BCHW tensor.

    If keep_native_size=False, use the previous deterministic preprocessing:
    upscale only when needed and take a centered im_size x im_size crop.

    If keep_native_size=True, preserve the original spatial dimensions exactly.
    """
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"External image does not exist: {path}")

    image = Image.open(path).convert("RGB")
    tensor = v2.ToImage()(image)
    tensor = v2.ToDtype(torch.float32, scale=True)(tensor)

    original_h, original_w = tensor.shape[-2:]

    if keep_native_size:
        # Keep the image exactly at its original H x W resolution.
        if original_h % 8 != 0 or original_w % 8 != 0:
            print(
                "[image] warning: native height/width are not multiples of 8. "
                "A U-Net or multiscale RAM architecture may require divisible "
                "spatial dimensions and could fail at runtime."
            )
    else:
        im_size = int(cfg.data.im_size)
        h, w = tensor.shape[-2:]
        if h < im_size or w < im_size:
            scale = max(im_size / float(h), im_size / float(w))
            tensor = v2.functional.resize(
                tensor,
                size=[
                    max(im_size, int(math.ceil(h * scale))),
                    max(im_size, int(math.ceil(w * scale))),
                ],
                antialias=True,
            )

        tensor = v2.functional.center_crop(tensor, [im_size, im_size])

    if bool(cfg.data.get("im_transform", True)):
        tensor = tensor.mul(2.0).sub(1.0)

    tensor = tensor.unsqueeze(0).to(device)
    print(
        f"[image] loaded {path}\n"
        f"[image] processed shape={tuple(tensor.shape)}, "
        f"range=({tensor.min().item():.6g}, {tensor.max().item():.6g})"
    )
    return tensor


def pad_image_to_multiple(
    x: torch.Tensor,
    multiple: int,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Pad only the bottom and right borders so H and W are divisible by `multiple`.
    Returns the padded tensor and the original (H, W), allowing exact cropping
    of reconstructed outputs back to native size.
    """
    if multiple <= 1:
        return x, tuple(x.shape[-2:])

    original_hw = tuple(x.shape[-2:])
    h, w = original_hw
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if pad_h == 0 and pad_w == 0:
        return x, original_hw

    # Reflect padding avoids adding an artificial constant-valued frame.
    x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    print(
        f"[image] internally padded from {(h, w)} to {tuple(x.shape[-2:])} "
        f"for model/physics compatibility"
    )
    return x, original_hw


def crop_to_hw(x: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    h, w = hw
    return x[..., :h, :w]


def configure_runtime_physics(
    model: torch.nn.Module,
    dphys: torch.nn.Module,
    clean: torch.Tensor,
    cfg,
    device: torch.device,
) -> None:
    """
    Rebuild fixed-geometry DeepInv operators for the runtime image shape.

    The configured operators are normally created for
        (C, cfg.data.im_size, cfg.data.im_size).
    Native-size inference therefore requires rebuilding operators whose masks,
    Fourier buffers, or adjoints depend on H and W.
    """
    import deepinv as dinv

    problem_name = str(cfg.problems.get("name", "")).lower()
    forward_name = type(getattr(dphys, "forward_model", None)).__name__
    image_size = tuple(int(v) for v in clean.shape[1:])
    channels, height, width = image_size

    print(
        f"[physics] configured problem={problem_name!r}, "
        f"forward_model={forward_name}, runtime_img_size={image_size}"
    )

    if "super_resolution" in problem_name or "super-resolution" in problem_name:
        factor = int(cfg.problems.downscaling_factor)
        dphys.forward_model = dinv.physics.Downsampling(
            img_size=image_size,
            factor=factor,
            device=device,
            noise_model=dphys.noise_model,
            filter="bicubic",
            padding="reflect",
        ).to(device)
        detail = (
            f"super-resolution, factor={factor}, "
            f"measurement_size={tuple(dphys.A(clean[:1]).shape[1:])}"
        )

    elif "deblurr" in problem_name or "blur" in forward_name.lower():
        from src.v2.physics.blur_sampling import BatchBlurFFT
        if not hasattr(dphys, "filter"):
            raise AttributeError(
                "Cannot rebuild native-size deblurring physics because dphys.filter "
                "is unavailable."
            )
        dphys.forward_model = BatchBlurFFT(
            img_size=image_size,
            filter=dphys.filter,
            device=device,
            noise_model=dphys.noise_model,
        ).to(device)
        detail = f"deblurring/BlurFFT with filter_shape={tuple(dphys.filter.shape)}"

    elif "inpaint" in problem_name:
        # Reuse the exact mask-generation rules from the configured physics,
        # but update the dimensions first.
        dphys.H = height
        dphys.W = width
        if not hasattr(dphys, "_get_mask"):
            raise AttributeError(
                "Cannot rebuild native-size inpainting physics because "
                "dphys._get_mask() is unavailable."
            )

        mask = dphys._get_mask().to(device)
        dphys.mask = mask
        dphys.forward_model = dinv.physics.Inpainting(
            tensor_size=image_size,
            mask=mask,
            noise_model=dphys.noise_model,
        ).to(device)
        observed_fraction = float(mask.float().mean().item())
        detail = (
            f"inpainting with mask_shape={tuple(mask.shape)}, "
            f"observed_fraction={observed_fraction:.6g}"
        )

    elif problem_name in {"identity", "denoising"}:
        detail = "identity/denoising; no geometry-dependent rebuild needed"

    else:
        print(
            "[physics] warning: no native-size rebuild rule is implemented for "
            f"problem={problem_name!r}. The configured operator may still be "
            "tied to cfg.data.im_size."
        )
        return

    # Keep the stacked wrapper synchronized with the rebuilt physics object.
    if hasattr(model, "stacked_dphys"):
        model.stacked_dphys.physics = dphys
        if hasattr(model.stacked_dphys, "physics_list"):
            try:
                model.stacked_dphys.physics_list[0] = dphys
            except Exception:
                pass

    print(f"[physics] rebuilt runtime operator: {detail}")


def euler_flow_map(
    state: torch.Tensor,
    velocity: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    clamp: bool = True,
) -> torch.Tensor:
    delta = expand_time_like(end - start, state)
    out = state + delta * velocity
    return out.clamp(-1.0, 1.0) if clamp else out

# -------------------------------------------------------------------------
# Residual autocorrelation and diagnostics.
# For consistency, we want the residual r = A x_pred - y to be close to
# white noise with variance sigma_y^2. This means:
#     - the histogram of residual values should be close to N(0, sigma_y^2)
#     - the autocorrelation of the residual should be close to a delta function
# -------------------------------------------------------------------------

def center_crop_2d(x: torch.Tensor, crop_size: int) -> torch.Tensor:
    if crop_size <= 0:
        return x
    h, w = x.shape[-2:]
    crop_h = min(crop_size, h)
    crop_w = min(crop_size, w)
    top = (h - crop_h) // 2
    left = (w - crop_w) // 2
    return x[..., top:top + crop_h, left:left + crop_w]


def residual_autocorrelation_fft(residual: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Normalized cyclic autocorrelation averaged over batch and channels.

    Input: residual with shape [B, C, H, W].
    Output: autocorrelation map with shape [H, W], fftshifted, center value 1.
    """
    r = residual.detach().float()
    if r.ndim != 4:
        raise ValueError(f"Expected BCHW residual, got shape {tuple(r.shape)}")

    r = r - r.mean(dim=(-2, -1), keepdim=True)
    fft = torch.fft.fftn(r, dim=(-2, -1))
    ac = torch.fft.ifftn(fft * torch.conj(fft), dim=(-2, -1)).real
    ac = torch.fft.fftshift(ac, dim=(-2, -1))

    center_h = ac.shape[-2] // 2
    center_w = ac.shape[-1] // 2
    zero_lag = ac[..., center_h:center_h + 1, center_w:center_w + 1].clamp_min(eps)
    ac = ac / zero_lag

    return ac.mean(dim=(0, 1)).detach().cpu()


def radial_profile_2d(x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Radial average of a 2D tensor around its center.
    """
    x_np = x.detach().cpu().numpy()
    h, w = x_np.shape
    yy, xx = np.indices((h, w))
    cy = h // 2
    cx = w // 2
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int64)

    max_r = rr.max()
    radial_sum = np.bincount(rr.ravel(), weights=x_np.ravel(), minlength=max_r + 1)
    radial_count = np.bincount(rr.ravel(), minlength=max_r + 1).clip(min=1)
    radial_mean = radial_sum / radial_count

    radii = np.arange(max_r + 1)
    return radii, radial_mean


def off_center_autocorr_stats(ac: torch.Tensor, center_radius: int = 0) -> Dict[str, float]:
    """
    Compute off-center autocorrelation summary.
    For white residuals, off-center values should be close to 0.
    """
    ac = ac.detach().float()
    h, w = ac.shape
    cy, cx = h // 2, w // 2

    yy, xx = torch.meshgrid(
        torch.arange(h, device=ac.device),
        torch.arange(w, device=ac.device),
        indexing="ij",
    )
    dist = torch.sqrt((yy - cy).float() ** 2 + (xx - cx).float() ** 2)
    mask = dist > float(center_radius)

    values = ac[mask]
    return {
        "acf_offcenter_mean": float(values.mean().item()),
        "acf_offcenter_abs_mean": float(values.abs().mean().item()),
        "acf_offcenter_max_abs": float(values.abs().max().item()),
    }


def save_residual_histogram(
    residual: torch.Tensor,
    sigma_y: float,
    path: Path,
    title: str,
    max_points: int = 500000,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    values = residual.detach().flatten().float().cpu().numpy()
    if values.size > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(values.size, size=max_points, replace=False)
        values = values[idx]

    fig = plt.figure(figsize=(6, 4))
    plt.hist(values, bins=100, density=True, alpha=0.75)

    if sigma_y > 0:
        xs = np.linspace(values.min(), values.max(), 500)
        pdf = np.exp(-0.5 * (xs / sigma_y) ** 2) / (sigma_y * np.sqrt(2.0 * np.pi))
        plt.plot(xs, pdf, linewidth=2, label=f"N(0, sigma_y^2), sigma_y={sigma_y:.4g}")
        plt.legend()

    plt.title(title)
    plt.xlabel("Residual value")
    plt.ylabel("Density")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_autocorr_heatmap(ac: torch.Tensor, path: Path, title: str, crop_size: int = 65):
    path.parent.mkdir(parents=True, exist_ok=True)

    ac_crop = center_crop_2d(ac, crop_size).detach().cpu().numpy()

    fig = plt.figure(figsize=(5, 4))
    plt.imshow(ac_crop, origin="lower")
    plt.colorbar(label="normalized autocorrelation")
    plt.title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_radial_autocorr(ac: torch.Tensor, path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)

    radii, profile = radial_profile_2d(ac)

    fig = plt.figure(figsize=(6, 4))
    plt.plot(radii, profile, marker="o", markersize=2)
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.title(title)
    plt.xlabel("Lag radius")
    plt.ylabel("Radial autocorrelation")
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_mean_variance_figure(
    rows: List[Dict[str, Any]],
    sigma_y: float,
    path: Path,
    title: str,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    means = np.array([float(row["residual_mean"]) for row in rows], dtype=np.float64)
    variances = np.array([float(row["residual_var"]) for row in rows], dtype=np.float64)

    fig = plt.figure(figsize=(7, 4))
    ax1 = plt.gca()
    ax1.plot(means, marker="o", label="empirical mean")
    ax1.axhline(0.0, linestyle="--", linewidth=1, label="target mean 0")
    ax1.set_xlabel("sample index")
    ax1.set_ylabel("mean")

    ax2 = ax1.twinx()
    ax2.plot(variances, marker="x", label="empirical variance")
    ax2.axhline(float(sigma_y) ** 2, linestyle=":", linewidth=2, label="target sigma_y^2")
    ax2.set_ylabel("variance")

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

    plt.title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

def tensor_stats_dict(
    x: torch.Tensor,
    prefix: str,
    eps: float = 1e-6,
    max_quantile_points: int = 1_000_000,
) -> Dict[str, float]:
    """
    Compute exact scalar statistics and approximate quantiles.

    torch.quantile has a CUDA/input-size limitation for very large native-size
    images. To avoid that failure, quantiles are evaluated on a deterministic,
    evenly spaced subset of at most `max_quantile_points` values. Min, max,
    mean, std, and saturation fractions are still computed on the full tensor.
    """
    x = x.detach().float()
    flat = x.flatten()

    if max_quantile_points > 0 and flat.numel() > max_quantile_points:
        stride = max(1, math.ceil(flat.numel() / max_quantile_points))
        quantile_values = flat[::stride][:max_quantile_points]
    else:
        quantile_values = flat

    quantiles = torch.quantile(
        quantile_values,
        torch.tensor(
            [0.001, 0.01, 0.99, 0.999],
            device=quantile_values.device,
            dtype=quantile_values.dtype,
        ),
    )

    return {
        f"{prefix}_min": float(x.min().item()),
        f"{prefix}_max": float(x.max().item()),
        f"{prefix}_mean": float(x.mean().item()),
        f"{prefix}_std": float(x.std(unbiased=False).item()),
        f"{prefix}_q001": float(quantiles[0].item()),
        f"{prefix}_q01": float(quantiles[1].item()),
        f"{prefix}_q99": float(quantiles[2].item()),
        f"{prefix}_q999": float(quantiles[3].item()),
        f"{prefix}_frac_le_minus1": float((x <= -1.0 + eps).float().mean().item()),
        f"{prefix}_frac_ge_plus1": float((x >= 1.0 - eps).float().mean().item()),
        f"{prefix}_quantile_num_points": int(quantile_values.numel()),
    }

@torch.no_grad()
def measurement_consistency_diagnostics(
    dphys,
    x_pred: torch.Tensor,
    y: torch.Tensor,
    sigma_y: float,
    out_dir: Path,
    prefix: str,
    global_start_idx: int,
    acf_crop_size: int = 65,
) -> List[Dict[str, Any]]:
    """
    Compute diagnostics for r = A x_pred - y.

    Saves:
        - residual histogram
        - autocorrelation heatmap
        - radial autocorrelation
        - mean/variance figure
        - residual_stats_<prefix>.csv
        - residual_summary_<prefix>.json
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    Ax = dphys.A(x_pred.detach())
    residual = Ax - y

    if residual.ndim != 4:
        raise ValueError(f"Expected residual BCHW, got shape {tuple(residual.shape)}")

    residual_float = residual.detach().float()
    flat = residual_float.flatten(1)

    per_sample_mean = flat.mean(dim=1)
    per_sample_var = flat.var(dim=1, unbiased=False)
    per_sample_abs_mean = flat.abs().mean(dim=1)
    per_sample_mse_to_zero = flat.square().mean(dim=1)

    ac = residual_autocorrelation_fft(residual_float)
    ac_stats = off_center_autocorr_stats(ac, center_radius=0)

    rows: List[Dict[str, Any]] = []
    for i in range(residual.shape[0]):
        rows.append(
            {
                "sample_idx": global_start_idx + i,
                "prefix": prefix,
                "residual_mean": float(per_sample_mean[i].item()),
                "residual_var": float(per_sample_var[i].item()),
                "residual_abs_mean": float(per_sample_abs_mean[i].item()),
                "residual_mse_to_zero": float(per_sample_mse_to_zero[i].item()),
                "target_sigma_y": float(sigma_y),
                "target_sigma_y_sq": float(sigma_y) ** 2,
                "acf_offcenter_mean": ac_stats["acf_offcenter_mean"],
                "acf_offcenter_abs_mean": ac_stats["acf_offcenter_abs_mean"],
                "acf_offcenter_max_abs": ac_stats["acf_offcenter_max_abs"],
            }
        )

    # Figures.
    fig_dir = out_dir / "figures"
    save_residual_histogram(
        residual=residual_float,
        sigma_y=sigma_y,
        path=fig_dir / f"{prefix}_residual_hist.png",
        title=f"{prefix}: residual histogram r = A x - y",
    )
    save_autocorr_heatmap(
        ac=ac,
        path=fig_dir / f"{prefix}_residual_autocorr_heatmap.png",
        title=f"{prefix}: normalized residual autocorrelation",
        crop_size=acf_crop_size,
    )
    save_radial_autocorr(
        ac=ac,
        path=fig_dir / f"{prefix}_residual_radial_autocorr.png",
        title=f"{prefix}: radial residual autocorrelation",
    )
    save_mean_variance_figure(
        rows=rows,
        sigma_y=sigma_y,
        path=fig_dir / f"{prefix}_residual_mean_variance.png",
        title=f"{prefix}: residual mean and variance",
    )

    # CSV.
    csv_path = out_dir / f"residual_stats_{prefix}.csv"
    base_fieldnames = [
        "sample_idx",
        "source_index",
        "repeat_index",
        "num_steps",
        "t_y",
        "y_index",
        "timesteps",
        "psnr_1step",
        "lpips_1step",
        "psnr_final",
        "lpips_final",
    ]

    extra_keys = []
    for row in rows:
        for key in row.keys():
            if key not in base_fieldnames and key not in extra_keys:
                extra_keys.append(key)

    fieldnames = base_fieldnames + extra_keys
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # JSON summary.
    all_values = residual_float.flatten()
    summary = {
        "prefix": prefix,
        "shape_residual": list(residual.shape),
        "global_mean": float(all_values.mean().item()),
        "global_var": float(all_values.var(unbiased=False).item()),
        "global_abs_mean": float(all_values.abs().mean().item()),
        "target_sigma_y": float(sigma_y),
        "target_sigma_y_sq": float(sigma_y) ** 2,
        **ac_stats,
    }

    json_path = out_dir / f"residual_summary_{prefix}.json"
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[residual:{prefix}] mean={summary['global_mean']:.6g}, "
        f"var={summary['global_var']:.6g}, "
        f"target_var={summary['target_sigma_y_sq']:.6g}, "
        f"acf_abs_mean={summary['acf_offcenter_abs_mean']:.6g}, "
        f"acf_max_abs={summary['acf_offcenter_max_abs']:.6g}"
    )

    return rows


# -------------------------------------------------------------------------
# Conditioning schedule.
#
# Training-side intended schedule:
#     y_t = a(t) Ax + b(t) eps_y
#
# with:
#     a(t) = 1 - (1 - y_signal_min) t
#     b(t) = y_noise_max t
#
# At inference, the observed y already contains sigma_y noise:
#     y = Ax + sigma_y eps_obs
#
# To build y_t at large t, use:
#     y_t = a(t) y + extra_std(t) eps_extra
#
# where:
#     extra_std(t)^2 = b(t)^2 - [a(t) sigma_y]^2
#
# so the total noise level in y_t matches b(t).
# -------------------------------------------------------------------------
def y_schedule_coeffs(cfg, t: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    conditioning = cfg.get("conditioning", {})
    y_signal_min = float(conditioning.get("y_signal_min", 1.0))
    y_noise_max = float(conditioning.get("y_noise_max", cfg.diffusion.sigma_data))

    tt = expand_time_like(t, y)
    a_t = 1.0 - (1.0 - y_signal_min) * tt
    b_t = y_noise_max * tt
    return a_t, b_t


def y_from_observed_with_extra_noise(
    y: torch.Tensor,
    t: torch.Tensor,
    sigma_y: float,
    cfg,
    noise_y: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if noise_y is None:
        noise_y = torch.randn_like(y)

    a_t, b_t = y_schedule_coeffs(cfg, t, y)

    existing_std = torch.abs(a_t) * float(sigma_y)
    extra_var = torch.clamp(b_t.square() - existing_std.square(), min=0.0)
    extra_std = torch.sqrt(extra_var)

    return a_t * y + extra_std * noise_y


def infer_second_step_time_from_sigma_y(cfg, sigma_y: float) -> float:
    """
    Solve b(t) = sigma_y for the linear b(t) = y_noise_max * t.

    This is the time at which the training conditioning path has the same
    nominal y-noise level as the observed measurement. At the second step,
    we then use y directly as y_t, as requested.
    """
    conditioning = cfg.get("conditioning", {})
    y_noise_max = float(conditioning.get("y_noise_max", cfg.diffusion.sigma_data))
    y_signal_min = float(conditioning.get("y_signal_min", cfg.diffusion.sigma_data))

    if y_noise_max <= 0:
        return 0.0

    #t = float(sigma_y) / y_noise_max
    t = 1/(y_noise_max/float(sigma_y) - y_signal_min + 1)
    return max(0.0, min(1.0, t))


# -------------------------------------------------------------------------
# Model construction.
# -------------------------------------------------------------------------
def _ram_has_xt_identity_last_block(ram: torch.nn.Module) -> bool:
    """Return True when RAM contains the new x_t/identity final Krylov block."""
    try:
        last_block = ram.m_up1.enc[-1]
    except (AttributeError, IndexError, TypeError):
        return False

    return bool(
        getattr(last_block, "measurement_mode", None) == "xt_identity"
        or hasattr(last_block, "PhysicsBlock_xt")
        or hasattr(last_block, "conv1xy")
    )


def _configure_ram_architecture(
    ram: torch.nn.Module,
    architecture: str,
    device: torch.device,
) -> torch.nn.Module:
    """
    Configure the RAM last decoder block before loading the checkpoint.

    The current/new ram.py hard-codes ``m_up1`` to use ``xt_identity`` in its
    last residual block.  Old checkpoints instead expect all four residual
    blocks in ``m_up1`` to use the original stacked measurement branch.  We
    rebuild only ``m_up1`` for old checkpoints so that key names, parameters,
    and forward behaviour match the architecture that was actually trained.
    """
    architecture = str(architecture).lower()
    if architecture not in {"old", "new"}:
        raise ValueError(f"Unknown RAM architecture: {architecture!r}")

    has_new_last_block = _ram_has_xt_identity_last_block(ram)

    if architecture == "new":
        if not has_new_last_block:
            raise RuntimeError(
                "The checkpoint uses the new RAM architecture, but the imported "
                "ram.py does not provide the xt_identity final block. Install/use "
                "the new ram.py before sampling this checkpoint."
            )
        setattr(ram, "_bam_architecture", "new")
        return ram

    # Old checkpoint + already-old RAM implementation: nothing to change.
    if not has_new_last_block:
        setattr(ram, "_bam_architecture", "old")
        return ram

    # Old checkpoint + new RAM implementation: reconstruct the old m_up1.
    ram_module = inspect.getmodule(type(ram))
    BaseEncBlock = getattr(ram_module, "BaseEncBlock", None)
    if BaseEncBlock is None:
        raise RuntimeError(
            "Could not find BaseEncBlock in the imported RAM module; cannot "
            "reconstruct the old RAM architecture."
        )

    signature = inspect.signature(BaseEncBlock.__init__)
    if "last_block_mode" not in signature.parameters:
        raise RuntimeError(
            "The imported RAM reports the new final block but BaseEncBlock does "
            "not expose last_block_mode; cannot safely build the old variant."
        )

    try:
        first_block = ram.m_up1.enc[0]
        channels = int(first_block.conv1.in_channels)
        num_blocks = int(len(ram.m_up1.enc))
    except (AttributeError, IndexError, TypeError) as exc:
        raise RuntimeError("Could not infer the m_up1 layout from RAM.") from exc

    ram.m_up1 = BaseEncBlock(
        channels,
        channels,
        nb=num_blocks,
        img_channels=ram.in_channels,
        decode_upscale=1,
        last_block_mode="stacked",
    ).to(device)
    setattr(ram, "_bam_architecture", "old")
    return ram


def build_model(cfg, device: torch.device, ram_architecture: str):
    from src.v2.physics.forward_models import get_physics_model
    from src.v2.physics.stacked_sbm_physics import StackedJointPhysics
    from src.v2.scheduler.scheduler import SIScheduler
    from src.v2.models.models import Models
    from model_ram.ram.ram.models.ram import RAM as MyRAM

    dphys = get_physics_model(name=cfg.problems.name, cfg=cfg, device=device)
    stacked_dphys = StackedJointPhysics(physics=dphys, device=device, cfg=cfg)
    scheduler = SIScheduler(cfg=cfg, device=device)

    ram = MyRAM(device=device, cfg=cfg).to(device)
    ram = _configure_ram_architecture(ram, ram_architecture, device)

    model = Models(
        dphys=dphys,
        stacked_dphys=stacked_dphys,
        scheduler=scheduler,
        device=device,
        cfg=cfg,
        ram=ram,
    ).to(device)

    print(f"[architecture] built RAM architecture={ram_architecture}")
    return model, dphys, scheduler


# -------------------------------------------------------------------------
# Checkpoint loading.
# -------------------------------------------------------------------------
def strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if all(k.startswith(prefix) for k in state_dict.keys()):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def clean_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        kk = k
        if kk.startswith("module."):
            kk = kk[len("module."):]
        if kk.startswith("_orig_mod."):
            kk = kk[len("_orig_mod."):]
        out[kk] = v
    return out


def looks_like_state_dict(obj) -> bool:
    return isinstance(obj, dict) and len(obj) > 0 and all(
        torch.is_tensor(v) or isinstance(v, torch.nn.Parameter)
        for v in obj.values()
    )


def extract_state_dict(ckpt):
    """
    Handles several common checkpoint layouts:
        - direct state_dict
        - {"model_state_dict": ...}
        - {"ema_model_state_dict": ...}
        - {"ema_model": state_dict or nn.Module}
        - {"state_dict": ...}
        - {"ram": ...}
    """
    if looks_like_state_dict(ckpt):
        return ckpt

    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint object of type {type(ckpt)}")

    priority_keys = [
        "ema_model_state_dict",
        "ema_state_dict",
        "ema_model",
        "model_ema",
        "model_state_dict",
        "state_dict",
        "model",
        "ram_state_dict",
        "ram",
        "net",
    ]

    for key in priority_keys:
        if key not in ckpt:
            continue

        obj = ckpt[key]

        if isinstance(obj, torch.nn.Module):
            return obj.state_dict()

        if looks_like_state_dict(obj):
            return obj

        if isinstance(obj, dict):
            nested = extract_state_dict(obj)
            if nested is not None:
                return nested

    raise KeyError(
        "Could not find a state_dict in checkpoint. "
        f"Available top-level keys: {list(ckpt.keys())}"
    )


def read_checkpoint_state_dict(
    ckpt_path: str,
    map_location: Any = "cpu",
) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = extract_state_dict(ckpt)
    return clean_state_dict_keys(state_dict)


def detect_ram_architecture(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    Detect whether a checkpoint was trained with the old stacked final block or
    the new x_t/identity final block.

    New checkpoints contain parameters unique to the final ``xt_identity``
    branch.  State-dict prefixes do not matter because the markers are searched
    anywhere in each key.
    """
    new_markers = (
        "PhysicsBlock_xt",
        "conv1xy",
        "gainxt",
        "gainxy",
    )
    return "new" if any(
        any(marker in key for marker in new_markers)
        for key in state_dict.keys()
    ) else "old"


def _validate_architecture_load(
    architecture: str,
    missing: List[str],
    unexpected: List[str],
) -> None:
    """Reject silent old/new last-block mismatches after a non-strict load."""
    architecture_markers = (
        "m_up1.enc.3.PhysicsBlock_xt",
        "m_up1.enc.3.conv1xy",
        "m_up1.enc.3.gainxt",
        "m_up1.enc.3.gainxy",
    )
    critical_missing = [
        key for key in missing if any(marker in key for marker in architecture_markers)
    ]
    critical_unexpected = [
        key for key in unexpected if any(marker in key for marker in architecture_markers)
    ]
    if critical_missing or critical_unexpected:
        raise RuntimeError(
            "RAM architecture/checkpoint mismatch after loading. "
            f"selected={architecture}, critical_missing={critical_missing[:8]}, "
            f"critical_unexpected={critical_unexpected[:8]}"
        )


def load_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str,
    device: torch.device,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
):
    if state_dict is None:
        state_dict = read_checkpoint_state_dict(ckpt_path, map_location=device)
    else:
        state_dict = clean_state_dict_keys(state_dict)

    # First try full model.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # If it looks like a RAM-only checkpoint, try loading into model.ram.
    too_many_unexpected = len(unexpected) > 0.5 * max(len(state_dict), 1)
    too_many_missing = len(missing) > 0.5 * max(len(model.state_dict()), 1)

    if too_many_unexpected or too_many_missing:
        ram_sd = clean_state_dict_keys(state_dict)
        ram_sd = strip_prefix_if_present(ram_sd, "ram.")

        missing_ram, unexpected_ram = model.ram.load_state_dict(ram_sd, strict=False)
        architecture = getattr(model.ram, "_bam_architecture", "unknown")
        _validate_architecture_load(architecture, missing_ram, unexpected_ram)

        print("[checkpoint] Loaded into model.ram")
        print(f"[checkpoint] missing_ram={len(missing_ram)}, unexpected_ram={len(unexpected_ram)}")
        if len(missing_ram) > 0:
            print("[checkpoint] first missing RAM keys:", missing_ram[:10])
        if len(unexpected_ram) > 0:
            print("[checkpoint] first unexpected RAM keys:", unexpected_ram[:10])
    else:
        architecture = getattr(model.ram, "_bam_architecture", "unknown")
        _validate_architecture_load(architecture, missing, unexpected)

        print("[checkpoint] Loaded into full model")
        print(f"[checkpoint] missing={len(missing)}, unexpected={len(unexpected)}")
        if len(missing) > 0:
            print("[checkpoint] first missing keys:", missing[:10])
        if len(unexpected) > 0:
            print("[checkpoint] first unexpected keys:", unexpected[:10])


# -------------------------------------------------------------------------
# Velocity prediction and N-step SI sampling.
#
# We still call model.ram directly, avoiding any legacy reset logic in
# Models.forward, but adapt the RAM keyword arguments to the imported version:
#   - old RAM: physics only;
#   - new RAM: physics + original y_physics + t + s.
# -------------------------------------------------------------------------
def _ram_forward_supports(ram: torch.nn.Module, name: str) -> bool:
    signature = inspect.signature(ram.forward)
    return bool(
        name in signature.parameters
        or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    )


@torch.no_grad()
def predict_velocity(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    y_t: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    cfg,
) -> torch.Tensor:
    stacked_input = model.stacked_dphys(
        y=y_t,
        xt=x_t,
        t=start,
        s=end,
        x_shape=x_t.shape,
    )

    model.stacked_dphys.set_noise_model(t=start, s=end, x_shape=x_t.shape)

    ram_kwargs: Dict[str, Any] = {"physics": model.stacked_dphys}
    if _ram_forward_supports(model.ram, "y_physics"):
        # This is essential for the new final block: y_t must be processed by
        # the original inverse-problem operator, not by RAM's identity fallback.
        ram_kwargs["y_physics"] = model.dphys
    if _ram_forward_supports(model.ram, "t"):
        ram_kwargs["t"] = start
    if _ram_forward_supports(model.ram, "s"):
        ram_kwargs["s"] = end

    out = model.ram(stacked_input, **ram_kwargs)

    if isinstance(out, (tuple, list)):
        F_theta = out[0]
    else:
        F_theta = out

    velocity_output_scale = float(
        cfg.get("conditioning", {}).get("velocity_output_scale", cfg.diffusion.sigma_data)
    )
    return velocity_output_scale * F_theta

def parse_custom_timesteps(value: Optional[str]) -> Optional[List[float]]:
    """
    Parse a custom comma/semicolon/space-separated list of start times.

    Examples:
        --timesteps "1,0.9,0.7,0.5,0.25"
        --timesteps "[1, 0.9, 0.7, 0.5, 0.25]"

    These are start times for maps X_{t,0}, so do not include 0.
    """
    if value is None:
        return None

    value = value.strip()
    if value == "":
        return None

    value = value.replace("[", "").replace("]", "")
    value = value.replace(";", ",").replace(" ", ",")

    parts = [p for p in value.split(",") if p.strip() != ""]
    times = [float(p) for p in parts]

    if len(times) == 0:
        return None

    for t in times:
        if not (0.0 < t <= 1.0):
            raise ValueError(
                f"Invalid custom timestep {t}. "
                "Timesteps must satisfy 0 < t <= 1. Do not include 0, "
                "because each step already maps to endpoint 0."
            )

    # Remove exact duplicates after sorting.
    times = sorted(times, reverse=True)
    unique_times = []
    for t in times:
        if len(unique_times) == 0 or abs(t - unique_times[-1]) > 1.0e-10:
            unique_times.append(t)

    return unique_times


def build_sampling_times(
    num_steps: int,
    t_y: float,
    custom_timesteps: Optional[List[float]] = None,
) -> Tuple[List[float], int]:
    """
    Return start times for maps X_{t,0}.

    If custom_timesteps is None, use N equally spaced values between 1 and 0,
    excluding 0:
        N=1 -> [1]
        N=2 -> [1, 1/2]
        N=4 -> [1, 3/4, 1/2, 1/4]

    If custom_timesteps is provided, use those values instead.

    In both cases, the point closest to t_y is replaced by exactly t_y.
    The first point is kept fixed, because the first iteration starts from
    prior noise before any previous x_0 prediction exists.
    """
    if custom_timesteps is not None:
        base = [float(t) for t in custom_timesteps]
        if len(base) < 1:
            raise ValueError("custom_timesteps must contain at least one value.")
    else:
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        base = torch.linspace(1.0, 0.0, steps=num_steps + 1)[:-1].tolist()

    base = sorted([max(0.0, min(1.0, float(t))) for t in base], reverse=True)

    if len(base) == 1:
        return base, -1

    # Keep the first start time fixed. Usually this is t=1.
    candidate_indices = list(range(1, len(base)))
    replace_idx = min(candidate_indices, key=lambda i: abs(float(base[i]) - float(t_y)))
    base[replace_idx] = float(t_y)

    # Sort again after replacement.
    times = sorted([max(0.0, min(1.0, float(t))) for t in base], reverse=True)
    y_index = min(range(len(times)), key=lambda i: abs(times[i] - float(t_y)))

    return times, y_index


def apply_A_noiseless(dphys: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply the noiseless forward operator A, not the noisy dphys(x) call."""
    if hasattr(dphys, "A"):
        return dphys.A(x)
    if hasattr(dphys, "forward_model") and hasattr(dphys.forward_model, "A"):
        return dphys.forward_model.A(x)
    raise AttributeError("Could not find a noiseless A operator on dphys.")


def y_at_observation_level(y: torch.Tensor, t_y: float, cfg) -> torch.Tensor:
    """
    Construct y_{t_y} from the observed measurement y.

    t_y is chosen so that b_y(t_y) / a_y(t_y) = sigma_y, hence
        a_y(t_y) y = a_y(t_y) Ax + b_y(t_y) eps
    is consistent with the training-side SI measurement path.
    """
    t_y_tensor = make_time(t_y, y)
    a_y, _ = y_schedule_coeffs(cfg, t_y_tensor, y)
    return a_y * y


def y_bridge_from_observation_level_to_Ax(
    y: torch.Tensor,
    Ax: torch.Tensor,
    t: torch.Tensor,
    t_y: float,
    cfg,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """
    Bridge measurement states for t < t_y between:
        y_0     = Ax, where x is the previous clean prediction,
        y_{t_y} = a_y(t_y) y, where y is the observed noisy measurement.

    We use the same-noise SI bridge. If
        y_t = a_y(t) Ax + b_y(t) eps,
    and y_{t_y} is fixed, then for t <= t_y:
        y_t = a_y(t) Ax + [b_y(t)/b_y(t_y)] [y_{t_y} - a_y(t_y) Ax].
    """
    t = expand_time_like(t, y)
    t_y_tensor = make_time(t_y, y)

    a_t, b_t = y_schedule_coeffs(cfg, t, y)
    a_ty, b_ty = y_schedule_coeffs(cfg, t_y_tensor, y)
    y_ty = a_ty * y

    beta = b_t / b_ty.clamp_min(eps)
    return a_t * Ax + beta * (y_ty - a_ty * Ax)


def make_x_t_from_prediction(
    x_pred: Optional[torch.Tensor],
    t: torch.Tensor,
    x_shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    sigma_data: float,
) -> torch.Tensor:
    eps_x = torch.randn(x_shape, device=device, dtype=dtype)
    if x_pred is None:
        # First step: start from prior noise. This is intended for t=1.
        return sigma_data * eps_x
    return (1.0 - t) * x_pred.detach() + t * sigma_data * eps_x




@torch.no_grad()
def sample_n_steps(
    model: torch.nn.Module,
    dphys: torch.nn.Module,
    y: torch.Tensor,
    cfg,
    sigma_y: float,
    x_shape: Tuple[int, ...],
    num_steps: int,
    t_y_override: Optional[float] = None,
    custom_timesteps: Optional[List[float]] = None,
    clamp_sample: bool = True,
) -> Dict[str, Any]:
    """
    N-step refinement sampler using learned maps X_{t,0}.

    At every map starting from t, RAM predicts

        F = F_theta(x_t, y_t; t, 0),

    and the current clean estimate is obtained with one Euler flow-map update
    from t directly to 0. The estimate is then reused to construct the next
    refinement state.
    """
    sigma_data = float(cfg.diffusion.sigma_data)

    t_y = (
        float(t_y_override)
        if t_y_override is not None
        else infer_second_step_time_from_sigma_y(cfg, sigma_y)
    )
    t_y = max(0.0, min(0.98, t_y))
    times, y_index = build_sampling_times(
        num_steps=num_steps,
        t_y=t_y,
        custom_timesteps=custom_timesteps,
    )

    x_prev: Optional[torch.Tensor] = None
    x_first: Optional[torch.Tensor] = None
    x_last_start: Optional[torch.Tensor] = None
    step_records: List[Dict[str, Any]] = []

    # Reuse one y-noise realization along the ordinary sampling trajectory.
    fixed_noise = torch.randn_like(y)

    for step_idx, t_value in enumerate(times):
        ref = (
            x_prev
            if x_prev is not None
            else torch.empty(x_shape, device=y.device, dtype=y.dtype)
        )
        t_cur = make_time(t_value, ref)
        t0 = make_time(0.0, ref)

        x_t = make_x_t_from_prediction(
            x_pred=x_prev,
            t=t_cur,
            x_shape=x_shape,
            device=y.device,
            dtype=y.dtype,
            sigma_data=sigma_data,
        )

        if t_value >= t_y - 1.0e-8:
            y_t = y_from_observed_with_extra_noise(
                y=y,
                t=make_time(t_value, y),
                sigma_y=sigma_y,
                cfg=cfg,
                noise_y=fixed_noise,
            )
            y_mode = (
                "observed_extra_noise"
                if t_value > t_y + 1.0e-8
                else "observed_y_level"
            )
        else:
            if x_prev is None:
                raise RuntimeError(
                    "Need a previous x_0 prediction to bridge y_t for t < t_y."
                )
            Ax_prev = apply_A_noiseless(dphys, x_prev.detach())
            y_t = y_bridge_from_observation_level_to_Ax(
                y=y,
                Ax=Ax_prev,
                t=make_time(t_value, y),
                t_y=t_y,
                cfg=cfg,
            )
            y_mode = "bridge_to_Ax_prev"

        velocity = predict_velocity(
            model=model,
            x_t=x_t,
            y_t=y_t,
            start=t_cur,
            end=t0,
            cfg=cfg,
        )

        x_pred = euler_flow_map(
            state=x_t,
            velocity=velocity,
            start=t_cur,
            end=t0,
            clamp=clamp_sample,
        )

        if x_first is None:
            x_first = x_pred
        x_last_start = x_t
        x_prev = x_pred

        step_records.append(
            {
                "step_index": step_idx,
                "time": float(t_value),
                "y_mode": y_mode,
                "x_t": x_t.detach(),
                "y_t": y_t.detach(),
                "x_pred": x_pred.detach(),
            }
        )

    assert x_first is not None and x_prev is not None and x_last_start is not None
    return {
        "x_1step": x_first,
        "x_final": x_prev,
        "x_last_start": x_last_start,
        "t_y": float(t_y),
        "times": times,
        "y_index": int(y_index),
        "steps": step_records,
    }

def compute_psnr_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 2.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Per-image PSNR for tensors in [-1, 1]."""
    pred = pred.detach().clamp(-1.0, 1.0).float()
    target = target.detach().clamp(-1.0, 1.0).float()
    mse = (pred - target).pow(2).flatten(1).mean(dim=1)
    return 20.0 * math.log10(float(data_range)) - 10.0 * torch.log10(mse.clamp_min(eps))


def prepare_for_lpips(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().clamp(-1.0, 1.0).float()
    if x.ndim != 4:
        raise ValueError(f"LPIPS expects BCHW tensors, got shape {tuple(x.shape)}")
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    if x.shape[1] == 3:
        return x
    raise ValueError(
        f"LPIPS expects 1 or 3 image channels, got {x.shape[1]}. "
        "Use --no-lpips for non-RGB/non-grayscale tensors."
    )


class LPIPSEvaluator:
    """Small wrapper supporting either the `lpips` package or torchmetrics."""

    def __init__(self, device: torch.device, net_type: str = "alex"):
        self.device = device
        self.impl = None
        self.metric = None
        self.has_reduction_none = False

        try:
            import lpips  # type: ignore

            self.metric = lpips.LPIPS(net=net_type).eval().to(device)
            self.impl = "lpips"
            print(f"[metrics] Using lpips.LPIPS(net='{net_type}')")
            return
        except Exception as exc_lpips:
            lpips_error = exc_lpips

        try:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # type: ignore

            try:
                self.metric = LearnedPerceptualImagePatchSimilarity(
                    net_type=net_type,
                    normalize=False,
                    reduction="none",
                ).eval().to(device)
                self.has_reduction_none = True
            except TypeError:
                self.metric = LearnedPerceptualImagePatchSimilarity(
                    net_type=net_type,
                    normalize=False,
                ).eval().to(device)
                self.has_reduction_none = False

            self.impl = "torchmetrics"
            print(f"[metrics] Using torchmetrics LPIPS(net_type='{net_type}')")
            return
        except Exception as exc_tm:
            raise ImportError(
                "LPIPS was requested, but neither `lpips` nor a compatible "
                "`torchmetrics.image.lpip` implementation could be loaded. "
                "Install one of them, or rerun with --no-lpips.\n"
                f"lpips import error: {repr(lpips_error)}\n"
                f"torchmetrics import error: {repr(exc_tm)}"
            )

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_lp = prepare_for_lpips(pred).to(self.device)
        target_lp = prepare_for_lpips(target).to(self.device)

        if self.impl == "lpips":
            values = self.metric(pred_lp, target_lp)
            return values.detach().flatten()

        if self.has_reduction_none:
            values = self.metric(pred_lp, target_lp)
            if hasattr(self.metric, "reset"):
                self.metric.reset()
            return values.detach().flatten()

        # Older torchmetrics versions only return a scalar for a batch. Loop to
        # still write per-image values in metrics.csv.
        values = []
        for i in range(pred_lp.shape[0]):
            value = self.metric(pred_lp[i:i + 1], target_lp[i:i + 1])
            values.append(value.detach().reshape(1))
            if hasattr(self.metric, "reset"):
                self.metric.reset()
        return torch.cat(values, dim=0)


def save_batch_images(tensor: torch.Tensor, out_dir: Path, prefix: str, global_start_idx: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(tensor.shape[0]):
        save_image(
            to_01(tensor[i]),
            out_dir / f"{prefix}_{global_start_idx + i:05d}.png",
        )


def is_image_batch(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 4 and tensor.shape[1] in (1, 3)


def save_grid(tensor: torch.Tensor, path: Path, nrow: Optional[int] = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if nrow is None or nrow <= 0:
        nrow = max(1, int(math.ceil(math.sqrt(tensor.shape[0]))))
    save_image(to_01(tensor.cpu()), path, nrow=nrow)


def append_grid_tensor(
    storage: List[torch.Tensor],
    tensor: torch.Tensor,
    max_images: int,
) -> int:
    if max_images <= 0:
        return 0
    current = sum(chunk.shape[0] for chunk in storage)
    remaining = max_images - current
    if remaining <= 0:
        return 0
    take = min(remaining, tensor.shape[0])
    storage.append(tensor[:take].detach().cpu())
    return take


def summarize_metric_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    keys = [
        "psnr_1step",
        "psnr_final",
        "lpips_1step",
        "lpips_final",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = []
        for row in rows:
            value = row.get(key, "")
            if value == "" or value is None:
                continue
            values.append(float(value))
        if not values:
            continue
        tensor = torch.tensor(values, dtype=torch.float64)
        summary[key] = {
            "mean": float(tensor.mean().item()),
            "std": float(tensor.std(unbiased=False).item()),
            "min": float(tensor.min().item()),
            "max": float(tensor.max().item()),
            "n": int(tensor.numel()),
        }
    return summary


def write_metrics(out_dir: Path, rows: List[Dict[str, Any]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "metrics.csv"
    json_path = out_dir / "metrics_summary.json"

    base_fieldnames = [
        "sample_idx",
        "source_index",
        "repeat_index",
        "num_steps",
        "t_y",
        "y_index",
        "timesteps",
        "psnr_1step",
        "lpips_1step",
        "psnr_final",
        "lpips_final",
    ]

    extra_keys = []
    for row in rows:
        for key in row.keys():
            if key not in base_fieldnames and key not in extra_keys:
                extra_keys.append(key)

    fieldnames = base_fieldnames + extra_keys

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    summary = summarize_metric_rows(rows)
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"[metrics] wrote per-sample metrics to: {csv_path}")
    print(f"[metrics] wrote aggregate metrics to: {json_path}")
    if summary:
        for key, value in summary.items():
            print(
                f"[metrics] {key}: mean={value['mean']:.4f}, "
                f"std={value['std']:.4f}, n={value['n']}"
            )


def add_metric_rows(
    rows: List[Dict[str, Any]],
    global_start_idx: int,
    source_indices: List[int],
    repeat_indices: List[int],
    num_steps: int,
    t_y: float,
    y_index: int,
    timesteps: List[float],
    clean: torch.Tensor,
    x_1step: torch.Tensor,
    x_final: torch.Tensor,
    lpips_evaluator: Optional[LPIPSEvaluator],
):
    psnr_1 = compute_psnr_batch(x_1step, clean).detach().cpu()
    psnr_final = compute_psnr_batch(x_final, clean).detach().cpu()

    lpips_1 = None
    lpips_final = None
    if lpips_evaluator is not None:
        lpips_1 = lpips_evaluator(x_1step, clean).detach().cpu()
        lpips_final = lpips_evaluator(x_final, clean).detach().cpu()

    timesteps_str = ";".join(f"{float(t):.8f}" for t in timesteps)
    batch_size = clean.shape[0]
    for i in range(batch_size):
        row = {
            "sample_idx": global_start_idx + i,
            "source_index": source_indices[i],
            "repeat_index": repeat_indices[i],
            "num_steps": int(num_steps),
            "t_y": float(t_y),
            "y_index": int(y_index),
            "timesteps": timesteps_str,
            "psnr_1step": float(psnr_1[i].item()),
            "lpips_1step": "" if lpips_1 is None else float(lpips_1[i].item()),
            "psnr_final": float(psnr_final[i].item()),
            "lpips_final": "" if lpips_final is None else float(lpips_final[i].item()),
        }
        row.update(tensor_stats_dict(x_final[i:i + 1], "x_final"))
        row.update(tensor_stats_dict(clean[i:i + 1], "clean"))
        rows.append(row)


class RunningPosteriorStats:
    """
    Online per-pixel mean and population variance for BCHW posterior samples.

    Only two full-resolution CPU tensors are retained (mean and M2), so this
    remains practical for native-resolution images where storing every sample
    would consume several gigabytes.
    """

    def __init__(self):
        self.count = 0
        self.mean: Optional[torch.Tensor] = None
        self.m2: Optional[torch.Tensor] = None

    @torch.no_grad()
    def update(self, samples: torch.Tensor) -> None:
        samples = samples.detach().cpu().float()
        if samples.ndim != 4:
            raise ValueError(
                f"RunningPosteriorStats expects BCHW samples, got {tuple(samples.shape)}"
            )
        if samples.shape[0] == 0:
            return

        batch_count = int(samples.shape[0])
        batch_mean = samples.mean(dim=0, keepdim=True)
        batch_m2 = (samples - batch_mean).square().sum(dim=0, keepdim=True)

        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return

        assert self.mean is not None and self.m2 is not None
        new_count = self.count + batch_count
        delta = batch_mean - self.mean

        self.mean = self.mean + delta * (batch_count / float(new_count))
        self.m2 = (
            self.m2
            + batch_m2
            + delta.square() * (self.count * batch_count / float(new_count))
        )
        self.count = new_count

    def finalize(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.count <= 0 or self.mean is None or self.m2 is None:
            raise RuntimeError("No posterior samples were accumulated.")

        variance = self.m2 / float(self.count)
        std = variance.clamp_min(0.0).sqrt()
        return self.mean, std


def save_single_mode_posterior_summary(
    out_dir: Path,
    posterior_stats: RunningPosteriorStats,
    clean_single: torch.Tensor,
    metric_rows: List[Dict[str, Any]],
    lpips_evaluator: Optional[LPIPSEvaluator],
):
    """
    Summarize repeated reconstructions of one fixed inverse problem.

    Saves:
        - mean_image.png and mean_image.pt
        - std_image_normalized.png and std_image.pt
        - single_posterior_summary.json
        - single_posterior_summary.csv

    It compares:
        1. the mean of the PSNR values of individual samples;
        2. the PSNR of the empirical posterior mean image.

    The pixelwise standard-deviation image describes sample variability.
    """
    if posterior_stats.count <= 0:
        return

    summary_dir = out_dir / "single_posterior_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    mean_image_raw, std_image = posterior_stats.finalize()
    mean_image = mean_image_raw.clamp(-1.0, 1.0)

    clean = clean_single.detach().cpu().float()
    if clean.ndim == 3:
        clean = clean.unsqueeze(0)
    clean = clean[:1]

    if tuple(mean_image.shape) != tuple(clean.shape):
        raise ValueError(
            "Posterior mean and clean reference have different shapes: "
            f"{tuple(mean_image.shape)} vs {tuple(clean.shape)}"
        )

    # Raw tensors for quantitative analysis.
    torch.save(mean_image_raw, summary_dir / "mean_image_raw.pt")
    torch.save(mean_image, summary_dir / "mean_image.pt")
    torch.save(std_image, summary_dir / "std_image.pt")

    # Visualizations.
    save_image(to_01(mean_image), summary_dir / "mean_image.png")
    std_max = std_image.max().clamp_min(1.0e-12)
    save_image(
        (std_image / std_max).clamp(0.0, 1.0),
        summary_dir / "std_image_normalized.png",
    )

    psnr_mean_image = float(compute_psnr_batch(mean_image, clean).item())

    lpips_mean_image = None
    if lpips_evaluator is not None:
        lpips_mean_image = float(
            lpips_evaluator(mean_image, clean).detach().cpu().item()
        )

    psnr_values = [
        float(row["psnr_final"])
        for row in metric_rows
        if row.get("psnr_final", "") not in ("", None)
    ]
    lpips_values = [
        float(row["lpips_final"])
        for row in metric_rows
        if row.get("lpips_final", "") not in ("", None)
    ]

    mean_psnr_samples = (
        float(np.mean(psnr_values)) if len(psnr_values) > 0 else None
    )
    std_psnr_samples = (
        float(np.std(psnr_values)) if len(psnr_values) > 0 else None
    )
    mean_lpips_samples = (
        float(np.mean(lpips_values)) if len(lpips_values) > 0 else None
    )
    std_lpips_samples = (
        float(np.std(lpips_values)) if len(lpips_values) > 0 else None
    )

    psnr_gap = (
        None
        if mean_psnr_samples is None
        else float(mean_psnr_samples - psnr_mean_image)
    )

    summary = {
        "num_samples": int(posterior_stats.count),
        "sample_shape": [
            int(posterior_stats.count),
            *[int(v) for v in mean_image.shape[1:]],
        ],
        "mean_image_psnr": psnr_mean_image,
        "mean_image_lpips": lpips_mean_image,
        "mean_of_sample_psnrs": mean_psnr_samples,
        "std_of_sample_psnrs": std_psnr_samples,
        "mean_of_sample_lpips": mean_lpips_samples,
        "std_of_sample_lpips": std_lpips_samples,
        "mean_psnr_minus_psnr_of_mean": psnr_gap,
        "std_image_global_mean": float(std_image.mean().item()),
        "std_image_global_std": float(std_image.std(unbiased=False).item()),
        "std_image_global_max": float(std_image.max().item()),
        "std_image_global_min": float(std_image.min().item()),
    }

    with (summary_dir / "single_posterior_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (summary_dir / "single_posterior_summary.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    if mean_psnr_samples is not None:
        print(
            f"[single-summary] mean_PSNR(samples)="
            f"{mean_psnr_samples:.6g} +/- {std_psnr_samples:.6g}"
        )
    print(
        f"[single-summary] PSNR(mean image)={psnr_mean_image:.6g}, "
        f"mean_PSNR - PSNR(mean)="
        f"{psnr_gap if psnr_gap is not None else 'NA'}"
    )
    if lpips_mean_image is not None:
        print(
            f"[single-summary] mean_LPIPS(samples)="
            f"{mean_lpips_samples:.6g} +/- {std_lpips_samples:.6g}, "
            f"LPIPS(mean image)={lpips_mean_image:.6g}"
        )
    print(
        f"[single-summary] pixelwise STD: "
        f"mean={summary['std_image_global_mean']:.6g}, "
        f"max={summary['std_image_global_max']:.6g}"
    )
    print(f"[single-summary] saved posterior summary to: {summary_dir}")


def maybe_extract_image(sample):
    if isinstance(sample, (tuple, list)):
        return sample[0], sample[1] if len(sample) > 1 else None
    return sample, None


def read_custom_ids_file(path: str) -> List[str]:
    """
    Read one requested dataset ID per line.

    Blank lines and lines beginning with '#' are ignored. IDs can be:
      - exact filenames, e.g. 60031.png;
      - filename stems, e.g. 60031;
      - relative/full paths;
      - integer dataset indices, used only when no filename/path match exists.
    """
    txt_path = Path(path).expanduser().resolve()
    if not txt_path.is_file():
        raise FileNotFoundError(f"Custom ID file does not exist: {txt_path}")

    ids: List[str] = []
    for raw_line in txt_path.read_text().splitlines():
        token = raw_line.strip().strip('"').strip("'")
        if not token or token.startswith("#"):
            continue
        ids.append(token)

    if not ids:
        raise ValueError(f"No usable IDs were found in: {txt_path}")

    return ids


def _path_from_metadata_entry(entry: Any) -> Optional[str]:
    if isinstance(entry, (str, os.PathLike)):
        return os.fspath(entry)

    if isinstance(entry, dict):
        for key in (
            "path",
            "filepath",
            "file_path",
            "filename",
            "file_name",
            "image_path",
            "img_path",
        ):
            value = entry.get(key)
            if isinstance(value, (str, os.PathLike)):
                return os.fspath(value)
        return None

    if isinstance(entry, (tuple, list)) and len(entry) > 0:
        first = entry[0]
        if isinstance(first, (str, os.PathLike)):
            return os.fspath(first)

    return None


def _sequence_to_paths(value: Any, expected_len: int) -> Optional[List[str]]:
    if isinstance(value, (str, bytes, dict, torch.Tensor, np.ndarray)):
        return None

    try:
        if len(value) != expected_len:
            return None
    except Exception:
        return None

    paths: List[str] = []
    try:
        for entry in value:
            path = _path_from_metadata_entry(entry)
            if path is None:
                return None
            paths.append(path)
    except Exception:
        return None

    return paths


def extract_dataset_paths(
    dataset,
    _visited: Optional[set] = None,
) -> Optional[List[str]]:
    """
    Extract the image path corresponding to every dataset index.

    Supports common torchvision/custom dataset attributes such as samples,
    imgs, files, paths, image_paths and filenames, and recursively handles
    Subset-like wrappers.
    """
    if _visited is None:
        _visited = set()

    object_id = id(dataset)
    if object_id in _visited:
        return None
    _visited.add(object_id)

    try:
        dataset_len = len(dataset)
    except Exception:
        return None

    # torch.utils.data.Subset and similar wrappers.
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        try:
            parent_paths = extract_dataset_paths(dataset.dataset, _visited)
            if parent_paths is not None:
                return [parent_paths[int(i)] for i in dataset.indices]
        except Exception:
            pass

    # ConcatDataset-like wrappers.
    if hasattr(dataset, "datasets"):
        try:
            chunks: List[str] = []
            for child in dataset.datasets:
                child_paths = extract_dataset_paths(child, _visited)
                if child_paths is None:
                    chunks = []
                    break
                chunks.extend(child_paths)
            if len(chunks) == dataset_len:
                return chunks
        except Exception:
            pass

    preferred_attributes = (
        "samples",
        "imgs",
        "files",
        "paths",
        "image_paths",
        "img_paths",
        "filenames",
        "file_names",
        "image_files",
        "list_images",
    )

    for attr in preferred_attributes:
        if not hasattr(dataset, attr):
            continue
        paths = _sequence_to_paths(getattr(dataset, attr), dataset_len)
        if paths is not None:
            print(f"[custom] resolved dataset paths from attribute {attr!r}")
            return paths

    # Generic fallback: inspect same-length path-like sequences stored by the
    # dataset, without depending on a particular attribute name.
    try:
        attributes = vars(dataset)
    except Exception:
        attributes = {}

    for attr, value in attributes.items():
        if attr.startswith("_"):
            continue
        paths = _sequence_to_paths(value, dataset_len)
        if paths is not None:
            print(f"[custom] resolved dataset paths from attribute {attr!r}")
            return paths

    # Some wrappers expose a same-length parent dataset without indices.
    if hasattr(dataset, "dataset"):
        try:
            parent = dataset.dataset
            if len(parent) == dataset_len:
                return extract_dataset_paths(parent, _visited)
        except Exception:
            pass

    return None


def resolve_custom_dataset_ids(
    dataset,
    requested_ids: List[str],
) -> List[Dict[str, Any]]:
    """
    Resolve requested filename/path IDs to indices of the configured dataset.

    Resolution priority:
      1. exact normalized path;
      2. exact basename, e.g. 60031.png;
      3. exact stem, e.g. 60031;
      4. case-insensitive versions of the above;
      5. direct integer dataset index.
    """
    dataset_paths = extract_dataset_paths(dataset)
    dataset_len = len(dataset)

    exact_map: Dict[str, List[int]] = {}
    lower_map: Dict[str, List[int]] = {}

    if dataset_paths is not None:
        for index, raw_path in enumerate(dataset_paths):
            path = Path(str(raw_path))
            keys = {
                os.path.normpath(str(raw_path)),
                path.as_posix(),
                path.name,
                path.stem,
            }
            for key in keys:
                exact_map.setdefault(key, []).append(index)
                lower_map.setdefault(key.lower(), []).append(index)

    def unique_match(mapping: Dict[str, List[int]], key: str) -> Optional[int]:
        matches = mapping.get(key, [])
        if len(matches) == 1:
            return int(matches[0])
        if len(matches) > 1:
            raise ValueError(
                f"Custom ID {key!r} is ambiguous: it matches dataset indices "
                f"{matches[:20]}{'...' if len(matches) > 20 else ''}."
            )
        return None

    records: List[Dict[str, Any]] = []
    missing: List[str] = []

    for requested_id in requested_ids:
        normalized = os.path.normpath(requested_id)
        candidate_keys = [
            normalized,
            Path(requested_id).as_posix(),
            Path(requested_id).name,
            Path(requested_id).stem,
        ]

        resolved_index: Optional[int] = None
        match_kind: Optional[str] = None

        if dataset_paths is not None:
            for key in candidate_keys:
                resolved_index = unique_match(exact_map, key)
                if resolved_index is not None:
                    match_kind = "path_or_filename"
                    break

            if resolved_index is None:
                for key in candidate_keys:
                    resolved_index = unique_match(lower_map, key.lower())
                    if resolved_index is not None:
                        match_kind = "case_insensitive_path_or_filename"
                        break

        # Only interpret a pure integer as an index after filename/stem matching.
        if resolved_index is None:
            try:
                integer_index = int(requested_id)
            except ValueError:
                integer_index = None

            if integer_index is not None and 0 <= integer_index < dataset_len:
                resolved_index = integer_index
                match_kind = "dataset_index"

        if resolved_index is None:
            missing.append(requested_id)
            continue

        resolved_path = (
            dataset_paths[resolved_index]
            if dataset_paths is not None
            else ""
        )
        records.append(
            {
                "requested_id": requested_id,
                "dataset_index": int(resolved_index),
                "resolved_path": str(resolved_path),
                "match_kind": str(match_kind),
            }
        )

    if missing:
        metadata_message = (
            "Dataset filename metadata was unavailable; only integer dataset "
            "indices can be resolved."
            if dataset_paths is None
            else "The IDs were not present in the configured dataset."
        )
        raise ValueError(
            f"Could not resolve {len(missing)} custom IDs. {metadata_message} "
            f"First unresolved IDs: {missing[:20]}"
        )

    return records


class CustomIndexDataset(Dataset):
    """Dataset view that returns each image together with its original index."""

    def __init__(self, dataset, indices: List[int]):
        self.dataset = dataset
        self.indices = [int(index) for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        source_index = self.indices[position]
        sample = self.dataset[source_index]
        image, _ = maybe_extract_image(sample)
        return image, source_index


def write_custom_selection(
    out_dir: Path,
    records: List[Dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "custom_selection.csv"

    rows = []
    for output_index, record in enumerate(records):
        rows.append(
            {
                "output_sample_idx": output_index,
                **record,
            }
        )

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "output_sample_idx",
                "requested_id",
                "dataset_index",
                "resolved_path",
                "match_kind",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[custom] wrote resolved custom selection to: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=".", help="Path to BAM repo root.")
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml used to build the model.")
    parser.add_argument("--problem", type=str, default=None, help="Hydra problem preset, e.g. deb or sr.")
    parser.add_argument("--override", action="append", default=[], help="Hydra override; repeat as needed.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint.")
    parser.add_argument(
        "--ram-architecture",
        type=str,
        default="auto",
        choices=["auto", "old", "new"],
        help=(
            "RAM architecture used by the checkpoint. 'auto' detects the new "
            "xt_identity final block from checkpoint keys; use an explicit value "
            "only for partial/non-standard checkpoints."
        ),
    )
    parser.add_argument("--out-dir", type=str, required=True, help="Directory where samples are written.")
    parser.add_argument(
        "--image-path",
        "--image_path",
        dest="image_path",
        type=str,
        default=None,
        help=(
            "Optional clean image path. When provided, bypass the dataset, "
            "create the observation with the configured physics, and run in single mode."
        ),
    )
    parser.add_argument(
        "--keep-native-size",
        action="store_true",
        help=(
            "When --image-path is used, preserve the final image's original H x W. "
            "Internally, the image may be padded for model/physics compatibility "
            "and reconstructed outputs are cropped back to the native size."
        ),
    )
    parser.add_argument(
        "--native-size-multiple",
        type=int,
        default=8,
        help=(
            "Internal spatial divisibility used with --keep-native-size. "
            "RAM has three factor-2 downsampling stages, so 8 is the minimum. "
            "The script also includes the super-resolution factor via lcm()."
        ),
    )

    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--subset", type=str, default="test", choices=["train", "test"])
    parser.add_argument(
        "--crop-origin",
        type=int,
        nargs=2,
        metavar=("TOP", "LEFT"),
        default=None,
        help=(
            "Optional deterministic crop origin for high-resolution datasets "
            "(DIV2K/LSDIR/4KLSDB/mixed/HQ-50K), in (top, left) pixels. "
            "Example: --crop-origin 0 0. If omitted, the dataset keeps its "
            "existing random-crop behavior."
        ),
    )

    parser.add_argument("--sigma-y", type=float, default=None, help="Observed measurement noise level.")
    parser.add_argument("--t-second", type=float, default=None, help="Manual y-level time. Defaults to the time inferred from sigma_y.")
    parser.add_argument("--num-steps", type=int, default=2, help="Number N of refinement iterations/maps X_{t,0}.")

    parser.add_argument(
        "--timesteps",
        type=str,
        default=None,
        help=(
            "Optional custom list of start timesteps for the maps X_{t,0}. "
            "Example: --timesteps '1,0.9,0.7,0.5,0.25'. "
            "Do not include 0. The inferred y-level timestep replaces its nearest neighbor."
        ),
    )
    parser.add_argument("--save-trajectory", action="store_true", help="Save per-step x_t and x_pred images for the N-step trajectory.")

    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-y", action="store_true", help="Save individual observation images, when y is image-shaped.")
    parser.add_argument("--save-clean", action="store_true", help="Save individual clean target images.")

    parser.add_argument(
        "--sample-mode",
        type=str,
        default="dataset",
        choices=["dataset", "single", "custom"],
        help=(
            "dataset: sample once from the first num_samples dataset entries; "
            "single: sample num_samples times from one fixed image/observation; "
            "custom: sample once from each configured-dataset ID listed in --custom-ids-file."
        ),
    )
    parser.add_argument(
        "--custom-ids-file",
        "--custom_ids_file",
        "--ids-file",
        dest="custom_ids_file",
        type=str,
        default=None,
        help=(
            "Text file used with --sample-mode custom. Put one dataset filename, "
            "filename stem, path, or integer dataset index on each line."
        ),
    )
    parser.add_argument(
        "--single-index",
        type=int,
        default=0,
        help="Dataset index used when --sample-mode single.",
    )
    parser.add_argument(
        "--resample-observation-noise",
        action="store_true",
        help=(
            "Only for --sample-mode single. By default the same observed y is reused for all posterior samples; "
            "this flag recomputes dphys(x) for each repeated sample."
        ),
    )

    parser.add_argument("--no-lpips", action="store_true", help="Disable LPIPS computation.")
    parser.add_argument(
        "--lpips-net",
        type=str,
        default="vgg",
        choices=["alex", "vgg", "squeeze"],
        help="Backbone used for LPIPS, if available.",
    )
    parser.add_argument(
        "--grid-nrow",
        type=int,
        default=0,
        help="Number of images per row in saved grids. 0 chooses ceil(sqrt(N)).",
    )
    parser.add_argument(
        "--max-grid-images",
        type=int,
        default=64,
        help="Maximum number of images stored in each grid. Set 0 to disable grids.",
    )
    parser.add_argument(
        "--measurement-diagnostics",
        action="store_true",
        help="Compute residual diagnostics for r = A x_sample - y.",
    )
    parser.add_argument(
        "--measurement-diagnostics-steps",
        type=str,
        default="final",
        choices=["final", "one_and_final"],
        help="Which sampled outputs to diagnose.",
    )
    parser.add_argument(
        "--acf-crop-size",
        type=int,
        default=65,
        help="Crop size for autocorrelation heatmap. Use 0 for full map.",
    )
    parser.add_argument(
        "--disable-sample-clamp",
        action="store_true",
        help="Do not clamp x_pred to [-1,1] inside the Euler sampling steps.",
    )
    args = parser.parse_args()

    if args.sample_mode == "custom" and args.custom_ids_file is None:
        parser.error("--sample-mode custom requires --custom-ids-file.")
    if args.sample_mode != "custom" and args.custom_ids_file is not None:
        print(
            "[custom] warning: --custom-ids-file is ignored unless "
            "--sample-mode custom is selected."
        )

    custom_timesteps = parse_custom_timesteps(args.timesteps)
    if custom_timesteps is not None:
        args.num_steps = len(custom_timesteps)

    add_repo_to_path(args.repo_root)
    load_dotenv()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    from hydra import initialize_config_dir, compose
    from pathlib import Path

    config_path = Path(args.config).resolve()
    config_dir = str(config_path.parent)
    config_name = config_path.stem

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        overrides = ([f"problems={args.problem}"] if args.problem else []) + args.override
        cfg = compose(config_name=config_name, overrides=overrides)

    OmegaConf.set_struct(cfg, False)

    # Safe updates, even if some keys are missing.
    OmegaConf.update(cfg, "logs.used_wandb", False, force_add=True)
    OmegaConf.update(cfg, "status", "eval", force_add=True)
    OmegaConf.update(cfg, "train.validation", False, force_add=True)
    OmegaConf.update(cfg, "data.test_batch_size", args.batch_size, force_add=True)
    OmegaConf.update(cfg, "integrate_velocity.method", "euler", force_add=True)

    # Optional deterministic dataset crop.  The shared dataset code reads these
    # fields only for high-resolution datasets that would otherwise use RandomCrop.
    if args.crop_origin is not None:
        crop_top, crop_left = map(int, args.crop_origin)
        if crop_top < 0 or crop_left < 0:
            parser.error("--crop-origin TOP LEFT requires non-negative coordinates.")
        OmegaConf.update(cfg, "data.crop_top", crop_top, force_add=True)
        OmegaConf.update(cfg, "data.crop_left", crop_left, force_add=True)
    else:
        OmegaConf.update(cfg, "data.crop_top", None, force_add=True)
        OmegaConf.update(cfg, "data.crop_left", None, force_add=True)

    # Make sure SI/LSD sampling conventions are active.
    if "integrate_velocity" not in cfg:
        cfg.integrate_velocity = {}
    cfg.integrate_velocity.method = "euler"

    if "conditioning" not in cfg:
        cfg.conditioning = {}
    cfg.conditioning.setdefault("y_signal_min", 1.0)
    cfg.conditioning.setdefault("y_noise_max", cfg.diffusion.sigma_data)
    cfg.conditioning.setdefault("input_normalization", "fixed")
    cfg.conditioning.setdefault("x_input_scale", cfg.diffusion.sigma_data)
    cfg.conditioning.setdefault("y_input_scale", cfg.diffusion.sigma_data)
    cfg.conditioning.setdefault("velocity_output_scale", cfg.diffusion.sigma_data)
    cfg.conditioning.setdefault("ram_noise_level", "rms")

    if args.sigma_y is not None:
        cfg.noise.sigma_y = float(args.sigma_y)

    sigma_y = float(cfg.noise.sigma_y)

    checkpoint_state_dict = read_checkpoint_state_dict(
        args.checkpoint,
        map_location="cpu",
    )
    detected_ram_architecture = detect_ram_architecture(checkpoint_state_dict)
    ram_architecture = (
        detected_ram_architecture
        if args.ram_architecture == "auto"
        else args.ram_architecture
    )

    print(f"[config] problem_name={cfg.problems.name}")
    print(f"[config] checkpoint={args.checkpoint}")
    print(
        f"[architecture] requested={args.ram_architecture}, "
        f"detected={detected_ram_architecture}, selected={ram_architecture}"
    )
    if args.ram_architecture != "auto" and args.ram_architecture != detected_ram_architecture:
        print(
            "[architecture] warning: explicit --ram-architecture overrides "
            "checkpoint-key detection."
        )
    print(f"[config] sigma_data={float(cfg.diffusion.sigma_data)}")
    print(f"[config] sigma_y={sigma_y}")
    print(f"[config] y_signal_min={float(cfg.conditioning.y_signal_min)}")
    print(f"[config] y_noise_max={float(cfg.conditioning.y_noise_max)}")
    print(f"[config] ram_noise_level={cfg.conditioning.ram_noise_level}")
    print(f"[config] inferred t_y={infer_second_step_time_from_sigma_y(cfg, sigma_y)}")
    print(f"[sampling] requested_sample_mode={args.sample_mode}")
    if args.crop_origin is None:
        print("[sampling] dataset_crop_origin=random/default")
    else:
        print(
            f"[sampling] dataset_crop_origin=(top={int(args.crop_origin[0])}, "
            f"left={int(args.crop_origin[1])})"
        )

    if args.sample_mode == "custom":
        print(
            f"[sampling] custom_ids_file="
            f"{Path(args.custom_ids_file).expanduser().resolve()}"
        )
    if args.image_path is not None:
        print(f"[sampling] image_path={Path(args.image_path).expanduser().resolve()}")
        print(f"[sampling] keep_native_size={args.keep_native_size}")
        if args.keep_native_size:
            print(f"[sampling] native_size_multiple={args.native_size_multiple}")
    print(f"[sampling] num_steps={args.num_steps}")
    if custom_timesteps is not None:
        print(f"[sampling] custom_timesteps={custom_timesteps}")
    print(f"[sampling] effective_num_steps={args.num_steps}")

    from src.v2.datasets.datasets import get_datasets

    OmegaConf.update(cfg, "features.return_feats", False, force_add=True)   # To allow for multiple resolutions in the dataset, we disable returning features here.
    model, dphys, scheduler = build_model(
        cfg,
        device=device,
        ram_architecture=ram_architecture,
    )
    load_checkpoint(
        model,
        args.checkpoint,
        device=device,
        state_dict=checkpoint_state_dict,
    )

    model.eval()
    dphys.eval() if hasattr(dphys, "eval") else None

    lpips_evaluator = None if args.no_lpips else LPIPSEvaluator(device=device, net_type=args.lpips_net)

    external_clean: Optional[torch.Tensor] = None
    external_original_hw: Optional[Tuple[int, int]] = None
    custom_records: Optional[List[Dict[str, Any]]] = None
    custom_dataset: Optional[CustomIndexDataset] = None
    if args.image_path is not None:
        external_clean = load_external_image(
            args.image_path,
            cfg,
            device,
            keep_native_size=args.keep_native_size,
        )

        if args.keep_native_size:
            external_original_hw = tuple(external_clean.shape[-2:])
            sr_factor = int(cfg.problems.get("downscaling_factor", 1))
            required_multiple = math.lcm(
                max(1, int(args.native_size_multiple)),
                max(1, sr_factor),
            )
            external_clean, _ = pad_image_to_multiple(
                external_clean,
                multiple=required_multiple,
            )
            configure_runtime_physics(
                model=model,
                dphys=dphys,
                clean=external_clean,
                cfg=cfg,
                device=device,
            )

        if args.sample_mode != "single":
            print("[image] --image-path activates single-image mode.")
        args.sample_mode = "single"
        testset = None
    else:
        testset = get_datasets(cfg, subset_data=args.subset)

        if args.sample_mode == "custom":
            requested_ids = read_custom_ids_file(args.custom_ids_file)
            custom_records = resolve_custom_dataset_ids(
                dataset=testset,
                requested_ids=requested_ids,
            )

            # Respect --num-samples and preserve the order of the .txt file.
            num_available = len(custom_records)
            num_selected = min(int(args.num_samples), num_available)

            custom_records = custom_records[:num_selected]

            custom_indices = [
                int(record["dataset_index"])
                for record in custom_records
            ]
            custom_dataset = CustomIndexDataset(
                dataset=testset,
                indices=custom_indices,
            )

            # Prevent the sampling loop from requesting more than the selected subset.
            args.num_samples = num_selected

            print(
                f"[custom] selected the first {num_selected} IDs "
                f"out of {num_available} available in the text file"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    if custom_records is not None:
        write_custom_selection(out_dir, custom_records)
    one_dir = out_dir / "one_step"
    final_dir = out_dir / f"{args.num_steps}_steps"
    mid_dir = out_dir / "last_step_xt"
    trajectory_dir = out_dir / "trajectory"
    y_dir = out_dir / "observations"
    clean_dir = out_dir / "clean"
    grid_dir = out_dir / "grids"
    residual_dir = out_dir / "measurement_consistency"
    residual_rows: List[Dict[str, Any]] = []

    metric_rows: List[Dict[str, Any]] = []
    grid_y: List[torch.Tensor] = []
    grid_one: List[torch.Tensor] = []
    grid_final: List[torch.Tensor] = []
    grid_clean: List[torch.Tensor] = []

    posterior_stats: Optional[RunningPosteriorStats] = None
    single_clean_for_summary: Optional[torch.Tensor] = None

    n_done = 0

    with torch.no_grad():
        if args.sample_mode == "single":
            if external_clean is not None:
                clean_single = external_clean
                source_index = -1
            else:
                if testset is None:
                    raise RuntimeError("No dataset is available and no --image-path was provided.")
                sample = testset[args.single_index]
                clean_single, _ = maybe_extract_image(sample)
                clean_single = (
                    clean_single.unsqueeze(0).to(device)
                    if clean_single.ndim == 3
                    else clean_single.to(device)
                )
                source_index = args.single_index

            if external_original_hw is not None:
                single_clean_for_summary = crop_to_hw(
                    clean_single,
                    external_original_hw,
                ).detach().cpu().float()
            else:
                single_clean_for_summary = clean_single.detach().cpu().float()

            varying_observations = (
                getattr(dphys, "resample_kernel", False) or args.resample_observation_noise
            )
            posterior_stats = None if varying_observations else RunningPosteriorStats()
            observe = getattr(dphys, "simulate_observation", dphys)
            y_single = None if varying_observations else observe(clean_single)

            while n_done < args.num_samples:
                current_bs = min(args.batch_size, args.num_samples - n_done)
                batch = repeat_first_dim(clean_single, current_bs)
                y = observe(batch) if varying_observations else repeat_first_dim(y_single, current_bs)

                sample_result = sample_n_steps(
                    model=model,
                    dphys=dphys,
                    y=y,
                    cfg=cfg,
                    sigma_y=sigma_y,
                    x_shape=tuple(batch.shape),
                    num_steps=args.num_steps,
                    t_y_override=args.t_second,
                    custom_timesteps=custom_timesteps,
                    clamp_sample=not args.disable_sample_clamp,
                )
                x_1step = sample_result["x_1step"]
                x_final = sample_result["x_final"]
                x_last_start = sample_result["x_last_start"]

                # Sampling and data consistency use the internally padded tensors.
                # User-facing images and full-reference metrics use native H x W.
                if external_original_hw is not None:
                    x_1step_output = crop_to_hw(x_1step, external_original_hw)
                    x_final_output = crop_to_hw(x_final, external_original_hw)
                    x_last_start_output = crop_to_hw(x_last_start, external_original_hw)
                    batch_output = crop_to_hw(batch, external_original_hw)
                else:
                    x_1step_output = x_1step
                    x_final_output = x_final
                    x_last_start_output = x_last_start
                    batch_output = batch

                if posterior_stats is not None:
                    posterior_stats.update(x_final_output)

                t_y_used = float(sample_result["t_y"])
                timesteps = sample_result["times"]
                y_index = int(sample_result["y_index"])
                if n_done == 0:
                    print(f"[sampling] t_y={t_y_used:.8f}, y_index={y_index}, timesteps={timesteps}")

                save_batch_images(x_1step_output, one_dir, "x_pred_1step", n_done)
                save_batch_images(x_final_output, final_dir, f"x_pred_{args.num_steps}step", n_done)
                save_batch_images(x_last_start_output, mid_dir, f"x_last_start_t{timesteps[-1]:.5f}", n_done)

                if args.measurement_diagnostics:
                    if args.measurement_diagnostics_steps == "one_and_final":
                        residual_rows.extend(
                            measurement_consistency_diagnostics(
                                dphys=dphys,
                                x_pred=sample_result["x_1step"],
                                y=y,
                                sigma_y=sigma_y,
                                out_dir=residual_dir,
                                prefix=f"one_step_{n_done:05d}",
                                global_start_idx=n_done,
                                acf_crop_size=args.acf_crop_size,
                            )
                        )

                    residual_rows.extend(
                        measurement_consistency_diagnostics(
                            dphys=dphys,
                            x_pred=sample_result["x_final"],
                            y=y,
                            sigma_y=sigma_y,
                            out_dir=residual_dir,
                            prefix=f"final_{n_done:05d}",
                            global_start_idx=n_done,
                            acf_crop_size=args.acf_crop_size,
                        )
                    )

                if args.save_trajectory:
                    for rec in sample_result["steps"]:
                        step_dir = trajectory_dir / f"step_{rec['step_index']:02d}_t{rec['time']:.5f}_{rec['y_mode']}"
                        rec_x_t = (
                            crop_to_hw(rec["x_t"], external_original_hw)
                            if external_original_hw is not None else rec["x_t"]
                        )
                        rec_x_pred = (
                            crop_to_hw(rec["x_pred"], external_original_hw)
                            if external_original_hw is not None else rec["x_pred"]
                        )
                        save_batch_images(rec_x_t, step_dir, "x_t", n_done)
                        save_batch_images(rec_x_pred, step_dir, "x_pred", n_done)

                if args.save_y and is_image_batch(y):
                    save_batch_images(y, y_dir, "y", n_done)
                if args.save_clean:
                    save_batch_images(batch_output, clean_dir, "x_clean", n_done)

                if is_image_batch(y):
                    append_grid_tensor(grid_y, y, args.max_grid_images)
                elif n_done == 0 and args.max_grid_images > 0:
                    print(f"[grid] skipping observation grid because y has shape {tuple(y.shape)}")
                append_grid_tensor(grid_one, x_1step_output, args.max_grid_images)
                append_grid_tensor(grid_final, x_final_output, args.max_grid_images)
                if args.save_clean:
                    append_grid_tensor(grid_clean, batch_output, args.max_grid_images)

                source_indices = [source_index] * current_bs
                repeat_indices = list(range(n_done, n_done + current_bs))
                add_metric_rows(
                    rows=metric_rows,
                    global_start_idx=n_done,
                    source_indices=source_indices,
                    repeat_indices=repeat_indices,
                    num_steps=args.num_steps,
                    t_y=t_y_used,
                    y_index=y_index,
                    timesteps=timesteps,
                    clean=batch_output,
                    x_1step=x_1step_output,
                    x_final=x_final_output,
                    lpips_evaluator=lpips_evaluator,
                )

                n_done += current_bs
                print(f"[sampling] saved {n_done}/{args.num_samples}")

        else:
            if testset is None:
                raise RuntimeError("Dataset mode requires a configured dataset.")

            if args.sample_mode == "custom":
                if custom_dataset is None:
                    raise RuntimeError("Custom dataset selection was not initialized.")
                loader = DataLoader(
                    custom_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=int(cfg.data.get("num_workers", 0)),
                    pin_memory=True,
                )
            else:
                loader = DataLoader(
                    testset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=int(cfg.data.get("num_workers", 0)),
                    pin_memory=True,
                )

            for loader_batch in loader:
                if n_done >= args.num_samples:
                    break

                if args.sample_mode == "custom":
                    batch, source_indices_tensor = loader_batch
                    source_indices = [
                        int(index)
                        for index in source_indices_tensor.tolist()
                    ]
                else:
                    batch, _ = loader_batch
                    source_indices = list(
                        range(n_done, n_done + int(batch.shape[0]))
                    )

                batch = batch.to(device, non_blocking=True)
                remaining = args.num_samples - n_done
                if batch.shape[0] > remaining:
                    batch = batch[:remaining]
                    source_indices = source_indices[:remaining]

                # Observed measurement y = A(x) + measurement noise from dphys.
                observe = getattr(dphys, "simulate_observation", dphys)
                y = observe(batch)

                sample_result = sample_n_steps(
                    model=model,
                    dphys=dphys,
                    y=y,
                    cfg=cfg,
                    sigma_y=sigma_y,
                    x_shape=tuple(batch.shape),
                    num_steps=args.num_steps,
                    t_y_override=args.t_second,
                    custom_timesteps=custom_timesteps,
                    clamp_sample=not args.disable_sample_clamp,
                )
                x_1step = sample_result["x_1step"]
                x_final = sample_result["x_final"]
                x_last_start = sample_result["x_last_start"]
                t_y_used = float(sample_result["t_y"])
                timesteps = sample_result["times"]
                y_index = int(sample_result["y_index"])
                if n_done == 0:
                    print(f"[sampling] t_y={t_y_used:.8f}, y_index={y_index}, timesteps={timesteps}")

                save_batch_images(x_1step, one_dir, "x_pred_1step", n_done)
                save_batch_images(x_final, final_dir, f"x_pred_{args.num_steps}step", n_done)
                save_batch_images(x_last_start, mid_dir, f"x_last_start_t{timesteps[-1]:.5f}", n_done)

                if args.save_trajectory:
                    for rec in sample_result["steps"]:
                        step_dir = trajectory_dir / f"step_{rec['step_index']:02d}_t{rec['time']:.5f}_{rec['y_mode']}"
                        save_batch_images(rec["x_t"], step_dir, "x_t", n_done)
                        save_batch_images(rec["x_pred"], step_dir, "x_pred", n_done)

                if args.save_y and is_image_batch(y):
                    save_batch_images(y, y_dir, "y", n_done)
                if args.save_clean:
                    save_batch_images(batch, clean_dir, "x_clean", n_done)

                if args.measurement_diagnostics:
                    if args.measurement_diagnostics_steps == "one_and_final":
                        residual_rows.extend(
                            measurement_consistency_diagnostics(
                                dphys=dphys,
                                x_pred=sample_result["x_1step"],
                                y=y,
                                sigma_y=sigma_y,
                                out_dir=residual_dir,
                                prefix=f"one_step_{n_done:05d}",
                                global_start_idx=n_done,
                                acf_crop_size=args.acf_crop_size,
                            )
                        )

                    residual_rows.extend(
                        measurement_consistency_diagnostics(
                            dphys=dphys,
                            x_pred=sample_result["x_final"],
                            y=y,
                            sigma_y=sigma_y,
                            out_dir=residual_dir,
                            prefix=f"final_{n_done:05d}",
                            global_start_idx=n_done,
                            acf_crop_size=args.acf_crop_size,
                        )
                    )

                if is_image_batch(y):
                    append_grid_tensor(grid_y, y, args.max_grid_images)
                elif n_done == 0 and args.max_grid_images > 0:
                    print(f"[grid] skipping observation grid because y has shape {tuple(y.shape)}")
                append_grid_tensor(grid_one, x_1step, args.max_grid_images)
                append_grid_tensor(grid_final, x_final, args.max_grid_images)
                if args.save_clean:
                    append_grid_tensor(grid_clean, batch, args.max_grid_images)

                current_bs = batch.shape[0]
                repeat_indices = [0] * current_bs
                add_metric_rows(
                    rows=metric_rows,
                    global_start_idx=n_done,
                    source_indices=source_indices,
                    repeat_indices=repeat_indices,
                    num_steps=args.num_steps,
                    t_y=t_y_used,
                    y_index=y_index,
                    timesteps=timesteps,
                    clean=batch,
                    x_1step=x_1step,
                    x_final=x_final,
                    lpips_evaluator=lpips_evaluator,
                )

                n_done += current_bs
                print(f"[sampling] saved {n_done}/{args.num_samples}")

    write_metrics(out_dir, metric_rows)

    if (
        args.sample_mode == "single"
        and posterior_stats is not None
        and posterior_stats.count > 0
        and single_clean_for_summary is not None
    ):
        save_single_mode_posterior_summary(
            out_dir=out_dir,
            posterior_stats=posterior_stats,
            clean_single=single_clean_for_summary,
            metric_rows=metric_rows,
            lpips_evaluator=lpips_evaluator,
        )

    if args.max_grid_images > 0:
        nrow = None if args.grid_nrow <= 0 else args.grid_nrow
        if grid_y:
            save_grid(torch.cat(grid_y, dim=0), grid_dir / "observations_grid.png", nrow=nrow)
        if grid_one:
            save_grid(torch.cat(grid_one, dim=0), grid_dir / "one_step_grid.png", nrow=nrow)
        if grid_final:
            save_grid(torch.cat(grid_final, dim=0), grid_dir / f"{args.num_steps}_steps_grid.png", nrow=nrow)
        if grid_clean:
            save_grid(torch.cat(grid_clean, dim=0), grid_dir / "clean_grid.png", nrow=nrow)
        print(f"[grid] grids saved to: {grid_dir}")
    
    if args.measurement_diagnostics and len(residual_rows) > 0:
        residual_dir.mkdir(parents=True, exist_ok=True)
        residual_csv = residual_dir / "residual_stats_all.csv"
        fieldnames = list(residual_rows[0].keys())

        with residual_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in residual_rows:
                writer.writerow(row)

        print(f"[residual] wrote global residual diagnostics to: {residual_csv}")

    print(f"[done] samples saved to: {out_dir}")


if __name__ == "__main__":
    main()
