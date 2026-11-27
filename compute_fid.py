#!/usr/bin/env python3
"""Add FID or CMMD to BAM/baseline/RAM metrics_summary.json files.

Examples (paths are relative to the current directory):
    python compute_fid.py results/results_DIV2K_finetuned_all_problems --dry-run
    python compute_fid.py results/results_DIV2K_finetuned_all_problems \
        results/results_DIV2K_official_baselines --device cuda
    python compute_fid.py ../SILO/results/results_DIV2K_official_baselines
    python compute_fid.py ../RAM_original/results --dry-run
    python compute_fid.py results/results_DIV2K_finetuned_all_problems --fid-mode UD2M
    python compute_fid.py results/results_LSUN_all_problems --metric CMMD --device cuda

Each input may be a results collection, method, problem, or sigma folder.
All descendant metrics_summary.json files are processed once. BAM gets
fid_1step, fid_<N>step, and fid_final; baselines also get the alias fid.
RAM_original's clean/ and reconstruction/ layout is supported: its single
comparison is saved as fid, fid_final, and fid_1step.
Scores are dataset-level floats, not means of per-image scores. fid_details
records counts, input directories, and the FID implementation/settings.

Uses pytorch-fid, Inception-v3 pool3 / 2048 features, with its standard
bilinear resizing. Whole saved images are evaluated, without patch splitting.
Keep the FID implementation and sample sets identical when comparing methods.
Small evaluation sets (e.g. 64 images) give noisy, biased FID estimates.
--fid-mode UD2M reproduces src/evaluations: create_batches(..., num=4)
and pyiqa FID with mode=clean. For divisible square images this uses 16 grid
patches plus 9 half-patch-offset patches per image. --ud2m-num-patches changes
the number of divisions per axis (the original evaluator's num argument).
UD2M requires equal-size square RGB/RGBA PNGs and the original evaluator's
dependencies (pyiqa, matplotlib, OpenCV). Patches are temporary and removed.
Both modes update the same fid_* entries; rerunning in another mode replaces
those scores and records the protocol in fid_details. Do not mix modes in tables.
Install if needed: python -m pip install pytorch-fid==0.3.0
Pretrained Inception weights are downloaded on first use; populate
the same Torch cache on a network-enabled node before an offline SLURM run.

--metric CMMD instead uses OpenAI CLIP ViT-L/14@336px and Gaussian MMD-squared
(sigma=10, scale=1000), following the authors' released CMMD implementation:
https://github.com/google-research/google-research/tree/master/cmmd
Images are center-cropped to a square then resized with PIL bicubic to 336px;
CLIP embeddings are L2-normalized. All images, including partial batches, are
included. CMMD always uses full images: --fid-mode and --ud2m-num-patches are
ignored. The default --cmmd-estimator biased matches the released code;
--cmmd-estimator unbiased matches Eq. 4 of https://arxiv.org/abs/2401.09603v1
and may produce negative estimates. This PyTorch implementation uses float32
features and float64 kernel sums; it is not a bitwise JAX reproduction.
CMMD writes cmmd_1step, cmmd_<N>step, cmmd_final, cmmd for baselines/RAM, and
cmmd_details, preserving existing fid_* entries. Lower scores are better.
Requires open_clip_torch (tested with 3.3.0, already in the BAM environment).
The official weights download to ~/.cache/clip/ViT-L-14-336px.pt on first use;
prepopulate this cache on a network-enabled node before offline SLURM runs.

Run after sampling finishes: mismatched image IDs/counts or changes during
evaluation cause that summary to be left untouched. Other runs continue;
any failure gives a nonzero exit code. Rerunning refreshes the selected metric.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


SUMMARY = "metrics_summary.json"
STEP_DIR = re.compile(r"([1-9]\d*)_steps")
SAMPLE_ID = re.compile(r"_(\d+)$")


@dataclass
class Run:
    path: Path
    summary_bytes: bytes
    csv_bytes: bytes | None
    clean: tuple
    reconstructions: dict
    final_dir: str
    bam: bool


def discover_runs(folders):
    """Deduplicate overlapping selections, retaining errors for the caller."""
    found, errors = set(), []
    for folder in folders:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            errors.append(f"Not a directory: {root}")
            continue
        summaries = list(root.rglob(SUMMARY))
        if not summaries:
            errors.append(f"No {SUMMARY} found under {root}")
        found.update(p.parent for p in summaries)
    return sorted(found), errors


def image_snapshot(folder):
    """Return IDs and file signatures for saved images."""
    from PIL import Image

    if not folder.is_dir():
        raise ValueError(f"Missing image folder: {folder}; sampling needs --save-clean")
    extensions = Image.registered_extensions()
    images = []
    ids = set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        match = SAMPLE_ID.search(path.stem)
        if match is None:
            raise ValueError(f"Expected an image name ending in _<sample_idx>: {path}")
        sample_id = int(match.group(1))
        if sample_id in ids:
            raise ValueError(f"Duplicate sample_idx {sample_id} in {folder}")
        ids.add(sample_id)
        stat = path.stat()
        images.append((sample_id, str(path), stat.st_size, stat.st_mtime_ns))
    if len(images) < 2:
        raise ValueError(f"FID/CMMD needs at least 2 images in {folder}; found {len(images)}")
    return tuple(images)


def inspect_run(path):
    summary_bytes = (path / SUMMARY).read_bytes()
    summary = json.loads(summary_bytes)
    if not isinstance(summary, dict):
        raise ValueError(f"{SUMMARY} must contain a JSON object")
    clean = image_snapshot(path / "clean")
    clean_ids = {entry[0] for entry in clean}
    csv_path = path / "metrics.csv"
    csv_bytes = csv_path.read_bytes() if csv_path.exists() else None
    final_steps = set()
    if csv_bytes is not None:
        reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))
        if "sample_idx" not in (reader.fieldnames or []):
            raise ValueError("metrics.csv is missing sample_idx")
        rows = list(reader)
        ids = [int(row["sample_idx"]) for row in rows]
        if len(set(ids)) != len(ids) or set(ids) != clean_ids:
            raise ValueError("metrics.csv sample_idx values do not match clean images")
        final_steps = {int(row["num_steps"]) for row in rows if row.get("num_steps")}
        if len(final_steps) > 1:
            raise ValueError("metrics.csv has multiple num_steps values; split the runs first")

    ram = (path / "reconstruction").is_dir()
    bam = not ram and ((path / "one_step").is_dir() or any(
        key in summary for key in ("psnr_1step", "lpips_1step")
    ))
    step_dirs = sorted(
        (p for p in path.iterdir() if p.is_dir() and STEP_DIR.fullmatch(p.name)),
        key=lambda p: int(STEP_DIR.fullmatch(p.name).group(1)),
    )
    if ram:
        if step_dirs or (path / "one_step").is_dir():
            raise ValueError("Ambiguous layout: reconstruction/ coexists with step folders")
        if final_steps and final_steps != {1}:
            raise ValueError("RAM reconstruction/ requires num_steps=1 in metrics.csv")
        final_dir = "reconstruction"
        reconstruction_dirs = [path / final_dir]
    elif not step_dirs:
        raise ValueError("No reconstruction folder matching <N>_steps found")
    elif final_steps:
        final_dir = f"{next(iter(final_steps))}_steps"
        if final_dir not in {p.name for p in step_dirs}:
            raise ValueError(f"metrics.csv requires missing final folder {final_dir}")
    elif len(step_dirs) == 1:
        final_dir = step_dirs[0].name
    else:
        raise ValueError("Multiple step folders: metrics.csv must identify final num_steps")

    # Evaluate every saved step count, including 3_steps even if final is 2_steps.
    if not ram:
        reconstruction_dirs = ([path / "one_step"] if bam else []) + step_dirs
    reconstructions = {}
    for folder in reconstruction_dirs:
        images = image_snapshot(folder)
        if {entry[0] for entry in images} != clean_ids:
            raise ValueError(
                f"{folder.name} image IDs do not match clean "
                f"({len(images)} reconstruction images, {len(clean)} clean images)"
            )
        reconstructions[folder.name] = images
    for key in ("psnr_final", "lpips_final", "psnr_1step", "lpips_1step"):
        metric = summary.get(key)
        if isinstance(metric, dict) and "n" in metric and metric["n"] != len(clean):
            raise ValueError(f"{key}.n={metric['n']} does not match {len(clean)} clean images")
    return Run(path, summary_bytes, csv_bytes, clean, reconstructions, final_dir, bam)


class FIDBackend:
    """Reuse one Inception network and each run's clean statistics."""

    def __init__(self, device, batch_size, num_workers):
        try:
            import numpy as np
            import torch
            from pytorch_fid.fid_score import calculate_frechet_distance, get_activations
            from pytorch_fid.inception import InceptionV3
        except ImportError as exc:
            raise RuntimeError(
                "Activate the BAM environment and install pytorch-fid: "
                f"python -m pip install pytorch-fid==0.3.0 (import error: {exc})"
            ) from exc
        self.np = np
        self.frechet_distance = calculate_frechet_distance
        self.get_activations = get_activations
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use a GPU allocation or --device cpu")
        self.model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(self.device).eval()
        self.batch_size, self.num_workers = batch_size, num_workers
        self.version = version("pytorch-fid")

    def statistics(self, images):
        from PIL import Image

        files = [entry[1] for entry in images]
        sizes = set()
        for path in files:
            with Image.open(path) as img:
                sizes.add(img.size)
        # pytorch-fid batches before resizing inside Inception. A batch of one
        # handles mixed native resolutions without changing its preprocessing.
        batch_size = min(self.batch_size, len(files)) if len(sizes) == 1 else 1
        features = self.get_activations(
            files, model=self.model, dims=2048, device=self.device,
            batch_size=batch_size, num_workers=self.num_workers,
        ).astype(self.np.float64)
        if features.shape != (len(files), 2048) or not self.np.isfinite(features).all():
            raise ValueError(f"Invalid Inception features: {features.shape}")
        return features.mean(axis=0), self.np.cov(features, rowvar=False)

    def distance(self, reference, reconstructed):
        value = float(self.frechet_distance(*reference, *reconstructed))
        if not math.isfinite(value) or value < -1e-3:
            raise ValueError(f"Invalid FID: {value}")
        return max(0.0, value)  # Tiny negative values are numerical roundoff.


def validate_ud2m_run(run, num_patches):
    """Reject inputs outside the assumptions of the original patch helper."""
    from PIL import Image

    size = None
    for images in (run.clean, *run.reconstructions.values()):
        for _, filename, _, _ in images:
            with Image.open(filename) as img:
                if img.format != "PNG" or img.mode not in ("RGB", "RGBA"):
                    raise ValueError(f"UD2M requires RGB/RGBA PNG images: {filename}")
                if img.width != img.height or img.width < num_patches:
                    raise ValueError(f"UD2M requires square images at least {num_patches}px wide: {filename}")
                if size is not None and img.size != size:
                    raise ValueError(f"UD2M requires equal-size clean/reconstruction images: {filename}")
                size = img.size


def ud2m_statistics(images, num_patches, create_batches, get_features, np):
    """Use the original patch writer in isolation, with no persistent patch cache."""
    with tempfile.TemporaryDirectory(prefix="bam_fid_ud2m_") as temporary:
        staged = Path(temporary) / "images"
        staged.mkdir()
        for index, (_, filename, _, _) in enumerate(images):
            (staged / f"{index:08d}.png").symlink_to(Path(filename).resolve())
        patches = Path(create_batches(str(staged), num_patches))
        count = len(list(patches.glob("*.png")))
        if count < 2:
            raise ValueError(f"UD2M FID needs at least 2 patches; found {count}")
        features = get_features(str(patches))
        if features.shape != (count, 2048) or not np.isfinite(features).all():
            raise ValueError(f"Invalid UD2M Inception features: {features.shape}")
        # Preserve pyiqa's feature dtype/mean calculation, including float32 mean.
        return (np.mean(features, axis=0), np.cov(features, rowvar=False)), count


class UD2MFIDBackend(FIDBackend):
    """Original UD2M patch construction and pyiqa clean-FID statistics."""

    protocol = "UD2M"

    def __init__(self, device, batch_size, num_workers, num_patches):
        try:
            import numpy as np
            import torch
            import pyiqa
            from pyiqa.archs.fid_arch import frechet_distance, get_folder_features
            from src.evaluations.utils import create_batches
        except ImportError as exc:
            raise RuntimeError(
                "UD2M requires pyiqa, matplotlib, and working OpenCV, as in src/evaluations. "
                "If libGL.so.1 is missing, use an environment with libGL or headless OpenCV. "
                f"Import error: {exc}"
            ) from exc
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use a GPU allocation or --device cpu")
        self.metric = pyiqa.create_metric("fid", device=self.device)
        self.np, self.frechet_distance = np, frechet_distance
        self.create_batches = create_batches
        self.num_patches = num_patches
        self.version = version("pyiqa")

        def get_features(directory):
            return get_folder_features(
                directory, model=self.metric.net.model, mode="clean", device=self.device,
                batch_size=batch_size, num_workers=num_workers,
                test_img_size=self.metric.net.test_img_size,
            )

        self.get_features = get_features

    def statistics(self, images):
        statistics, self.last_num_features = ud2m_statistics(
            images, self.num_patches, self.create_batches, self.get_features, self.np,
        )
        return statistics


def evaluate_run(run, backend):
    metric = getattr(backend, "metric_name", "fid")
    reference = backend.statistics(run.clean)
    ud2m = getattr(backend, "protocol", "STANDARD") == "UD2M"
    if ud2m:
        reference_count = backend.last_num_features
    scores, details = {}, {}
    for directory, images in run.reconstructions.items():
        reconstructed = backend.statistics(images)
        value = backend.distance(reference, reconstructed)
        # A 1_steps final may coexist with one_step; retain the true one_step score.
        key = (
            f"{metric}_1step" if directory in ("one_step", "reconstruction")
            else f"{metric}_{directory.split('_')[0]}step"
        )
        if directory == "1_steps" and "one_step" in run.reconstructions:
            key = f"{metric}_final"
        scores[key] = value
        details[key] = {"reference_dir": "clean", "reconstruction_dir": directory,
                        "n_clean": len(run.clean), "n_reconstructed": len(images)}
        if ud2m:
            details[key].update(n_clean_patches=reference_count,
                                n_reconstructed_patches=backend.last_num_features)
        if directory == run.final_dir:
            scores[f"{metric}_final"] = value
            details[f"{metric}_final"] = details[key].copy()
            if not run.bam:
                scores[metric] = value
                details[metric] = details[key].copy()
        print(f"[{metric.upper()}] {run.path}: {key}={value:.6f} (n={len(images)})", flush=True)

    # Detect a sampler (or another evaluator) updating this run while we work.
    if inspect_run(run.path) != run:
        raise RuntimeError(f"Run changed during {metric.upper()} computation; retry after sampling finishes")
    summary = json.loads(run.summary_bytes)
    summary.update(scores)
    metadata = dict(backend.metadata) if metric == "cmmd" else {
        "backend": "pytorch-fid", "backend_version": backend.version,
        "backbone": "inceptionv3", "dims": 2048, "resize": "pytorch_bilinear_299x299",
        "image_unit": "full_image",
        "protocol": "STANDARD",
    }
    if ud2m:
        metadata.update(
            protocol="UD2M", backend="pyiqa", resize="clean", image_unit="patch",
            num_patches_per_axis=backend.num_patches,
            patch_offset="floor(patch_size / 2)",
            patch_implementation="src.evaluations.utils.create_batches",
        )
    metadata.update(computed_at_utc=datetime.now(timezone.utc).isoformat(), comparisons=details)
    summary[f"{metric}_details"] = metadata
    atomic_write_summary(run.path / SUMMARY, summary)


def atomic_write_summary(path, summary):
    """Replace only a completely serialized summary; preserve its permissions."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                                         prefix=".metrics_summary_fid_", delete=False) as f:
            temporary = Path(f.name)
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temporary.chmod(path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", help="One or more result folders; searched recursively")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N (default: auto)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--metric", type=str.upper, choices=("FID", "CMMD"), default="FID",
                        help="Dataset metric to compute (default: FID); CMMD preserves FID entries")
    parser.add_argument("--cmmd-estimator", type=str.lower, choices=("biased", "unbiased"), default="biased",
                        help="CMMD only: biased matches released code; unbiased matches v1 paper Eq. 4")
    parser.add_argument("--fid-mode", type=str.upper, choices=("STANDARD", "UD2M"), default="STANDARD",
                        help="FID only: STANDARD full-image pytorch-fid; UD2M src/evaluations patch FID")
    parser.add_argument("--ud2m-num-patches", type=int, default=4,
                        help="UD2M divisions per axis, matching src/evaluations num (default: 4)")
    parser.add_argument("--dry-run", action="store_true", help="Validate/list runs without loading models or changing files")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative")
    if args.ud2m_num_patches < 1:
        parser.error("--ud2m-num-patches must be positive")
    if args.metric == "CMMD":
        print(f"[CMMD] estimator={args.cmmd_estimator}; full images; FID/UD2M options are ignored", flush=True)
    paths, errors = discover_runs(args.folders)
    for error in errors:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
    backend, succeeded, failed = None, 0, len(errors)
    for path in paths:
        try:
            run = inspect_run(path)
            if args.metric == "FID" and args.fid_mode == "UD2M":
                validate_ud2m_run(run, args.ud2m_num_patches)
        except Exception as exc:
            print(f"[ERROR] {path}: {exc}", file=sys.stderr, flush=True)
            failed += 1
            continue
        print(f"[RUN] {path}: clean vs {', '.join(run.reconstructions)}; "
              f"n={len(run.clean)}; final={run.final_dir}; metric={args.metric}; "
              f"mode={args.fid_mode if args.metric == 'FID' else args.cmmd_estimator}", flush=True)
        if args.dry_run:
            succeeded += 1
            continue
        if backend is None:
            try:
                if args.metric == "CMMD":
                    from cmmd_backend import CMMDBackend
                    backend = CMMDBackend(args.device, args.batch_size, args.num_workers,
                                          args.cmmd_estimator)
                elif args.fid_mode == "UD2M":
                    backend = UD2MFIDBackend(args.device, args.batch_size, args.num_workers,
                                            args.ud2m_num_patches)
                else:
                    backend = FIDBackend(args.device, args.batch_size, args.num_workers)
            except Exception as exc:
                print(f"[ERROR] Cannot initialize {args.metric}: {exc}", file=sys.stderr, flush=True)
                return 1
        try:
            evaluate_run(run, backend)
            succeeded += 1
            print(f"[UPDATED] {path / SUMMARY}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {path}: {exc}", file=sys.stderr, flush=True)
    print(f"[DONE] {'Validated' if args.dry_run else 'Updated'} {succeeded} run(s); {failed} error(s).", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
