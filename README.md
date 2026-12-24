<div align="center">

# BAM! Bayesian Anything Model

**A foundation model for generative computational imaging**

[![arXiv](https://img.shields.io/badge/arXiv-2609.39660-b31b1b)](https://arxiv.org/abs/2609.39660)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://bayesian-anything-model.github.io/)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-demo-yellow)](https://huggingface.co/spaces/Alesun/bam-demo)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<a href="https://bayesian-anything-model.github.io/"><img src="assets/teaser.webp" width="100%" alt="Animated before/after comparison of observations and BAM posterior samples: super-resolution, Gaussian deblurring, inpainting, JPEG restoration and blind motion deblurring"></a>

*Observations (left) and BAM posterior samples (right), each drawn in 3 steps.
Move the sliders yourself on the [project page](https://bayesian-anything-model.github.io/).*

</div>

BAM is a lightweight, physics-aware conditional flow map that draws posterior samples
$x \sim p(x \mid y, A, \sigma_y)$ for linear inverse problems in **3 network evaluations**. The forward
operator $A$ is an input of the network, so one model covers many operators and noise levels, with no
likelihood approximation, no guidance weight and no task-specific retraining. BAM builds on the
[Reconstruct Anything Model (RAM)](https://github.com/matthieutrs/ram) backbone.

This repository contains the training and sampling code, the released checkpoints (baseline, JPEG and CT)
and the scripts that reproduce the BAM results of the paper.

## Contents

- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [Quick start: restore an image](#quick-start-restore-an-image)
- [Reproducing the paper tables](#reproducing-the-paper-tables)
- [Training](#training)
- [Other experiments](#other-experiments)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

Tested with Python 3.12, PyTorch 2.11 and CUDA 12.6 on NVIDIA H100 GPUs.

```bash
git clone https://github.com/Bayesian-Anything-Model/BAM.git && cd BAM
python3.12 -m venv .venv && source .venv/bin/activate
# PyTorch for your CUDA driver (see https://pytorch.org/get-started/locally/), e.g. CUDA 12.6:
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Every command below runs from the repository root, with the bundled RAM package on the Python path
and the dataset location set:

```bash
export PYTHONPATH="$PWD/model_ram/ram${PYTHONPATH:+:$PYTHONPATH}"
export DATASETS_PATH=/path/to/datasets      # see "Datasets" below
```

## Checkpoints

The [Releases page](../../releases/latest) has three checkpoints of 160 MB each:

| File | Use | Training step |
| :--- | :--- | :--- |
| `BAM_ckpt.pth` | baseline BAM: all the problems of the table below | 144,007 |
| `BAM_JPEG.pth` | JPEG restoration, fine-tuned from the baseline on FFHQ | 189,264 |
| `BAM_CT.pth` | sparse-view CT, fine-tuned from the baseline on LIDC-IDRI | 167,083 |

Download them into `checkpoints/` and check them:

```bash
mkdir -p checkpoints && cd checkpoints
for f in BAM_ckpt BAM_JPEG BAM_CT; do
  wget https://github.com/Bayesian-Anything-Model/BAM/releases/latest/download/$f.pth
done
sha256sum -c <<EOF
3ad3e1a2758abd035e1efb7269ec8f2c9524779b99bbbc2886a8b59c7b8346d9  BAM_ckpt.pth
85920b1964a63ed8f6ba3f765d87fd037402be6dde291845c357ae43bc7ec231  BAM_JPEG.pth
5ba1c607047e6ddcd469be1151686e0197e37a18da5bf40977b645666a9cec56  BAM_CT.pth
EOF
cd ..
```

`BAM_ckpt.pth` is the **baseline BAM** of the paper: a single network trained jointly on all the problems below,
with measurement noise $\sigma_y \in [0, 0.05]$ (images in $[0, 1]$), on 512×512 crops of a mixed
corpus of natural images (4KLSDB, HQ-50K, DIV2K, FFHQ-512 and LSDIR). It works at any resolution.

| Problem | `--problem` | Operator |
| :--- | :--- | :--- |
| Gaussian deblurring | `deb` | isotropic Gaussian kernel (training: σ ∈ [1, 6] px; evaluation: σ = 3 px) |
| Motion deblurring | `deb` + overrides, see below | random 61×61 motion kernel |
| Super-resolution | `sr` | bicubic ×4 (training: ×4 and ×8) |
| Inpainting | `inp` | 80% of the pixels missing at random |
| Demosaicing | `demosaic` | Bayer colour filter array |
| Compressed sensing | `compressed_sensing` | structured random operator, 25% of the measurements |

Each file holds the model weights (`model_state_dict`) and the training step counters, without
optimizer state. It loads with `torch.load(..., weights_only=True)`.

## Quick start: restore an image

To try BAM without installing anything, use the [Hugging Face demo](https://huggingface.co/spaces/Alesun/bam-demo).

`sample_BAM.py` simulates a noisy measurement $y = Ax + \sigma_y n$ of a clean image with the chosen
operator and draws posterior samples from BAM:

```bash
python sample_BAM.py \
  --config configs/v2/config_sample.yaml --problem sr --override data=div2k \
  --checkpoint checkpoints/BAM_ckpt.pth \
  --image-path my_image.png --keep-native-size \
  --num-samples 8 --batch-size 1 \
  --sigma-y 0.1 --timesteps "[0.85,0.8,0.5]" \
  --save-y --save-clean --out-dir results/my_image_sr
```

- **Noise convention.** `--sigma-y` is the noise standard deviation for images in $[-1, 1]$, twice the
  value in the paper: `--sigma-y 0.1` is the paper's $\sigma_y = 0.05$ and `--sigma-y 0.05` is
  $\sigma_y = 0.025$.
- **Steps.** `--timesteps` lists the start times of the 3 flow-map steps. The sampler keeps the first
  time and replaces the listed time closest to $t_y$ (the time at which the measurement interpolant
  has the noise level $\sigma_y$, capped at 0.98) by $t_y$. The paper's arguments, `"[0.85,0.8,0.5]"`
  at $\sigma_y = 0.05$ and `"[0.98,0.85,0.5]"` at $\sigma_y = 0.025$, give the schedules
  [0.98, 0.85, 0.5] and [0.98, 0.85, 0.586] (column `timesteps` of `metrics.csv`).
- **Outputs.** With `--image-path`, the script runs in single mode: all `--num-samples` posterior samples
  share one observation $y$. `--out-dir` receives the 3-step samples (`3_steps/`), the 1-step samples
  (`one_step/`), $y$ (`observations/`), the clean image (`clean/`), their grids (`grids/`), per-sample
  PSNR and LPIPS (`metrics.csv`, `metrics_summary.json`), and the pixelwise posterior mean and standard
  deviation (`single_posterior_summary/mean_image.png`, `std_image_normalized.png`, also as `.pt`).
- **Memory.** A 2K image (2040×1356) needs about 14 GB of GPU memory per sample in a batch: raise
  `--batch-size` only if memory allows.
- **Resolution.** `--keep-native-size` restores the whole image at its size (padded internally to a
  multiple of 8 and cropped back). Without it, BAM restores the centred square crop of the `data`
  config size (1024 px for `data=div2k`, 512 px for `data=ffhq`), upscaling the image first only if it
  is smaller.
- **Motion deblurring.** Use `--problem deb --override problems.kernel_name=motion
  --override problems.kernel_size=61 --override problems.resample_kernel=false
  --override problems.random_sigma=false`.
- **Dataset images.** Replace `--image-path` by `--sample-mode dataset --num-samples N` to restore the
  first `N` test images of the `data` config (one sample each), as in the reproduction script below.

`python sample_BAM.py --help` lists all options.

## Reproducing the paper tables

### Datasets

Each dataset is a folder of `DATASETS_PATH` with `train/` and `test/` subfolders of images (PNG/JPEG).
`sample_BAM.py --sample-mode dataset` takes the first `N` images of `test/` in sorted order.

| Folder | Source | `test/` contents | Images used |
| :--- | :--- | :--- | :--- |
| `FFHQ/` | [FFHQ](https://github.com/NVlabs/ffhq-dataset) 1024×1024 PNGs (resized to 512×512 by the loader) | images `60000.png`–`69999.png` | first 64 (`60000`–`60063`) |
| `AFHQ/` | [AFHQ v2](https://github.com/clovaai/stargan-v2) (512×512) | `cat/`, `dog/`, `wild/` subfolders | first 64 (cats) |
| `DIV2K/` | [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) HR | validation images `0801.png`–`0900.png` | first 64, 1024×1024 crops at (256, 256) |
| `LSUN/` | [LSUN](https://github.com/fyu/lsun) bedroom (resized to 256×256 by the loader) | the 300 images of the official validation split | all 300 |

### Running

```bash
bash scripts/reproduce_paper_tables.sh               # FFHQ, AFHQ, DIV2K and LSUN
bash scripts/reproduce_paper_tables.sh ffhq div2k    # a subset of datasets
PROBLEMS="deb sr" NOISE=0.05 bash scripts/reproduce_paper_tables.sh ffhq
```

For each dataset, problem and noise level, the script runs 3-step BAM (one posterior sample per
observation, seed 1234, batch 16), computes FID and CMMD, and finally prints the results next to the
paper's values (`scripts/paper_reference.json`). A single setting of the script is:

```bash
python sample_BAM.py --repo-root . --config configs/v2/config_sample.yaml \
  --problem deb --override data=ffhq \
  --checkpoint checkpoints/BAM_ckpt.pth \
  --sample-mode dataset --num-samples 64 --batch-size 16 \
  --sigma-y 0.1 --timesteps "[0.85,0.8,0.5]" --crop-origin 256 256 --lpips-net vgg \
  --save-clean --save-y --max-grid-images 16 \
  --out-dir results/results_FFHQ_all_problems/deb/sigma_y_0.1
python compute_fid.py results/results_FFHQ_all_problems                 # FID
python compute_fid.py results/results_FFHQ_all_problems --metric CMMD   # CMMD
```

Results are written to `results/results_<DATASET>_all_problems/<problem>/sigma_y_<2σ_y>/`:
`3_steps/` (BAM samples), `one_step/` (1-step samples), `clean/`, `observations/`, `grids/`,
`metrics.csv` (per image) and `metrics_summary.json`.

**Metrics.** PSNR on $[0, 1]$ images and LPIPS (VGG) are averaged over the images by `sample_BAM.py`.
FID ([pytorch-fid](https://github.com/mseitzer/pytorch-fid), Inception-v3 pool3 on whole images) and
CMMD (CLIP ViT-L/14@336px, biased MMD² × 1000) are dataset-level scores from `compute_fid.py`,
stored as `fid_final` and `cmmd_final`. With 64 images, FID is noisy: CMMD is the more reliable of the
two. `python scripts/summarize_results.py results` prints the table again.

## Training

Training needs the `mixed/` training set and the frozen DINO ViT-S/8 that the discriminator loads at
start-up (the adversarial loss itself is off in this configuration: `train.disc_step_start` is beyond
the training length):

```bash
wget -O checkpoints/dino_vit_small_patch8_224.pth \
  https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth
export ROOT_CHECKPOINTS=$PWD/checkpoints
```

**Training set.** `DATASETS_PATH/mixed/train/` holds all training images in one flat folder. The
baseline used 4KLSDB downsampled ×2 to 2K resolution (129,484 images), HQ-50K (33,287), DIV2K train
(800), FFHQ-512 train (60,000) and the LSDIR images above 1K resolution (7,311), and its `test/`
folder held held-out images of the same sources (only a few batches are used for validation during
training). Images larger than 512×512 are randomly cropped to 512×512. Any folder of natural images
works: set `data=mixed` to its name, or add a file in `configs/v2/data/`.

**From the RAM weights.** `configs/v2/config_bam_train.yaml` holds the settings of the run that produced
the released checkpoint: the five problem families sampled per batch with weights
0.3 / 0.25 / 0.15 / 0.15 / 0.15, Gaussian and motion blur kernels, $\sigma_y \in [0, 0.05]$,
Lagrangian self-distillation with LPIPS and a contrast loss, AdamW, batch 10 per GPU. The network
starts from the public RAM checkpoint (downloaded from Hugging Face, `mterris/ram`). On one node with
8 GPUs:

```bash
torchrun --nproc_per_node=8 v2_train_bam_general.py --config-name config_bam_train
```

On SLURM, start one `torchrun` per node with `--nnodes`, `--node_rank`, `--master_addr` and
`--master_port`. Any setting can be overridden from the command line in Hydra syntax, e.g.
`data=ffhq train.lr_cram=1e-4 logs.used_wandb=true` (W&B logging also needs `WANDB_API_KEY`).
At start-up, the trainer downloads the RAM weights, the LPIPS weights and DINOv3
(`timm/vit_large_patch16_dinov3.lvd1689m`) from Hugging Face; no token is needed.

**Fine-tuning the released checkpoint** on a target dataset, still across all problems (the paper's
BAM-FT models continue from the baseline for 16 hours on 2 H100 GPUs per dataset):

```bash
torchrun --nproc_per_node=2 v2_train_bam_general.py --config-name config_bam_train \
  train.resume=true setup.resumed_ckpt_path=checkpoints \
  setup.resumed_ckpt_name=BAM_ckpt.pth \
  data=ffhq
```

Training resumes the epoch and step counters of the checkpoint (epoch 287). The optimizer starts from
scratch because the release file has no optimizer state. Keep `train.epochs` (default 10,000) above the
resumed epoch.

**Outputs.** Checkpoints go to
`bam_checkpoints_512/cm_lagrangian/sigma_y_0.0/<date>/<eval_problem>/`: `ckpt_v06_512x512.pth` (last
epoch, with optimizer state), `_ema.pth` (EMA weights), `_BestPsnr.pth` and `_BestLPIPS.pth`
(best validation PSNR / LPIPS on super-resolution ×4). Logs go to `results_CM_News/`, and a copy of
the code and of the resolved config to `BAM_backups/<date>/`. The paper samples from `_BestLPIPS.pth`
(`model_state_dict`).

**Compute.** The released checkpoint took about 170 hours on 8 H100 GPUs (144,007 steps at a global
batch of 80), as a sequence of resumed runs that ended with the settings of
`config_bam_train.yaml`.

## Other experiments

**Sparse-view CT** on LIDC-IDRI uses `BAM_CT.pth`. [CT.md](CT.md) covers the data download, sampling
and fine-tuning.

**JPEG restoration** uses `BAM_JPEG.pth`. This example restores the first 64 FFHQ test images at quality
factor 10, with noise of standard deviation 0.01 (images in [0, 1]) added before compression
(`configs/v2/problems/jpeg.yaml`):

```bash
python sample_BAM.py --config configs/v2/config_sample.yaml \
  --problem jpeg --override data=ffhq --checkpoint checkpoints/BAM_JPEG.pth \
  --sample-mode dataset --num-samples 64 --batch-size 16 \
  --sigma-y 0.1 --timesteps "[0.85,0.8,0.5]" --lpips-net vgg \
  --save-clean --save-y --out-dir results/results_FFHQ_JPEG
```

On these 64 images, `BAM_JPEG.pth` reaches 31.05 dB PSNR and 0.235 LPIPS, against 30.95 dB and 0.236 in
the paper: the released file was trained slightly longer than the one behind the paper's table.

To fine-tune the baseline on JPEG, use the fine-tuning command above with
`data=ffhq problems=jpeg list_problems=[jpeg] problem_weights=[1.0] eval_problem=jpeg`.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `sample_BAM.py` | posterior sampling and per-image metrics |
| `v2_train_bam_general.py` | training entry point (Hydra) |
| `compute_fid.py`, `cmmd_backend.py` | FID and CMMD of saved samples |
| `configs/v2/` | Hydra configs: `config_bam_train.yaml` (training), `config_sample.yaml` (sampling), `problems/`, `data/`, ... |
| `src/v2/` | model, physics (forward operators), datasets, scheduler, trainer and losses |
| `model_ram/ram/` | RAM backbone, adapted for BAM |
| `scripts/` | paper reproduction, results summary, LIDC-IDRI download |
| `tests/` | unit tests (`python -m pytest tests`; the CT tests need `requirements-ct.txt`) |

## Citation

```bibtex
@inproceedings{spagnoletti2026bam,
  title     = {{BAM!} {B}ayesian {A}nything {M}odel: a foundation model for generative computational imaging},
  author    = {Spagnoletti, Alessio and Kemajou Mbakam, Charlesquin and Spence, Jonathan and
               Almansa, Andr{\'e}s and Pereyra, Marcelo},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements and license

BAM builds on UD2M (Kemajou Mbakam, Spence and Pereyra, *Learning few-step posterior samplers by
unfolding and distillation of diffusion models*, arXiv:2507.02686, 2025) and on RAM (Terris et al.,
*Reconstruct Anything Model*, [matthieutrs/ram](https://github.com/matthieutrs/ram)). The motion
kernels come from [LeviBorodenko/motionblur](https://github.com/LeviBorodenko/motionblur), and the
adversarial loss uses [DINO](https://github.com/facebookresearch/dino) features.

The code and the checkpoints are released under the MIT license ([LICENSE](LICENSE)). The bundled RAM code keeps its
BSD 3-Clause license ([model_ram/ram/LICENSE](model_ram/ram/LICENSE)).
