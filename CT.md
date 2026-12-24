# Sparse-view CT (RAM paper)

The implementation uses DeepInv's parallel-beam `Tomography` and
`LidcIdriSliceDataset`, with BAM registry name `tomography` (alias `ct`).
The reference is [arXiv:2503.08915v4](https://arxiv.org/html/2503.08915v4).

| Preset | Image size | Projection angles | Gaussian standard deviation |
| --- | --- | --- | --- |
| `problems=ct` | 512 | 51 | 0.0001 (0.0002 in BAM's coordinates) |
| `problems=ct_train` | 128 crops | 10 | 0.01 |

Standard deviations are given for images in [0,1], as in the paper. BAM works in [-1,1], where they
double: `ct.yaml` therefore stores `sigma_y: 2.0e-4`, the value used for the CT results of the paper.

## Sampling with BAM_CT

`BAM_CT.pth` ([Releases page](../../releases/latest)) is the baseline BAM fine-tuned on `problems=ct`.
After downloading LIDC-IDRI (see below), draw one posterior sample for each of 64 test slices:

```bash
python sample_BAM.py --config configs/v2/config_sample.yaml \
  --problem ct --override data=lidc_idri --checkpoint checkpoints/BAM_CT.pth \
  --sample-mode dataset --num-samples 64 --batch-size 16 \
  --sigma-y 0.0002 --timesteps "[0.98,0.85,0.5]" \
  --save-clean --save-y --out-dir results/results_CT
```

For the posterior mean and standard deviation of a single slice (64 draws, as in the paper's figure),
use `--sample-mode single --single-index 0`. The test slices depend on which CT series are downloaded.

Select `data=lidc_idri noise=ct` alongside the problem preset. `noise=ct`
resolves its noise level from `problems.sigma_y`; ordinary `noise=gaussian`
still uses the caller's existing `noise.sigma_y`. The training preset follows
Table 5; Section 5.2 inconsistently says 0.0001 is also the training noise.
Both choices are explicit rather than silently switching based on run status.
The training image size must be selected with `data.im_size=128`.

Angles are uniformly spaced in [0,180), without duplicating 180 degrees.
The full square image is retained (`circle=False`). Operator normalization is
enabled, with DeepInv estimating its spectral norm. Sequential projection
reduces memory use; `problems.parallel_computation=true` enables batched angles.
The exact adjoint is used, not filtered backprojection. A paired autograd
implementation supports the double backward needed by BAM's LSD/JVP loss;
ordinary `grid_sample` double backward is not implemented in PyTorch.

## Dataset download

From the BAM repository, run:

```bash
python -m pip install -r requirements-ct.txt
python scripts/download_lidc_idri.py --root "$DATASETS_PATH/LIDC-IDRI"
```

The downloader uses the public [TCIA NBIA API](https://wiki.cancerimagingarchive.net/display/Public/NBIA+Search+REST+API+Guide).
It downloads CT DICOM series only, retains licensing files, checks ZIP CRCs
and slice counts, and produces the `metadata.csv` required by DeepInv. Failed
HTTP transfers are retried; restarting skips complete series after checking
file counts and sizes. Individual interrupted series restart from scratch.
Only verified series are published in the metadata, including on interruption.
Run only one downloader per destination directory.

```bash
# Inspect the catalogue and expected size without downloading images:
python scripts/download_lidc_idri.py --catalog-only
# Optional small initial download (rerun without the limit for all series):
python scripts/download_lidc_idri.py --max-series 2
# Retry interrupted HTTP responses; skip persistent failures and keep going:
python scripts/download_lidc_idri.py --continue-on-error --retries 5
```

With `--continue-on-error`, failed series are recorded in
`download_failures.json` (failures from the latest invocation), and metadata
contains only completed scans. Rerun the same command to retry missing series
without downloading complete scans again. The process exits with status 1 if
any selected series failed, even when it continued through the whole list.
Ctrl-C still stops the download and saves metadata for completed scans.

The verified catalogue contains 1,018 CT series / 243,958 slices; the paper
reports 244,526 slices. The loader uses the downloaded data rather than
assuming the paper's count. No dataset images were downloaded during this
implementation. The download script needs only Python's standard library;
`pydicom` and `pandas` are needed when loading the scans in BAM.

## Loading and use

`configs/v2/data/lidc_idri.yaml` points to `$DATASETS_PATH/LIDC-IDRI`.
It loads single-channel float images, applies DICOM rescale slope/intercept,
clips HU to [-1200,800], maps to [0,1], then to BAM's [-1,1]
(`data.im_transform=true`). It uses a seeded 95%/4%/1%
random **slice** split, matching Appendix A's procedure; the authors' actual
split seed/indices are not supplied. Patients can therefore occur in multiple
splits. `get_datasets(cfg, "val")` and `get_datasets(cfg, "test")` select distinct
splits. Training uses random crops and evaluation uses center crops; at 512
the native slice is preserved. No RGB conversion or 8-bit quantization occurs.

For existing Hydra entry points, the evaluation overrides are:

```text
data=lidc_idri problems=ct noise=ct
```

To fine-tune the baseline on CT, as for `BAM_CT.pth` (512x512 slices, 51 angles), add these overrides
to the fine-tuning command of the [README](README.md#training):

```text
data=lidc_idri problems=ct list_problems=[ct] problem_weights=[1.0] eval_problem=ct
```

These configure the inverse problem, not a reproduction of RAM's training
recipe. BAM's existing SI trainer constructs its time-dependent noisy
conditioning from `A(x)`; it does not draw the fixed Gaussian observation
noise in the training loop. `physics(x)` simulates the noisy CT measurement;
`physics.A(x)` is noiseless. Use a CT-trained checkpoint for meaningful BAM
sampling; RGB-only finetuning does not train RAM's grayscale heads.
With `data.im_transform=false` the dataset returns [0,1] images; the measurement
noise must then be halved to match the paper. RGB perceptual/discriminator losses are not CT metrics.

Validation: `python -m pytest tests/test_v2_ct.py -q` checks the true adjoint,
Gaussian noise, double-backward JVP, stacked physics, DICOM HU preprocessing,
deterministic disjoint slice splits, archive extraction, and download restart.
