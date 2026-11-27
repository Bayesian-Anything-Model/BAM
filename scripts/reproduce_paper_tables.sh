#!/usr/bin/env bash
# Reproduce the BAM rows of the paper's restoration tables with the released checkpoint:
# 3-step BAM on FFHQ, AFHQ (cat), DIV2K and LSUN bedroom, for the five problems
# (Gaussian deblurring, bicubic SR x4, 80% random inpainting, demosaicing, compressed
# sensing 25%) at the two noise levels of the paper, then FID and CMMD.
#
#   bash scripts/reproduce_paper_tables.sh [DATASET ...]      # default: ffhq afhq div2k lsun
#
# Environment (see README.md): DATASETS_PATH, and optionally
#   CKPT       checkpoint (default checkpoints/bam_baseline_2026-07-31.pth)
#   OUT        results root (default results)
#   PROBLEMS   space-separated subset of "deb sr inp demosaic compressed_sensing"
#   NOISE      space-separated subset of "0.05 0.025" (paper sigma_y, images in [0, 1])
#   DEVICE     default cuda
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$PWD
export PYTHONPATH="$REPO/model_ram/ram${PYTHONPATH:+:$PYTHONPATH}"
: "${DATASETS_PATH:?set DATASETS_PATH to the folder that contains FFHQ/, AFHQ/, DIV2K/ and LSUN/}"
export DATASETS_PATH

CKPT=${CKPT:-checkpoints/bam_baseline_2026-07-31.pth}
OUT=${OUT:-results}
PROBLEMS=${PROBLEMS:-"deb sr inp demosaic compressed_sensing"}
NOISE=${NOISE:-"0.05 0.025"}
DEVICE=${DEVICE:-cuda}
DATASETS=("$@")
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(ffhq afhq div2k lsun)

[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT (see README.md, Checkpoint)"; exit 1; }

for data in "${DATASETS[@]}"; do
    case $data in
        ffhq)  name=FFHQ;  n=64  ;;
        afhq)  name=AFHQ;  n=64  ;;   # first 64 test images = cats (AFHQ/test/cat sorts first)
        div2k) name=DIV2K; n=64  ;;   # 1024x1024 crops at (256, 256)
        lsun)  name=LSUN;  n=300 ;;
        *) echo "unknown dataset $data (ffhq, afhq, div2k, lsun)"; exit 1 ;;
    esac
    for problem in $PROBLEMS; do
        for noise in $NOISE; do
            # sample_BAM.py takes sigma_y for images in [-1, 1] (twice the paper's value) and
            # uses the 3-step time schedule of the paper for each noise level.
            case $noise in
                0.05)  sigma=0.1;  timesteps="[0.85,0.8,0.5]" ;;
                0.025) sigma=0.05; timesteps="[0.98,0.85,0.5]" ;;
                *) echo "unknown noise level $noise (0.05, 0.025)"; exit 1 ;;
            esac
            out="$OUT/results_${name}_all_problems/$problem/sigma_y_$sigma"
            if [ -f "$out/metrics_summary.json" ]; then
                echo "skip $out (done)"
                continue
            fi
            echo "=== $name $problem sigma_y=$noise -> $out"
            python sample_BAM.py \
                --repo-root "$REPO" \
                --config configs/v2/config_sample.yaml \
                --problem "$problem" \
                --override "data=$data" \
                --checkpoint "$CKPT" \
                --out-dir "$out" \
                --num-samples "$n" \
                --batch-size 16 \
                --timesteps "$timesteps" \
                --sigma-y "$sigma" \
                --sample-mode dataset \
                --crop-origin 256 256 \
                --lpips-net vgg \
                --save-clean \
                --save-y \
                --max-grid-images 16 \
                --device "$DEVICE"
        done
    done
    # Dataset-level metrics, written into each metrics_summary.json (fid_final, cmmd_final).
    python compute_fid.py "$OUT/results_${name}_all_problems" --device "$DEVICE"
    python compute_fid.py "$OUT/results_${name}_all_problems" --metric CMMD --device "$DEVICE"
done

python scripts/summarize_results.py "$OUT"
