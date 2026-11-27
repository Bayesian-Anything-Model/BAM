#!/usr/bin/env python3
"""Print the metrics of scripts/reproduce_paper_tables.sh next to the paper's values.

    python scripts/summarize_results.py [results]

Reads <results>/results_<DATASET>_all_problems/<problem>/sigma_y_<s>/metrics_summary.json
(written by sample_BAM.py and compute_fid.py) and scripts/paper_reference.json (the metrics of the
evaluation runs behind the BAM rows of the paper's tables, 3 steps, at full precision). Noise levels
are reported in the paper's convention (images in [0, 1]); the folder name sigma_y_<s> uses
sample_BAM.py's [-1, 1] convention (s = 2 sigma_y).
"""
import json
import math
import sys
from pathlib import Path

PROBLEMS = ["deb", "sr", "inp", "demosaic", "compressed_sensing"]
DATASETS = ["FFHQ", "AFHQ", "DIV2K", "LSUN"]
NOISE = {"0.05": "0.1", "0.025": "0.05"}  # paper sigma_y -> sample_BAM.py --sigma-y


def fmt(x, digits):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    ref = json.loads((Path(__file__).parent / "paper_reference.json").read_text())
    rows = []
    for dataset in DATASETS:
        for problem in PROBLEMS:
            for noise, folder in NOISE.items():
                path = root / f"results_{dataset}_all_problems" / problem / f"sigma_y_{folder}" / "metrics_summary.json"
                if not path.exists():
                    continue
                m = json.loads(path.read_text())
                ours = (m["psnr_final"]["mean"], m["lpips_final"]["mean"], m.get("fid_final"), m.get("cmmd_final"))
                paper = ref.get(f"{dataset}/{problem}/{noise}", {})
                rows.append(
                    f"| {dataset} | {problem} | {noise} | {m['psnr_final']['n']} "
                    f"| {fmt(ours[0], 2)} ({fmt(paper.get('psnr'), 2)}) "
                    f"| {fmt(ours[1], 3)} ({fmt(paper.get('lpips'), 3)}) "
                    f"| {fmt(ours[2], 2)} ({fmt(paper.get('fid'), 2)}) "
                    f"| {fmt(ours[3], 3)} ({fmt(paper.get('cmmd'), 3)}) |"
                )
    if not rows:
        print(f"no metrics_summary.json found under {root}")
        return
    print("Reproduced (paper) values, BAM 3 steps.\n")
    print("| dataset | problem | sigma_y | images | PSNR | LPIPS | FID | CMMD |")
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
