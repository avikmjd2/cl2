"""Hindi numbers used in the report that hn/hindi_pipeline.py does not compute.

The main Hindi results (Spearman rho with BCa intervals, paired differences,
geometry, removal) come straight from hn/<Model>/results/ and
hn/comparison/. This script adds, for raw vectors:
  - Kendall tau-b with the human ratings, with a percentile bootstrap interval;
  - the norm sweep cos(u, v) * (|u||v|)^alpha, using |u||v| = dot / cos.

It reads hn/<Model>/results/pair_scores.csv, where distances are stored as
distances (larger = less similar), so they are negated here.

Run from the repository root:
    python report/scripts/hindi_from_csv.py                       # Hin-RG63
    python report/scripts/hindi_from_csv.py --dataset hin_ws353   # Hindi WordSim-353
Models whose results folder is missing are skipped.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

MODELS = {"fastText cc.hi.300": Path("hn/FastText/results"),
          "word2vec (HF)": Path("hn/Word2Vec/results"),
          "GloVe (CFILT)": Path("hn/GloVe/results")}
SIGN = {"cosine": 1, "dot": 1, "spearman_vec": 1, "euclidean": -1, "manhattan": -1}
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
N_BOOT = 2000
SEED = 2025


def ci(values):
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="hin_rg63", help="hin_rg63 (default) or another dataset subfolder")
    args = p.parse_args()
    sub = [] if args.dataset == "hin_rg63" else [args.dataset]
    print(f"Dataset: {args.dataset}")
    for label, folder in MODELS.items():
        path = folder.joinpath(*sub, "pair_scores.csv")
        if not path.exists():
            print(f"\n== {label}: no {path}, skipped")
            continue
        h = pd.read_csv(path, encoding="utf-8-sig")
        human = h["human"].to_numpy()
        n = len(h)
        boot_idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
        print(f"\n== {label} ({n} pairs, {N_BOOT} resamples)")

        print("Kendall tau-b with human ratings")
        for m, s in SIGN.items():
            x = s * h[m].to_numpy()
            point = kendalltau(x, human).statistic
            lo, hi = ci([kendalltau(x[i], human[i]).statistic for i in boot_idx])
            print(f"  {m:13s} tau_b={point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

        print("Norm sweep: rho of cos * (|u||v|)^alpha")
        cos = h["cosine"].to_numpy()
        norm_product = h["dot"].to_numpy() / cos
        for a in ALPHAS:
            x = cos * norm_product**a
            point = spearmanr(x, human).statistic
            lo, hi = ci([spearmanr(x[i], human[i]).statistic for i in boot_idx])
            print(f"  alpha={a:.1f}  rho={point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        print(f"  norm product range {norm_product.min():.2f} to {norm_product.max():.2f}; "
              f"Spearman with human ratings {spearmanr(norm_product, human).statistic:.3f}")


if __name__ == "__main__":
    main()
