"""Recompute the Hindi numbers reported in Section 6 of the report.

Reads the per-pair scores already written by hn/FastText/main.py
(hn/FastText/hin_rg63_fasttext_results.csv) and adds what that script does not:
percentile-bootstrap 95% intervals, paired differences against cosine, and a
norm sweep. The norm product is recovered as dot / cosine, because
dot(u, v) = cos(u, v) * |u| * |v|.

Run from the repository root:
    python report/scripts/hindi_from_csv.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

CSV = Path("hn/FastText/hin_rg63_fasttext_results.csv")
N_BOOT = 2000
SEED = 2025


def rho(scores, human, idx):
    return spearmanr(np.asarray(scores)[idx], np.asarray(human)[idx]).statistic


def main():
    h = pd.read_csv(CSV, encoding="utf-8-sig")
    n = len(h)
    human = h["human"].to_numpy()
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    full = np.arange(n)

    # Higher score = more similar for every entry.
    scores = {
        "cosine": h["cosine"],
        "dot": h["dot"],
        "euclidean": -h["euclidean"],
        "manhattan": -h["manhattan"],
        "kl": -h["kl"],
        "js": -h["js"],
    }
    norm_product = h["dot"] / h["cosine"]
    for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        scores[f"alpha={a:.1f}"] = h["cosine"] * norm_product**a

    print(f"pairs: {n}, bootstrap resamples: {N_BOOT}, seed: {SEED}")
    boots = {}
    for name, s in scores.items():
        b = np.array([rho(s, human, i) for i in boot_idx])
        boots[name] = b
        print(f"{name:12s} rho={rho(s, human, full):.3f}  95% CI [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")

    print("\nKendall tau-b with human scores")
    for name in ("cosine", "dot", "euclidean", "manhattan", "kl", "js"):
        t = np.array([kendalltau(np.asarray(scores[name])[i], human[i]).statistic for i in boot_idx])
        point = kendalltau(scores[name], human).statistic
        print(f"{name:12s} tau_b={point:.3f}  95% CI [{np.percentile(t, 2.5):.3f}, {np.percentile(t, 97.5):.3f}]")

    print("\npaired difference vs cosine")
    for name in ("dot", "euclidean", "manhattan"):
        d = boots[name] - boots["cosine"]
        point = rho(scores[name], human, full) - rho(scores["cosine"], human, full)
        print(f"{name:12s} diff={point:+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

    print("\nnorm product |u||v|: range", round(norm_product.min(), 3), "-", round(norm_product.max(), 3),
          " Spearman with human:", round(spearmanr(norm_product, human).statistic, 3))
    print("rank agreement JS vs Euclidean:", round(spearmanr(h["js"], h["euclidean"]).statistic, 4),
          " KL vs Euclidean:", round(spearmanr(h["kl"], h["euclidean"]).statistic, 4))


if __name__ == "__main__":
    main()
