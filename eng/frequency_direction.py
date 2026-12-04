"""Does the dominant direction encode word frequency?

The removal experiment shows that the top principal component (PC) of the frequent-word sample is what
makes vector Spearman beat cosine. Earlier work (Mu & Viswanath 2018; Gong et al. 2018) links the
top directions to word frequency. This script measures that link on our models.

For each model it takes the N most frequent words (the same sample the preprocessing uses, so the PCs
are exactly the ones ABTT removes) and reports:
  - pc{i}_rho:     Spearman correlation between each word's projection on PC i and its frequency rank.
                   The sign of a PC is arbitrary, so read |rho|.
  - pc{i}_share:   variance share of PC i (centred).
  - r2_top1, r2_top_d, r2_top10: R^2 of a linear fit of log frequency rank on the projections onto the
                   top 1, d (= dim/100, the ABTT default) and 10 PCs.
  - r2_all:        the same fit on all dimensions; the ceiling, i.e. how much frequency is linearly
                   decodable at all. r2_top1 / r2_all is the fraction carried by PC 1 alone.
  - mean_rho:      Spearman between frequency rank and the projection of the raw vector on the mean.
  - norm_rho:      Spearman between frequency rank and vector length.
  - cos_mean_small_pc1, cos_mean_large_pc1, cos_mean_small_large: how the mean vector of the top
                   n_small words relates to the top PC of the top N words. This explains why the split
                   between "closed by centring" and "closed by PC removal" depends on N (report 5.4).

Frequency rank is the row index: every model file lists words from most to least frequent. Models
that carry real counts use them instead.

Run from eng/:
    python frequency_direction.py
    python frequency_direction.py --models glove6b_300d fasttext_cc_en_300
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from embeddings import EXTRA_MODELS, MODELS, load_embedding
from plots import plt, save

DEFAULT_MODELS = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d", *EXTRA_MODELS]


def frequency_rank(emb, rows):
    if emb.counts is not None:
        return rankdata(-np.asarray(emb.counts)[rows], method="average")
    return rows.astype(np.float64) + 1.0


def r2(features, target):
    A = np.column_stack([np.ones(len(target)), features])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    resid = target - A @ coef
    return float(1.0 - resid.var() / target.var())


def unit(v):
    return v / np.linalg.norm(v)


def analyse(emb, n_stats, n_small, n_pcs):
    rows = emb.frequent_rows(n_stats)
    X = np.asarray(emb.matrix[rows], dtype=np.float64)
    rank = frequency_rank(emb, rows)
    log_rank = np.log(rank)

    mu = X.mean(axis=0)
    centred = X - mu
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    share = s**2 / (s**2).sum()
    proj = centred @ vt[:max(n_pcs, 10)].T

    dim = X.shape[1]
    d_top = max(1, dim // 100)
    row = {"model": emb.name, "dim": dim, "n_words": len(X), "d_top": d_top}
    pc_rows = []
    for i in range(n_pcs):
        rho = spearmanr(proj[:, i], rank).statistic
        row[f"pc{i + 1}_rho"] = rho
        row[f"pc{i + 1}_share"] = share[i]
        pc_rows.append({"model": emb.name, "pc": i + 1, "share": share[i], "rho": rho, "abs_rho": abs(rho)})

    row["r2_top1"] = r2(proj[:, :1], log_rank)
    row["r2_top_d"] = r2(proj[:, :d_top], log_rank)
    row["r2_top10"] = r2(proj[:, :10], log_rank)
    row["r2_all"] = r2(centred, log_rank)
    row["top1_fraction_of_all"] = row["r2_top1"] / row["r2_all"] if row["r2_all"] > 0 else np.nan

    row["mean_rho"] = spearmanr(X @ unit(mu), rank).statistic
    row["norm_rho"] = spearmanr(np.linalg.norm(X, axis=1), rank).statistic

    small = X[: min(n_small, len(X))] if emb.counts is None else np.asarray(emb.frequent_matrix(n_small))
    mu_small = small.mean(axis=0)
    v1 = vt[0]
    row["n_small"] = len(small)
    row["cos_mean_small_pc1"] = abs(float(unit(mu_small) @ v1))
    row["cos_mean_large_pc1"] = abs(float(unit(mu) @ v1))
    row["cos_mean_small_large"] = float(unit(mu_small) @ unit(mu))

    # Binned curve for the figure: PC1 projection (z-scored, oriented so frequent words are positive).
    sign = -np.sign(row["pc1_rho"]) if row["pc1_rho"] != 0 else 1.0
    z = sign * (proj[:, 0] - proj[:, 0].mean()) / proj[:, 0].std()
    edges = np.unique(np.geomspace(1, len(X) + 1, 31).astype(int))
    which = np.digitize(rank, edges) - 1
    curve = [
        {"model": emb.name, "rank_mid": float(np.sqrt(edges[b] * edges[b + 1])), "pc1_z": float(z[which == b].mean())}
        for b in range(len(edges) - 1)
        if (which == b).any()
    ]
    return row, pc_rows, curve


def plot_curves(curves, out_dir):
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    for model, g in curves.groupby("model", sort=False):
        ax.plot(g["rank_mid"], g["pc1_z"], marker="o", ms=3, lw=1.2, label=model)
    ax.set_xscale("log")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("frequency rank (log scale, 1 = most frequent)")
    ax.set_ylabel("projection on top PC (z-score, mean per bin)")
    ax.set_title("Does the top principal component track word frequency?", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    return save(fig, out_dir, "frequency_pc1")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Correlate the top principal directions with word frequency.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--n-stats", type=int, default=50000, help="frequent-word sample, same as the main runs")
    p.add_argument("--n-small", type=int, default=10000, help="smaller sample for the mean-vector comparison")
    p.add_argument("--pcs", type=int, default=5, help="number of PCs to report one by one")
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--out", type=Path, default=Path("results/frequency"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    unknown = [m for m in args.models if m not in MODELS]
    if unknown:
        print(f"unknown models: {unknown}; known: {', '.join(MODELS)}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    rows, pc_rows, curves = [], [], []
    for name in args.models:
        emb = load_embedding(name, args.data_root, args.cache_dir)
        row, pcs, curve = analyse(emb, args.n_stats, args.n_small, args.pcs)
        rows.append(row)
        pc_rows.extend(pcs)
        curves.extend(curve)
        print(f"[done] {name}: |rho(PC1, freq)| = {abs(row['pc1_rho']):.3f}, "
              f"R2 top1 / all = {row['r2_top1']:.3f} / {row['r2_all']:.3f}")
        del emb

    summary = pd.DataFrame(rows)
    pcs = pd.DataFrame(pc_rows)
    curves = pd.DataFrame(curves)
    summary.to_csv(args.out / "frequency_direction.csv", index=False)
    pcs.to_csv(args.out / "frequency_by_pc.csv", index=False)
    curves.to_csv(args.out / "frequency_pc1_curve.csv", index=False)
    plot_curves(curves, args.out / "figures")

    cols = ["model", "pc1_share", "pc1_rho", "r2_top1", "r2_top_d", "r2_top10", "r2_all", "top1_fraction_of_all",
            "mean_rho", "norm_rho", "cos_mean_small_pc1", "cos_mean_large_pc1", "cos_mean_small_large"]
    text = summary[cols].to_string(index=False, float_format="%.3f")
    (args.out / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
