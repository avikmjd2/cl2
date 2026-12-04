"""Figures for the final report, drawn from finished results (no experiment is rerun).

Writes PDFs to report/figures/final/. Run from the repository root after final_analysis.py:
    python report/scripts/make_figures.py

Colours: two categorical slots (blue, orange; validated for colour-blind separation). Both sit below
3:1 contrast on white, so every figure also separates series by marker shape or direct labels.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "eng" / "results"
HN = ROOT / "hn"
AN = ROOT / "report" / "analysis"
OUT = ROOT / "report" / "figures" / "final"

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
FULL, COL = 6.3, 3.03  # ACL text width and column width, inches

ORDER = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d", "glove840b_300d",
         "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
LABEL = {"glove6b_50d": "GloVe 6B 50d", "glove6b_100d": "GloVe 6B 100d", "glove6b_200d": "GloVe 6B 200d",
         "glove6b_300d": "GloVe 6B 300d", "glove840b_300d": "GloVe 840B", "fasttext_wiki_news_300d": "fastText wiki-news",
         "fasttext_wiki_news_sub_300d": "fastText wiki-news+sub", "fasttext_cc_en_300": "fastText cc.en.300",
         "word2vec_gnews_300d": "word2vec GoogleNews"}
TAG = {"glove6b_50d": "6B-50", "glove6b_100d": "6B-100", "glove6b_200d": "6B-200", "glove6b_300d": "6B-300",
       "glove840b_300d": "840B", "fasttext_wiki_news_300d": "wiki", "fasttext_wiki_news_sub_300d": "wiki+sub",
       "fasttext_cc_en_300": "cc.en", "word2vec_gnews_300d": "w2v-GN"}
DS = {"simlex999": "SimLex-999", "ws353": "WordSim-353", "rg65": "RG-65"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_gap():
    g = pd.read_csv(AN / "gap_holm.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.5), sharey=True, layout="constrained")
    y = np.arange(len(ORDER))[::-1]
    for ax, ds in zip(axes, ["simlex999", "ws353", "rg65"]):
        s = g[g.dataset == ds].set_index("model").reindex(ORDER)
        sig = (s.holm_verdict == "better").to_numpy()
        ax.axvline(0, color=INK2, lw=0.8)
        ax.hlines(y, s.gap_fixed_lo, s.gap_fixed_hi, color=BLUE, lw=1.4)
        ax.scatter(s.gap_fixed[sig], y[sig], s=22, color=BLUE, zorder=3, label="better than cosine (Holm)")
        ax.scatter(s.gap_fixed[~sig], y[~sig], s=22, facecolor="white", edgecolor=BLUE, lw=1.2, zorder=3, label="tie")
        ax.set_title(f"{DS[ds]} (n = {int(s.n_used.iloc[0])})")
        grid(ax)
    fig.supxlabel(r"gap = $\rho$(vector Spearman) $-$ $\rho$(cosine), raw vectors, with paired 95% interval", fontsize=8)
    axes[0].set_yticks(y, [LABEL[m] for m in ORDER])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "gap")


def fig_removal():
    r = pd.read_csv(ENG / "e3e5_models" / "removal.csv")
    steps = [("raw", 0), ("centred", 0), ("removed", 1), ("removed", 2), ("removed", 3), ("removed", 5), ("removed", 10)]
    xt = ["raw", "centred", "1", "2", "3", "5", "10"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=False, layout="constrained")
    for ax, ds in zip(axes, ["simlex999", "ws353"]):
        for model in ORDER:
            s = r[(r.dataset == ds) & (r.model == model)]
            for method, color, marker in (("random", ORANGE, "o"), ("top", BLUE, "D")):
                vals = []
                for stage, d in steps:
                    m = "top" if stage in ("raw", "centred") else method
                    vals.append(s[(s.method == m) & (s.stage == stage) & (s.d == d)].gap.mean())
                ax.plot(range(len(steps)), vals, color=color, lw=1.0, alpha=0.85, marker=marker, ms=2.5)
            if model == "glove840b_300d":
                ax.annotate(TAG[model], (0, s[(s.method == "top") & (s.stage == "raw")].gap.iloc[0]),
                            textcoords="offset points", xytext=(-4, 0), ha="right", va="center", fontsize=6.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(1.5, color=GRID, lw=0.8, ls=":")
        ax.set_xticks(range(len(steps)), xt)
        ax.set_title(DS[ds])
        grid(ax, "y")
    axes[0].set_ylabel(r"gap ($\rho$ difference)")
    fig.supxlabel("raw vectors, then centred, then number of directions removed after centring", fontsize=8)
    handles = [plt.Line2D([], [], color=BLUE, marker="D", ms=3, lw=1, label="top principal components removed"),
               plt.Line2D([], [], color=ORANGE, marker="o", ms=3, lw=1, label="random directions removed (mean of 5 seeds)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "removal")


def fig_length():
    t = pd.read_csv(AN / "length_rule.csv")
    m = t.groupby(["language", "model"])[["length_cv", "euclid_minus_cos", "dot_minus_cos"]].mean().reset_index()
    short = {"fastText wiki-news": "wiki", "GloVe 6B 300d": "6B-300", "GloVe 840B": "840B", "word2vec GoogleNews": "w2v-GN",
             "fastText wiki-news+sub": "wiki+sub", "fastText cc.en.300": "cc.en", "word2vec (HF, Hindi)": "w2v-hi",
             "fastText cc.hi.300": "cc.hi"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), sharex=True, layout="constrained")
    for ax, col, title in ((axes[0], "euclid_minus_cos", "Euclidean minus cosine"), (axes[1], "dot_minus_cos", "dot product minus cosine")):
        for lang, color, marker, name in (("en", BLUE, "o", "English"), ("hi", ORANGE, "s", "Hindi")):
            s = m[m.language == lang]
            ax.scatter(s.length_cv, s[col], s=26, color=color, marker=marker, label=name, zorder=3)
            for row in s.itertuples():
                if row.length_cv < 0.2:
                    continue  # the three low-spread models sit on top of each other; labelled once below
                off = (4, 3)
                if row.model == "word2vec (HF, Hindi)":  # keep w2v-hi and w2v-GN apart
                    off = (6, -3) if col == "dot_minus_cos" else (5, -9)
                elif row.model == "word2vec GoogleNews" and col == "dot_minus_cos":
                    off = (2, -10)
                ax.annotate(short[row.model], (row.length_cv, getattr(row, col)), textcoords="offset points",
                            xytext=off, fontsize=6.5, color=INK2)
        low = m[m.length_cv < 0.2]
        if col == "dot_minus_cos":
            ax.annotate("6B-300, 840B, wiki", (low.length_cv.max(), low[col].max()), textcoords="offset points",
                        xytext=(5, 2), fontsize=6.5, color=INK2)
        else:
            ax.annotate("6B-300, 840B, wiki", (low.length_cv.max(), low[col].min()), textcoords="offset points",
                        xytext=(5, -9), fontsize=6.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title + r" ($\rho$, raw vectors)")
        ax.set_xlabel("spread of vector lengths (coefficient of variation)")
        grid(ax, "both")
    axes[0].set_ylabel(r"$\rho$ difference (mean over datasets)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "length")


def fig_geometry():
    g = pd.read_csv(AN / "gap_holm.csv")
    geo = pd.read_csv(AN / "geometry_english.csv").set_index("model")
    perm = pd.read_csv(AN / "geometry_vs_gap_perm.csv")
    s = g[g.dataset == "simlex999"].set_index("model").reindex(ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True, layout="constrained")
    panels = (("pc1_share_x_d", "top-PC variance share $\\times$ d (fixed in advance)"),
              ("pc1_ipr_x_d", "top-PC concentration on coordinates (exploratory)"))
    for ax, (metric, xlabel) in zip(axes, panels):
        x = geo.loc[ORDER, metric]
        glove6b = [m.startswith("glove6b") for m in ORDER]
        for mask, color, marker, name in ((np.array(glove6b), BLUE, "o", "GloVe 6B (4 sizes)"), (~np.array(glove6b), ORANGE, "s", "other models")):
            ax.errorbar(x[mask], s.gap_fixed[mask], yerr=[s.gap_fixed[mask] - s.gap_fixed_lo[mask], s.gap_fixed_hi[mask] - s.gap_fixed[mask]],
                        fmt=marker, color=color, ms=4, elinewidth=0.8, capsize=0, label=name)
        for model in ORDER:
            up = model == "glove6b_200d"  # 6B-200 and 6B-300 sit close together
            ax.annotate(TAG[model], (x[model], s.gap_fixed[model]), textcoords="offset points",
                        xytext=(-3, 6) if up else (4, 2), ha="right" if up else "left", fontsize=6.5, color=INK2)
        p9 = perm[(perm.dataset == "simlex999") & (perm.metric == metric) & (perm.set == "9 models")].iloc[0]
        p6 = perm[(perm.dataset == "simlex999") & (perm.metric == metric) & (perm.set == "6 families")].iloc[0]
        ax.set_title(f"9 models: r = {p9.r:+.2f} (p = {p9.perm_p:.2f})\none per family: r = {p6.r:+.2f} (p = {p6.perm_p:.2f})", fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.axhline(0, color=INK2, lw=0.8)
        grid(ax, "both")
    axes[0].set_ylabel("SimLex-999 gap")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "geometry")


def fig_frequency():
    c = pd.read_csv(ENG / "frequency" / "frequency_pc1_curve.csv")
    fig, ax = plt.subplots(figsize=(COL, 2.3), layout="constrained")
    for model in ORDER:
        s = c[c.model == model]
        is6b = model.startswith("glove6b")
        ax.plot(s.rank_mid, s.pc1_z, color=BLUE if is6b else ORANGE, marker="o" if is6b else "s", ms=2, lw=1.0, alpha=0.9)
    ax.set_xscale("log")
    ax.set_ylim(-3.5, 4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("frequency rank (1 = most frequent)")
    ax.set_ylabel("projection on top PC (z)")
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ms=3, lw=1, label="GloVe 6B (4 sizes)"),
               plt.Line2D([], [], color=ORANGE, marker="s", ms=3, lw=1, label="other 5 models")]
    fig.legend(handles=handles, frameon=False, loc="outside upper center", ncol=2)
    grid(ax, "y")
    save(fig, "frequency")


def main():
    fig_gap()
    fig_removal()
    fig_length()
    fig_geometry()
    fig_frequency()
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
