"""Analysis for the final report. Reads finished results only; runs no experiment.

Inputs
  eng/results/models/       all measures, 6 English models x 5 datasets (+ bootstrap samples)
  eng/results/e3e5_models/  gap, geometry, removal, norm sweep, 9 English models x 5 datasets
  eng/results/frequency/    top PCs vs word frequency
  eng/results/e3e5/, e3e5_10k/  GloVe 6B with the frequent-word sample N = 50K and 10K
  hn/{FastText,Word2Vec}/results[/hin_ws353]/  Hindi, Hin-RG63 and Hin-WS353
  hn/comparison/[hin_ws353/]model_difference.csv

Outputs (report/analysis/)
  analysis_output.txt  everything printed below (quoted in the report appendix)
  *.csv                the tables behind the report

Run from the repository root:
    python report/scripts/final_analysis.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "eng" / "results"
HN = ROOT / "hn"
OUT = ROOT / "report" / "analysis"

SHORT = {
    "glove6b_50d": "GloVe 6B 50d", "glove6b_100d": "GloVe 6B 100d", "glove6b_200d": "GloVe 6B 200d",
    "glove6b_300d": "GloVe 6B 300d", "glove840b_300d": "GloVe 840B", "fasttext_wiki_news_300d": "fastText wiki-news",
    "fasttext_wiki_news_sub_300d": "fastText wiki-news+sub", "fasttext_cc_en_300": "fastText cc.en.300",
    "word2vec_gnews_300d": "word2vec GoogleNews",
}
ORDER = list(SHORT)
DATASETS = ["simlex999", "ws353", "ws353_sim", "ws353_rel", "rg65"]
DS_SHORT = {"simlex999": "SimLex", "ws353": "WS-353", "ws353_sim": "WS-sim", "ws353_rel": "WS-rel", "rg65": "RG-65"}
# Measures that are not cosine in disguise (cosine distance and angular rank pairs exactly as cosine).
DISTINCT = ["cosine", "dot", "pearson", "euclidean", "manhattan", "chebyshev", "spearman_vec", "kendall_vec", "canberra", "braycurtis"]

lines = []


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text)
    lines.append(text)


def section(title):
    say("")
    say("=" * 100)
    say(title)
    say("=" * 100)


def show(df, **kw):
    say(df.to_string(**kw))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def perm_spearman(x, y):
    """Spearman r and its exact two-sided permutation p-value (all n! orderings; fine for n <= 9)."""
    rx, ry = rankdata(x), rankdata(y)
    r = spearmanr(x, y).statistic
    perms = np.array(list(itertools.permutations(ry)), dtype=float)
    rxc = rx - rx.mean()
    pc = perms - perms.mean(axis=1, keepdims=True)
    null = (pc @ rxc) / (np.linalg.norm(pc, axis=1) * np.linalg.norm(rxc))
    p = float(np.mean(np.abs(null) >= abs(r) - 1e-12))
    return r, p


# ------------------------------------------------------------------------------------------------
def measure_ranking():
    section("A. Which measures agree best with humans? Mean rank over the 30 model x dataset cells "
            "(6 English models x 5 datasets; 1 = best of the 10 distinct measures), Friedman test")
    res = pd.read_csv(ENG / "models" / "results.csv")
    rows = []
    for pre in ["raw", "abtt"]:
        sub = res[(res.preprocessing == pre) & res.measure.isin(DISTINCT)]
        table = sub.pivot_table(index=["model", "dataset"], columns="measure", values="rho")[DISTINCT]
        ranks = table.rank(axis=1, ascending=False)
        stat, p = friedmanchisquare(*[table[m].to_numpy() for m in DISTINCT])
        summary = pd.DataFrame({"mean_rank": ranks.mean(), "mean_rho": table.mean(), "best_in_n_cells": (ranks == 1).sum()})
        summary = summary.sort_values("mean_rank")
        say(f"\n-- {pre}: Friedman chi2 = {stat:.1f}, p = {p:.2g}, {len(table)} cells")
        show(summary.round(3))
        summary.insert(0, "preprocessing", pre)
        rows.append(summary.reset_index())
    pd.concat(rows).to_csv(OUT / "measure_ranking.csv", index=False)

    say("\n-- Verdicts against cosine over the same 30 cells (rho; paired bootstrap, 95%): better / tie / worse")
    d = pd.read_csv(ENG / "models" / "diff_vs_cosine.csv")
    d = d[(d.stat == "rho") & d.measure.isin(DISTINCT)]
    v = pd.crosstab([d.measure], [d.preprocessing, d.verdict]).reindex(DISTINCT[1:])
    v = v.reindex(columns=pd.MultiIndex.from_product([["raw", "l2", "center", "abtt"], ["better", "tie", "worse"]]), fill_value=0)
    show(v)
    v.to_csv(OUT / "verdicts_vs_cosine.csv")

    say("\n-- Does Kendall tau_b give the same verdicts as rho? (vector Spearman vs cosine, all preprocessings)")
    d2 = pd.read_csv(ENG / "models" / "diff_vs_cosine.csv")
    d2 = d2[d2.measure == "spearman_vec"].pivot_table(index=["model", "dataset", "preprocessing"], columns="stat", values="verdict", aggfunc="first")
    agree = (d2["rho"] == d2["tau_b"]).mean()
    say(f"   same verdict in {agree:.1%} of {len(d2)} cells")
    show(pd.crosstab(d2["rho"], d2["tau_b"], rownames=["rho verdict"], colnames=["tau_b verdict"]))


# ------------------------------------------------------------------------------------------------
def gap_table():
    section("B. The gap: rho(vector Spearman) - rho(cosine), raw vectors, 9 models x 5 datasets. "
            "Holm correction over all 45 tests")
    g = pd.read_csv(ENG / "e3e5_models" / "gap.csv")
    g = g[g.preprocessing == "raw"].copy()
    g["p_holm"] = holm(g["gap_fixed_p"].to_numpy())
    g["holm_verdict"] = np.where(g.p_holm < 0.05, np.where(g.gap_fixed > 0, "better", "worse"), "tie")
    g["model_s"] = g.model.map(SHORT)
    g["cell"] = g.apply(lambda r: f"{r.gap_fixed:+.3f} [{r.gap_fixed_lo:+.3f},{r.gap_fixed_hi:+.3f}]", axis=1)
    table = g.pivot(index="model", columns="dataset", values="cell").reindex(index=ORDER, columns=DATASETS)
    table.index = [SHORT[m] for m in table.index]
    show(table)
    say("\n-- uncorrected verdict / Holm verdict counts")
    show(pd.crosstab(g.gap_fixed_verdict, g.holm_verdict, rownames=["uncorrected"], colnames=["Holm"]))
    say("\n-- cells that are 'better' after Holm:")
    better = g[g.holm_verdict == "better"]
    show(better.groupby("model_s").dataset.apply(lambda s: ", ".join(DS_SHORT[x] for x in s)).to_frame("datasets"))
    say("\n-- split-half gap (best measure picked on half the pairs, scored on the other half; 100 splits) vs fixed gap")
    say(f"   Spearman r between fixed and split-half gaps over 45 cells: {spearmanr(g.gap_fixed, g.gap_split).statistic:.3f}; "
        f"mean |difference| {np.mean(np.abs(g.gap_fixed - g.gap_split)):.3f}")
    say("   split-half winners: " + ", ".join(f"{k} {v}" for k, v in g.split_winner.value_counts().items()))
    g.to_csv(OUT / "gap_holm.csv", index=False)

    say("\n-- sizes: mean gap per model over SimLex and WS-353 (the two independent large datasets)")
    big = g[g.dataset.isin(["simlex999", "ws353"])].groupby("model").gap_fixed.mean().reindex(ORDER)
    big.index = [SHORT[m] for m in big.index]
    show(big.round(3).to_frame("mean gap"))
    return g


# ------------------------------------------------------------------------------------------------
def removal_analysis():
    section("C. Removal experiment: share of the raw gap closed (1 - gap_after / gap_raw), models with a gap")
    r = pd.read_csv(ENG / "e3e5_models" / "removal.csv")
    rows = []
    for (model, ds), s in r.groupby(["model", "dataset"]):
        raw = s[(s.method == "top") & (s.stage == "raw")].gap.iloc[0]
        cen = s[(s.method == "top") & (s.stage == "centred")].gap.iloc[0]
        row = {"model": model, "dataset": ds, "gap_raw": raw, "gap_centred": cen}
        for d in (1, 3, 10):
            row[f"top_d{d}"] = s[(s.method == "top") & (s.stage == "removed") & (s.d == d)].gap.iloc[0]
            rnd = s[(s.method == "random") & (s.stage == "removed") & (s.d == d)]
            row[f"rand_d{d}"] = rnd.gap.mean()
            row[f"rand_d{d}_max"] = rnd.gap.max()
            row[f"unc_d{d}"] = s[(s.method == "top_uncentered") & (s.stage == "removed") & (s.d == d)].gap.iloc[0]
        cos = s[s.method == "top"].set_index(["stage", "d"]).cosine_rho
        row["cos_raw"], row["cos_top10"] = cos[("raw", 0)], cos[("removed", 10)]
        sp = s[s.method == "top"].set_index(["stage", "d"]).comparator_rho
        row["spv_raw"], row["spv_top10"] = sp[("raw", 0)], sp[("removed", 10)]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "removal_summary.csv", index=False)
    gap_models = ["glove6b_100d", "glove6b_200d", "glove6b_300d", "glove840b_300d", "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d"]
    for ds in ["simlex999", "ws353"]:
        s = t[(t.dataset == ds) & t.model.isin(gap_models)].set_index("model").reindex(gap_models)
        # Both removals start from the centred vectors, so their effect is measured against the centred gap.
        out = pd.DataFrame({
            "gap raw": s.gap_raw, "gap centred": s.gap_centred,
            "top d=1": s.top_d1, "top d=3": s.top_d3, "top d=10": s.top_d10,
            "random d=10 (mean)": s.rand_d10, "random d=10 (max)": s.rand_d10_max,
            "top d=10: change from centred": s.top_d10 - s.gap_centred,
            "random d=10: change from centred": s.rand_d10 - s.gap_centred,
        })
        out.index = [SHORT[m] for m in out.index]
        say(f"\n-- {DS_SHORT[ds]}")
        show(out.round(3))
    say("\n-- why the gap closes: change from raw to top-10 removed (all 9 models, mean over the 5 datasets)")
    m = t.groupby("model")[["cos_raw", "cos_top10", "spv_raw", "spv_top10"]].mean().reindex(ORDER)
    m["cosine gain"] = m.cos_top10 - m.cos_raw
    m["vector Spearman gain"] = m.spv_top10 - m.spv_raw
    m.index = [SHORT[i] for i in m.index]
    show(m.round(3))
    say("\n-- top-PC removal without centring vs with centring (d = 3), max |difference| in gap over all 45 cells: "
        f"{np.max(np.abs(t.unc_d3 - t.top_d3)):.3f}; at d = 1: {np.max(np.abs(t.unc_d1 - t.top_d1)):.3f}")
    say("-- centring alone, share of the raw gap closed (cells with raw gap > 0.02):")
    c = t[t.gap_raw > 0.02].copy()
    c["closed_by_centring"] = 1 - c.gap_centred / c.gap_raw
    say(f"   median {c.closed_by_centring.median():.2f}, range {c.closed_by_centring.min():.2f} to {c.closed_by_centring.max():.2f} over {len(c)} cells")
    return t


# ------------------------------------------------------------------------------------------------
def geometry_vs_gap(g):
    section("D. Does geometry predict the gap across models? Spearman r with exact permutation p "
            "(9 models; and 6 models = one per family, GloVe 6B 300d only)")
    geo = pd.read_csv(ENG / "e3e5_models" / "geometry.csv")
    geo = geo[geo.preprocessing == "raw"].set_index("model")
    metrics = ["pc1_share_x_d", "top10_share_x_d", "eff_rank_ratio", "mean_rand_cos", "norm_cv",
               "rogue_cc_top1", "coord_share_x_d", "pc1_ipr_x_d"]
    say("\n-- geometry of raw vectors (N = 50,000 frequent words)")
    show(geo.reindex(ORDER)[metrics].rename(index=SHORT).round(3))
    geo.reindex(ORDER)[metrics].to_csv(OUT / "geometry_english.csv")
    rows = []
    family = ["glove6b_300d", "glove840b_300d", "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
    for ds in ["simlex999", "ws353", "ws353_sim", "ws353_rel", "rg65"]:
        gap = g[g.dataset == ds].set_index("model").gap_fixed
        for metric in metrics:
            for label, models in (("9 models", ORDER), ("6 families", family)):
                r, p = perm_spearman(geo.loc[models, metric].to_numpy(), gap.loc[models].to_numpy())
                rows.append({"dataset": ds, "metric": metric, "set": label, "r": r, "perm_p": p})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "geometry_vs_gap_perm.csv", index=False)
    for label in ("9 models", "6 families"):
        say(f"\n-- {label}: r (permutation p)")
        tab = c[c.set == label].assign(cell=lambda x: x.apply(lambda r: f"{r.r:+.2f} ({r.perm_p:.3f})", axis=1))
        show(tab.pivot(index="metric", columns="dataset", values="cell").reindex(index=metrics, columns=DATASETS))
    say("\nNote: pc1_share_x_d was fixed in advance as the main geometry number. rogue_cc_top1, coord_share_x_d and "
        "pc1_ipr_x_d were added after seeing the RG-65 result, and 8 metrics x 5 datasets were tested, so any "
        "single small p here is exploratory.")


# ------------------------------------------------------------------------------------------------
def length_rule():
    section("E. Vector length: does the spread of vector lengths predict how much dot product and Euclidean lose to cosine?")
    res = pd.read_csv(ENG / "models" / "results.csv")
    geo = pd.read_csv(ENG / "e3e5_models" / "geometry.csv")
    cv = geo[geo.preprocessing == "raw"].set_index("model").norm_cv
    raw = res[res.preprocessing == "raw"].pivot_table(index=["model", "dataset"], columns="measure", values="rho")
    rows = []
    for (model, ds), r in raw.iterrows():
        rows.append({"language": "en", "model": SHORT[model], "dataset": DS_SHORT[ds], "length_cv": cv[model],
                     "cosine": r["cosine"], "dot_minus_cos": r["dot"] - r["cosine"], "euclid_minus_cos": r["euclidean"] - r["cosine"]})
    for folder, name in (("FastText", "fastText cc.hi.300"), ("Word2Vec", "word2vec (HF, Hindi)")):
        gcv = pd.read_csv(HN / folder / "results" / "geometry.csv", encoding="utf-8-sig")
        hcv = gcv[gcv.preprocessing == "raw"].norm_cv.iloc[0]
        for sub, ds in (("", "Hin-RG63"), ("hin_ws353/", "Hin-WS353")):
            c = pd.read_csv(HN / folder / "results" / f"{sub}correlations.csv", encoding="utf-8-sig")
            c = c[c.preprocessing == "raw"].set_index("measure").rho
            rows.append({"language": "hi", "model": name, "dataset": ds, "length_cv": hcv, "cosine": c["cosine"],
                         "dot_minus_cos": c["dot"] - c["cosine"], "euclid_minus_cos": c["euclidean"] - c["cosine"]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "length_rule.csv", index=False)
    per_model = t.groupby(["language", "model"])[["length_cv", "dot_minus_cos", "euclid_minus_cos"]].mean().sort_values("length_cv")
    say("\n-- per model, averaged over its datasets")
    show(per_model.round(3))
    for col in ("dot_minus_cos", "euclid_minus_cos"):
        r, p = perm_spearman(per_model.length_cv.to_numpy(), per_model[col].to_numpy())
        say(f"   length CV vs {col}: Spearman r = {r:+.2f}, exact permutation p = {p:.4f} ({len(per_model)} models, English + Hindi)")
    say("\n-- after L2 normalisation, Euclidean and dot give exactly the cosine ranking (see equivalence check), "
        "so the whole penalty is a length effect.")


# ------------------------------------------------------------------------------------------------
def model_comparisons():
    section("F. Model comparisons with paired bootstrap (same resampled pairs for every model), cosine rho on raw vectors")
    pairs = [
        ("fasttext_cc_en_300", "word2vec_gnews_300d", "subword fastText vs word-level word2vec (English; H4)"),
        ("fasttext_wiki_news_sub_300d", "fasttext_wiki_news_300d", "same model with vs without subwords (English)"),
        ("fasttext_cc_en_300", "glove6b_300d", "fastText cc.en.300 vs GloVe 6B 300d"),
        ("glove840b_300d", "glove6b_300d", "same algorithm, 840B vs 6B tokens"),
    ]
    rows = []
    for ds in DATASETS:
        f = next((ENG / "models" / "boot").glob(f"{ds}__*.npz"))
        data = np.load(f)
        ids = list(data["cell_ids"])
        rho_i = list(data["stats"]).index("rho")
        res = pd.read_csv(ENG / "models" / "results.csv")
        for a, b, label in pairs:
            ba = data["boot"][ids.index(f"{a}|raw|cosine"), rho_i]
            bb = data["boot"][ids.index(f"{b}|raw|cosine"), rho_i]
            pa = res[(res.model == a) & (res.dataset == ds) & (res.preprocessing == "raw") & (res.measure == "cosine")].rho.iloc[0]
            pb = res[(res.model == b) & (res.dataset == ds) & (res.preprocessing == "raw") & (res.measure == "cosine")].rho.iloc[0]
            diff = ba - bb
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"comparison": label, "dataset": DS_SHORT[ds], "rho_a": pa, "rho_b": pb, "diff": pa - pb, "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "model_comparisons.csv", index=False)
    for label, s in t.groupby("comparison", sort=False):
        say(f"\n-- {label}  (a - b; percentile interval)")
        show(s.drop(columns="comparison").round(3), index=False)
    say("\n-- Hindi: fastText cc.hi.300 minus word2vec (HF), cosine rho, raw (from hn/comparison/*/model_difference.csv; sign flipped to a - b)")
    for sub, name in (("", "Hin-RG63"), ("hin_ws353/", "Hin-WS353")):
        md = pd.read_csv(HN / "comparison" / f"{sub}model_difference.csv", encoding="utf-8-sig")
        r = md[(md.preprocessing == "raw") & (md.measure == "cosine")].iloc[0]
        say(f"   {name}: {-r.diff_b_minus_a:+.3f} [{-r.diff_hi:+.3f}, {-r.diff_lo:+.3f}]  (n = {r.n_common})")


# ------------------------------------------------------------------------------------------------
def frequency():
    section("G. Is the dominant direction a frequency direction? (50K most frequent words)")
    f = pd.read_csv(ENG / "frequency" / "frequency_direction.csv").set_index("model").reindex(ORDER)
    p = pd.read_csv(ENG / "frequency" / "frequency_by_pc.csv").pivot(index="model", columns="pc", values="abs_rho").reindex(ORDER)
    out = pd.DataFrame({
        "|rho| PC1-freq": f.pc1_rho.abs(), "max |rho| PC2-5": p[[2, 3, 4, 5]].max(axis=1),
        "R2 top1": f.r2_top1, "R2 top d": f.r2_top_d, "R2 top10": f.r2_top10, "R2 all": f.r2_all,
        "cos(mean10K, PC1 50K)": f.cos_mean_small_pc1, "cos(mean50K, PC1 50K)": f.cos_mean_large_pc1,
    })
    out.index = [SHORT[m] for m in out.index]
    show(out.round(3))
    out.to_csv(OUT / "frequency.csv")


def sample_size():
    section("H. Same experiment, frequent-word sample N = 10K vs 50K (GloVe 6B)")
    rows = []
    for n, folder in (("10K", "e3e5_10k"), ("50K", "e3e5")):
        geo = pd.read_csv(ENG / folder / "geometry.csv")
        geo = geo[geo.preprocessing == "raw"].set_index("model")
        dec = pd.read_csv(ENG / folder / "gap_decomposition.csv")
        for r in dec.itertuples():
            rows.append({"N": n, "model": SHORT[r.model], "dataset": DS_SHORT[r.dataset], "mean_rand_cos": geo.loc[r.model, "mean_rand_cos"],
                         "gap_raw": r.gap_raw, "gap_centred": r.gap_centred, "gap_centred_topd": r.gap_top_removed})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sample_size.csv", index=False)
    show(t[t.model == "GloVe 6B 300d"].round(3), index=False)
    say("\n-- mean over all 4 GloVe sizes x 4 datasets")
    show(t.groupby("N")[["mean_rand_cos", "gap_raw", "gap_centred", "gap_centred_topd"]].mean().round(3))


def hindi():
    section("I. Hindi: gap and removal (two models x two datasets)")
    rows = []
    for folder, name in (("FastText", "fastText cc.hi.300"), ("Word2Vec", "word2vec (HF)")):
        for sub, ds in (("", "Hin-RG63"), ("hin_ws353/", "Hin-WS353")):
            c = pd.read_csv(HN / folder / "results" / f"{sub}correlations.csv", encoding="utf-8-sig")
            c = c[c.preprocessing == "raw"].set_index("measure")
            r = pd.read_csv(HN / folder / "results" / f"{sub}removal.csv", encoding="utf-8-sig")
            pick = lambda m, st, d: r[(r.method == m) & (r.stage == st) & (r.d == d)].gap.mean()
            rows.append({"model": name, "dataset": ds, "n": int(c.loc["cosine", "n_used"]), "cosine": c.loc["cosine", "rho"],
                         "gap": c.loc["spearman_vec", "diff_vs_cosine"], "gap_lo": c.loc["spearman_vec", "diff_lo"],
                         "gap_hi": c.loc["spearman_vec", "diff_hi"], "verdict": c.loc["spearman_vec", "verdict"],
                         "centred": pick("top", "centred", 0), "top_d1": pick("top", "removed", 1), "top_d3": pick("top", "removed", 3),
                         "random_d1": pick("random", "removed", 1), "random_d3": pick("random", "removed", 3)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "hindi_summary.csv", index=False)
    show(t.round(3), index=False)
    say("\n-- English counterpart with the same training recipe (fastText cc.en.300), raw gap:")
    g = pd.read_csv(OUT / "gap_holm.csv")
    s = g[g.model == "fasttext_cc_en_300"].set_index("dataset")
    for ds in ("rg65", "ws353"):
        say(f"   {DS_SHORT[ds]}: {s.loc[ds, 'gap_fixed']:+.3f} [{s.loc[ds, 'gap_fixed_lo']:+.3f}, {s.loc[ds, 'gap_fixed_hi']:+.3f}] cosine {s.loc[ds, 'cosine_rho']:.3f}")
    say("   Hin-WS353 keeps 235 of the 353 WS-353 pairs and was rated again in Hindi; the matched comparison on the same 235 pairs (the WS-235 2x2) is in hindi_analysis_output.txt, section 9.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    measure_ranking()
    g = gap_table()
    removal_analysis()
    geometry_vs_gap(g)
    length_rule()
    model_comparisons()
    frequency()
    sample_size()
    hindi()
    (OUT / "analysis_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
