#!/usr/bin/env python3
"""Analysis of the Hindi results (8 models x 4 datasets, plus the WS-235 2 x 2 experiment).

Reads only result files; runs no model. Writes report/analysis/hindi_*.csv and
report/analysis/hindi_analysis_output.txt.

Inputs
  hn/analysis/e1e2/  results.csv, diff_vs_cosine.csv       (all measures, 4 preprocessings)
  hn/analysis/e3e5/  gap.csv, removal.csv, geometry.csv, norm_sweep.csv
  hn/comparison/ws235_2x2.csv
  hn/FastText/results/ws353_en_calibration/correlations.csv
  eng/results/models/results.csv                             (calibration target)
  report/analysis/length_rule.csv                            (English length rule, from final_analysis.py)

Note: the 50d, 100d and 200d Hindi models are PCA reductions of the 300d ones
(source = pretrained_pca_reduced), so there are only two independent Hindi models.

Run from the repository root:  python report/scripts/hindi_analysis.py
"""
import io
import itertools
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
HN = ROOT / "hn"
E12 = HN / "analysis" / "e1e2"
E35 = HN / "analysis" / "e3e5"
OUT = ROOT / "report" / "analysis"
DATASETS = ["hin_rg63", "hin_ws353", "hin_ws353_sim", "hin_ws353_rel"]
MODELS = [f"{f}_{d}d" for f in ("fasttext_hi", "w2v_hi") for d in (50, 100, 200, 300)]
pd.set_option("display.width", 200)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def exact_perm_spearman(x, y):
    """Two-sided exact permutation p-value for Spearman r (n <= 9)."""
    r0 = spearmanr(x, y).statistic
    y = np.asarray(y)
    hits = total = 0
    for perm in itertools.permutations(range(len(y))):
        r = spearmanr(x, y[list(perm)]).statistic
        hits += abs(r) >= abs(r0) - 1e-12
        total += 1
    return r0, hits / total


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gap = pd.read_csv(E35 / "gap.csv")
    rem = pd.read_csv(E35 / "removal.csv")
    geo = pd.read_csv(E35 / "geometry.csv")
    geo = geo[geo.preprocessing == "raw"].set_index("model")
    sweep = pd.read_csv(E35 / "norm_sweep.csv")
    res = pd.read_csv(E12 / "results.csv")
    diff = pd.read_csv(E12 / "diff_vs_cosine.csv")

    section("0. Provenance")
    print(geo[["dim", "source", "corpus", "algorithm", "norm_cv"]].to_string())
    print("\nThe 50d/100d/200d models are PCA reductions of the 300d model of the same family:"
          "\nonly 2 independent Hindi models. Cross-model statistics below are reported with that caveat.")

    section("1. Calibration: Hindi pipeline vs English pipeline, cc.en.300 on WordSim-353 (raw)")
    cal = pd.read_csv(HN / "FastText/results/ws353_en_calibration/correlations.csv", encoding="utf-8-sig")
    cal = cal[cal.preprocessing == "raw"].set_index("measure")
    eng = pd.read_csv(ROOT / "eng/results/models/results.csv")
    eng = eng[(eng.model == "fasttext_cc_en_300") & (eng.dataset == "ws353") & (eng.preprocessing == "raw")].set_index("measure")
    rows = []
    for m in ["cosine", "dot", "euclidean", "manhattan", "spearman_vec"]:
        rows.append({"measure": m, "hindi_pipeline_rho": cal.loc[m, "rho"], "hindi_n": int(cal.loc[m, "n_used"]),
                     "english_pipeline_rho": eng.loc[m, "rho"], "english_n": int(eng.loc[m, "n_used"])})
    c = pd.DataFrame(rows)
    c["abs_diff"] = (c.hindi_pipeline_rho - c.english_pipeline_rho).abs()
    print(c.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("(The two pipelines differ by 2 pairs: the English loader drops duplicate pairs.)")
    c.to_csv(OUT / "hindi_calibration.csv", index=False)

    section("2. Gap = rho(vector Spearman) - rho(cosine), raw vectors, Holm over 32 tests")
    g = gap[gap.preprocessing == "raw"].copy()
    g["holm_p"] = holm(g.gap_fixed_p)
    g["holm_verdict"] = np.where((g.holm_p < 0.05) & (g.gap_fixed > 0), "better",
                                 np.where((g.holm_p < 0.05) & (g.gap_fixed < 0), "worse", "tie"))
    cols = ["model", "dataset", "n_used", "cosine_rho", "comparator_rho", "gap_fixed", "gap_fixed_lo", "gap_fixed_hi",
            "gap_fixed_p", "gap_fixed_verdict", "holm_p", "holm_verdict"]
    print(g[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nUncorrected verdicts:", g.gap_fixed_verdict.value_counts().to_dict())
    print("Holm verdicts:      ", g.holm_verdict.value_counts().to_dict())
    g3 = g[g.model.str.endswith("300d")].copy()
    g3["holm_p_300d"] = holm(g3.gap_fixed_p)
    print("\nHolm over the 8 tests of the two original 300d models only:")
    print(g3[["model", "dataset", "gap_fixed", "gap_fixed_p", "holm_p_300d"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    g = g.merge(g3[["model", "dataset", "holm_p_300d"]], on=["model", "dataset"], how="left")
    cols.append("holm_p_300d")
    print("\nMean gap by family and dataset:")
    g["family"] = g.model.str.rsplit("_", n=1).str[0]
    print(g.pivot_table(index="family", columns="dataset", values="gap_fixed").round(3).to_string())
    g[cols].to_csv(OUT / "hindi_gap_holm.csv", index=False)

    section("3. Removal: top principal components vs random directions (gap after centring and removal)")
    r = rem.groupby(["model", "dataset", "method", "stage", "d"], as_index=False).gap.mean()
    out = []
    for (m, ds), s in r.groupby(["model", "dataset"]):
        s = s.set_index(["method", "stage", "d"]).gap
        row = {"model": m, "dataset": ds, "raw": s[("top", "raw", 0)], "centred": s[("top", "centred", 0)]}
        for d in (1, 2, 3, 5, 10):
            row[f"top{d}"] = s[("top", "removed", d)]
            row[f"rand{d}"] = s[("random", "removed", d)]
        out.append(row)
    rt = pd.DataFrame(out)
    rt["model"] = pd.Categorical(rt.model, MODELS)
    rt = rt.sort_values(["dataset", "model"])
    print(rt.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    rt.to_csv(OUT / "hindi_removal.csv", index=False)
    print("\nChange from the centred gap, mean over the 4 datasets (negative = gap shrinks):")
    for d in (1, 3, 10):
        rt[f"dtop{d}"] = rt[f"top{d}"] - rt.centred
        rt[f"drand{d}"] = rt[f"rand{d}"] - rt.centred
    print(rt.groupby("model", observed=True)[["dtop1", "drand1", "dtop3", "drand3", "dtop10", "drand10"]].mean()
          .round(3).to_string())
    ws = rt[rt.dataset == "hin_ws353"]
    print("\nHin-WS353 only: top-10 gap range "
          f"[{ws.top10.min():+.3f}, {ws.top10.max():+.3f}], random-10 gap range [{ws.rand10.min():+.3f}, {ws.rand10.max():+.3f}]")

    section("4. Cosine and vector Spearman gain from removing top components (Hin-WS353, mean over datasets)")
    t = rem[(rem.method == "top")].groupby(["model", "dataset", "stage", "d"], as_index=False)[["cosine_rho", "comparator_rho"]].mean()
    gains = []
    for (m, ds), s in t.groupby(["model", "dataset"]):
        raw = s[s.stage == "raw"].iloc[0]
        best_cos = s[s.stage == "removed"].cosine_rho.max()
        best_cmp = s[s.stage == "removed"].comparator_rho.max()
        gains.append({"model": m, "dataset": ds, "cosine_gain": best_cos - raw.cosine_rho,
                      "spearman_vec_gain": best_cmp - raw.comparator_rho})
    gains = pd.DataFrame(gains)
    print(gains.groupby("model")[["cosine_gain", "spearman_vec_gain"]].mean().reindex(MODELS).round(3).to_string())
    gains.to_csv(OUT / "hindi_removal_gains.csv", index=False)

    section("5. Geometry vs gap across the 8 Hindi models (Spearman r, exact permutation p)")
    print("Only 2 independent models, so these are descriptive. Within a family the PCA-reduced"
          "\nmodels share the dominant directions of the 300d model by construction.")
    metrics = ["pc1_share_x_d", "top10_share_x_d", "eff_rank_ratio", "mean_rand_cos", "norm_cv"]
    rows = []
    for ds in DATASETS:
        s = g[g.dataset == ds].set_index("model").reindex(MODELS)
        for met in metrics:
            rr, p = exact_perm_spearman(geo.loc[MODELS, met].to_numpy(), s.gap_fixed.to_numpy())
            within = []
            for fam in ("fasttext_hi", "w2v_hi"):
                ms = [m for m in MODELS if m.startswith(fam)]
                within.append(spearmanr(geo.loc[ms, met], s.loc[ms, "gap_fixed"]).statistic)
            rows.append({"dataset": ds, "metric": met, "r_8": rr, "perm_p_8": p,
                         "r_within_fasttext": within[0], "r_within_w2v": within[1]})
    gv = pd.DataFrame(rows)
    print(gv.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    gv.to_csv(OUT / "hindi_geometry_vs_gap.csv", index=False)
    print("\nGeometry (raw vectors):")
    print(geo.loc[MODELS, metrics].round(3).to_string())

    print("\nHeld-out check of the exploratory English number (coordinate concentration of the top PC).")
    print("300d models only: PCA reduction makes each top component a single coordinate, so the reduced")
    print("sizes have IPR x d close to d by construction. English reference: models with a SimLex gap")
    print("have IPR x d 11 to 129; the two without have 3.0 (word2vec) and 17.1 (cc.en.300).")
    expl = ["rogue_cc_top1", "coord_share_x_d", "pc1_ipr_x_d"]
    held = geo.loc[["fasttext_hi_300d", "w2v_hi_300d"], expl].copy()
    for ds in DATASETS:
        held[f"gap_{ds}"] = g[g.dataset == ds].set_index("model").loc[held.index, "gap_fixed"]
    print(held.round(3).to_string())
    print("\nPCA-reduced sizes, IPR x d vs d (artefact):")
    print(geo.loc[MODELS, ["dim", "pc1_ipr_x_d"]].round(1).to_string())

    section("6. Length rule: Euclidean / dot minus cosine (raw) vs spread of vector lengths")
    d = diff[(diff.preprocessing == "raw") & (diff.stat == "rho") & diff.measure.isin(["euclidean", "dot"])]
    lp = d.pivot_table(index=["model", "dataset"], columns="measure", values="diff").reset_index()
    lm = lp.groupby("model")[["euclidean", "dot"]].mean().reindex(MODELS)
    lm["norm_cv"] = geo.loc[MODELS, "norm_cv"]
    print(lm.round(3).to_string())
    for col in ("euclidean", "dot"):
        rr, p = exact_perm_spearman(lm.norm_cv.to_numpy(), lm[col].to_numpy())
        print(f"  8 Hindi models: norm_cv vs {col} - cosine: r = {rr:+.2f}, exact p = {p:.3f} (descriptive)")
    dv = d.copy()
    print("\nCells where dot / Euclidean is better or worse than cosine (raw, uncorrected):")
    print(dv.groupby(["measure", "verdict"]).size().unstack(fill_value=0).to_string())
    print("\nDot product vs cosine, raw, per cell:")
    dd = dv[dv.measure == "dot"][["model", "dataset", "diff", "lo", "hi", "verdict"]]
    print(dd.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    lm.to_csv(OUT / "hindi_length.csv")

    eng_len = ROOT / "report/analysis/length_rule.csv"
    if eng_len.exists():
        el = pd.read_csv(eng_len)
        el = el.groupby(["language", "model"])[["length_cv", "euclid_minus_cos", "dot_minus_cos"]].mean().reset_index()
        print("\nPooled with English (one model per family; Hindi 300d only), from length_rule.csv:")
        print(el.round(3).to_string(index=False))
        for col in ("euclid_minus_cos", "dot_minus_cos"):
            rr, p = exact_perm_spearman(el.length_cv.to_numpy(), el[col].to_numpy())
            print(f"  n = {len(el)}: length CV vs {col}: r = {rr:+.2f}, exact p = {p:.3f}")

    section("7. Norm sweep: score = cos * (|u||v|)^alpha; best alpha vs cosine (alpha = 0)")
    rows = []
    for (m, ds), s in sweep.groupby(["model", "dataset"]):
        base = s[s.alpha == 0].rho.iloc[0]
        best = s.loc[s.rho.idxmax()]
        dot = s[s.alpha == 1].rho.iloc[0]
        rows.append({"model": m, "dataset": ds, "cosine": base, "best_alpha": best.alpha, "best_rho": best.rho,
                     "gain": best.rho - base, "dot_alpha1": dot, "dot_minus_cos": dot - base})
    ns = pd.DataFrame(rows)
    ns["model"] = pd.Categorical(ns.model, MODELS)
    ns = ns.sort_values(["model", "dataset"])
    print(ns.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nMean gain by family:")
    ns["family"] = ns.model.astype(str).str.rsplit("_", n=1).str[0]
    print(ns.groupby("family")[["gain", "dot_minus_cos"]].mean().round(3).to_string())
    ns.drop(columns="family").to_csv(OUT / "hindi_norm_sweep.csv", index=False)

    section("8. Measure ranking and dimension (cosine rho, raw vectors)")
    rr = res[(res.measure == "cosine") & (res.preprocessing == "raw")]
    print(rr.pivot_table(index="model", columns="dataset", values="rho").reindex(MODELS).round(3).to_string())
    print("\nBest measure per model and dataset (any preprocessing):")
    best = res.loc[res.groupby(["model", "dataset"]).rho.idxmax(), ["model", "dataset", "preprocessing", "measure", "rho"]]
    print(best.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nPreprocessing effect on cosine (mean over models and datasets):")
    print(res[res.measure == "cosine"].groupby("preprocessing").rho.mean().round(3).to_string())
    print("\nfastText minus word2vec, cosine rho raw, same dimension:")
    piv = rr.pivot_table(index="model", columns="dataset", values="rho")
    for dmn in (50, 100, 200, 300):
        print(f"  {dmn}d: " + "  ".join(f"{ds} {piv.loc[f'fasttext_hi_{dmn}d', ds] - piv.loc[f'w2v_hi_{dmn}d', ds]:+.3f}"
                                         for ds in DATASETS))

    section("9. WS-235 2 x 2: vectors x ratings on the identical 235 pairs")
    x = pd.read_csv(HN / "comparison/ws235_2x2.csv")
    print(x.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    gg = x.set_index("cell").gap
    print(f"\nVector effect  (cc.hi.300 - cc.en.300, mean over ratings) = {(gg.C + gg.D) / 2 - (gg.A + gg.B) / 2:+.3f}")
    print(f"Rating effect  (Hindi - English ratings, mean over vectors) = {(gg.B + gg.D) / 2 - (gg.A + gg.C) / 2:+.3f}")
    print(f"Interaction                                                  = {(gg.D - gg.C) - (gg.B - gg.A):+.3f}")
    cc = x.set_index("cell").cosine_rho
    print(f"\nCosine rho: English vectors {cc.A:.3f} (Eng ratings) / {cc.B:.3f} (Hindi ratings); "
          f"Hindi vectors {cc.C:.3f} / {cc.D:.3f}")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    (OUT / "hindi_analysis_output.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
