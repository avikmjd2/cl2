#!/usr/bin/env python3
"""Compare Hindi models (default: fastText cc.hi.300 vs word2vec AbhishekBiswas12/word2vec-hindi)
from their results folders.

Run hn/FastText/main.py and hn/Word2Vec/main.py first (with the same --dataset). Both use
hn/hindi_pipeline.py, so every number is computed the same way.

  python compare_models.py                       # Hin-RG63
  python compare_models.py --dataset hin_ws353   # Hindi WordSim-353

Outputs (default hn/comparison/ for Hin-RG63, hn/comparison/<dataset>/ otherwise):
  correlations_side_by_side.csv   rho [CI] and the gap to cosine for each model
  model_difference.csv            paired bootstrap: rho(model B) - rho(model A) on the pairs both cover
  geometry_side_by_side.csv       geometry of each space (no dataset involved)
  removal_side_by_side.csv        E3 removal curve: cosine rho and gap for each model
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HN_DIR.parent / "eng"))

from e3e5 import GeometryConfig  # noqa: E402
from measures import MEASURES  # noqa: E402
from metrics import RankCorrelation, Resampler, paired_difference, stable_seed  # noqa: E402

GEOMETRY_COLS = ["pc1_share_x_d", "top10_share_x_d", "eff_rank_ratio", "mean_rand_cos",
                 "pc1_share_uncentered", "mean_norm", "norm_cv", "n_words"]


def load(results_dir):
    d = Path(results_dir)
    if not (d / "config.json").exists():
        sys.exit(f"No results in {d}. Run that model's main.py first.")
    out = {"dir": d, "config": json.loads((d / "config.json").read_text(encoding="utf-8"))}
    for name in ("correlations", "geometry", "removal", "removal_geometry", "pair_scores",
                 "pair_scores_by_preprocessing"):
        p = d / f"{name}.csv"
        out[name] = pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None
    out["label"] = out["config"]["model"]
    return out


def side_by_side(frames, keys, value_cols):
    merged = None
    for label, df in frames:
        part = df[keys + value_cols].rename(columns={c: f"{c}__{label}" for c in value_cols})
        # left join keeps model A's row order (raw, l2, center, abtt / the removal curve order)
        merged = part if merged is None else merged.merge(part, on=keys, how="left")
    return merged


def pair_frame(res):
    """Per-pair scores by preprocessing; falls back to raw-only pair_scores.csv from older runs."""
    if res["pair_scores_by_preprocessing"] is not None:
        return res["pair_scores_by_preprocessing"]
    if res["pair_scores"] is not None:
        print(f"Note: {res['dir']} has no pair_scores_by_preprocessing.csv (older run); "
              "model differences only for raw vectors. Rerun that model to get all preprocessings.")
        return res["pair_scores"].assign(preprocessing="raw")
    return None


def model_difference(a, b, cfg, dataset_name="hin_rg63"):
    """Paired bootstrap of rho(b) - rho(a), same resamples of the pairs both models cover."""
    pa, pb = pair_frame(a), pair_frame(b)
    if pa is None or pb is None:
        return None, 0
    keys = ["preprocessing", "word1", "word2"]
    measures = [m for m in MEASURES if m in pa.columns and m in pb.columns]
    m = pa.merge(pb, on=keys, suffixes=("__a", "__b"))
    preps = list(dict.fromkeys(m["preprocessing"]))
    raw = m[m["preprocessing"] == preps[0]]
    n = len(raw)
    if n < 6:
        return None, n
    use_bca = n < cfg.eval.bca_below
    rs = Resampler(n, cfg.eval.n_boot, stable_seed(cfg.eval.seed, dataset_name, "model_compare"), jackknife=use_bca)
    order = raw[["word1", "word2"]].reset_index(drop=True)
    rc = RankCorrelation(raw["human__a"].to_numpy(), rs)
    rows = []
    for prep in preps:
        block = order.merge(m[m["preprocessing"] == prep], on=["word1", "word2"], how="left")
        for meas in measures:
            sign = 1.0 if MEASURES[meas].kind == "similarity" else -1.0
            ra = rc(sign * block[f"{meas}__a"].to_numpy())
            rb = rc(sign * block[f"{meas}__b"].to_numpy())
            d = paired_difference(rb, ra, use_bca, cfg.eval.alpha)
            rows.append({"preprocessing": prep, "measure": meas, "n_common": n,
                         f"rho__{a['label']}": ra["point"], f"rho__{b['label']}": rb["point"],
                         "diff_b_minus_a": d["diff"], "diff_lo": d["lo"], "diff_hi": d["hi"],
                         "diff_p": d["p"], "verdict_b_vs_a": d["verdict"], "ci_method": d["ci_method"]})
    return pd.DataFrame(rows), n


def removal_mean(df):
    cols = ["cosine_rho", "comparator_rho", "gap"] if "gap" in df.columns else \
        ["pc1_share_x_d", "eff_rank_ratio", "mean_rand_cos"]
    return df.groupby(["method", "stage", "d"], sort=False)[cols].mean().reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="hin_rg63",
                   help="Dataset the models were run on; picks the default results folders (default: hin_rg63)")
    p.add_argument("--a", default=None, help="Results folder of model A (default: FastText/results[/<dataset>])")
    p.add_argument("--b", default=None, help="Results folder of model B (default: Word2Vec/results[/<dataset>])")
    p.add_argument("--out-dir", type=Path, default=None, help="Default: comparison[/<dataset>]")
    p.add_argument("--n-boot", type=int, default=None, help="Bootstrap resamples (English: 1000)")
    args = p.parse_args()
    sub = [] if args.dataset == "hin_rg63" else [args.dataset]
    args.a = args.a or str(HN_DIR.joinpath("FastText", "results", *sub))
    args.b = args.b or str(HN_DIR.joinpath("Word2Vec", "results", *sub))
    args.out_dir = args.out_dir or HN_DIR.joinpath("comparison", *sub)

    a, b = load(args.a), load(args.b)
    names = {r["config"].get("dataset_name") or "hin_rg63" for r in (a, b)}
    if len(names) > 1:
        sys.exit(f"The two results folders are on different datasets: {', '.join(sorted(names))}")
    dataset_name = names.pop()
    if a["label"] == b["label"]:
        a["label"], b["label"] = a["label"] + "_A", b["label"] + "_B"
    labels = (a["label"], b["label"])
    cfg = GeometryConfig()
    if args.n_boot is not None:
        cfg.eval.n_boot = args.n_boot
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    fmt = lambda x: f"{x:.3f}"  # noqa: E731

    print(f"Model A: {labels[0]}  ({a['dir']})\nModel B: {labels[1]}  ({b['dir']})")
    for r in (a, b):
        c = r["config"]
        cov = c.get("coverage") or {}
        print(f"  {r['label']}: dim {c.get('meta', {}).get('dim', '?')}, n_stats {c['n_stats_used']:,}, "
              f"pairs {cov.get('pairs_covered', '?')}/{cov.get('pairs_total', '?')}")
    if a["config"]["n_stats_used"] != b["config"]["n_stats_used"]:
        print("Warning: the models used different numbers of frequent words for geometry.", file=sys.stderr)

    # 1. Correlations
    if a["correlations"] is not None and b["correlations"] is not None:
        cols = ["rho", "rho_lo", "rho_hi", "diff_vs_cosine", "verdict"]
        sbs = side_by_side([(labels[0], a["correlations"]), (labels[1], b["correlations"])],
                           ["preprocessing", "measure"], cols)
        sbs.to_csv(args.out_dir / "correlations_side_by_side.csv", index=False)
        print(f"\nSpearman rho with {dataset_name} (each model on the pairs it covers)")
        print(sbs[["preprocessing", "measure"] + [f"{c}__{l}" for l in labels for c in ("rho", "diff_vs_cosine", "verdict")]]
              .to_string(index=False, float_format=fmt))

        diff, n = model_difference(a, b, cfg, dataset_name)
        if diff is not None:
            diff.to_csv(args.out_dir / "model_difference.csv", index=False)
            print(f"\nrho({labels[1]}) - rho({labels[0]}) on the {n} pairs both cover "
                  f"(paired bootstrap, {diff['ci_method'].iloc[0]} 95% CI)")
            print(diff[["preprocessing", "measure", f"rho__{labels[0]}", f"rho__{labels[1]}", "diff_b_minus_a",
                        "diff_lo", "diff_hi", "verdict_b_vs_a"]].to_string(index=False, float_format=fmt))
        else:
            print(f"\nToo few common pairs ({n}) for a paired comparison.")

    # 2. Geometry (dataset-free)
    geo = side_by_side([(labels[0], a["geometry"]), (labels[1], b["geometry"])], ["preprocessing"], GEOMETRY_COLS)
    geo.to_csv(args.out_dir / "geometry_side_by_side.csv", index=False)
    print("\nGeometry of the space (pc1_share_x_d: 1 = even, larger = lopsided; mean_rand_cos: shared offset)")
    print(geo[["preprocessing"] + [f"{c}__{l}" for c in ("pc1_share_x_d", "eff_rank_ratio", "mean_rand_cos")
                                    for l in labels]].to_string(index=False, float_format=fmt))

    # 3. Removal curve
    rem_a = a["removal"] if a["removal"] is not None else a["removal_geometry"]
    rem_b = b["removal"] if b["removal"] is not None else b["removal_geometry"]
    if rem_a is not None and rem_b is not None:
        ra, rb = removal_mean(rem_a), removal_mean(rem_b)
        cols = [c for c in ra.columns if c not in ("method", "stage", "d") and c in rb.columns]
        rem = side_by_side([(labels[0], ra), (labels[1], rb)], ["method", "stage", "d"], cols)
        geo_a, geo_b = removal_mean(a["removal_geometry"]), removal_mean(b["removal_geometry"])
        rem = rem.merge(side_by_side([(labels[0], geo_a), (labels[1], geo_b)], ["method", "stage", "d"],
                                     ["pc1_share_x_d", "mean_rand_cos"]), on=["method", "stage", "d"], how="left")
        rem.to_csv(args.out_dir / "removal_side_by_side.csv", index=False)
        print("\nRemoval curve (E3; random directions averaged over seeds)")
        print(rem.to_string(index=False, float_format=fmt))

    print(f"\nComparison saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
