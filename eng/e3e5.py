import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluate import EvalConfig, ModelSource, build_pairsets, collect_coverage, score_matrix
from geometry import GEOMETRY_METRICS, geometry_stats
from measures import MEASURES, dense_measures
from metrics import paired_difference, stable_seed, summarise
from preprocess import fit_preprocessor

COSINE_EQUIVALENTS = ("cosine", "cosine_distance", "angular")


def default_candidates():
    return tuple(m for m in dense_measures() if m not in COSINE_EQUIVALENTS)


@dataclass
class GeometryConfig:
    reference: str = "cosine"
    comparator: str = "spearman_vec"
    candidates: tuple = field(default_factory=default_candidates)
    geometry_preprocessings: tuple = ("raw", "l2", "center", "abtt")
    gap_preprocessings: tuple = ("raw",)
    removal_d: tuple = (0, 1, 2, 3, 5, 10)
    random_seeds: int = 5
    alphas: tuple = tuple(round(0.1 * i, 1) for i in range(11))
    splits: int = 100
    geometry_pairs: int = 20000
    eval: EvalConfig = field(default_factory=EvalConfig)


def model_columns(name, meta):
    row = {"model": name}
    row.update(meta)
    return row


def rhos_for(measure_names, U, V, rc):
    scores = {m: MEASURES[m].score(U, V) for m in measure_names}
    return scores, {m: rc(s) for m, s in scores.items()}


def gap_row(base, rhos, cfg, use_bca, alpha):
    ref = rhos[cfg.reference]
    comp = rhos[cfg.comparator]
    fixed = paired_difference(comp, ref, use_bca, alpha)
    cand = [m for m in cfg.candidates if m in rhos]
    best = max(cand, key=lambda m: rhos[m]["point"])
    row = dict(base)
    row.update(
        {
            "cosine_rho": ref["point"],
            "comparator": cfg.comparator,
            "comparator_rho": comp["point"],
            "gap_fixed": fixed["diff"],
            "gap_fixed_lo": fixed["lo"],
            "gap_fixed_hi": fixed["hi"],
            "gap_fixed_p": fixed["p"],
            "gap_fixed_verdict": fixed["verdict"],
            "naive_best_measure": best,
            "naive_best_gap": rhos[best]["point"] - ref["point"],
        }
    )
    return row


def split_half_gap(scores, rc, cfg, n, seed):
    rng = np.random.default_rng(seed)
    cand = [m for m in cfg.candidates if m in scores]
    gaps, winners = [], []
    for _ in range(cfg.splits):
        perm = rng.permutation(n)
        select, test = perm[: n // 2], perm[n // 2 :]
        best = max(cand, key=lambda m: rc.on_subset(scores[m], select))
        gaps.append(rc.on_subset(scores[best], test) - rc.on_subset(scores[cfg.reference], test))
        winners.append(best)
    gaps = np.asarray(gaps)
    values, counts = np.unique(winners, return_counts=True)
    top = int(np.argmax(counts))
    return {
        "gap_split": float(gaps.mean()),
        "gap_split_lo": float(np.percentile(gaps, 2.5)),
        "gap_split_hi": float(np.percentile(gaps, 97.5)),
        "split_winner": str(values[top]),
        "split_winner_share": float(counts[top] / len(winners)),
    }


def removal_specs(cfg):
    specs = []
    for d in cfg.removal_d:
        if d == 0:
            specs.append(("top", 0, "center", 0))
            specs.append(("random", 0, "center", 0))
        else:
            specs.append(("top", d, f"abtt:{d}", 0))
            for r in range(cfg.random_seeds):
                specs.append(("random", d, f"random:{d}", r))
    return specs


def norm_sweep_rows(base, U, V, rc, alphas, use_bca, alpha_ci):
    rows = []
    cos = MEASURES["cosine"].score(U, V)
    prod = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1)
    for a in alphas:
        stat = rc(cos * prod**a)
        row = dict(base)
        row["alpha"] = a
        row.update({f"rho{'' if k == 'value' else '_' + k}": v for k, v in summarise(stat, use_bca, alpha_ci).items()})
        rows.append(row)
    return rows


def correlate(geometry, gaps, cfg, geometry_pre="raw", gap_pre="raw"):
    geo = geometry[geometry["preprocessing"] == geometry_pre].set_index("model")
    rows = []
    sub = gaps[gaps["preprocessing"] == gap_pre]
    for ds, block in sub.groupby("dataset", sort=False):
        block = block.set_index("model")
        models = [m for m in block.index if m in geo.index]
        for metric in GEOMETRY_METRICS:
            for gap_col in ("gap_fixed", "gap_split", "naive_best_gap"):
                x = geo.loc[models, metric].to_numpy(dtype=float)
                y = block.loc[models, gap_col].to_numpy(dtype=float)
                r = spearmanr(x, y).statistic if len(models) >= 3 else np.nan
                loo = []
                if len(models) >= 4:
                    for i in range(len(models)):
                        keep = np.arange(len(models)) != i
                        loo.append(spearmanr(x[keep], y[keep]).statistic)
                rows.append(
                    {
                        "dataset": ds,
                        "geometry_metric": metric,
                        "gap": gap_col,
                        "n_models": len(models),
                        "spearman_r": r,
                        "loo_min": float(np.nanmin(loo)) if loo else np.nan,
                        "loo_max": float(np.nanmax(loo)) if loo else np.nan,
                        "primary": metric == "pc1_share" and gap_col == "gap_fixed",
                    }
                )
    return pd.DataFrame(rows)


def run_e3e5(models, datasets, cfg=None, out_dir="results/e3e5", data_root="data/raw", cache_dir="data/cache", verbose=True):
    cfg = cfg or GeometryConfig()
    ev = cfg.eval
    log = print if verbose else (lambda *a, **k: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sources = [ModelSource(m, data_root, cache_dir) for m in models]
    masks, metas, coverage = collect_coverage(sources, datasets, log)
    pairsets = build_pairsets(sources, datasets, masks, ev)
    needed = sorted(set((cfg.reference, cfg.comparator) + tuple(cfg.candidates)))

    geometry_rows, gap_rows, removal_rows, removal_geo_rows, sweep_rows = [], [], [], [], []
    for src in sources:
        emb = src.load()
        meta = metas[src.name]
        sample = emb.frequent_matrix(ev.n_stats)
        geo_seed = stable_seed(ev.seed, "geometry")
        for pre_spec in cfg.geometry_preprocessings:
            pre = fit_preprocessor(pre_spec, emb, ev.n_stats, seed=stable_seed(ev.seed, emb.name, pre_spec))
            row = model_columns(src.name, meta)
            row.update({"preprocessing": pre_spec, "preprocess_param": pre.param_value()})
            row.update(geometry_stats(pre.transform(sample), cfg.geometry_pairs, geo_seed))
            geometry_rows.append(row)

        fitted = {}
        for kind, d, spec, r in removal_specs(cfg):
            key = (spec, r)
            if key not in fitted:
                fitted[key] = fit_preprocessor(spec, emb, ev.n_stats, seed=stable_seed(ev.seed, emb.name, spec, r))
                g = geometry_stats(fitted[key].transform(sample), cfg.geometry_pairs, geo_seed)
                row = model_columns(src.name, meta)
                row.update({"method": kind, "d": d, "seed": r})
                row.update({k: g[k] for k in GEOMETRY_METRICS})
                removal_geo_rows.append(row)

        for ds in datasets:
            ps = pairsets[(src.name, ds.name)]
            if ps.n < 6:
                log(f"[skip] {src.name} {ds.name}: only {ps.n} pairs")
                continue
            rc = ps.rank_correlation()
            base = model_columns(src.name, meta)
            base.update({"dataset": ds.name, "dataset_kind": ds.kind, "n_used": ps.n, "pairset": ps.key})

            for pre_spec in cfg.gap_preprocessings:
                pre = fit_preprocessor(pre_spec, emb, ev.n_stats, seed=stable_seed(ev.seed, emb.name, pre_spec))
                U, V = score_matrix(pre, emb, ps.sub)
                scores, rhos = rhos_for(needed, U, V, rc)
                row = gap_row(dict(base, preprocessing=pre_spec), rhos, cfg, ps.use_bca, ev.alpha)
                row.update(split_half_gap(scores, rc, cfg, ps.n, stable_seed(ev.seed, "split", ps.key)))
                gap_rows.append(row)

            for kind, d, spec, r in removal_specs(cfg):
                U, V = score_matrix(fitted[(spec, r)], emb, ps.sub)
                _, rhos = rhos_for((cfg.reference, cfg.comparator), U, V, rc)
                diff = paired_difference(rhos[cfg.comparator], rhos[cfg.reference], ps.use_bca, ev.alpha)
                row = dict(base)
                row.update(
                    {
                        "method": kind,
                        "d": d,
                        "seed": r,
                        "cosine_rho": rhos[cfg.reference]["point"],
                        "comparator_rho": rhos[cfg.comparator]["point"],
                        "gap": diff["diff"],
                        "gap_lo": diff["lo"],
                        "gap_hi": diff["hi"],
                    }
                )
                removal_rows.append(row)

            raw = fit_preprocessor("raw", emb, ev.n_stats)
            U, V = score_matrix(raw, emb, ps.sub)
            sweep_rows.extend(norm_sweep_rows(base, U, V, rc, cfg.alphas, ps.use_bca, ev.alpha))
        log(f"[done] {src.name} ({time.time() - started:.0f}s)")
        del emb

    geometry = pd.DataFrame(geometry_rows)
    gaps = pd.DataFrame(gap_rows)
    removal = pd.DataFrame(removal_rows)
    removal_geo = pd.DataFrame(removal_geo_rows)
    sweep = pd.DataFrame(sweep_rows)
    correlations = correlate(geometry, gaps, cfg)

    geometry.to_csv(out_dir / "geometry.csv", index=False)
    gaps.to_csv(out_dir / "gap.csv", index=False)
    removal.to_csv(out_dir / "removal.csv", index=False)
    removal_geo.to_csv(out_dir / "removal_geometry.csv", index=False)
    sweep.to_csv(out_dir / "norm_sweep.csv", index=False)
    correlations.to_csv(out_dir / "geometry_vs_gap.csv", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    log(f"[finished] E3/E5 in {time.time() - started:.0f}s -> {out_dir}")
    return {
        "geometry": geometry,
        "gaps": gaps,
        "removal": removal,
        "removal_geometry": removal_geo,
        "sweep": sweep,
        "correlations": correlations,
    }


def summary_tables(out):
    lines = []
    geo = out["geometry"]
    raw = geo[geo["preprocessing"] == "raw"]
    if not raw.empty:
        lines.append("Geometry (raw vectors, frequent words)")
        lines.append(raw[["model", "pc1_share", "top10_share", "pc1_share_uncentered", "mean_rand_cos"]].to_string(index=False, float_format="%.3f"))
    gaps = out["gaps"]
    if not gaps.empty:
        lines.append("\nGap = comparator rho - cosine rho (fixed comparator with paired CI; split-half best-of with split spread)")
        cols = ["model", "dataset", "preprocessing", "cosine_rho", "gap_fixed", "gap_fixed_lo", "gap_fixed_hi", "gap_fixed_verdict", "naive_best_gap", "gap_split", "split_winner"]
        lines.append(gaps[cols].to_string(index=False, float_format="%.3f"))
    corr = out["correlations"]
    if not corr.empty:
        lines.append("\nGeometry vs gap across models (Spearman r; primary rows marked)")
        sub = corr[corr["gap"] == "gap_fixed"]
        lines.append(sub.to_string(index=False, float_format="%.3f"))
    sweep = out["sweep"]
    if not sweep.empty:
        best = sweep.loc[sweep.groupby(["model", "dataset"])["rho"].idxmax()]
        lines.append("\nNorm sweep: best alpha per model and dataset (alpha 0 = cosine, 1 = dot)")
        lines.append(best[["model", "dataset", "alpha", "rho", "rho_lo", "rho_hi"]].to_string(index=False, float_format="%.3f"))
    return "\n".join(lines)