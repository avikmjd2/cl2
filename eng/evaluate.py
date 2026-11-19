import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from embeddings import MODELS, Embedding, EmbeddingSpec, load_embedding
from measures import MEASURES, dense_measures
from metrics import PairStatistics, RankCorrelation, Resampler, interval, paired_difference, stable_seed
from preprocess import fit_preprocessor

EQUIV_TOL = 1e-6


@dataclass
class EvalConfig:
    preprocessings: tuple = ("raw", "l2", "center", "abtt")
    measures: tuple = field(default_factory=lambda: tuple(dense_measures()))
    n_boot: int = 1000
    seed: int = 2025
    n_stats: int = 10000
    deltas: tuple = (0.0, 0.5, 1.0, 2.0)
    bca_below: int = 100
    pairs: str = "intersection"
    reference: str = "cosine"
    group: str = "main"
    alpha: float = 0.05


class ModelSource:
    def __init__(self, item, data_root, cache_dir):
        self.item = item
        self.data_root = data_root
        self.cache_dir = cache_dir
        if isinstance(item, Embedding):
            self.name = item.name
        elif isinstance(item, EmbeddingSpec):
            self.name = item.name
        else:
            self.name = str(item)
            if self.name not in MODELS:
                raise KeyError(f"unknown model: {self.name}")

    def load(self):
        if isinstance(self.item, Embedding):
            return self.item
        return load_embedding(self.item, self.data_root, self.cache_dir)


class PairSet:
    def __init__(self, dataset, index, config):
        self.dataset = dataset
        self.index = np.asarray(index, dtype=np.int64)
        self.sub = dataset.subset(self.index)
        self.signature = hashlib.sha1(self.index.tobytes()).hexdigest()[:10]
        self.key = f"{dataset.name}__{self.signature}"
        self.config = config
        self._stats = None
        self._resampler = None
        self._rank = None

    @property
    def n(self):
        return len(self.index)

    @property
    def use_bca(self):
        return self.n < self.config.bca_below

    def resampler(self):
        if self._resampler is None:
            seed = stable_seed(self.config.seed, self.dataset.name, self.signature)
            self._resampler = Resampler(self.n, self.config.n_boot, seed, jackknife=self.use_bca)
        return self._resampler

    def stats(self):
        if self._stats is None:
            self._stats = PairStatistics(
                self.sub.score, self.resampler(), self.config.deltas, se=self.sub.se, se_alt=self.sub.se_alt
            )
        return self._stats

    def rank_correlation(self):
        if self._rank is None:
            self._rank = RankCorrelation(self.sub.score, self.resampler())
        return self._rank


def coverage_mask(embedding, dataset):
    return np.array([a in embedding and b in embedding for a, b in zip(dataset.word1, dataset.word2)])


def missing_words(embedding, dataset):
    return sorted(w for w in dataset.words() if w not in embedding)


def collect_coverage(sources, datasets, log):
    masks, metas, rows = {}, {}, []
    for src in sources:
        emb = src.load()
        metas[src.name] = dict(emb.meta)
        metas[src.name]["vocab_size"] = len(emb)
        for ds in datasets:
            mask = coverage_mask(emb, ds)
            masks[(src.name, ds.name)] = mask
            rows.append(
                {
                    "model": src.name,
                    "dataset": ds.name,
                    "n_total": len(ds),
                    "n_covered": int(mask.sum()),
                    "missing_words": ";".join(missing_words(emb, ds)),
                }
            )
        log(f"[coverage] {src.name}: " + ", ".join(f"{d.name} {int(masks[(src.name, d.name)].sum())}/{len(d)}" for d in datasets))
        del emb
    return masks, metas, pd.DataFrame(rows)


def build_pairsets(sources, datasets, masks, config):
    pairsets = {}
    for ds in datasets:
        if config.pairs == "intersection":
            joint = np.logical_and.reduce([masks[(s.name, ds.name)] for s in sources])
            shared = PairSet(ds, np.flatnonzero(joint), config)
            for s in sources:
                pairsets[(s.name, ds.name)] = shared
        elif config.pairs == "per_model":
            for s in sources:
                pairsets[(s.name, ds.name)] = PairSet(ds, np.flatnonzero(masks[(s.name, ds.name)]), config)
        else:
            raise ValueError(f"unknown pairs mode: {config.pairs}")
    return pairsets


def score_matrix(pre, embedding, sub):
    words = sorted(set(sub.word1) | set(sub.word2))
    pos = {w: i for i, w in enumerate(words)}
    X = pre.transform(embedding.vectors(words))
    U = X[[pos[w] for w in sub.word1]]
    V = X[[pos[w] for w in sub.word2]]
    return U, V


def summarise_cell(result, n_cmp, use_bca, alpha):
    out, method = {}, "percentile"
    for name, stat in result.items():
        (lo, hi), method = interval(stat, use_bca, alpha)
        out[name] = stat["point"]
        out[f"{name}_lo"] = lo
        out[f"{name}_hi"] = hi
    for name, value in n_cmp.items():
        out[f"n_cmp_{name}"] = value
    out["ci_method"] = method
    return out


def diff_rows(block, reference, base, use_bca, alpha):
    rows = []
    if reference not in block:
        return rows
    ref = block[reference]
    for measure, result in block.items():
        if measure == reference:
            continue
        for stat in result:
            if stat not in ref:
                continue
            d = paired_difference(result[stat], ref[stat], use_bca, alpha)
            row = dict(base)
            row.update(
                {
                    "measure": measure,
                    "reference": reference,
                    "stat": stat,
                    "value": result[stat]["point"],
                    "reference_value": ref[stat]["point"],
                }
            )
            row.update(d)
            rows.append(row)
    return rows


def run_evaluation(models, datasets, config=None, out_dir="results", data_root="data/raw", cache_dir="data/cache", verbose=True):
    config = config or EvalConfig()
    log = print if verbose else (lambda *a, **k: None)
    out_dir = Path(out_dir)
    (out_dir / "boot").mkdir(parents=True, exist_ok=True)
    sources = [ModelSource(m, data_root, cache_dir) for m in models]
    measures = [MEASURES[m] for m in config.measures]
    started = time.time()

    masks, metas, coverage = collect_coverage(sources, datasets, log)
    pairsets = build_pairsets(sources, datasets, masks, config)
    coverage["n_used"] = [pairsets[(r.model, r.dataset)].n for r in coverage.itertuples()]
    coverage["pairset"] = [pairsets[(r.model, r.dataset)].key for r in coverage.itertuples()]

    rows, diffs, boot_store = [], [], {}
    for src in sources:
        emb = src.load()
        meta = metas[src.name]
        for pre_spec in config.preprocessings:
            pre = fit_preprocessor(pre_spec, emb, config.n_stats, seed=stable_seed(config.seed, emb.name, pre_spec))
            for ds in datasets:
                ps = pairsets[(src.name, ds.name)]
                if ps.n < 3:
                    log(f"[skip] {src.name} {ds.name}: only {ps.n} pairs")
                    continue
                stats = ps.stats()
                U, V = score_matrix(pre, emb, ps.sub)
                block = {}
                base = {
                    "model": src.name,
                    "dataset": ds.name,
                    "dataset_kind": ds.kind,
                    "language": ds.language,
                    "group": config.group,
                    "pairs_mode": config.pairs,
                    "pairset": ps.key,
                    "preprocessing": pre_spec,
                    "preprocess_param": pre.param_value(),
                    "n_total": len(ds),
                    "n_covered": int(masks[(src.name, ds.name)].sum()),
                    "n_used": ps.n,
                }
                for m in measures:
                    s = m.score(U, V)
                    result, n_cmp = stats.compute(s)
                    block[m.name] = result
                    store = boot_store.setdefault(ps.key, {"ids": [], "boot": [], "jack": [], "stats": stats.stat_names})
                    cell_id = f"{src.name}|{pre_spec}|{m.name}"
                    store["ids"].append(cell_id)
                    store["boot"].append(np.stack([result[k]["boot"] for k in stats.stat_names]).astype(np.float32))
                    if ps.use_bca:
                        store["jack"].append(np.stack([result[k]["jack"] for k in stats.stat_names]).astype(np.float32))
                    row = dict(base)
                    row.update({k: meta.get(k) for k in meta})
                    row.update(
                        {
                            "measure": m.name,
                            "measure_kind": m.kind,
                            "measure_family": m.family,
                            "boot_file": f"boot/{ps.key}.npz",
                            "boot_row": len(store["ids"]) - 1,
                        }
                    )
                    row.update(summarise_cell(result, n_cmp, ps.use_bca, config.alpha))
                    rows.append(row)
                diff_base = {k: base[k] for k in ("model", "dataset", "dataset_kind", "preprocessing", "pairset", "n_used")}
                diffs.extend(diff_rows(block, config.reference, diff_base, ps.use_bca, config.alpha))
            log(f"[done] {src.name} / {pre_spec}  ({time.time() - started:.0f}s)")
        del emb

    results = pd.DataFrame(rows)
    diff_df = pd.DataFrame(diffs)
    checks, passed = check_equivalences(results)
    write_outputs(out_dir, results, diff_df, coverage, checks, passed, datasets, config, boot_store)
    log(f"[finished] {len(results)} cells in {time.time() - started:.0f}s -> {out_dir}")
    return {"results": results, "diffs": diff_df, "coverage": coverage, "checks": checks, "equivalence_passed": passed}


def stat_columns(df):
    return [c for c in df.columns if c in ("rho", "tau_b") or (c.startswith("acc_") and not c.endswith(("_lo", "_hi")))]


def check_equivalences(results, tol=EQUIV_TOL):
    if results.empty:
        return pd.DataFrame(), True
    stats = stat_columns(results)
    key = ["model", "dataset", "preprocessing", "measure"]
    table = results.set_index(key)[stats]
    rows = []

    def compare(model, ds, pa, ma, pb, mb, expect):
        ia, ib = (model, ds, pa, ma), (model, ds, pb, mb)
        if ia not in table.index or ib not in table.index:
            return
        a, b = table.loc[ia].to_numpy(dtype=float), table.loc[ib].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        gap = float(np.max(np.abs(a[both] - b[both]))) if both.any() else np.nan
        ok = (gap <= tol) if expect == "equal" else True
        rows.append(
            {
                "model": model,
                "dataset": ds,
                "a": f"{ma}@{pa}",
                "b": f"{mb}@{pb}",
                "expected": expect,
                "max_abs_diff": gap,
                "pass": bool(ok),
            }
        )

    for model, ds in results[["model", "dataset"]].drop_duplicates().itertuples(index=False):
        for pre in results["preprocessing"].unique():
            compare(model, ds, pre, "cosine", pre, "cosine_distance", "equal")
            compare(model, ds, pre, "cosine", pre, "angular", "equal")
        compare(model, ds, "l2", "cosine", "l2", "dot", "equal")
        compare(model, ds, "l2", "cosine", "l2", "euclidean", "equal")
        compare(model, ds, "raw", "cosine", "l2", "cosine", "equal")
        compare(model, ds, "raw", "cosine", "raw", "pearson", "differs (info only)")
        compare(model, ds, "raw", "cosine", "raw", "dot", "differs (info only)")
    checks = pd.DataFrame(rows)
    passed = bool(checks["pass"].all()) if not checks.empty else True
    return checks, passed


def write_outputs(out_dir, results, diffs, coverage, checks, passed, datasets, config, boot_store):
    results.to_csv(out_dir / "results.csv", index=False)
    diffs.to_csv(out_dir / "diff_vs_cosine.csv", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    checks.to_csv(out_dir / "equivalence_check.csv", index=False)
    lines = [f"EQUIVALENCE CHECK: {'PASS' if passed else 'FAIL'}  (tolerance {EQUIV_TOL:g})", ""]
    if not checks.empty:
        lines.append(checks.to_string(index=False))
    (out_dir / "equivalence_check.txt").write_text("\n".join(lines))
    info = {d.name: {"kind": d.kind, "n_pairs": len(d), **{k: str(v) for k, v in d.info.items()}} for d in datasets}
    (out_dir / "datasets_info.json").write_text(json.dumps(info, indent=2))
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2, default=str))
    for key, store in boot_store.items():
        payload = {"cell_ids": np.asarray(store["ids"]), "stats": np.asarray(store["stats"]), "boot": np.stack(store["boot"])}
        if store["jack"]:
            payload["jack"] = np.stack(store["jack"])
        np.savez_compressed(out_dir / "boot" / f"{key}.npz", **payload)


def load_boot(out_dir, row):
    data = np.load(Path(out_dir) / row["boot_file"])
    stats = list(data["stats"])
    return {s: data["boot"][int(row["boot_row"]), i] for i, s in enumerate(stats)}


def format_cell(value, lo, hi):
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.3f} [{lo:.3f},{hi:.3f}]"


def print_tables(results, diffs, stat="rho"):
    marks = {"better": "+", "worse": "-", "tie": "="}
    verdict = {}
    if not diffs.empty:
        sub = diffs[diffs["stat"] == stat]
        verdict = {(r.model, r.dataset, r.preprocessing, r.measure): marks[r.verdict] for r in sub.itertuples()}
    pres = list(dict.fromkeys(results["preprocessing"]))
    for (model, ds), block in results.groupby(["model", "dataset"], sort=False):
        n_used = int(block["n_used"].iloc[0])
        n_total = int(block["n_total"].iloc[0])
        print(f"\n{model} | {ds} | {stat} with 95% CI | pairs {n_used}/{n_total} | vs cosine: + better, - worse, = tie")
        table = {}
        for r in block.itertuples():
            cell = format_cell(getattr(r, stat), getattr(r, f"{stat}_lo"), getattr(r, f"{stat}_hi"))
            mark = verdict.get((model, ds, r.preprocessing, r.measure), " ")
            table.setdefault(r.measure, {})[r.preprocessing] = f"{cell} {mark}"
        frame = pd.DataFrame(table).T.reindex(columns=pres)
        print(frame.to_string())