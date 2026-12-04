from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import delta_value

VERDICT_COLORS = {"better": "#1b9e77", "worse": "#d95f02", "tie": "#7570b3"}
FORMATS = ("png", "pdf")


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in FORMATS:
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths[0]


def distinct_series(series, tol=1e-9):
    kept, duplicates = [], {}
    for name, values in series.items():
        values = np.asarray(values, dtype=float)
        match = None
        for k in kept:
            other = np.asarray(series[k], dtype=float)
            if values.shape == other.shape and np.allclose(values, other, atol=tol, equal_nan=True):
                match = k
                break
        if match is None:
            kept.append(name)
        else:
            duplicates.setdefault(match, []).append(name)
    return kept, duplicates


def duplicate_note(duplicates):
    if not duplicates:
        return ""
    parts = [f"{k} = {', '.join(v)}" for k, v in duplicates.items()]
    return "identical lines merged: " + "; ".join(parts)


REFERENCE_STYLE = {"color": "black", "lw": 2.4, "marker": "D", "ms": 6, "zorder": 10}


def measure_color(measure, reference="cosine"):
    from measures import MEASURES
    names = [m for m in MEASURES if m != reference]
    palette = plt.get_cmap("tab10").colors + plt.get_cmap("Dark2").colors
    if measure in names:
        return palette[names.index(measure) % len(palette)]
    return palette[hash(measure) % len(palette)]


def line_style(measure, reference="cosine"):
    if measure == reference:
        return dict(REFERENCE_STYLE)
    return {"color": measure_color(measure, reference), "lw": 1.0, "marker": "o", "ms": 4, "alpha": 0.85, "zorder": 3}


def dodge(kept, width):
    if len(kept) < 2:
        return {m: 0.0 for m in kept}
    steps = np.linspace(-width / 2, width / 2, len(kept))
    return dict(zip(kept, steps))


def reference_first(kept, reference="cosine"):
    return [m for m in kept if m != reference] + [m for m in kept if m == reference]


def ordered(values):
    return list(dict.fromkeys(values))


def heatmap(results, dataset, out_dir, stat="rho", models=None):
    sub = results[results["dataset"] == dataset]
    if sub.empty:
        return None
    models = models or ordered(sub["model"])
    measures = ordered(sub["measure"])
    pres = ordered(sub["preprocessing"])
    values = sub[stat].to_numpy(dtype=float)
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    fig, axes = plt.subplots(1, len(models), figsize=(1.0 + 2.3 * len(pres) * len(models) / 2, 0.42 * len(measures) + 1.6), squeeze=False, layout="constrained")
    for ax, model in zip(axes[0], models):
        grid = sub[sub["model"] == model].pivot(index="measure", columns="preprocessing", values=stat).reindex(index=measures, columns=pres)
        im = ax.imshow(grid.to_numpy(dtype=float), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(pres)), pres, rotation=30, ha="right")
        ax.set_yticks(range(len(measures)), measures if ax is axes[0][0] else [""] * len(measures))
        ax.set_title(model, fontsize=10)
        for i in range(len(measures)):
            for j in range(len(pres)):
                v = grid.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < (vmin + vmax) / 2 else "black")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=stat)
    fig.suptitle(f"{dataset}: {stat} by measure and preprocessing", fontsize=11)
    return save(fig, out_dir, f"heatmap_{dataset}_{stat}")


def forest(diffs, dataset, model, out_dir, stat="rho", preprocessings=("raw", "abtt")):
    sub = diffs[(diffs["dataset"] == dataset) & (diffs["model"] == model) & (diffs["stat"] == stat)]
    pres = [p for p in preprocessings if p in set(sub["preprocessing"])]
    if sub.empty or not pres:
        return None
    fig, axes = plt.subplots(1, len(pres), figsize=(6.0 * len(pres), 4.6), squeeze=False, sharex=True, layout="constrained")
    for ax, pre in zip(axes[0], pres):
        part = sub[sub["preprocessing"] == pre]
        same = part[(part["diff"] == 0) & (part["lo"] == 0) & (part["hi"] == 0)]
        part = part.drop(same.index).sort_values("diff")
        y = np.arange(len(part))
        for yi, r in zip(y, part.itertuples()):
            color = VERDICT_COLORS.get(r.verdict, "gray")
            ax.errorbar(r.diff, yi, xerr=[[r.diff - r.lo], [r.hi - r.diff]], fmt="o", color=color, capsize=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y, part["measure"])
        title = f"{pre}"
        if len(same):
            title += f"\nidentical to cosine: {', '.join(same['measure'])}"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(f"Δ{stat} vs cosine (95% CI)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in VERDICT_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle(f"{dataset} | {model}: each measure minus cosine", fontsize=11)
    return save(fig, out_dir, f"diff_vs_cosine_{dataset}_{model}_{stat}")


def trend(results, dataset, out_dir, x="dim", stat="rho", preprocessing="raw", family=None):
    sub = results[(results["dataset"] == dataset) & (results["preprocessing"] == preprocessing)]
    if family is not None and "family" in sub:
        sub = sub[sub["family"] == family]
    if x not in sub or sub[x].nunique() < 2:
        return None
    if sub.duplicated(["measure", x]).any():
        # several models share an x value (e.g. many 300d models): a line over x is not defined
        return None
    sub = sub.sort_values(x)
    xs = ordered(sub[x])
    series = {m: g.set_index(x).reindex(xs)[stat].to_numpy() for m, g in sub.groupby("measure", sort=False)}
    kept, dups = distinct_series(series)
    span = (max(xs) - min(xs)) if len(xs) > 1 else 1.0
    shift = dodge(kept, 0.06 * span)
    fig, ax = plt.subplots(figsize=(7.0, 4.6), layout="constrained")
    for m in reference_first(kept):
        g = sub[sub["measure"] == m].set_index(x).reindex(xs)
        xv = np.asarray(xs, dtype=float) + shift[m]
        ax.errorbar(xv, g[stat], yerr=[g[stat] - g[f"{stat}_lo"], g[f"{stat}_hi"] - g[stat]], capsize=2, elinewidth=0.8, label=m, **line_style(m))
    ax.set_xlabel(x)
    ax.set_ylabel(f"{stat} (95% CI)")
    ax.set_xticks(xs)
    handles, labels_ = ax.get_legend_handles_labels()
    order = sorted(range(len(labels_)), key=lambda i: labels_[i] != "cosine")
    ax.legend([handles[i] for i in order], [labels_[i] for i in order], fontsize=7, ncol=2)
    title = f"{dataset} | {preprocessing}: {stat} vs {x}"
    note = duplicate_note(dups)
    ax.set_title(title + (f"\n{note}" if note else ""), fontsize=9)
    suffix = f"_{family}" if family else ""
    return save(fig, out_dir, f"trend_{dataset}_{x}_{preprocessing}{suffix}")


def tolerance(results, dataset, model, out_dir, preprocessing="raw"):
    sub = results[(results["dataset"] == dataset) & (results["model"] == model) & (results["preprocessing"] == preprocessing)]
    if sub.empty:
        return None
    dcols = sorted([c for c in sub.columns if c.startswith("acc_d") and not c.endswith(("_lo", "_hi"))], key=delta_value)
    ncols = [c for c in ("acc_noise", "acc_noise_alt") if c in sub and sub[c].notna().any()]
    cols = dcols + ncols
    series = {r["measure"]: [r[c] for c in cols] for _, r in sub.iterrows()}
    kept, dups = distinct_series(series)
    xd = np.arange(len(dcols))
    xn = len(dcols) + 0.6 + np.arange(len(ncols))
    fig, ax = plt.subplots(figsize=(7.0, 4.6), layout="constrained")
    shift = dodge(kept, 0.35)
    for m in reference_first(kept):
        r = sub[sub["measure"] == m].iloc[0]
        y = np.array([r[c] for c in cols], dtype=float)
        lo = np.array([r[f"{c}_lo"] for c in cols], dtype=float)
        hi = np.array([r[f"{c}_hi"] for c in cols], dtype=float)
        k = len(dcols)
        style = line_style(m)
        line = ax.errorbar(xd + shift[m], y[:k], yerr=[y[:k] - lo[:k], hi[:k] - y[:k]], capsize=2, elinewidth=0.8, label=m, **style)
        if ncols:
            point = {key: v for key, v in style.items() if key not in ("lw", "marker")}
            point["color"] = line[0].get_color()
            ax.errorbar(xn + shift[m], y[k:], yerr=[y[k:] - lo[k:], hi[k:] - y[k:]], fmt="s", capsize=2, elinewidth=0.8, **point)
    if ncols:
        ax.axvline(len(dcols) - 0.2, color="gray", lw=0.6, ls=":")
    labels = [f"δ={delta_value(c):g}" for c in dcols] + ["noise" if c == "acc_noise" else "noise (n/2)" for c in ncols]
    ax.set_xticks(np.concatenate([xd, xn]), labels)
    ax.set_ylabel("pairwise accuracy (95% CI)")
    note = duplicate_note(dups)
    ax.set_title(f"{dataset} | {model} | {preprocessing}: accuracy when near-ties are ignored" + (f"\n{note}" if note else ""), fontsize=9)
    handles, labels_ = ax.get_legend_handles_labels()
    order = sorted(range(len(labels_)), key=lambda i: labels_[i] != "cosine")
    ax.legend([handles[i] for i in order], [labels_[i] for i in order], fontsize=7, ncol=2)
    return save(fig, out_dir, f"tolerance_{dataset}_{model}_{preprocessing}")


def sim_vs_rel(diffs, model, out_dir, datasets=("ws353_sim", "ws353_rel"), stat="rho", preprocessing="raw"):
    sub = diffs[(diffs["model"] == model) & (diffs["stat"] == stat) & (diffs["preprocessing"] == preprocessing) & (diffs["dataset"].isin(datasets))]
    if sub["dataset"].nunique() < 2:
        return None
    zero = sub.groupby("measure").apply(lambda g: bool(((g["diff"] == 0) & (g["lo"] == 0) & (g["hi"] == 0)).all()), include_groups=False)
    measures = [m for m in ordered(sub["measure"]) if not zero.get(m, False)]
    fig, ax = plt.subplots(figsize=(7.0, 0.4 * len(measures) + 1.8), layout="constrained")
    offsets = np.linspace(-0.15, 0.15, len(datasets))
    colors = ["#1f78b4", "#e31a1c", "#33a02c", "#6a3d9a"]
    for off, ds, color in zip(offsets, datasets, colors):
        part = sub[sub["dataset"] == ds].set_index("measure").reindex(measures)
        y = np.arange(len(measures)) + off
        ax.errorbar(part["diff"], y, xerr=[part["diff"] - part["lo"], part["hi"] - part["diff"]], fmt="o", capsize=2, color=color, label=ds)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(np.arange(len(measures)), measures)
    ax.set_xlabel(f"Δ{stat} vs cosine (95% CI)")
    ax.legend(fontsize=8)
    ax.set_title(f"{model} | {preprocessing}: similarity vs relatedness", fontsize=10)
    return save(fig, out_dir, f"sim_vs_rel_{model}_{preprocessing}_{stat}")


def make_all(out_dir, focus_model=None, x="dim", stat="rho", family=None):
    out_dir = Path(out_dir)
    results = pd.read_csv(out_dir / "results.csv")
    diffs = pd.read_csv(out_dir / "diff_vs_cosine.csv") if (out_dir / "diff_vs_cosine.csv").stat().st_size > 1 else pd.DataFrame()
    fig_dir = out_dir / "figures"
    focus_model = focus_model or ordered(results["model"])[-1]
    made = []
    for ds in ordered(results["dataset"]):
        made.append(heatmap(results, ds, fig_dir, stat))
        if not diffs.empty:
            made.append(forest(diffs, ds, focus_model, fig_dir, stat))
        made.append(trend(results, ds, fig_dir, x=x, stat=stat, family=family))
        made.append(tolerance(results, ds, focus_model, fig_dir))
    if not diffs.empty:
        made.append(sim_vs_rel(diffs, focus_model, fig_dir, stat=stat))
    made = [p for p in made if p is not None]
    print(f"[plots] {len(made)} figures -> {fig_dir}")
    return made


def family_colors(families):
    palette = plt.get_cmap("tab10").colors
    return {f: palette[i % len(palette)] for i, f in enumerate(ordered(families))}


METRIC_LABELS = {
    "pc1_share_x_d": "top-PC share × dim (1 = even, higher = lopsided)",
    "top10_share_x_d": "top-10 share × dim/10 (1 = even, higher = lopsided)",
    "eff_rank_ratio": "effective rank / dim (1 = even, lower = lopsided)",
    "mean_rand_cos": "mean cosine of random word pairs",
    "pc1_share": "top-PC share, centred (not dim-adjusted)",
    "top10_share": "top-10 share, centred (not dim-adjusted)",
    "pc1_share_uncentered": "top-direction share, uncentred (not dim-adjusted)",
    "rogue_cc_top1": "largest one-coordinate contribution to mean cosine",
    "coord_share_x_d": "largest one-coordinate share of length × dim (1 = even)",
    "pc1_ipr_x_d": "top-PC concentration on coordinates × dim (1 = spread)",
}


def primary_metric(correlations, default="pc1_share_x_d"):
    if correlations is not None and "primary" in correlations:
        rows = correlations[correlations["primary"].astype(bool)]
        if not rows.empty:
            return rows["geometry_metric"].iloc[0]
    return default


def scatter_gap(geometry, gaps, correlations, dataset, out_dir, gap="gap_fixed", preprocessing="raw"):
    geo = geometry[geometry["preprocessing"] == "raw"].set_index("model")
    sub = gaps[(gaps["dataset"] == dataset) & (gaps["preprocessing"] == preprocessing)].set_index("model")
    models = [m for m in sub.index if m in geo.index]
    if len(models) < 2:
        return None
    lo_col, hi_col = (f"{gap}_lo", f"{gap}_hi")
    families = geo.loc[models, "family"] if "family" in geo else pd.Series(models, index=models)
    colors = family_colors(families)
    primary = primary_metric(correlations)
    metrics = [m for m in METRIC_LABELS if m in geo]
    ncols = min(4, len(metrics))
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False, sharey=True, layout="constrained")
    flat = axes.ravel()
    for ax in flat[len(metrics):]:
        ax.set_visible(False)
    for ax, metric in zip(flat, metrics):
        for m in models:
            x = geo.at[m, metric]
            y = sub.at[m, gap]
            err = [[y - sub.at[m, lo_col]], [sub.at[m, hi_col] - y]]
            ax.errorbar(x, y, yerr=err, fmt="o", capsize=3, color=colors[families[m]])
            ax.annotate(m, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.axhline(0, color="black", lw=0.7)
        c = correlations[(correlations["dataset"] == dataset) & (correlations["geometry_metric"] == metric) & (correlations["gap"] == gap)]
        r = c["spearman_r"].iloc[0] if not c.empty else np.nan
        n = int(c["n_models"].iloc[0]) if not c.empty else len(models)
        star = " (primary)" if metric == primary else ""
        ax.set_title(f"rank r = {r:.2f}, n = {n}{star}", fontsize=9, fontweight="bold" if star else "normal")
        ax.set_xlabel(METRIC_LABELS[metric], fontsize=8)
    for row in axes:
        row[0].set_ylabel(f"{gap} (comparator ρ − cosine ρ)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in colors.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(6, len(handles)), fontsize=8)
    fig.suptitle(f"{dataset}: does geometry predict the gap?", fontsize=11)
    return save(fig, out_dir, f"scatter_{gap}_vs_geometry_{dataset}")


REMOVAL_STYLES = {
    "top": {"color": "black", "marker": "D", "ls": "-", "lw": 1.6, "label": "centre, then remove top PCs"},
    "random": {"color": "#d95f02", "marker": "o", "ls": "-", "lw": 1.0, "label": "centre, then remove random directions (mean, band = range over seeds)"},
    "top_uncentered": {"color": "#1f78b4", "marker": "s", "ls": "--", "lw": 1.2, "label": "remove top PCs without centring"},
}


def removal_positions(data):
    """Map each removal row to an x position: raw = 0, centred = 1, then one slot per d."""
    ds = sorted(int(d) for d in data.loc[data["stage"] == "removed", "d"].unique())
    slot = {d: 2 + i for i, d in enumerate(ds)}
    labels = ["raw", "centred"] + [str(d) for d in ds]

    def pos(row):
        if row["stage"] == "raw":
            return 0
        if row["stage"] == "centred":
            return 1
        return slot[int(row["d"])]

    return pos, labels


REMOVAL_PANELS = (
    ("cosine_rho", "removal", "cosine ρ"),
    ("gap", "removal", "gap (comparator − cosine)"),
    (None, "geo", None),
    ("mean_rand_cos", "geo", "mean cosine of random word pairs"),
)


def removal_curves(removal, removal_geo, dataset, out_dir, geometry_metric="pc1_share_x_d"):
    sub = removal[removal["dataset"] == dataset]
    if sub.empty:
        return None
    if "stage" not in sub:
        print("[plots] removal.csv has no 'stage' column (old format); rerun run_e3e5.py")
        return None
    pos, labels = removal_positions(sub)
    models = ordered(sub["model"])
    panels = [(col or geometry_metric, src, label or METRIC_LABELS.get(geometry_metric, geometry_metric)) for col, src, label in REMOVAL_PANELS]
    panels = list(dict((p[0], p) for p in panels).values())
    fig, axes = plt.subplots(len(panels), len(models), figsize=(3.8 * len(models), 2.6 * len(panels) + 1.0), squeeze=False, sharex=True, layout="constrained")
    for j, model in enumerate(models):
        frames = {"removal": sub[sub["model"] == model], "geo": removal_geo[removal_geo["model"] == model]}
        for i, (col, src, label) in enumerate(panels):
            ax = axes[i][j]
            data = frames[src]
            if col not in data:
                ax.set_visible(False)
                continue
            data = data.assign(x=data.apply(pos, axis=1))
            for method, st in REMOVAL_STYLES.items():
                part = data[data["method"] == method]
                if part.empty:
                    continue
                g = part.groupby("x")[col]
                mean, lo, hi = g.mean(), g.min(), g.max()
                ax.plot(mean.index, mean.values, marker=st["marker"], color=st["color"], ls=st["ls"], lw=st["lw"], ms=4, label=st["label"])
                if method == "random":
                    ax.fill_between(mean.index, lo.values, hi.values, color=st["color"], alpha=0.2)
                if method == "top" and col == "gap":
                    t = part.sort_values("x")
                    ax.fill_between(t["x"], t["gap_lo"], t["gap_hi"], color="black", alpha=0.12)
            ax.axvline(1.5, color="gray", lw=0.8, ls=":")
            if col in ("gap", "mean_rand_cos"):
                ax.axhline(0, color="gray", lw=0.7)
            if j == 0:
                ax.set_ylabel(label, fontsize=8)
            if i == 0:
                ax.set_title(model, fontsize=9)
            if i == len(panels) - 1:
                ax.set_xticks(range(len(labels)), labels, fontsize=8)
                ax.set_xlabel("step 1: subtract mean ┊ step 2: directions removed", fontsize=8)
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle(f"{dataset}: raw → centred (shared offset) → top PCs removed (dominant directions)", fontsize=11)
    return save(fig, out_dir, f"removal_{dataset}")


def gap_decomposition_plot(decomposition, dataset, out_dir):
    sub = decomposition[decomposition["dataset"] == dataset]
    if sub.empty:
        return None
    models = ordered(sub["model"])
    stages = [("raw", "raw vectors", "#bdbdbd"), ("centred", "after centring", "#6baed6"), ("top_removed", "after centring + top-d PC removal", "#08519c")]
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 3.0, 4.4), layout="constrained")
    width = 0.8 / len(stages)
    x = np.arange(len(models))
    for k, (stage, label, color) in enumerate(stages):
        part = sub.set_index("model").reindex(models)
        y = part[f"gap_{stage}"].to_numpy(dtype=float)
        err = [y - part[f"gap_{stage}_lo"].to_numpy(dtype=float), part[f"gap_{stage}_hi"].to_numpy(dtype=float) - y]
        ax.bar(x + (k - 1) * width, y, width, yerr=err, capsize=2, color=color, label=label, error_kw={"lw": 0.8})
    for xi, model in zip(x, models):
        r = sub[sub["model"] == model].iloc[0]
        if np.isfinite(r["share_centring"]):
            note = f"centring {100 * r['share_centring']:.0f}%\ntop-{int(r['d_top'])} PCs {100 * r['share_top_pcs']:.0f}%"
        else:
            note = "raw gap ≤ 0"
        ax.annotate(note, (xi, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x, models, fontsize=8)
    ax.set_ylabel("gap: comparator ρ − cosine ρ (95% CI)")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.35 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"{dataset}: how much of the raw gap does each step close? (d = dim/100)", fontsize=10)
    return save(fig, out_dir, f"gap_decomposition_{dataset}")


def norm_sweep_plot(sweep, dataset, out_dir):
    sub = sweep[sweep["dataset"] == dataset]
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    for model, g in sub.groupby("model", sort=False):
        g = g.sort_values("alpha")
        line = ax.plot(g["alpha"], g["rho"], marker="o", ms=3, label=model)
        ax.fill_between(g["alpha"], g["rho_lo"], g["rho_hi"], color=line[0].get_color(), alpha=0.15)
        best = g.loc[g["rho"].idxmax()]
        ax.plot(best["alpha"], best["rho"], marker="*", ms=12, color=line[0].get_color())
    ax.set_xlabel("α in cos(u,v) · (‖u‖·‖v‖)^α   (0 = cosine, 1 = dot product)")
    ax.set_ylabel("ρ (95% CI)")
    ax.legend(fontsize=8)
    ax.set_title(f"{dataset}: how much should vector length count? (★ = best α)", fontsize=10)
    return save(fig, out_dir, f"norm_sweep_{dataset}")


def make_e3e5(out_dir):
    out_dir = Path(out_dir)
    read = lambda name: pd.read_csv(out_dir / name)
    geometry, gaps, removal = read("geometry.csv"), read("gap.csv"), read("removal.csv")
    removal_geo, sweep, corr = read("removal_geometry.csv"), read("norm_sweep.csv"), read("geometry_vs_gap.csv")
    dec_path = out_dir / "gap_decomposition.csv"
    decomposition = pd.read_csv(dec_path) if dec_path.exists() else pd.DataFrame()
    primary = primary_metric(corr)
    fig_dir = out_dir / "figures"
    made = []
    for ds in ordered(gaps["dataset"]):
        made.append(scatter_gap(geometry, gaps, corr, ds, fig_dir, "gap_fixed"))
        made.append(scatter_gap(geometry, gaps, corr, ds, fig_dir, "gap_split"))
        made.append(removal_curves(removal, removal_geo, ds, fig_dir, geometry_metric=primary))
        if not decomposition.empty:
            made.append(gap_decomposition_plot(decomposition, ds, fig_dir))
        made.append(norm_sweep_plot(sweep, ds, fig_dir))
    made = [p for p in made if p is not None]
    print(f"[plots] {len(made)} figures -> {fig_dir}")
    return made