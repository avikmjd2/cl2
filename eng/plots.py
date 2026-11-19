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