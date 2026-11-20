import argparse
import sys
from pathlib import Path

from e3e5 import GeometryConfig, default_candidates, run_e3e5, summary_tables
from evaluate import EvalConfig
from geometry import GEOMETRY_METRICS, PRIMARY_METRIC
from plots import make_e3e5
from wordsim_data import load_dataset

DEFAULT_MODELS = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d"]
DEFAULT_DATASETS = ["simlex999", "ws353", "ws353_sim", "ws353_rel"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="E3 geometry vs gap, component removal, and E5 norm sweep.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    p.add_argument("--comparator", default="spearman_vec")
    p.add_argument("--candidates", nargs="+", default=list(default_candidates()))
    p.add_argument("--gap-preprocess", nargs="+", default=["raw"])
    p.add_argument("--removal-d", nargs="+", type=int, default=[1, 2, 3, 5, 10], help="directions removed after the raw and centred steps")
    p.add_argument("--no-uncentered-removal", action="store_true", help="skip the curve that removes top PCs without centring")
    p.add_argument("--random-seeds", type=int, default=5)
    p.add_argument("--primary-metric", choices=GEOMETRY_METRICS, default=PRIMARY_METRIC, help="geometry metric marked primary; choose before looking at the gap correlations")
    p.add_argument("--alphas", nargs="+", type=float, default=[round(0.1 * i, 1) for i in range(11)])
    p.add_argument("--splits", type=int, default=100)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--n-stats", type=int, default=10000)
    p.add_argument("--pairs", choices=["intersection", "per_model"], default="intersection")
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--out", type=Path, default=Path("results/e3e5"))
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    datasets = [load_dataset(name, args.data_root) for name in args.datasets]
    ev = EvalConfig(n_boot=args.boot, seed=args.seed, n_stats=args.n_stats, pairs=args.pairs)
    cfg = GeometryConfig(
        comparator=args.comparator,
        candidates=tuple(args.candidates),
        gap_preprocessings=tuple(args.gap_preprocess),
        removal_d=tuple(args.removal_d),
        uncentered_removal=not args.no_uncentered_removal,
        random_seeds=args.random_seeds,
        primary_metric=args.primary_metric,
        alphas=tuple(args.alphas),
        splits=args.splits,
        eval=ev,
    )
    out = run_e3e5(args.models, datasets, cfg, args.out, args.data_root, args.cache_dir, verbose=not args.quiet)
    report = summary_tables(out)
    (args.out / "summary.txt").write_text(report)
    print("\n" + report)
    if not args.no_plots:
        make_e3e5(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())