import argparse
import sys
from pathlib import Path

from embeddings import MODELS
from evaluate import EvalConfig, print_tables, run_evaluation
from measures import dense_measures
from plots import make_all
from preprocess import PREPROCESSORS
from wordsim_data import DATASETS, load_dataset

DEFAULT_MODELS = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d"]
DEFAULT_DATASETS = ["simlex999", "ws353", "ws353_sim", "ws353_rel"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Score word-similarity datasets with many measures and preprocessings.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    p.add_argument("--preprocess", nargs="+", default=["raw", "l2", "center", "abtt"])
    p.add_argument("--measures", nargs="+", default=dense_measures())
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--n-stats", type=int, default=10000)
    p.add_argument("--deltas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    p.add_argument("--bca-below", type=int, default=100)
    p.add_argument("--pairs", choices=["intersection", "per_model"], default="intersection")
    p.add_argument("--group", default="main")
    p.add_argument("--data-root", type=Path, default=Path("data/raw"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--out", type=Path, default=Path("results/glove"))
    p.add_argument("--focus-model", default=None)
    p.add_argument("--trend-x", default="dim")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--list", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        print("models:", ", ".join(MODELS))
        print("datasets:", ", ".join(DATASETS))
        print("preprocessings:", ", ".join(PREPROCESSORS), "(remove-type ones accept :d, e.g. abtt:5)")
        print("measures:", ", ".join(dense_measures()))
        return 0
    datasets = [load_dataset(name, args.data_root) for name in args.datasets]
    for ds in datasets:
        print(f"[dataset] {ds.name}: {len(ds)} pairs ({ds.info.get('n_dropped_words', 0)} dropped for multi-word items, {ds.info.get('n_duplicates', 0)} duplicates)")
    config = EvalConfig(
        preprocessings=tuple(args.preprocess),
        measures=tuple(args.measures),
        n_boot=args.boot,
        seed=args.seed,
        n_stats=args.n_stats,
        deltas=tuple(args.deltas),
        bca_below=args.bca_below,
        pairs=args.pairs,
        group=args.group,
    )
    out = run_evaluation(args.models, datasets, config, args.out, args.data_root, args.cache_dir, verbose=not args.quiet)
    if not args.quiet:
        print_tables(out["results"], out["diffs"])
        reference = out["results"][(out["results"]["measure"] == "cosine") & (out["results"]["preprocessing"] == "raw")]
        if not reference.empty:
            print("\nSanity check: compare these cosine/raw values with published numbers for the same models")
            print(reference[["model", "dataset", "n_used", "rho"]].to_string(index=False))
    print(f"\nEquivalence check: {'PASS' if out['equivalence_passed'] else 'FAIL - see equivalence_check.txt'}")
    if not args.no_plots:
        make_all(args.out, focus_model=args.focus_model, x=args.trend_x)
    return 0 if out["equivalence_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())