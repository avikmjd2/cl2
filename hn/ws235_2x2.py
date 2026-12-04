#!/usr/bin/env python3
"""Collect the WS-235 2 x 2 experiment (vectors x scores, identical 235 pairs) into one table.

Cells (results folders written by hindi_pipeline.py):
  A  cc.en.300, English words, English scores   FastText/results/ws235_A
  B  cc.en.300, English words, Hindi scores     FastText/results/ws235_B
  C  cc.hi.300, Hindi words,   English scores   FastText/results/ws235_C
  D  cc.hi.300, Hindi words,   Hindi scores     FastText/results/hin_ws353
Gap = vector Spearman rho - cosine rho on raw vectors; removal rows are d = 1 (random: mean of seeds).

Run from hn/:  python ws235_2x2.py   (writes comparison/ws235_2x2.csv)
"""
from pathlib import Path

import pandas as pd

HN = Path(__file__).resolve().parent
CELLS = {
    "A": ("cc.en.300", "English", HN / "FastText/results/ws235_A"),
    "B": ("cc.en.300", "Hindi", HN / "FastText/results/ws235_B"),
    "C": ("cc.hi.300", "English", HN / "FastText/results/ws235_C"),
    "D": ("cc.hi.300", "Hindi", HN / "FastText/results/hin_ws353"),
}


def cell_row(name, vectors, scores, folder):
    corr = pd.read_csv(folder / "correlations.csv", encoding="utf-8-sig")
    raw = corr[corr["preprocessing"] == "raw"].set_index("measure")
    rem = pd.read_csv(folder / "removal.csv")
    rem = rem.groupby(["method", "stage", "d"])["gap"].mean()
    s = raw.loc["spearman_vec"]
    return {
        "cell": name, "vectors": vectors, "scores": scores, "n_pairs": int(raw.loc["cosine", "n_used"]),
        "cosine_rho": raw.loc["cosine", "rho"], "spearman_vec_rho": s["rho"],
        "gap": s["diff_vs_cosine"], "gap_lo": s["diff_lo"], "gap_hi": s["diff_hi"], "verdict": s["verdict"],
        "gap_centred": rem[("top", "centred", 0)],
        "gap_top1_removed": rem[("top", "removed", 1)],
        "gap_random1_removed": rem[("random", "removed", 1)],
    }


def main():
    missing = [c for c, (_, _, f) in CELLS.items() if not (f / "correlations.csv").exists()]
    if missing:
        print(f"Not run yet: cell(s) {', '.join(missing)}")
    table = pd.DataFrame([cell_row(c, *v) for c, v in CELLS.items() if c not in missing])
    out = HN / "comparison" / "ws235_2x2.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not missing:
        g = table.set_index("cell")["gap"]
        print(f"\nGap grid (rows = vectors, columns = scores):\n"
              f"               English scores   Hindi scores\n"
              f"  cc.en.300    A {g['A']:+.3f}         B {g['B']:+.3f}\n"
              f"  cc.hi.300    C {g['C']:+.3f}         D {g['D']:+.3f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
