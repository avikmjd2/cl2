#!/usr/bin/env python3
"""Checks on the Hindi datasets against their English originals.

Uses the hand-made pair mappings in hn/Dataset/mappings/:
  hin_rg63_to_rg65.csv     Hin-RG63 -> English RG-65 (same order; midday-noon and cock-rooster are missing)
  hin_ws353_to_ws353.csv   Hin-WS353 -> English WordSim-353 (row of eng/data/raw/wordsim353/combined.csv)
Each row also has both scores and a note on doubtful translations.

1. Score transfer: how well do the Hindi human scores agree with the English scores of the
   same pairs? This bounds how far "translate the English pairs and keep the English scores"
   (silver data) could be trusted.
2. Which WordSim-353 pairs the Hindi file dropped, and whether the dropped pairs differ
   (English score, similarity vs relatedness subset, proper nouns, RG/MC pairs, duplicates).

Run from the repository root or from hn/:
  python hn/dataset_checks.py
WordSim-353 (for the dropped-pair analysis) must be in eng/data/raw/ (python eng/download_data.py).
Writes hn/dataset_checks/: summary.txt, rg63_vs_rg65.csv, ws353_vs_hindi.csv, ws353_dropped.csv.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr

HN_DIR = Path(__file__).resolve().parent
ROOT = HN_DIR.parent
MAP_DIR = HN_DIR / "Dataset" / "mappings"
WS_DIR = ROOT / "eng" / "data" / "raw" / "wordsim353"
SIMREL_DIR = ROOT / "eng" / "data" / "raw" / "wordsim353_simrel" / "wordsim353_sim_rel"
OUT_DIR = HN_DIR / "dataset_checks"
N_BOOT, SEED = 10000, 2025


def boot_spearman(x, y):
    """Spearman rho with a percentile bootstrap 95% CI over pairs."""
    rng = np.random.default_rng(SEED)
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    boots = [spearmanr(x[i], y[i]).statistic for i in idx]
    return spearmanr(x, y).statistic, *np.nanpercentile(boots, [2.5, 97.5])


def transfer_block(df, hcol, ecol, label, lines):
    rho, lo, hi = boot_spearman(df[hcol], df[ecol])
    r = pearsonr(df[hcol], df[ecol]).statistic
    lines.append(f"{label}: n = {len(df)}, Spearman rho = {rho:.3f} [{lo:.3f}, {hi:.3f}], Pearson r = {r:.3f}")
    # Rank disagreement on a common 0-1 rank scale
    df = df.assign(hindi_rank=rankdata(df[hcol]) / len(df), english_rank=rankdata(df[ecol]) / len(df))
    df["rank_diff"] = df["hindi_rank"] - df["english_rank"]
    return df


def show(df, cols, k, lines):
    top = df.reindex(df["rank_diff"].abs().sort_values(ascending=False).index).head(k)
    lines.append(top[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def read_pairs(path, delimiter, header):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    rows = rows[1:] if header else rows
    return {frozenset((a.lower(), b.lower())) for a, b, *_ in rows if a}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    lines = ["Hindi datasets vs their English originals", "=" * 42, ""]

    # 1. Score transfer
    lines.append("1. Agreement of Hindi and English human scores on the same (translated) pairs")
    rg = pd.read_csv(MAP_DIR / "hin_rg63_to_rg65.csv", encoding="utf-8")
    rg = transfer_block(rg, "hindi_score_0_4", "english_score_0_4", "  Hin-RG63 vs RG-65   ", lines)
    ws = pd.read_csv(MAP_DIR / "hin_ws353_to_ws353.csv", encoding="utf-8")
    ws = transfer_block(ws, "hindi_score_0_10", "english_score_0_10", "  Hin-WS353 vs WS-353 ", lines)
    flagged = ws["note"].fillna("").str.contains("mistranslation")
    clean = ws[~flagged]
    rho, lo, hi = boot_spearman(clean["hindi_score_0_10"], clean["english_score_0_10"])
    lines.append(f"  Hin-WS353 without the {flagged.sum()} flagged mistranslations: rho = {rho:.3f} [{lo:.3f}, {hi:.3f}]")
    lines.append(f"  Mean score (0-10): Hindi {ws['hindi_score_0_10'].mean():.2f}, "
                 f"English {ws['english_score_0_10'].mean():.2f} on the same pairs")

    cols_rg = ["hindi_word1", "hindi_word2", "english_word1", "english_word2",
               "hindi_score_0_4", "english_score_0_4", "rank_diff", "note"]
    cols_ws = ["hindi_word1", "hindi_word2", "english_word1", "english_word2",
               "hindi_score_0_10", "english_score_0_10", "rank_diff", "note"]
    lines += ["", "  Largest rank disagreements, Hin-RG63 (rank_diff = Hindi rank - English rank, 0-1 scale):"]
    show(rg, cols_rg, 8, lines)
    lines += ["", "  Largest rank disagreements, Hin-WS353:"]
    show(ws, cols_ws, 12, lines)
    rg.to_csv(OUT_DIR / "rg63_vs_rg65.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # 2. Dropped WordSim-353 pairs
    lines += ["", "2. Which WordSim-353 pairs are missing from Hin-WS353"]
    en = pd.read_csv(WS_DIR / "combined.csv", encoding="utf-8")
    en.columns = ["english_word1", "english_word2", "english_score_0_10"]
    en["en_index"] = range(len(en))
    sim = read_pairs(SIMREL_DIR / "wordsim_similarity_goldstandard.txt", "\t", False)
    rel = read_pairs(SIMREL_DIR / "wordsim_relatedness_goldstandard.txt", "\t", False)
    key = [frozenset((a.lower(), b.lower())) for a, b in zip(en["english_word1"], en["english_word2"])]
    seen, dup = set(), []
    for k in key:
        dup.append(k in seen)
        seen.add(k)
    en["kept"] = en["en_index"].isin(ws["en_index"])
    en["in_sim_subset"] = [k in sim for k in key]
    en["in_rel_subset"] = [k in rel for k in key]
    en["proper_noun"] = [a[:1].isupper() or b[:1].isupper() for a, b in zip(en["english_word1"], en["english_word2"])]
    en["identical_words"] = [a.lower() == b.lower() for a, b in zip(en["english_word1"], en["english_word2"])]
    en["repeat_of_earlier_pair"] = dup
    en["rg_mc_block"] = en["en_index"].between(66, 95)  # rows 66-95 of combined.csv are the MC-30 / RG pairs

    kept, dropped = en[en["kept"]], en[~en["kept"]]
    lines.append(f"  kept {len(kept)}, dropped {len(dropped)} of {len(en)}")
    p = mannwhitneyu(kept["english_score_0_10"], dropped["english_score_0_10"]).pvalue
    lines.append(f"  English score: kept mean {kept['english_score_0_10'].mean():.2f}, "
                 f"dropped mean {dropped['english_score_0_10'].mean():.2f} (Mann-Whitney p = {p:.3f})")
    for col, label in [("in_sim_subset", "in the similarity subset"), ("in_rel_subset", "in the relatedness subset"),
                       ("proper_noun", "contain a proper noun"), ("identical_words", "are the same word twice"),
                       ("repeat_of_earlier_pair", "repeat an earlier pair"),
                       ("rg_mc_block", "are in the MC-30/RG block (rows 66-95)")]:
        lines.append(f"  {label:42s} kept {kept[col].mean():6.1%}   dropped {dropped[col].mean():6.1%}")
    lines.append(f"  Dropped pairs with none of the above reasons: "
                 f"{(~dropped[['proper_noun', 'identical_words', 'repeat_of_earlier_pair', 'rg_mc_block']].any(axis=1)).sum()}")
    dropped.drop(columns="kept").to_csv(OUT_DIR / "ws353_dropped.csv", index=False, encoding="utf-8-sig")

    ws = ws.merge(en[["en_index", "in_sim_subset", "in_rel_subset"]], on="en_index", how="left")
    for col, label in [("in_sim_subset", "similarity"), ("in_rel_subset", "relatedness")]:
        sub = ws[ws[col]]
        rho, lo, hi = boot_spearman(sub["hindi_score_0_10"], sub["english_score_0_10"])
        lines.append(f"  Hindi vs English scores on the kept {label} pairs: n = {len(sub)}, rho = {rho:.3f} [{lo:.3f}, {hi:.3f}]")
    ws.to_csv(OUT_DIR / "ws353_vs_hindi.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
