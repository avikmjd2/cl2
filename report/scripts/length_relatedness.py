"""Does vector length carry relatedness information, and is it a frequency effect?

For each English model (raw vectors from the cache):
  len_freq    Spearman(vector length, frequency rank) over the 50K most frequent words
              (row index = frequency rank; positive = rarer words are longer)
  human_len   Spearman(human rating, |u||v|) per dataset
  human_freq  Spearman(human rating, pair frequency), pair frequency = minus the mean log rank
              of the two words (positive = frequent pairs rated higher)
  dot_minus_cos and its paired bootstrap interval are read from eng/results/models/diff_vs_cosine.csv.

Outputs: report/analysis/length_relatedness.csv, length_relatedness_output.txt
Run from the repository root:  python report/scripts/length_relatedness.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "eng"
OUT = ROOT / "report" / "analysis"
sys.path.insert(0, str(ENG))
from wordsim_data import load_dataset  # noqa: E402

MODELS = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d", "glove840b_300d",
          "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
DATASETS = ["ws353_rel", "ws353_sim", "simlex999"]


def main():
    data = {d: load_dataset(d, ENG / "data/raw") for d in DATASETS}
    diff = pd.read_csv(ENG / "results" / "models" / "diff_vs_cosine.csv")
    diff = diff[(diff.stat == "rho") & (diff.preprocessing == "raw") & (diff.measure == "dot")].set_index(["model", "dataset"])
    rows = []
    for m in MODELS:
        words = (ENG / "data/cache" / f"{m}.words.txt").read_text(encoding="utf-8").split("\n")
        M = np.load(ENG / "data/cache" / f"{m}.npy", mmap_mode="r")
        ix = {}
        for i, w in enumerate(words):
            ix.setdefault(w, i)
        n50 = np.linalg.norm(np.asarray(M[:50000], dtype=np.float64), axis=1)
        len_freq = spearmanr(n50, np.arange(len(n50))).statistic
        for d, D in data.items():
            keep = [i for i, (a, b) in enumerate(zip(D.word1, D.word2)) if a in ix and b in ix]
            h = D.score[keep]
            a = np.array([ix[w] for w in D.word1[keep]]); b = np.array([ix[w] for w in D.word2[keep]])
            lu = np.linalg.norm(np.asarray(M[a], dtype=np.float64), axis=1)
            lv = np.linalg.norm(np.asarray(M[b], dtype=np.float64), axis=1)
            pair_freq = -(np.log1p(a) + np.log1p(b)) / 2
            row = {"model": m, "dataset": d, "n": len(h), "len_freq": len_freq,
                   "human_len": spearmanr(h, lu * lv).statistic, "human_freq": spearmanr(h, pair_freq).statistic}
            if (m, d) in diff.index:
                r = diff.loc[(m, d)]
                row.update({"dot_minus_cos": r["diff"], "dot_lo": r["lo"], "dot_hi": r["hi"], "dot_p": r["p"]})
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "length_relatedness.csv", index=False)
    lines = ["Vector length, relatedness and frequency (raw vectors)", ""]
    for col in ("human_len", "human_freq", "dot_minus_cos"):
        lines += [col, t.pivot(index="model", columns="dataset", values=col).reindex(MODELS)[DATASETS].round(3).to_string(), ""]
    lines += ["len_freq (positive = rarer words are longer)", t.groupby("model").len_freq.first().reindex(MODELS).round(3).to_string(), ""]
    sig = t.dropna(subset=["dot_lo"])
    lines += ["dot vs cosine, cells with 95% interval above zero:",
              sig[sig.dot_lo > 0][["model", "dataset", "dot_minus_cos", "dot_lo", "dot_hi", "dot_p"]].round(3).to_string(index=False)]
    text = "\n".join(lines) + "\n"
    print(text)
    (OUT / "length_relatedness_output.txt").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
