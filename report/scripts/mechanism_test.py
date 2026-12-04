"""Mechanism test: is the rank advantage caused by dominant directions that sit on a few coordinates?

Two controlled tests on the cached English vectors (no training).

1. Rotation. Multiply every vector by one random orthogonal matrix. Cosine is exactly unchanged,
   but a direction concentrated on a few coordinates gets spread over all of them. If the advantage
   of vector Spearman needs concentrated directions, the gap should shrink after rotation.

2. Injection. Start from vectors with no gap and add a meaningless shared direction w,
   x' = x + a_x w, with w spread evenly over k coordinates (|w| = 1) and a per-word coefficient
   a_x = c * mean_norm * (1 + 0.5 g_x), g_x ~ N(0, 1) fixed per word. The hypothesis predicts that
   cosine is hurt about equally for every k, while vector Spearman is hurt only when k is large,
   so the gap (vector Spearman - cosine) should fall as k grows.

Outputs: report/analysis/mechanism_rotation.csv, mechanism_injection.csv, mechanism_output.txt
Run from the repository root:  python report/scripts/mechanism_test.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
ENG = ROOT / "eng"
OUT = ROOT / "report" / "analysis"
sys.path.insert(0, str(ENG))

from embeddings import load_embedding  # noqa: E402
from preprocess import fit_preprocessor  # noqa: E402
from wordsim_data import load_dataset  # noqa: E402

MODELS = ["glove6b_50d", "glove6b_100d", "glove6b_200d", "glove6b_300d", "glove840b_300d",
          "fasttext_wiki_news_300d", "fasttext_wiki_news_sub_300d", "fasttext_cc_en_300", "word2vec_gnews_300d"]
DATASETS = ["simlex999", "ws353"]
N_STATS = 50000
SEEDS = range(5)
N_BOOT = 1000
lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


def cos_rows(U, V):
    return (U * V).sum(1) / (np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=1))


def spv_rows(U, V):
    a = rankdata(U, axis=1); b = rankdata(V, axis=1)
    a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def rho(h, s):
    return spearmanr(h, s).statistic


def boot_rho(h, s, idx):
    """Spearman rho on each bootstrap resample (rows of idx)."""
    rh = rankdata(h[idx], axis=1); rs = rankdata(s[idx], axis=1)
    rh -= rh.mean(1, keepdims=True); rs -= rs.mean(1, keepdims=True)
    return (rh * rs).sum(1) / (np.linalg.norm(rh, axis=1) * np.linalg.norm(rs, axis=1))


def pairs(emb, ds):
    keep = [i for i, (a, b) in enumerate(zip(ds.word1, ds.word2)) if a in emb and b in emb]
    words = sorted(set(ds.word1[keep]) | set(ds.word2[keep]))
    pos = {w: i for i, w in enumerate(words)}
    i1 = np.array([pos[w] for w in ds.word1[keep]]); i2 = np.array([pos[w] for w in ds.word2[keep]])
    return words, i1, i2, ds.score[keep]


def random_rotation(d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def rotation_test(datasets):
    say("=" * 100)
    say("1. Rotation: random orthogonal rotation of raw vectors (cosine unchanged; 5 rotations)")
    say("   gap = rho(vector Spearman) - rho(cosine); 'after' = mean over rotations;")
    say("   change CI: paired bootstrap over pairs (1000 resamples), using the first rotation")
    say("=" * 100)
    rows = []
    for m in MODELS:
        emb = load_embedding(m, ENG / "data/raw", ENG / "data/cache")
        for ds in datasets:
            words, i1, i2, h = pairs(emb, ds)
            X = emb.vectors(words)
            c = cos_rows(X[i1], X[i2]); s0 = spv_rows(X[i1], X[i2])
            after, cos_after, s_first = [], [], None
            for seed in SEEDS:
                Q = random_rotation(X.shape[1], 1000 + seed)
                Y = X @ Q
                cos_after.append(rho(h, cos_rows(Y[i1], Y[i2])))
                s1 = spv_rows(Y[i1], Y[i2])
                after.append(rho(h, s1))
                if s_first is None:
                    s_first = s1
            idx = np.random.default_rng(7).integers(0, len(h), size=(N_BOOT, len(h)))
            change = boot_rho(h, s_first, idx) - boot_rho(h, s0, idx)
            rc = rho(h, c)
            rows.append({"model": m, "dataset": ds.name, "n": len(h), "cosine": rc,
                         "cosine_after_max_change": float(np.max(np.abs(np.array(cos_after) - rc))),
                         "spv_before": rho(h, s0), "spv_after_mean": float(np.mean(after)),
                         "spv_after_min": float(np.min(after)), "spv_after_max": float(np.max(after)),
                         "gap_before": rho(h, s0) - rc, "gap_after_mean": float(np.mean(after)) - rc,
                         "change_lo": float(np.percentile(change, 2.5)), "change_hi": float(np.percentile(change, 97.5))})
        del emb
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "mechanism_rotation.csv", index=False)
    say(t.round(3).to_string(index=False))
    geo = pd.read_csv(OUT / "geometry_english.csv", index_col=0)
    for ds in DATASETS:
        s = t[t.dataset == ds].set_index("model")
        r = spearmanr(geo.loc[s.index, "pc1_ipr_x_d"], s.gap_before - s.gap_after_mean).statistic
        say(f"\n{ds}: Spearman r between IPR x d and the gap lost by rotation, 9 models: {r:+.2f}")
    return t


def word_noise(words, seed):
    """g_x ~ N(0, 1), fixed per word and seed (stable across runs and datasets)."""
    return np.array([np.random.default_rng([zlib.crc32(w.encode("utf-8")), seed]).standard_normal() for w in words])


def inject(X, g, k, c, mean_norm, seed):
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    coords = rng.choice(d, size=k, replace=False)
    w = np.zeros(d); w[coords] = rng.choice([-1.0, 1.0], size=k) / np.sqrt(k)
    a = c * mean_norm * (1 + 0.5 * g)
    return X + a[:, None] * w[None, :]


def injection_test(datasets):
    say("\n" + "=" * 100)
    say("2. Injection: add a shared, meaningless direction spread over k coordinates")
    say("   base vectors with no gap: word2vec GoogleNews (raw) and GloVe 6B 300d after removing 10 top PCs")
    say("   strength c in units of the mean vector length; 5 random directions per setting (mean shown)")
    say("=" * 100)
    rows = []
    for m, pre_spec in (("word2vec_gnews_300d", "raw"), ("glove6b_300d", "abtt:10")):
        emb = load_embedding(m, ENG / "data/raw", ENG / "data/cache")
        pre = fit_preprocessor(pre_spec, emb, N_STATS)
        mean_norm = float(np.linalg.norm(pre.transform(emb.frequent_matrix(N_STATS)), axis=1).mean())
        for ds in datasets:
            words, i1, i2, h = pairs(emb, ds)
            X = pre.transform(emb.vectors(words))
            base_c = rho(h, cos_rows(X[i1], X[i2])); base_s = rho(h, spv_rows(X[i1], X[i2]))
            rows.append({"base": f"{m} {pre_spec}", "dataset": ds.name, "c": 0.0, "k": 0, "cosine": base_c,
                         "spv": base_s, "gap": base_s - base_c})
            noise = {seed: word_noise(words, seed) for seed in SEEDS}
            for c in (0.5, 1.0, 2.0):
                for k in (1, 3, 10, 30, 100, 300):
                    cs, ss = [], []
                    for seed in SEEDS:
                        Y = inject(X, noise[seed], k, c, mean_norm, seed)
                        cs.append(rho(h, cos_rows(Y[i1], Y[i2]))); ss.append(rho(h, spv_rows(Y[i1], Y[i2])))
                    rows.append({"base": f"{m} {pre_spec}", "dataset": ds.name, "c": c, "k": k,
                                 "cosine": float(np.mean(cs)), "spv": float(np.mean(ss)),
                                 "gap": float(np.mean(ss) - np.mean(cs)),
                                 "gap_min": float(np.min(np.array(ss) - np.array(cs))),
                                 "gap_max": float(np.max(np.array(ss) - np.array(cs)))})
        del emb
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "mechanism_injection.csv", index=False)
    for (base, ds), s in t.groupby(["base", "dataset"], sort=False):
        say(f"\n-- {base} | {ds}  (baseline: cosine {s.cosine.iloc[0]:.3f}, vector Spearman {s.spv.iloc[0]:.3f}, gap {s.gap.iloc[0]:+.3f})")
        for col in ("cosine", "spv", "gap"):
            p = s[s.c > 0].pivot(index="c", columns="k", values=col)
            say(f"   {col} (rows c, columns k)")
            say(p.round(3).to_string())
    return t


def main():
    datasets = [load_dataset(d, ENG / "data/raw") for d in DATASETS]
    rotation_test(datasets)
    injection_test(datasets)
    (OUT / "mechanism_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
