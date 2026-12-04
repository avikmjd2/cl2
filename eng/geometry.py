import numpy as np

from preprocess import fit_preprocessor

# pc1_share and top10_share have a floor that depends on dimension (1/d and 10/d in a perfectly
# even space), so they shrink with d even when the shape does not change. The *_x_d versions divide
# by that floor (1 = perfectly even, larger = more lopsided), and eff_rank_ratio is the fraction of
# dimensions the space actually uses (1 = perfectly even, smaller = more lopsided). mean_rand_cos is
# 0 in an even space at any d, so it needs no correction.
GEOMETRY_METRICS = (
    "pc1_share_x_d",
    "top10_share_x_d",
    "eff_rank_ratio",
    "mean_rand_cos",
    "pc1_share",
    "top10_share",
    "pc1_share_uncentered",
    # Coordinate-level ("rogue dimension", Timkey & van Schijndel 2021). Added after the RG-65 check showed
    # that the fastText models have a larger pc1_share_x_d than GloVe but no rank advantage, so these are
    # exploratory, not pre-registered. Vector Spearman ranks coordinates, so what should matter is whether a
    # few individual coordinates dominate, not whether one direction (spread over many coordinates) does.
    "rogue_cc_top1",
    "coord_share_x_d",
    "pc1_ipr_x_d",
)
DIMENSION_ADJUSTED = ("pc1_share_x_d", "top10_share_x_d", "eff_rank_ratio", "mean_rand_cos")
PRIMARY_METRIC = "pc1_share_x_d"


def random_pairs(n, n_pairs, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, size=n_pairs)
    b = rng.integers(0, n - 1, size=n_pairs)
    b = b + (b >= a)
    return a, b


def geometry_stats(X, n_pairs=20000, seed=0, top=10):
    X = np.asarray(X, dtype=np.float64)
    centered = X - X.mean(axis=0)
    _, sing, vt = np.linalg.svd(centered, full_matrices=False)
    var_c = sing ** 2
    var_u = np.linalg.svd(X, compute_uv=False) ** 2
    norms = np.linalg.norm(X, axis=1)
    unit = X / np.maximum(norms, 1e-12)[:, None]
    a, b = random_pairs(len(X), n_pairs, seed)
    contrib = unit[a] * unit[b]                  # per-coordinate terms of cosine, one row per random pair
    cos = contrib.sum(axis=1)
    cc = contrib.mean(axis=0)                    # Timkey's CC_i: coordinate i's share of the expected cosine
    dim = X.shape[1]
    coord_energy = (unit ** 2).mean(axis=0)      # sums to 1 over coordinates
    v1 = vt[0]
    share = var_c / var_c.sum()
    pc1 = float(share[0])
    topk = float(share[:top].sum())
    p = share[share > 0]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    return {
        "pc1_share_x_d": pc1 * dim,
        "top10_share_x_d": topk * dim / min(top, dim),
        "eff_rank_ratio": eff_rank / dim,
        "eff_rank": eff_rank,
        "pc1_share": pc1,
        "top10_share": topk,
        "pc1_share_uncentered": float(var_u[0] / var_u.sum()),
        "mean_rand_cos": float(cos.mean()),
        "rogue_cc_top1": float(np.abs(cc).max()),           # largest single-coordinate contribution to E[cos]
        "rogue_cc_top1_dim": int(np.abs(cc).argmax()),
        "coord_share_x_d": float(coord_energy.max() * dim),  # 1 = every coordinate carries equal length
        "pc1_ipr_x_d": float((v1 ** 4).sum() * dim),         # 1 = top PC spread over all coordinates, dim = on one
        "mean_rand_cos_sd": float(cos.std()),
        "mean_norm": float(norms.mean()),
        "norm_cv": float(norms.std() / max(norms.mean(), 1e-12)),
        "n_words": int(len(X)),
    }


def embedding_geometry(embedding, n_words, preprocessing="raw", n_pairs=20000, seed=0):
    sample = embedding.frequent_matrix(n_words)
    pre = fit_preprocessor(preprocessing, embedding, n_words, seed=seed)
    stats = geometry_stats(pre.transform(sample), n_pairs=n_pairs, seed=seed)
    stats["preprocessing"] = preprocessing
    stats["preprocess_param"] = pre.param_value()
    return stats