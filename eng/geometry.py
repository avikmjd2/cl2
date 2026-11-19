import numpy as np

from preprocess import fit_preprocessor

GEOMETRY_METRICS = ("pc1_share", "top10_share", "pc1_share_uncentered", "mean_rand_cos")
PRIMARY_METRIC = "pc1_share"


def random_pairs(n, n_pairs, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, size=n_pairs)
    b = rng.integers(0, n - 1, size=n_pairs)
    b = b + (b >= a)
    return a, b


def geometry_stats(X, n_pairs=20000, seed=0, top=10):
    X = np.asarray(X, dtype=np.float64)
    centered = X - X.mean(axis=0)
    var_c = np.linalg.svd(centered, compute_uv=False) ** 2
    var_u = np.linalg.svd(X, compute_uv=False) ** 2
    norms = np.linalg.norm(X, axis=1)
    unit = X / np.maximum(norms, 1e-12)[:, None]
    a, b = random_pairs(len(X), n_pairs, seed)
    cos = np.einsum("ij,ij->i", unit[a], unit[b])
    return {
        "pc1_share": float(var_c[0] / var_c.sum()),
        "top10_share": float(var_c[:top].sum() / var_c.sum()),
        "pc1_share_uncentered": float(var_u[0] / var_u.sum()),
        "mean_rand_cos": float(cos.mean()),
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