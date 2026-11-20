from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

EPS = 1e-12


@dataclass(frozen=True)
class Measure:
    name: str
    fn: object
    kind: str
    family: str
    space: str = "dense"
    note: str = ""

    def raw(self, U, V):
        return self.fn(np.asarray(U, dtype=np.float64), np.asarray(V, dtype=np.float64))

    def score(self, U, V):
        values = self.raw(U, V)
        return values if self.kind == "similarity" else -values


MEASURES = {}


def register_measure(name, kind, family, space="dense", note=""):
    def wrap(fn):
        MEASURES[name] = Measure(name, fn, kind, family, space, note)
        return fn
    return wrap


def row_dot(U, V):
    return np.einsum("ij,ij->i", U, V)


def row_norm(X):
    return np.sqrt(row_dot(X, X))


def cos_rows(U, V):
    return row_dot(U, V) / np.maximum(row_norm(U) * row_norm(V), EPS)


def center_rows(X):
    return X - X.mean(axis=1, keepdims=True)


@register_measure("cosine", "similarity", "angular")
def cosine(U, V):
    return cos_rows(U, V)


@register_measure("cosine_distance", "distance", "angular")
def cosine_distance(U, V):
    return 1.0 - cos_rows(U, V)


@register_measure("angular", "distance", "angular")
def angular(U, V):
    return np.arccos(np.clip(cos_rows(U, V), -1.0, 1.0)) / np.pi


@register_measure("dot", "similarity", "angular")
def dot(U, V):
    return row_dot(U, V)


@register_measure("pearson", "similarity", "angular")
def pearson(U, V):
    return cos_rows(center_rows(U), center_rows(V))


@register_measure("euclidean", "distance", "minkowski")
def euclidean(U, V):
    return row_norm(U - V)


@register_measure("manhattan", "distance", "minkowski")
def manhattan(U, V):
    return np.abs(U - V).sum(axis=1)


@register_measure("chebyshev", "distance", "minkowski")
def chebyshev(U, V):
    return np.abs(U - V).max(axis=1)


@register_measure("spearman_vec", "similarity", "rank_robust")
def spearman_vec(U, V):
    return cos_rows(center_rows(rankdata(U, axis=1)), center_rows(rankdata(V, axis=1)))


def _kendall_tau_b_rows(U, V, chunk=64):
    """Kendall tau-b between the coordinates of each row of U and the same row of V."""
    n, d = U.shape
    i, j = np.triu_indices(d, k=1)
    n0 = len(i)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        su = np.sign(U[start:start + chunk, i] - U[start:start + chunk, j])
        sv = np.sign(V[start:start + chunk, i] - V[start:start + chunk, j])
        concord = (su * sv).sum(axis=1)
        ties_u = (su == 0).sum(axis=1)
        ties_v = (sv == 0).sum(axis=1)
        den = np.sqrt((n0 - ties_u) * (n0 - ties_v).astype(np.float64))
        out[start:start + chunk] = np.where(den > 0, concord / np.where(den > 0, den, 1.0), 0.0)
    return out


@register_measure("kendall_vec", "similarity", "rank_robust")
def kendall_vec(U, V):
    return _kendall_tau_b_rows(U, V)


@register_measure("canberra", "distance", "rank_robust")
def canberra(U, V):
    num = np.abs(U - V)
    den = np.abs(U) + np.abs(V)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0).sum(axis=1)


@register_measure(
    "braycurtis",
    "distance",
    "rank_robust",
    note="scipy definition sum|u-v|/sum|u+v|; unstable when sum|u+v| is near zero for signed vectors",
)
def braycurtis(U, V):
    return np.abs(U - V).sum(axis=1) / np.maximum(np.abs(U + V).sum(axis=1), EPS)


def dense_measures():
    return [name for name, m in MEASURES.items() if m.space == "dense"]


def get_measure(name):
    return MEASURES[name]