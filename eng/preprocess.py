import numpy as np

EPS = 1e-12


def l2_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, EPS)


class Preprocessor:
    name = "base"

    def __init__(self, **params):
        self.params = params

    def fit(self, sample):
        return self

    def transform(self, X):
        raise NotImplementedError

    def label(self):
        return self.name

    def param_value(self):
        return None


class Raw(Preprocessor):
    name = "raw"

    def transform(self, X):
        return np.asarray(X, dtype=np.float64)


class L2(Preprocessor):
    name = "l2"

    def transform(self, X):
        return l2_rows(np.asarray(X, dtype=np.float64))


class Center(Preprocessor):
    name = "center"

    def fit(self, sample):
        self.mu = sample.mean(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64) - self.mu


class RemoveDirections(Preprocessor):
    name = "remove"

    def __init__(self, d=None, **params):
        super().__init__(d=d, **params)
        self.d = d

    def resolve_d(self, dim):
        return self.d if self.d is not None else max(1, int(round(dim / 100)))

    def directions(self, centered, d):
        raise NotImplementedError

    def fit(self, sample):
        self.mu = sample.mean(axis=0)
        centered = sample - self.mu
        self.d_used = min(self.resolve_d(sample.shape[1]), sample.shape[1] - 1)
        self.P = self.directions(centered, self.d_used)
        return self

    def transform(self, X):
        Xc = np.asarray(X, dtype=np.float64) - self.mu
        return Xc - (Xc @ self.P.T) @ self.P

    def label(self):
        return self.name if self.d is None else f"{self.name}:{self.d}"

    def param_value(self):
        return getattr(self, "d_used", self.d)


class ABTT(RemoveDirections):
    name = "abtt"

    def directions(self, centered, d):
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return vt[:d]


class TopUncentered(RemoveDirections):
    """Remove the top d directions of the raw (uncentred) vectors, without subtracting the mean.

    On raw vectors the top direction is close to the shared mean vector, so this curve shows
    whether removing one direction does the same job as centring.
    """

    name = "pcu"

    def fit(self, sample):
        self.mu = np.zeros(sample.shape[1])
        self.d_used = min(self.resolve_d(sample.shape[1]), sample.shape[1] - 1)
        _, _, vt = np.linalg.svd(sample, full_matrices=False)
        self.P = vt[: self.d_used]
        return self


class RandomRemoval(RemoveDirections):
    name = "random"

    def __init__(self, d=None, seed=0, **params):
        super().__init__(d=d, seed=seed, **params)
        self.seed = seed

    def directions(self, centered, d):
        rng = np.random.default_rng(self.seed)
        q, _ = np.linalg.qr(rng.standard_normal((centered.shape[1], d)))
        return q.T


PREPROCESSORS = {}


def register_preprocessor(cls):
    PREPROCESSORS[cls.name] = cls
    return cls


for _cls in (Raw, L2, Center, ABTT, TopUncentered, RandomRemoval):
    register_preprocessor(_cls)


def make_preprocessor(spec, seed=0):
    name, _, arg = str(spec).partition(":")
    if name not in PREPROCESSORS:
        raise KeyError(f"unknown preprocessing: {spec}")
    cls = PREPROCESSORS[name]
    if issubclass(cls, RemoveDirections):
        d = int(arg) if arg else None
        return cls(d=d, seed=seed) if cls is RandomRemoval else cls(d=d)
    return cls()


def fit_preprocessor(spec, embedding, n_stats, seed=0):
    pre = make_preprocessor(spec, seed=seed)
    return pre.fit(embedding.frequent_matrix(n_stats))