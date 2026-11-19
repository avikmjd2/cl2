import hashlib

import numpy as np
from scipy.stats import norm, rankdata

Z95 = 1.959963984540054


def stable_seed(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:16], 16) % (2**32)


def delta_label(d):
    return "acc_d" + f"{d:g}".replace(".", "p")


def delta_value(label):
    return float(label[len("acc_d"):].replace("p", "."))


class Resampler:
    def __init__(self, n, n_boot, seed, jackknife=False):
        rng = np.random.default_rng(seed)
        self.n = n
        self.n_boot = n_boot
        self.idx = rng.integers(0, n, size=(n_boot, n))
        self.counts = np.zeros((n_boot, n), dtype=np.float32)
        rows = np.repeat(np.arange(n_boot), n)
        np.add.at(self.counts, (rows, self.idx.ravel()), 1.0)
        self.jackknife = jackknife
        if jackknife:
            full = np.arange(n)
            self.jack_idx = np.stack([np.delete(full, i) for i in range(n)])
            self.jack_counts = (1.0 - np.eye(n)).astype(np.float32)


def rank_rows(X):
    return rankdata(X, axis=1)


def corr_rows(A, B):
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt((A * A).sum(axis=1) * (B * B).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * B).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def quad_form(C, A):
    return ((C @ A) * C).sum(axis=1, dtype=np.float64)


class PairStatistics:
    def __init__(self, human, resampler, deltas=(0.0, 0.5, 1.0, 2.0), se=None, se_alt=None):
        self.h = np.asarray(human, dtype=np.float64)
        self.n = len(self.h)
        self.rs = resampler
        dh = self.h[:, None] - self.h[None, :]
        self.hsign = np.sign(dh).astype(np.float32)
        tie_h = (dh == 0).astype(np.float32)
        self.masks = {}
        for d in deltas:
            self.masks[delta_label(d)] = (np.abs(dh) > d).astype(np.float32)
        for label, values in (("acc_noise", se), ("acc_noise_alt", se_alt)):
            if values is not None and np.isfinite(values).any():
                v = np.asarray(values, dtype=np.float64)
                tol = Z95 * np.sqrt(v[:, None] ** 2 + v[None, :] ** 2)
                with np.errstate(invalid="ignore"):
                    self.masks[label] = (np.abs(dh) > tol).astype(np.float32)
        self.masks64 = {k: m.astype(np.float64) for k, m in self.masks.items()}
        self.stat_names = ["rho", "tau_b"] + list(self.masks)
        self.h_ranks = self.batch_apply(lambda idx: rank_rows(self.h[idx]))
        self.tie_h_q = self.batch_quad(tie_h)
        self.mask_totals = {k: self.batch_quad(m) for k, m in self.masks.items()}

    def views(self):
        out = {"point": (np.arange(self.n)[None, :], np.ones((1, self.n), dtype=np.float32))}
        out["boot"] = (self.rs.idx, self.rs.counts)
        if self.rs.jackknife:
            out["jack"] = (self.rs.jack_idx, self.rs.jack_counts)
        return out

    def batch_apply(self, fn):
        return {k: fn(idx) for k, (idx, _) in self.views().items()}

    def batch_quad(self, A):
        A64 = A.astype(np.float64)
        out = {}
        for k, (_, C) in self.views().items():
            out[k] = quad_form(C.astype(np.float64), A64) if k == "point" else quad_form(C, A)
        return out

    def compute(self, s):
        s = np.asarray(s, dtype=np.float64)
        ds = s[:, None] - s[None, :]
        ssign = np.sign(ds).astype(np.float32)
        K = self.hsign * ssign
        K64 = K.astype(np.float64)
        has_ties = bool((ssign == 0).sum() > self.n)
        tie_s = (ds == 0).astype(np.float32) if has_ties else None
        tie_s64 = tie_s.astype(np.float64) if has_ties else None
        result = {name: {} for name in self.stat_names}
        n_cmp = {}
        for view, (idx, C) in self.views().items():
            Cv = C.astype(np.float64) if view == "point" else C
            Kv = K64 if view == "point" else K
            Tv = tie_s64 if view == "point" else tie_s
            result["rho"][view] = corr_rows(rank_rows(s[idx]), self.h_ranks[view])
            m = Cv.sum(axis=1, dtype=np.float64)
            n0 = m * (m - 1) / 2
            n1 = 0.5 * (self.tie_h_q[view] - m)
            if tie_s is not None:
                n2 = 0.5 * (quad_form(Cv, Tv) - m)
            else:
                n2 = np.zeros_like(m)
            cd = 0.5 * quad_form(Cv, Kv)
            with np.errstate(invalid="ignore", divide="ignore"):
                result["tau_b"][view] = cd / np.sqrt((n0 - n1) * (n0 - n2))
            for name, M in self.masks.items():
                total = 0.5 * self.mask_totals[name][view]
                Mv = self.masks64[name] if view == "point" else M
                a_minus_d = 0.5 * quad_form(Cv, Mv * Kv)
                if tie_s is not None:
                    ties = 0.5 * quad_form(Cv, Mv * Tv)
                else:
                    ties = np.zeros_like(total)
                agree = (total - ties + a_minus_d) / 2
                with np.errstate(invalid="ignore", divide="ignore"):
                    result[name][view] = (agree + 0.5 * ties) / total
                if view == "point":
                    n_cmp[name] = int(round(total[0]))
        for name in self.stat_names:
            result[name]["point"] = float(result[name]["point"][0])
        return result, n_cmp


class RankCorrelation:
    def __init__(self, human, resampler):
        self.h = np.asarray(human, dtype=np.float64)
        self.n = len(self.h)
        self.rs = resampler
        self.views = {"point": np.arange(self.n)[None, :], "boot": resampler.idx}
        if resampler.jackknife:
            self.views["jack"] = resampler.jack_idx
        self.h_ranks = {k: rank_rows(self.h[idx]) for k, idx in self.views.items()}

    def __call__(self, s):
        s = np.asarray(s, dtype=np.float64)
        out = {k: corr_rows(rank_rows(s[idx]), self.h_ranks[k]) for k, idx in self.views.items()}
        out["point"] = float(out["point"][0])
        return out

    def on_subset(self, s, index):
        index = np.asarray(index)
        a = rank_rows(np.asarray(s, dtype=np.float64)[index][None, :])
        b = rank_rows(self.h[index][None, :])
        return float(corr_rows(a, b)[0])


def summarise(stat, use_bca, alpha=0.05):
    (lo, hi), method = interval(stat, use_bca, alpha)
    return {"value": stat["point"], "lo": lo, "hi": hi, "ci_method": method}


def percentile_ci(boot, alpha=0.05):
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return np.nan, np.nan
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def bca_ci(boot, point, jack, alpha=0.05):
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    jack = np.asarray(jack, dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    if boot.size == 0 or not np.isfinite(point):
        return np.nan, np.nan
    if np.ptp(boot) == 0:
        return float(boot[0]), float(boot[0])
    prop = (boot < point).mean() + 0.5 * (boot == point).mean()
    prop = min(max(prop, 1.0 / (boot.size + 1)), boot.size / (boot.size + 1))
    z0 = norm.ppf(prop)
    diff = jack.mean() - jack
    den = 6.0 * (diff**2).sum() ** 1.5
    a = (diff**3).sum() / den if den > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(q)
        adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(float(np.percentile(boot, 100 * adj)))
    return out[0], out[1]


def interval(stat, use_bca, alpha=0.05):
    if use_bca and "jack" in stat:
        return bca_ci(stat["boot"], stat["point"], stat["jack"], alpha), "bca"
    return percentile_ci(stat["boot"], alpha), "percentile"


def paired_difference(stat_a, stat_b, use_bca, alpha=0.05):
    diff = {"point": stat_a["point"] - stat_b["point"], "boot": stat_a["boot"] - stat_b["boot"]}
    if "jack" in stat_a and "jack" in stat_b:
        diff["jack"] = stat_a["jack"] - stat_b["jack"]
    (lo, hi), method = interval(diff, use_bca, alpha)
    d = diff["boot"][np.isfinite(diff["boot"])]
    if d.size == 0 or np.all(d == 0):
        p = 1.0
    else:
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    if np.isfinite(lo) and lo > 0:
        verdict = "better"
    elif np.isfinite(hi) and hi < 0:
        verdict = "worse"
    else:
        verdict = "tie"
    return {"diff": float(diff["point"]), "lo": lo, "hi": hi, "p": p, "verdict": verdict, "ci_method": method}


def holm(pvalues):
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted