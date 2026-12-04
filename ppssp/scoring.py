# criteria weighting (CRITIC / entropy) and fuzzy TOPSIS scoring

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

from .config import CRITERIA, DIRECTIONS, MIN_CLUSTER_FOR_LOCAL, SCORE_VARIANTS, SHRINK_KAPPA


def direction_adjust(Xn):
    Xd = np.array(Xn, dtype=float, copy=True)
    neg = DIRECTIONS == -1
    Xd[:, neg] = 1.0 - Xd[:, neg]
    return Xd


def critic_weights(Xd):
    """CRITIC weights; zero-variance columns get a tiny sd, an all-zero result falls back to equal weights"""
    n, m = Xd.shape
    if n < 2:
        return np.full(m, 1.0 / m)
    sd = Xd.std(axis=0)
    sd = np.where(sd == 0, 1e-9, sd)
    C = np.nan_to_num(np.corrcoef(Xd, rowvar=False))
    np.fill_diagonal(C, 1.0)
    info = sd * (1.0 - C).sum(axis=1)
    s = info.sum()
    return info / s if s > 0 else np.full(m, 1.0 / m)


def entropy_weights(Xd):
    n, m = Xd.shape
    if n < 2:
        return np.full(m, 1.0 / m)
    P = Xd + 1e-12
    P = P / P.sum(axis=0, keepdims=True)
    e = -(P * np.log(P)).sum(axis=0) / np.log(n)
    d = 1.0 - e
    s = d.sum()
    return d / s if s > 0 else np.full(m, 1.0 / m)


def fuzzy_anchors(Xd, eps):

    return ((1 + eps) * Xd).max(axis=0), ((1 - eps) * Xd).min(axis=0)


def fuzzy_closeness(Xd, W, eps, FP, FN, agg="l1"):
    """vertex-method fuzzy TOPSIS closeness. agg='l1' sums the per-criterion distances, 'l2' is the usual euclidean form."""
    L, U = (1 - eps) * Xd, (1 + eps) * Xd

    def dist(ref):
        per = ((W * L - W * ref) ** 2 + (W * Xd - W * ref) ** 2 + (W * U - W * ref) ** 2) / 3.0
        return np.sqrt(per).sum(axis=1) if agg == "l1" else np.sqrt(per.sum(axis=1))

    dp, dm = dist(FP), dist(FN)
    den = dp + dm
    den = np.where(den == 0, 1e-9, den)
    return dm / den


class Scorer:
    """fit on a pool, then score it (or a subset) with the frozen scaler, clusters, weights and anchors"""

    def __init__(self, k, eps=0.10, random_state=42):
        self.k, self.eps, self.rs = k, eps, random_state

    def fit(self, df):
        X = df[CRITERIA].values.astype(float)
        self.scaler = MinMaxScaler().fit(X)
        Xn = self.scaler.transform(X)
        Xd = direction_adjust(Xn)
        self.Xd_train = Xd
        self.km = KMeans(n_clusters=self.k, random_state=self.rs, n_init=10).fit(Xn)
        lab = self.km.labels_
        self.w_global = critic_weights(Xd)
        self.w_entropy = entropy_weights(Xd)
        self.w_local = np.vstack(
            [
                critic_weights(Xd[lab == c]) if (lab == c).sum() >= MIN_CLUSTER_FOR_LOCAL else self.w_global
                for c in range(self.k)
            ]
        )
        self.FP, self.FN = fuzzy_anchors(Xd, self.eps)
        return self

    def _prep(self, df):
        Xn = self.scaler.transform(df[CRITERIA].values.astype(float))
        return Xn, direction_adjust(Xn), self.km.predict(Xn)

    def cluster_weight_table(self, scheme):

        K, M = self.w_local.shape
        if scheme == "critic_local":
            return self.w_local.copy()
        if scheme == "critic_global":
            return np.tile(self.w_global, (K, 1))
        if scheme == "equal":
            return np.full((K, M), 1.0 / M)
        if scheme == "critic_shrink":
            sizes = np.array([(self.km.labels_ == c).sum() for c in range(K)], float)
            lam = (sizes / (sizes + SHRINK_KAPPA))[:, None]
            return lam * self.w_local + (1.0 - lam) * self.w_global
        raise ValueError(scheme)

    def _weights(self, scheme, Xd, lab):
        N, M = Xd.shape
        if scheme == "critic_local":
            return self.w_local[lab]
        if scheme == "critic_global":
            return np.tile(self.w_global, (N, 1))
        if scheme == "equal":
            return np.full((N, M), 1.0 / M)
        if scheme == "entropy_global":
            return np.tile(self.w_entropy, (N, 1))
        if scheme == "critic_shrink":
            return self.cluster_weight_table("critic_shrink")[lab]
        if scheme == "critic_randpart":
            lr = np.random.RandomState(self.rs + 7).permutation(lab)
            ws = {
                c: (
                    critic_weights(Xd[lr == c]) if (lr == c).sum() >= MIN_CLUSTER_FOR_LOCAL else self.w_global
                )
                for c in np.unique(lr)
            }
            return np.vstack([ws[c] for c in lr])
        raise ValueError(scheme)

    def cc(self, Xd, lab, scheme, anchors, eps=None, agg="l1"):
        eps = self.eps if eps is None else eps
        W = self._weights(scheme, Xd, lab)
        if anchors == "global":
            FP, FN = (self.FP, self.FN) if eps == self.eps else fuzzy_anchors(self.Xd_train, eps)
        else:
            FP, FN = np.empty_like(Xd), np.empty_like(Xd)
            for c in np.unique(lab):
                m = lab == c
                FP[m], FN[m] = fuzzy_anchors(Xd[m], eps)
        return fuzzy_closeness(Xd, W, eps, FP, FN, agg)

    def score_variants(self, df, eps=None):
        _, Xd, lab = self._prep(df)
        out = {"cluster": lab}
        for name, (scheme, anch, agg) in SCORE_VARIANTS.items():
            out[name] = self.cc(Xd, lab, scheme, anch, eps, agg)
        out["SAW_local"] = (Xd * self.w_local[lab]).sum(axis=1)
        return out


def select_k(Xn, rs=42, kmax=8):
    sil = {}
    for k in range(2, min(kmax + 1, len(Xn))):
        lab = KMeans(k, random_state=rs, n_init=10).fit_predict(Xn)
        sil[k] = float(silhouette_score(Xn, lab)) if len(set(lab)) > 1 else -1.0
    best, best_s = None, -2.0
    for k, s in sil.items():
        if s > best_s:
            best, best_s = k, s
    return best, sil


def score_projects(df, k=None, eps=0.10, rs=42):
    """returns (scored frame, K, silhouette per K, fitted scorer)"""
    df = df.reset_index(drop=True).copy()
    sil = None
    if k is None:
        Xn = MinMaxScaler().fit_transform(df[CRITERIA].values.astype(float))
        k, sil = select_k(Xn, rs)
    sc = Scorer(k, eps, rs).fit(df)
    out = df.copy()
    for name, v in sc.score_variants(df).items():
        out[name] = v
    return out, k, sil, sc
