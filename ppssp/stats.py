# small statistics helpers

import numpy as np
from scipy.stats import kruskal
from scipy.stats import mannwhitneyu


def holm(pvals):

    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x[0]), float(x[0])) if len(x) else (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def describe(x):
    x = np.asarray(x, float)
    lo, hi = boot_ci(x)
    return dict(
        n=len(x),
        mean=float(x.mean()),
        std=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        median=float(np.median(x)),
        q1=float(np.percentile(x, 25)),
        q3=float(np.percentile(x, 75)),
        min=float(x.min()),
        max=float(x.max()),
        ci_lo=lo,
        ci_hi=hi,
    )


def pairwise_mwu(groups, pairs):
    """Mann-Whitney between algorithms (runs are not paired), Holm over the pairs, plus Kruskal-Wallis"""
    rows = []
    for a, b in pairs:
        try:
            p = float(mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue)
        except Exception:
            p = 1.0
        rows.append(dict(a=a, b=b, p_raw=p, cliffs_delta=cliffs_delta(groups[a], groups[b])))
    if rows:
        adj = holm([r["p_raw"] for r in rows])
        for r, q in zip(rows, adj):
            r["p_holm"] = float(q)
    try:
        kw = float(kruskal(*[groups[k] for k in groups]).pvalue)
    except Exception:
        kw = float("nan")
    return rows, kw


def mean_list(x):
    return [x] if isinstance(x, dict) else x


def min_instances_holm(m, alpha=0.05):

    n = 1
    while m * 2.0 * 0.5**n >= alpha:
        n += 1
    return n


def pct_diff(a, b):
    return 100.0 * (a - b) / b if (b not in (0, 0.0) and np.isfinite(b)) else float("nan")


def mean_metric(ms, key, per_project=False):
    ms = mean_list(ms)
    if per_project:
        return float(np.mean([m[key] / max(m["n_funded"], 1) for m in ms]))
    return float(np.mean([m[key] for m in ms]))
