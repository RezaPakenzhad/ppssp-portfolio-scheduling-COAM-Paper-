# figures

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

from .config import ALGOS, CRITERIA, CRIT_CORR_WARN, SCORE_VARIANTS, log
from .stats import mean_list

matplotlib.use("Agg")


def save_fig(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, "figures", name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def safe_plot(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:
        log(f"  (figure skipped: {fn.__name__}: {e})")
        plt.close("all")


def try_call(fn, *a, **k):

    try:
        return fn(*a, **k)
    except Exception as e:
        log(f"  (optional analysis skipped: {fn.__name__}: {e})")
        return None


def grid_curve(hist, grid, base):
    xs = np.array([h[0] for h in hist], float)
    ys = np.array([h[1] for h in hist], float)
    out = np.full(len(grid), base, float)
    if len(xs):
        pos = np.searchsorted(xs, grid, side="right") - 1
        ok = pos >= 0
        out[ok] = ys[pos[ok]]
    return out


def fig_criteria(crit, out_dir, label):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(crit["corr_dir"], annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax, cbar=True)
    ax.set_title("Direction-adjusted criteria correlations (|r|>%.2f flags redundancy)" % CRIT_CORR_WARN)
    save_fig(fig, out_dir, f"{label}_criteria_corr.png")


def fig_clusters(df_scored, K, sil, out_dir, label):
    X = MinMaxScaler().fit_transform(df_scored[CRITERIA].values.astype(float))
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:2].T
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    if sil:
        ax[0].plot(list(sil.keys()), list(sil.values()), "o-")
        ax[0].axvline(K, ls="--", c="grey")
    ax[0].set_xlabel("K")
    ax[0].set_ylabel("mean silhouette")
    ax[0].set_title("Silhouette sweep")
    for c in sorted(df_scored["cluster"].unique()):
        m = df_scored["cluster"].values == c
        ax[1].scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.6, label=f"cluster {c}")
    ax[1].set_title("K-means partition (PCA projection of the 7 criteria)")
    ax[1].legend()
    save_fig(fig, out_dir, f"{label}_clusters.png")


def fig_algorithms(algos, baselines, best_greedy, out_dir, label):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].boxplot([algos[a]["scores"] for a in ALGOS])
    ax[0].set_xticklabels(ALGOS)
    ax[0].axhline(baselines["Greedy_CC"]["objective"], c="r", ls="--", label="Greedy_CC")
    ax[0].axhline(max(b["objective"] for b in baselines.values()), c="g", ls=":", label="strongest greedy")
    ax[0].set_title("Scalar objective (CC + synergy)")
    ax[0].legend()
    ax[1].boxplot([[m["native_value"] for m in algos[a]["metrics"]] for a in ALGOS])
    ax[1].set_xticklabels(ALGOS)
    ax[1].axhline(baselines["Greedy_CC"]["native_value"], c="r", ls="--", label="Greedy_CC")
    ax[1].axhline(baselines[best_greedy]["native_value"], c="g", ls=":", label=f"best greedy ({best_greedy})")
    ax[1].set_title("Neutral metric: native benchmark value")
    ax[1].legend(fontsize=8)
    save_fig(fig, out_dir, f"{label}_algorithms.png")


def fig_convergence(algos, base, max_evals, out_dir, label):
    grid = np.linspace(0, max_evals, 120)
    fig, ax = plt.subplots(figsize=(8, 5))
    for a in ALGOS:
        C = np.array([grid_curve(h, grid, base) for h in algos[a]["histories"]])
        mu, sd = C.mean(axis=0), C.std(axis=0)
        ax.plot(grid, mu, label=a)
        ax.fill_between(grid, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("best objective so far")
    ax.legend()
    ax.set_title("Convergence (mean ± sd over runs)")
    save_fig(fig, out_dir, f"{label}_convergence.png")


def fig_weighting(wab, out_dir, label):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, metric in enumerate(("native_value", "equal_util")):
        ax[k].boxplot([[m[metric] for m in wab[v]["metrics"]] for v in SCORE_VARIANTS])
        ax[k].set_xticklabels([v.replace("CC_", "") for v in SCORE_VARIANTS])
        ax[k].set_title(f"Weighting ablation on neutral metric: {metric}")
        ax[k].tick_params(axis="x", rotation=20)
    save_fig(fig, out_dir, f"{label}_weighting.png")


def fig_decomposition(decomp, out_dir, label):
    arms = [
        "greedy_cc",
        "init_greedy",
        "opt_cc_no_synergy",
        "opt_cc_synergy",
        "opt_native_value",
        "greedy_shuffled",
        "opt_shuffled",
    ]
    mu = [np.mean([m["native_value"] for m in mean_list(decomp[a]["metrics"])]) for a in arms]
    sd = [np.std([m["native_value"] for m in mean_list(decomp[a]["metrics"])]) for a in arms]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(
        range(len(arms)),
        mu,
        yerr=sd,
        capsize=4,
        color=["#9aa5b1", "#b7c4d1", "#6fa8dc", "#2f6db3", "#7fb77e", "#c9a0a0", "#d97777"],
    )
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=20)
    ax.set_ylabel("native value (neutral metric)")
    ax.set_title("Signal decomposition")
    save_fig(fig, out_dir, f"{label}_decomposition.png")


def fig_budget(budget, out_dir, label):
    ms = sorted(budget)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ms, [budget[m]["greedy_cc"] for m in ms], "s-", label="Greedy_CC")
    ax.plot(ms, [budget[m]["best_greedy"] for m in ms], "^-", label="best greedy variant")
    ax.errorbar(
        ms,
        [np.mean(budget[m]["algo_scores"]) for m in ms],
        yerr=[np.std(budget[m]["algo_scores"]) for m in ms],
        fmt="o-",
        label="metaheuristic (mean ± sd)",
    )
    ax.set_xlabel("budget multiplier")
    ax.set_ylabel("objective")
    ax.legend()
    save_fig(fig, out_dir, f"{label}_budget.png")


def fig_nsga(nsga, out_dir, label):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, e in nsga.items():
        g, s = zip(*e["history"])
        ax[0].plot(g, s, label=name)
        ax[0].axhline(e["pop"], c="grey", ls=":")
    ax[0].set_xlabel("generation")
    ax[0].set_ylabel("non-dominated front size")
    ax[0].legend()
    e = nsga["2obj"]
    ax[1].scatter(e["front_objs"][:, 0], e["front_objs"][:, 1], s=10, label="NSGA-II front")
    ax[1].scatter(
        [e["best_algo_point"][0]],
        [e["best_algo_point"][1]],
        marker="*",
        s=200,
        c="r",
        label="best scalarised schedule",
    )
    ax[1].set_xlabel("total value incl. synergy (max)")
    ax[1].set_ylabel("total risk (min)")
    ax[1].set_title(f"dominated by front: {e['best_algo_dominated_by_front']}")
    ax[1].legend()
    save_fig(fig, out_dir, f"{label}_nsga.png")


def fig_rank_reversal(rr, out_dir, label):
    df = pd.DataFrame(rr["rows"])
    if df.empty:
        return
    df["scn"] = df["scenario"] + df["arg"].apply(lambda a: "" if a is None else f":{a}")
    g = df.groupby(["scn", "scorer"])["spearman"].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    g.plot(kind="bar", ax=ax)
    ax.set_ylabel("mean Spearman vs full-pool ranking")
    ax.set_ylim(min(0.0, g.values.min() - 0.05), 1.01)
    ax.set_title("Rank-reversal stress tests (re-fit on reduced pools)")
    ax.tick_params(axis="x", rotation=30)
    save_fig(fig, out_dir, f"{label}_rank_reversal.png")


def fig_dashboard(ex, prob, out_dir, label):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    yrs = np.arange(prob.TB)
    ax[0].bar(yrs, ex["spend_by_year"], label="committed spend")
    ax[0].plot(yrs, prob.budgets, "r-", label="budget")
    ax[0].axvline(prob.T - 0.5, c="grey", ls="--")
    ax[0].set_xlabel("year (dashed: end of initiation window T)")
    ax[0].legend()
    ax[0].set_title("Annual spend vs budget (best schedule)")
    sched = ex["schedule"]
    ax[1].barh(
        range(len(sched.head(40))),
        sched.head(40)["end_year"] - sched.head(40)["start_year"],
        left=sched.head(40)["start_year"],
    )
    ax[1].set_xlabel("year")
    ax[1].set_ylabel("40 largest funded projects")
    ax[1].set_title("Schedule excerpt")
    save_fig(fig, out_dir, f"{label}_dashboard.png")
