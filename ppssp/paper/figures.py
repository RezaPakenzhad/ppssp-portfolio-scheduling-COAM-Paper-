import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import shutil
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..config import ALGOS
from .common import (
    ALGO_COL,
    C,
    MODE_COL,
    MODE_NAME,
    PRIMARY_MODE,
    PRIMARY_VARIANT,
    REPRESENTATIVE_SCALE,
    SCALES,
    SCALE_COL,
    SCORER_COL,
    SCORER_MARK,
    SCORER_NAME,
    SECOND_MODE,
    VARIANT_NAME,
    bootstrap_ci,
    box_with_points,
    instance_legend,
    label_panel,
    legend_under,
    mean_metric,
    new_instance_flags,
    new_instance_map,
    pct_change,
    save_figure,
)


def fig_exact_vs_heuristic(D, out):
    fig, axes = plt.subplots(
        1, 3, figsize=(6.3, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.1], wspace=0.52)
    )
    ax = axes[0]
    for mi, m in enumerate((PRIMARY_MODE, SECOND_MODE)):
        T = D[m]["T"].get("T07_bounds")
        if T is None:
            continue
        nm = new_instance_map(D[m])
        for si, s in enumerate(SCALES):
            sub = T[T.scale == s]
            box_with_points(
                ax,
                [sub.milp_vs_heuristic_pct.values],
                [si + (mi - 0.5) * 0.38],
                MODE_COL[m],
                [new_instance_flags(sub, nm)],
                width=0.32,
                jitter=0.07,
                seed=si + 7 * mi,
                ms=10,
            )
    ax.axhline(0, color=C["black"], lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.set_xlabel("Projects $N$")
    ax.set_ylabel("MILP lead (% obj.)")
    label_panel(ax, "a", -0.28)

    ax = axes[1]
    T = D[PRIMARY_MODE]["T"].get("T07_bounds")
    if T is not None:
        nm = new_instance_map(D[PRIMARY_MODE])
        for si, s in enumerate(SCALES):
            sub = T[T.scale == s]
            box_with_points(
                ax,
                [sub.gap_to_tightest_ub_pct.values],
                [si - 0.2],
                C["red"],
                [new_instance_flags(sub, nm)],
                width=0.3,
                jitter=0.06,
                seed=si,
                ms=10,
            )
            box_with_points(
                ax,
                [sub.milp_gap_pct.values],
                [si + 0.2],
                C["blue"],
                [new_instance_flags(sub, nm)],
                width=0.3,
                jitter=0.06,
                seed=si + 3,
                ms=10,
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.set_xlabel("Projects $N$")
    ax.set_ylabel("Gap to bound (%)")
    label_panel(ax, "b", -0.28)

    ax = axes[2]
    Tb = D[PRIMARY_MODE]["T"].get("T07b_milp_anytime")
    if Tb is not None and len(Tb):
        for s in SCALES:
            sub = Tb[Tb.scale == s]
            if sub.empty:
                continue
            for _, g in sub.groupby("instance"):
                ax.plot(g.seconds, g.vs_best_heuristic_pct, color=SCALE_COL[s], alpha=0.25, lw=0.8)
            mean = sub.groupby("seconds").vs_best_heuristic_pct.mean()
            ax.plot(mean.index, mean.values, color=SCALE_COL[s], marker="o", lw=1.7, ms=4)
        ax.set_xscale("log")
        ax.axhline(0, color=C["black"], lw=0.8)
    ax.set_xlabel("MILP limit (s)")
    ax.set_ylabel("MILP lead (%)")
    label_panel(ax, "c", -0.28)

    h = [
        Patch(fc=MODE_COL[PRIMARY_MODE], alpha=0.6, label="(a) Value-aware"),
        Patch(fc=MODE_COL[SECOND_MODE], alpha=0.6, label="(a) Sum-of-scores"),
        Patch(fc=C["red"], alpha=0.6, label="(b) Best metaheuristic"),
        Patch(fc=C["blue"], alpha=0.6, label="(b) MILP incumbent"),
    ]
    h += [Line2D([0], [0], color=SCALE_COL[s], lw=1.7, marker="o", ms=4, label=f"(c) N={s}") for s in SCALES]
    legend_under(fig, h, 4, y=-0.06)
    return [
        (
            "Fig02_exact_vs_heuristic_scheduling",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig02_exact_vs_heuristic_scheduling", show=True
            ),
            "Exact versus heuristic scheduling of the scalarized problem. (a) Advantage of the time-limited MILP incumbent over the best single metaheuristic run across all repetitions of all three algorithms. "
            "(b) Gap to the tightest dual upper bound. (c) MILP advantage across time limits on nine anytime instances (thin lines: instances, thick lines: means). "
            "Filled markers: confirmatory instances; hollow markers: earlier exploratory instances.",
        )
    ]


def fig_gains(D, out):
    metrics = [
        ("lift_obj_vs_STRONGEST_greedy_pct", "Scalar obj. vs.\nstrongest greedy (%)"),
        ("lift_native_vs_BEST_greedy_pct", "Benchmark value vs.\nbest greedy (%)"),
        ("lift_equalutil_vs_BEST_greedy_pct", "Equal utility vs.\nbest greedy (%)"),
    ]
    fig, axes = plt.subplots(
        2, 3, figsize=(6.3, 5.2), sharex=True, gridspec_kw=dict(hspace=0.58, wspace=0.52)
    )
    for ri, m in enumerate((PRIMARY_MODE, SECOND_MODE)):
        T = D[m]["T"].get("T02_algorithm_performance")
        if T is None:
            continue
        nm = new_instance_map(D[m])
        for ci, (col, lab) in enumerate(metrics):
            ax = axes[ri, ci]
            for si, s in enumerate(SCALES):
                for ai, a in enumerate(ALGOS):
                    sub = T[(T.scale == s) & (T.algo == a)]
                    box_with_points(
                        ax,
                        [sub[col].values],
                        [si + (ai - 1) * 0.27],
                        ALGO_COL[a],
                        [new_instance_flags(sub, nm)],
                        width=0.22,
                        jitter=0.05,
                        seed=si * 3 + ai,
                        ms=7,
                    )
            ax.axhline(0, color=C["black"], lw=0.8)
            ax.set_xticks(range(3))
            ax.set_xticklabels([f"{s}" for s in SCALES])
            ax.set_ylabel(lab)
            if ri == 1:
                ax.set_xlabel("Projects $N$")
            label_panel(ax, "abcdef"[ri * 3 + ci], -0.34, 1.00)
        p0, p2 = axes[ri, 0].get_position(), axes[ri, 2].get_position()
        title_str = (
            "Value-aware objective (CC x value)"
            if m == PRIMARY_MODE
            else "Sum-of-scores objective (sum of CC)"
        )
        fig.text(
            (p0.x0 + p2.x1) / 2,
            p0.y1 + 0.068,
            title_str,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    legend_under(
        fig, [Patch(fc=ALGO_COL[a], alpha=0.6, label=a) for a in ALGOS] + instance_legend(), 3, y=0.01
    )
    return [
        (
            "Fig03_metaheuristic_gains_over_greedy",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig03_metaheuristic_gains_over_greedy", show=True
            ),
            "Gains of GRASP, genetic algorithm (GA), and simulated annealing (SA) over the strongest greedy rule under the value-aware (top) "
            "and sum-of-scores (bottom) objectives. Each point is one instance mean.",
        )
    ]


def weighting_effects(Dm):
    rows = []
    for r in Dm["R"]:
        w = r.get("wab") or {}
        if PRIMARY_VARIANT not in w:
            continue
        p = w[PRIMARY_VARIANT]["metrics"]
        for v in VARIANT_NAME:
            if v in w:
                q = w[v]["metrics"]
                rows.append(
                    dict(
                        instance=r["label"],
                        scale=r["scale"],
                        variant=v,
                        d_eq=pct_change(
                            mean_metric(p, "equal_util", True), mean_metric(q, "equal_util", True)
                        ),
                        d_nat=pct_change(mean_metric(p, "native_value"), mean_metric(q, "native_value")),
                    )
                )
    return pd.DataFrame(rows)


def fig_weighting_forest(D, out):
    order = [
        "CC_RandPartition",
        "CC_GlobalW",
        "CC_Equal",
        "CC_ShrinkLocal",
        "CC_LocalAnchor",
        "CC_Entropy",
        "CC_Euclid",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True, gridspec_kw=dict(wspace=0.10))
    for pi, (col, lab) in enumerate(
        (
            ("d_eq", "Utility per funded project:\nproposed minus alt. (%)"),
            ("d_nat", "Benchmark value:\nproposed minus alt. (%)"),
        )
    ):
        ax = axes[pi]
        ax.axvspan(-1, 1, color=C["grey"], alpha=0.15, lw=0)
        for mi, m in enumerate((PRIMARY_MODE, SECOND_MODE)):
            we = weighting_effects(D[m])
            if we.empty:
                continue
            for yi, v in enumerate(order):
                x = we[we.variant == v][col].values
                mean, lo, hi = bootstrap_ci(x)
                y = yi + (mi - 0.5) * 0.28
                ax.plot([lo, hi], [y, y], color=MODE_COL[m], lw=2.0, solid_capstyle="round")
                ax.plot(
                    [mean],
                    [y],
                    marker="o",
                    color=MODE_COL[m],
                    ms=5,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    zorder=3,
                )
        ax.axvline(0, color=C["black"], lw=0.9)
        ax.set_xlabel(lab)
        ax.set_yticks(range(len(order)))
        label_panel(ax, "ab"[pi], -0.06 if pi else -0.58)
    axes[0].set_yticklabels([VARIANT_NAME[v] for v in order])
    axes[0].invert_yaxis()
    legend_under(
        fig,
        [
            Line2D([0], [0], color=MODE_COL[PRIMARY_MODE], lw=2, marker="o", ms=5, label="Value-aware"),
            Line2D([0], [0], color=MODE_COL[SECOND_MODE], lw=2, marker="o", ms=5, label="Sum-of-scores"),
            Patch(fc=C["grey"], alpha=0.3, label="Equivalence margin (±1%)"),
        ],
        3,
        y=-0.12,
    )
    return [
        (
            "Fig04_clustering_and_weighting_comparison",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig04_clustering_and_weighting_comparison", show=True
            ),
            "Clustering and weighting comparison on neutral metrics (mean difference and 95% bootstrap CI over 30 instances; grey band: ±1% equivalence margin).",
        )
    ]


RR_ORDER = [
    "random:0.01",
    "random:0.05",
    "random:0.1",
    "random:0.2",
    "random:0.3",
    "random_rederived_pct:0.05",
    "random_rederived_pct:0.1",
    "random_rederived_pct:0.3",
    "raw_extremes_rederived:0.01",
    "raw_extremes_rederived:0.03",
    "ideal_antiideal_tails:0.05",
    "ideal_antiideal_tails:0.15",
    "cluster_removed",
]


def rr_label(key):
    if key == "cluster_removed":
        return "Cluster removed"
    sc, a = key.split(":")
    a = f"{float(a) * 100:g}%"
    return {
        "random": f"Rand. {a}",
        "random_rederived_pct": f"Rand. {a} (re-pct)",
        "raw_extremes_rederived": f"Extremes {a}",
        "ideal_antiideal_tails": f"Tails {a}",
    }.get(sc, key)


def rr_frame(Dm):
    t = Dm["T"].get("T11_rank_reversal")
    if t is None or t.empty:
        return None
    t = t.copy()
    t["key"] = [
        ("cluster_removed" if s == "cluster_removed" else f"{s}:{float(a):g}")
        for s, a in zip(t.scenario, t.arg)
    ]
    return t


def fig_rank_stability(D, out):
    t = rr_frame(D[PRIMARY_MODE])
    if t is None:
        return []
    scorers = [
        s
        for s in ("proposed", "shrink_local", "global_critic", "equal_weights", "euclid_l2", "local_anchor")
        if s in set(t.scorer)
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(6.3, 3.8), gridspec_kw=dict(width_ratios=[1.45, 1.0], wspace=0.36)
    )
    ax = axes[0]
    keys = [k for k in RR_ORDER if k in set(t.key)] + [k for k in sorted(set(t.key)) if k not in RR_ORDER]
    x = np.arange(len(keys))
    for sc in scorers:
        s = (
            t[t.scorer == sc]
            .groupby(["instance", "key"])
            .spearman_mean.mean()
            .unstack("key")
            .reindex(columns=keys)
        )
        mu, lo, hi = s.mean(axis=0).values, s.quantile(0.25, axis=0).values, s.quantile(0.75, axis=0).values
        ax.plot(
            x,
            mu,
            color=SCORER_COL[sc],
            marker=SCORER_MARK[sc],
            ms=4.0,
            lw=1.4,
            label=SCORER_NAME[sc],
            zorder=3,
        )
        ax.fill_between(x, lo, hi, color=SCORER_COL[sc], alpha=0.10, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels([rr_label(k) for k in keys], rotation=48, ha="right", fontsize=8.0)
    ax.set_ylabel("Mean Spearman vs. full pool")
    ax.set_ylim(top=1.01)

    ax = axes[1]
    pos = np.arange(len(scorers))
    data = [t[t.scorer == sc].groupby("instance").spearman_min.min().values for sc in scorers]
    box_with_points(ax, data, pos, [SCORER_COL[s] for s in scorers], width=0.55, jitter=0.12, ms=11)
    short = {
        "proposed": "Local",
        "shrink_local": "Shrink.",
        "global_critic": "Global",
        "equal_weights": "Equal",
        "euclid_l2": "Euclid.",
        "local_anchor": "L. anch.",
    }
    ax.set_xticks(pos)
    ax.set_xticklabels([short[s] for s in scorers], rotation=30, ha="right", fontsize=8.0)
    ax.set_ylabel("Worst-scenario Spearman")
    ax.set_ylim(top=1.01)
    label_panel(axes[0], "a", -0.18)
    label_panel(axes[1], "b", -0.25)
    h, _ = axes[0].get_legend_handles_labels()
    legend_under(fig, h, 3, y=-0.20)
    return [
        (
            "Fig05_rank_stability_after_refit",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig05_rank_stability_after_refit", show=True
            ),
            "Rank stability after refitting on reduced pools across 13 removal scenarios (30 instances). (a) Mean Spearman correlation per scenario (band: IQR). "
            "(b) Worst single scenario per instance. Global CRITIC and equal weights remain stable; shrinkage mitigates local-CRITIC instability.",
        )
    ]


def fig_objective_definition(D, out):
    t = D[PRIMARY_MODE]["T"].get("T17_objective_definition")
    if t is None or t.empty:
        return []
    nm = new_instance_map(D[PRIMARY_MODE])
    base = t[t.objective == "sum_cc"].set_index("instance")
    rows = []
    for r in t.itertuples():
        if r.instance not in base.index:
            continue
        b = base.loc[r.instance]
        rows.append(
            dict(
                instance=r.instance,
                scale=r.scale,
                objective=r.objective,
                d_native=pct_change(r.native_mean, b.native_mean),
                d_funded=pct_change(r.funded_mean, b.funded_mean),
                d_eqpp=pct_change(r.equal_util_per_project, b.equal_util_per_project),
            )
        )
    d = pd.DataFrame(rows)
    objs = [o for o in ("sum_cc", "cc_rescaled", "cc_x_value") if o in set(d.objective)]
    names = {"sum_cc": "Sum\nCC", "cc_rescaled": "Rescaled\nCC", "cc_x_value": "CC x\nvalue"}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.0), gridspec_kw=dict(wspace=0.52))
    for ax, (col, lab, pl) in zip(
        axes,
        (
            ("d_native", "Benchmark value\n(% vs. sum of CC)", "a"),
            ("d_funded", "Funded projects\n(% vs. sum of CC)", "b"),
            ("d_eqpp", "Utility/project\n(% vs. sum of CC)", "c"),
        ),
    ):
        for oi, o in enumerate(objs):
            sub = d[d.objective == o]
            for si, s in enumerate(SCALES):
                ss = sub[sub.scale == s]
                box_with_points(
                    ax,
                    [ss[col].values],
                    [oi + (si - 1) * 0.22],
                    SCALE_COL[s],
                    [new_instance_flags(ss, nm)],
                    width=0.18,
                    jitter=0.04,
                    seed=oi * 3 + si,
                    ms=8,
                )
        ax.axhline(0, color=C["black"], lw=0.8)
        if col == "d_native":
            ax.set_yscale("symlog", linthresh=25)
            ax.set_yticks([-20, 0, 25, 50, 100, 200, 400])
            ax.set_yticklabels(["-20", "0", "25", "50", "100", "200", "400"])
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xticks(range(len(objs)))
        ax.set_xticklabels([names[o] for o in objs], fontsize=8.0)
        ax.set_ylabel(lab + (" [symlog]" if col == "d_native" else ""))
        label_panel(ax, pl, -0.32)
    legend_under(
        fig,
        [Patch(fc=SCALE_COL[s], alpha=0.7, label=f"N={s}") for s in SCALES] + instance_legend(),
        3,
        y=-0.03,
    )
    return [
        (
            "Fig06_objective_definition_tradeoff",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig06_objective_definition_tradeoff", show=True
            ),
            "Effect of the scalar objective definition on (a) benchmark value, (b) funded projects, and (c) 7-criteria utility per funded project relative to sum-of-scores.",
        )
    ]


ARM_NAME = {
    "greedy_cc": "Greedy by score ($s_i$)",
    "init_greedy": "Best greedy rule (search start)",
    "opt_cc_no_synergy": "Optimized, score without synergy",
    "opt_cc_synergy": "Optimized, score with synergy",
    "opt_native_value": "Optimized, benchmark value objective",
    "greedy_shuffled": "Greedy, shuffled criteria",
    "opt_shuffled": "Optimized, shuffled criteria",
}


ARM_SHORT = {
    "greedy_cc": "Greedy (s_i)",
    "init_greedy": "Best greedy",
    "opt_cc_no_synergy": "Opt., no syn.",
    "opt_cc_synergy": "Opt., + syn.",
    "opt_native_value": "Opt., raw val.",
    "greedy_shuffled": "Greedy, shuf.",
    "opt_shuffled": "Opt., shuf.",
}


def fig_signal_decomposition(D, out):
    t = D[PRIMARY_MODE]["T"].get("T10_signal_decomposition")
    if t is None or t.empty:
        return []
    nm = new_instance_map(D[PRIMARY_MODE])
    t = t.copy()
    t["funded_share"] = 100.0 * t["funded_mean"] / t["scale"]
    arms = [
        a
        for a in (
            "greedy_cc",
            "init_greedy",
            "opt_cc_no_synergy",
            "opt_cc_synergy",
            "opt_native_value",
            "greedy_shuffled",
            "opt_shuffled",
        )
        if a in set(t.arm)
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.7), gridspec_kw=dict(wspace=0.66))
    for ax, (col, lab, pl) in zip(
        axes,
        (
            ("vs_greedyCC_pct", "Benchmark value vs.\ngreedy ($s_i$) (%)", "a"),
            ("cc_per_project", "Mean CC per\nfunded project", "b"),
            ("funded_share", "Funded share\n(% of N)", "c"),
        ),
    ):
        for ai, a in enumerate(arms):
            sub = t[t.arm == a]
            for si, s in enumerate(SCALES):
                ss = sub[sub.scale == s]
                box_with_points(
                    ax,
                    [ss[col].values],
                    [ai + (si - 1) * 0.24],
                    SCALE_COL[s],
                    [new_instance_flags(ss, nm)],
                    width=0.2,
                    jitter=0.04,
                    seed=ai * 3 + si,
                    ms=7,
                )
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(
            [("Greedy ($s_i$)" if a == "greedy_cc" else ARM_SHORT[a]) for a in arms],
            rotation=48,
            ha="right",
            fontsize=8.0,
        )
        ax.set_ylabel(lab)
        label_panel(ax, pl, -0.36)
        if col == "vs_greedyCC_pct":
            ax.axhline(0, color=C["black"], lw=0.8)
    legend_under(
        fig,
        [Patch(fc=SCALE_COL[s], alpha=0.7, label=f"N={s}") for s in SCALES] + instance_legend(),
        3,
        y=-0.16,
    )
    return [
        (
            "Fig07_where_does_the_gain_come_from",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig07_where_does_the_gain_come_from", show=True
            ),
            "Signal decomposition of optimized schedules (value-aware objective, 30 instances): (a) benchmark value vs. greedy sorting by score ($s_i$), "
            "(b) mean closeness score ($CC_i$) per funded project, and (c) funded share of candidates.",
        )
    ]


def fig_many_objective(D, out):
    t = D[PRIMARY_MODE]["T"].get("T14_nsga")
    if t is None or t.empty:
        return []
    cats = [
        ("2obj", "nsga2", "2o\nII"),
        ("4obj", "nsga2", "4o\nII"),
        ("4obj", "nsga3", "4o\nIII"),
        ("7obj", "nsga2", "7o\nII"),
        ("7obj", "nsga3", "7o\nIII"),
    ]
    cats = [c for c in cats if ((t.objectives == (c[0] if c[1] == "nsga2" else c[0] + "_nsga3"))).any()]
    colr = lambda alg: C["blue"] if alg == "nsga2" else C["orange"]
    sub_of = lambda sp, alg: t[t.objectives == (sp if alg == "nsga2" else sp + "_nsga3")]
    fig, axes = plt.subplots(
        1, 3, figsize=(6.3, 3.0), gridspec_kw=dict(wspace=0.55, width_ratios=[1.15, 1.15, 0.95])
    )
    for ax, (col, lab, pl) in zip(
        axes[:2],
        (
            ("front_over_pop", "Nondominated share\nof population", "a"),
            ("scalar_gap_vs_metaheuristic_pct", "Best scalar utility gap\nbelow best MH (%)", "b"),
        ),
    ):
        for ci, (sp, alg, nmx) in enumerate(cats):
            box_with_points(ax, [sub_of(sp, alg)[col].values], [ci], colr(alg), width=0.5, jitter=0.1, ms=12)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([c[2] for c in cats], fontsize=8.0)
        ax.set_ylabel(lab)
        label_panel(ax, pl, -0.32)
    axes[0].axhline(1.0, color=C["black"], lw=0.7, ls=":")
    ax = axes[2]
    for sp, mk, nmx in (("4obj", "o", "4 obj."), ("7obj", "s", "7 obj.")):
        a2, a3 = sub_of(sp, "nsga2"), sub_of(sp, "nsga3")
        if a2.empty or a3.empty:
            continue
        m = a2.merge(a3, on=["scale", "instance"], suffixes=("_2", "_3"))
        ax.scatter(
            m.hv_mc_2,
            m.hv_mc_3,
            marker=mk,
            s=22,
            color=C["navy"],
            alpha=0.8,
            label=nmx,
            edgecolor="white",
            linewidth=0.4,
        )
    lim = [0, max(0.05, float(np.nanmax(t.hv_mc.values)) * 1.08)] if "hv_mc" in t else [0, 1]
    ax.plot(lim, lim, color=C["grey"], lw=0.8, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Hypervolume\nNSGA-II")
    ax.set_ylabel("Hypervolume\nNSGA-III")
    label_panel(ax, "c", -0.36)
    ax.legend(loc="lower right", fontsize=8.0)
    n_dom = (
        int(t.scalarised_dominated_in_own_space.fillna(False).astype(bool).sum())
        if "scalarised_dominated_in_own_space" in t
        else 0
    )
    legend_under(
        fig,
        [
            Patch(fc=C["blue"], alpha=0.6, label="II = NSGA-II"),
            Patch(fc=C["orange"], alpha=0.6, label="III = NSGA-III"),
        ],
        2,
        y=-0.04,
    )
    return [
        (
            "Fig08_many_objective_baselines",
            save_figure(fig, os.path.join(out, "figures_main"), "Fig08_many_objective_baselines", show=True),
            f"Many-objective baselines across 11 instances: (a) nondominated share, (b) a-posteriori scalar utility deficit below the best scalarized metaheuristic (MH), and (c) Monte Carlo hypervolume fraction (NSGA-II vs. NSGA-III; {n_dom} of {len(t)} fronts dominated the scalarized schedule).",
        )
    ]


def fig_robustness(D, out):
    t18, t19 = D[PRIMARY_MODE]["T"].get("T18_weight_perturbation"), D[PRIMARY_MODE]["T"].get(
        "T19_criteria_realism"
    )
    if t18 is None or t19 is None or t18.empty or t19.empty:
        return []
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.1), gridspec_kw=dict(hspace=0.60, wspace=0.42))
    sch = [
        ("local_critic", "Local", C["red"]),
        ("global_critic", "Global", C["blue"]),
        ("shrink_critic", "Shrink.", C["purple"]),
        ("equal", "Equal", C["green"]),
    ]
    for ax, (col, lab, pl) in zip(
        axes[0],
        (
            ("jaccard_mean", "Funded-set Jaccard\noverlap (Dirichlet)", "a"),
            ("eqpp_pct_sd", "SD of utility/project\nunder perturbation (%)", "b"),
        ),
    ):
        for i, (k, nmx, colr) in enumerate(sch):
            box_with_points(ax, [t18[t18.scheme == k][col].values], [i], colr, width=0.5, jitter=0.1, ms=10)
        ax.set_xticks(range(len(sch)))
        ax.set_xticklabels([s[1] for s in sch], fontsize=8.0)
        ax.set_ylabel(lab)
        label_panel(ax, pl, -0.30)
    t19 = t19[t19.variant != "baseline_repeat"].copy()
    vn = {
        "minmax_log_raw": "Log\nmin-max",
        "likert_1_5": "5-point\nLikert",
        "gaussian_noise_sd15": "Gaussian\nnoise (15)",
    }
    vs = [v for v in vn if v in set(t19.variant)]
    ax = axes[1, 0]
    for i, v in enumerate(vs):
        box_with_points(
            ax,
            [t19[t19.variant == v].spearman_vs_baseline.values],
            [i],
            C["navy"],
            width=0.5,
            jitter=0.1,
            ms=10,
        )
    ax.set_xticks(range(len(vs)))
    ax.set_xticklabels([vn[v] for v in vs], fontsize=8.0)
    ax.set_ylabel("Score Spearman vs.\nbaseline criteria")
    label_panel(ax, "c", -0.30)
    ax = axes[1, 1]
    comp = [
        ("proposed_vs_global_eqpp_pct", "vs. global", C["blue"]),
        ("proposed_vs_randpart_eqpp_pct", "vs. random", C["grey"]),
        ("proposed_vs_shrink_eqpp_pct", "vs. shrinkage", C["purple"]),
    ]
    for i, v in enumerate(vs):
        for j, (col, nmx, colr) in enumerate(comp):
            x = t19[t19.variant == v][col].values
            mean, lo, hi = bootstrap_ci(x)
            xp = i + (j - 1) * 0.24
            ax.plot([xp, xp], [lo, hi], color=colr, lw=2)
            ax.plot([xp], [mean], marker="o", color=colr, ms=4.5, markeredgecolor="white", zorder=3)
    ax.axhline(0, color=C["black"], lw=0.8)
    ax.axhspan(-1, 1, color=C["grey"], alpha=0.15, lw=0)
    ax.set_xticks(range(len(vs)))
    ax.set_xticklabels([vn[v] for v in vs], fontsize=8.0)
    ax.set_ylabel("Proposed minus alt.,\nutility/project (%)")
    label_panel(ax, "d", -0.30)
    ax.legend(
        handles=[Line2D([0], [0], color=c, lw=2, marker="o", ms=4, label=n) for _, n, c in comp],
        fontsize=8.0,
        loc="best",
    )
    return [
        (
            "Fig09_robustness_weights_and_criteria",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig09_robustness_weights_and_criteria", show=True
            ),
            "Robustness: (a, b) Dirichlet weight perturbations (concentration 100); (c, d) re-measuring the six structural criteria via log min-max scaling, five-point Likert scale, and Gaussian assessment noise (SD = 15 points).",
        )
    ]


CLAIM_NAME = {
    "A_obj_GA": "Optimizer (GA) vs. strongest greedy, objective",
    "B_native_GA": "Optimizer (GA) vs. best greedy, benchmark value",
    "D_milp_vs_heuristic": "MILP vs. best metaheuristic",
    "E_eqpp_vs_CC_RandPartition": "K-means vs. random partition, utility",
    "F_real_vs_shuffled_ccpp": "Real vs. shuffled criteria, mean score",
    "G_rank_stability_vs_global": "Local vs. global CRITIC, rank stability",
    "J_ccxvalue_vs_sumcc_native": "Value-aware vs. sum-of-scores, benchmark value",
    "K_rank_stability_shrink_vs_proposed": "Shrinkage vs. local CRITIC, rank stability",
    "K_rank_stability_shrink_vs_global": "Shrinkage vs. global CRITIC, rank stability",
    "K_worstcase_rank_shrink_vs_proposed": "Shrinkage vs. local, worst-case rank stability",
    "K_worstcase_rank_global_vs_proposed": "Global vs. local, worst-case rank stability",
    "M_milp_matched_vs_heuristic": "Time-matched MILP vs. best metaheuristic",
    "H_cc_vs_native_obj_native": "Scalarized vs. benchmark-value objective, value",
    "H_cc_vs_native_obj_eqpp": "Scalarized vs. benchmark-value objective, utility",
    "E_eqpp_vs_CC_ShrinkLocal": "Local vs. shrinkage CRITIC, utility",
    "E_eqpp_vs_CC_GlobalW": "Local vs. global CRITIC, utility",
    "F_real_vs_shuffled_native": "Real vs. shuffled criteria, benchmark value",
}


CLAIM_SHORT = {
    "A_obj_GA": "GA vs. strongest greedy (obj.)",
    "B_native_GA": "GA vs. best greedy (value)",
    "D_milp_vs_heuristic": "MILP vs. best metaheuristic",
    "E_eqpp_vs_CC_RandPartition": "K-means vs. random (utility)",
    "F_real_vs_shuffled_ccpp": "Real vs. shuffled (mean CC)",
    "G_rank_stability_vs_global": "Local vs. global CRITIC (rank)",
    "J_ccxvalue_vs_sumcc_native": "Value-aware vs. sum-of-CC (val.)",
    "M_milp_matched_vs_heuristic": "Time-matched MILP vs. best MH",
    "K_rank_stability_shrink_vs_proposed": "Shrinkage vs. local (mean rank)",
    "K_rank_stability_shrink_vs_global": "Shrinkage vs. global (mean rank)",
    "K_worstcase_rank_shrink_vs_proposed": "Shrinkage vs. local (worst rank)",
    "K_worstcase_rank_global_vs_proposed": "Global vs. local (worst rank)",
    "E_eqpp_vs_CC_GlobalW": "Local vs. global CRITIC (util.)",
    "E_eqpp_vs_CC_ShrinkLocal": "Local vs. shrinkage (util.)",
    "H_cc_vs_native_obj_native": "Scalarized vs. raw-value (val.)",
    "H_cc_vs_native_obj_eqpp": "Scalarized vs. raw-value (util.)",
    "F_real_vs_shuffled_native": "Real vs. shuffled (value)",
}


VERDICT_COL = {
    "SUPPORTED": C["green"],
    "CONTRADICTED": C["red"],
    "EQUIVALENT": C["blue"],
    "INCONCLUSIVE": C["grey"],
    "UNDERPOWERED": C["yellow"],
}


def verdict_key(v):
    v = str(v).upper()
    for k in VERDICT_COL:
        if v.startswith(k):
            return k
    return "INCONCLUSIVE"


def claims_tables(Dm):
    pooled = Dm["T"].get("C01_claims_all_instances_full")
    conf = None
    for k in Dm["T"]:
        if k.startswith("C02") and k.endswith("_full"):
            conf = Dm["T"][k]
    return pooled, conf


def fig_claims(D, out):
    prim = [
        "A_obj_GA",
        "B_native_GA",
        "D_milp_vs_heuristic",
        "E_eqpp_vs_CC_RandPartition",
        "F_real_vs_shuffled_ccpp",
        "G_rank_stability_vs_global",
        "J_ccxvalue_vs_sumcc_native",
    ]
    sec = [
        "M_milp_matched_vs_heuristic",
        "K_rank_stability_shrink_vs_proposed",
        "K_rank_stability_shrink_vs_global",
        "K_worstcase_rank_shrink_vs_proposed",
        "K_worstcase_rank_global_vs_proposed",
        "E_eqpp_vs_CC_GlobalW",
        "E_eqpp_vs_CC_ShrinkLocal",
        "H_cc_vs_native_obj_native",
        "H_cc_vs_native_obj_eqpp",
        "F_real_vs_shuffled_native",
    ]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.3, 6.4),
        gridspec_kw=dict(height_ratios=[len(prim), len(sec)], hspace=0.24, wspace=0.08),
        sharey="row",
    )
    for ci, m in enumerate((PRIMARY_MODE, SECOND_MODE)):
        pooled, conf = claims_tables(D[m])
        tstr = "Value-aware objective" if m == PRIMARY_MODE else "Sum-of-scores objective"
        for ri, claims in enumerate((prim, sec)):
            ax = axes[ri, ci]
            ax.set_xscale("symlog", linthresh=1.0)
            ax.axvspan(-1, 1, color=C["grey"], alpha=0.13, lw=0)
            ax.axvline(0, color=C["black"], lw=0.8)
            for yi, cl in enumerate(claims):
                for tab, off, mk in ((pooled, -0.17, "o"), (conf, 0.17, "D")):
                    if tab is None:
                        continue
                    row = tab[tab.claim == cl]
                    if row.empty:
                        continue
                    r = row.iloc[0]
                    col = VERDICT_COL[verdict_key(r.verdict)]
                    ax.plot(
                        [r.ci_lo, r.ci_hi],
                        [yi + off] * 2,
                        color=col,
                        lw=1.8,
                        alpha=0.9,
                        solid_capstyle="round",
                    )
                    ax.plot(
                        [r.mean_pct],
                        [yi + off],
                        marker=mk,
                        color=col,
                        ms=4.8,
                        markeredgecolor="white",
                        markeredgewidth=0.5,
                        zorder=3,
                    )
            lim = ax.get_xlim()
            tk = [v for v in (-100, -10, -1, 0, 1, 10, 100) if lim[0] <= v <= lim[1]]
            ax.set_xticks(tk)
            ax.set_xticklabels([f"{v:g}" for v in tk], fontsize=8.0)
            ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_xlim(lim)
            ax.set_yticks(range(len(claims)))
            if ci == 0:
                ax.set_yticklabels([CLAIM_SHORT.get(c, c) for c in claims], fontsize=8.0)
            ax.invert_yaxis()
            if ri == 0:
                ax.set_title(tstr, fontsize=9.0, fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Effect (%, symlog)", fontsize=8.5)
    label_panel(axes[0, 0], "a", -1.05, 1.02)
    label_panel(axes[1, 0], "b", -1.05, 1.02)
    h = [
        Patch(fc=VERDICT_COL[k], label=k.capitalize())
        for k in ("SUPPORTED", "CONTRADICTED", "EQUIVALENT", "INCONCLUSIVE")
    ]
    h += [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C["grey"], markersize=5.5, label="All (30)"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=C["grey"],
            markersize=5.5,
            label="Confirmatory (25)",
        ),
    ]
    legend_under(fig, h, 3, y=0.04)
    return [
        (
            "Fig10_prespecified_claims_overview",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig10_prespecified_claims_overview", show=True
            ),
            "Prespecified claims: mean effect and 95% bootstrap CI over instances (symmetric log axis) for primary (a) and selected secondary (b) claims under both objectives.",
        )
    ]


def fig_budget_tightness(D, out):
    t = D[PRIMARY_MODE]["T"].get("T13_budget_sensitivity")
    if t is None or t.empty:
        return []
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    for s in SCALES:
        sub = t[t.scale == s]
        if sub.empty:
            continue
        for _, g in sub.groupby("instance"):
            ax.plot(g.budget_mult, g.lift_vs_best_greedy_pct, color=SCALE_COL[s], alpha=0.25, lw=0.8)
        mu = sub.groupby("budget_mult").lift_vs_best_greedy_pct.mean()
        ax.plot(mu.index, mu.values, color=SCALE_COL[s], marker="o", ms=4, lw=1.7, label=f"N = {s}")
    ax.set_xlabel("Annual budget multiplier")
    ax.set_ylabel("Optimizer vs. best greedy (%)")
    ax.legend(loc="best", fontsize=8.0)
    return [
        (
            "Fig11_budget_tightness",
            save_figure(fig, os.path.join(out, "figures_main"), "Fig11_budget_tightness", show=True),
            "Sensitivity to budget tightness (annual budgets scaled by 0.75, 1.00, and 1.25; thin lines: instances, thick lines: means).",
        )
    ]


def fig_clustering(D, out):
    Dm = D[PRIMARY_MODE]
    t09a, t09b = Dm["T"].get("T09a_K_sensitivity"), Dm["T"].get("T09b_cluster_stability")
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.9), gridspec_kw=dict(wspace=0.50))
    ax = axes[0]
    for s in SCALES:
        ks, arr = None, []
        for r in Dm["R"]:
            if r["scale"] == s and r.get("silhouette"):
                ks = sorted(r["silhouette"])
                arr.append([r["silhouette"][k] for k in ks])
        if arr:
            a = np.array(arr)
            ax.plot(ks, a.mean(axis=0), color=SCALE_COL[s], marker="o", ms=3.5, lw=1.6, label=f"N={s}")
            ax.fill_between(ks, a.min(axis=0), a.max(axis=0), color=SCALE_COL[s], alpha=0.12, lw=0)
    ax.set_xlabel("Clusters $K$")
    ax.set_ylabel("Silhouette")
    ax.legend(fontsize=8.0)
    label_panel(ax, "a", -0.30)

    ax = axes[1]
    if t09b is not None and not t09b.empty:
        for si, s in enumerate(SCALES):
            sub = t09b[t09b.scale == s]
            box_with_points(
                ax, [sub.ari_single_start_min.values], [si - 0.2], C["red"], width=0.3, jitter=0.06, ms=9
            )
            box_with_points(
                ax, [sub.ari_boot_mean.values], [si + 0.2], C["blue"], width=0.3, jitter=0.06, ms=9
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.set_xlabel("Projects $N$")
    ax.set_ylabel("Adjusted Rand index")
    label_panel(ax, "b", -0.30)

    ax = axes[2]
    if t09a is not None and not t09a.empty:
        kk = pd.to_numeric(t09a["K"], errors="coerce")
        kmax = float(kk.max()) if kk.notna().any() else 8.0
        for s in SCALES:
            sub = t09a[t09a.scale == s]
            if sub.empty:
                continue
            num = sub[pd.to_numeric(sub["K"], errors="coerce").notna()].copy()
            num["Kn"] = pd.to_numeric(num["K"])
            g = num.groupby("Kn").spearman_vs_selected.mean()
            ax.plot(g.index, g.values, color=SCALE_COL[s], marker="o", ms=3.5, lw=1.6)
            non = sub[pd.to_numeric(sub["K"], errors="coerce").isna()]
            if len(non):
                ax.scatter(
                    [kmax + 1.4],
                    [non.spearman_vs_selected.mean()],
                    color=SCALE_COL[s],
                    marker="s",
                    s=22,
                    zorder=3,
                )
        ticks = sorted(set(int(v) for v in kk.dropna())) + [kmax + 1.4]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks[:-1]] + ["Glob."], fontsize=8.0)
    ax.set_xlabel("Clusters $K$")
    ax.set_ylabel("Score Spearman vs. $K^*$")
    label_panel(ax, "c", -0.30)
    legend_under(
        fig,
        [
            Patch(fc=C["red"], alpha=0.5, label="(b) single start, worst seed"),
            Patch(fc=C["blue"], alpha=0.5, label="(b) bootstrap, mean"),
        ],
        2,
        y=-0.04,
    )
    return [
        (
            "Fig12_cluster_structure_and_stability",
            save_figure(
                fig, os.path.join(out, "figures_main"), "Fig12_cluster_structure_and_stability", show=True
            ),
            "Cluster structure and stability: (a) silhouette vs. K, (b) Adjusted Rand Index (ARI) stability, and (c) score Spearman agreement vs. selected K*.",
        )
    ]


def fig_supp_rank_instance(D, out, label):
    t = rr_frame(D[PRIMARY_MODE])
    if t is None:
        return []
    t = t[t.instance == label]
    if t.empty:
        return []
    scorers = [
        s
        for s in ("proposed", "shrink_local", "global_critic", "equal_weights", "euclid_l2", "local_anchor")
        if s in set(t.scorer)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1.0], wspace=0.35))
    keys = [k for k in RR_ORDER if k in set(t.key)]
    x = np.arange(len(keys))
    for sc in scorers:
        s = t[t.scorer == sc].groupby("key").spearman_mean.mean().reindex(keys)
        mn = t[t.scorer == sc].groupby("key").spearman_min.min().reindex(keys)
        axes[0].plot(
            x, s.values, color=SCORER_COL[sc], marker=SCORER_MARK[sc], ms=4.0, lw=1.4, label=SCORER_NAME[sc]
        )
        axes[1].plot(x, mn.values, color=SCORER_COL[sc], marker=SCORER_MARK[sc], ms=4.0, lw=1.4)
    for ax, lab in zip(axes, ("Mean Spearman", "Worst-trial Spearman")):
        ax.set_xticks(x)
        ax.set_xticklabels([rr_label(k) for k in keys], rotation=48, ha="right", fontsize=7.5)
        ax.set_ylabel(lab)
        ax.set_ylim(top=1.01)
    label_panel(axes[0], "a", -0.20)
    label_panel(axes[1], "b", -0.26)
    h, _ = axes[0].get_legend_handles_labels()
    legend_under(fig, h, 3, y=-0.20)
    return [
        (
            "S03_rank_stability_representative_instance",
            save_figure(
                fig, os.path.join(out, "figures_supplementary"), "S03_rank_stability_representative_instance"
            ),
            f"Rank stability of one representative instance ({label}).",
        )
    ]


def fig_supp_leakage_loo(D, out):
    Dm = D[PRIMARY_MODE]
    t16, t12b = Dm["T"].get("T16_criteria_leakage"), Dm["T"].get("T12b_leave_one_criterion_out")
    if t16 is None or t12b is None:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw=dict(wspace=0.52))
    crit = list(t16.criterion.unique())
    ax = axes[0]
    for ci, c in enumerate(crit):
        s = t16[t16.criterion == c]
        ax.scatter(
            [ci - 0.12] * len(s),
            s.spearman_with_cost,
            s=12,
            color=C["red"],
            alpha=0.7,
            edgecolor="white",
            linewidth=0.3,
        )
        ax.scatter(
            [ci + 0.12] * len(s),
            s.spearman_with_duration,
            s=12,
            color=C["blue"],
            alpha=0.7,
            edgecolor="white",
            linewidth=0.3,
        )
    ax.axhline(0, color=C["black"], lw=0.8)
    ax.set_xticks(range(len(crit)))
    ax.set_xticklabels([c.replace("_", "\n") for c in crit], fontsize=6.8)
    ax.set_ylabel("Spearman with cost / duration")
    label_panel(ax, "a", -0.28)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=C["red"], label="with cost"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=C["blue"], label="with duration"),
        ],
        fontsize=7.5,
    )
    ax = axes[1]
    dc = list(t12b.dropped_criterion.unique())
    box_with_points(
        ax,
        [t12b[t12b.dropped_criterion == c].spearman_vs_full.values for c in dc],
        list(range(len(dc))),
        C["navy"],
        width=0.5,
        jitter=0.1,
        ms=9,
    )
    ax.set_xticks(range(len(dc)))
    ax.set_xticklabels([c.replace("_", "\n") for c in dc], fontsize=6.8)
    ax.set_ylabel("Score Spearman vs. full")
    label_panel(ax, "b", -0.28)
    return [
        (
            "S02_criteria_leakage_and_leave_one_out",
            save_figure(
                fig, os.path.join(out, "figures_supplementary"), "S02_criteria_leakage_and_leave_one_out"
            ),
            "(a) Rank correlation of each structural criterion with project cost and duration. (b) Leave-one-criterion-out score agreement.",
        )
    ]


def fig_supp_runtime(D, out):
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    for m in (PRIMARY_MODE, SECOND_MODE):
        t = D[m]["T"].get("T01_instances")
        if t is None:
            continue
        ax.scatter(
            t.N + (0 if m == PRIMARY_MODE else 12),
            t.runtime_min,
            s=14,
            color=MODE_COL[m],
            alpha=0.8,
            edgecolor="white",
            linewidth=0.3,
            label=MODE_NAME[m],
        )
    ax.set_xlabel("Projects $N$")
    ax.set_ylabel("Total instance runtime (min)")
    ax.set_xticks(SCALES)
    ax.legend(fontsize=7.5)
    return [
        (
            "S04_runtime_per_instance",
            save_figure(fig, os.path.join(out, "figures_supplementary"), "S04_runtime_per_instance"),
            "Wall-clock time per instance across all runs and ablations.",
        )
    ]


def copy_instance_png(D, out, label):
    src = os.path.join(D[PRIMARY_MODE]["dir"], "figures")
    names = [
        ("dashboard", "S05_dashboard"),
        ("algorithms", "S06_algorithm_comparison"),
        ("convergence", "S07_convergence"),
        ("weighting", "S08_weighting_variants"),
        ("clusters", "S09_clusters"),
        ("criteria_corr", "S10_criteria_correlation"),
        ("decomposition", "S11_signal_decomposition"),
        ("budget", "S12_budget"),
        ("nsga", "S13_nsga"),
    ]
    out_l = []
    for suffix, new in names:
        f = os.path.join(src, f"{label}_{suffix}.png")
        if os.path.exists(f):
            dst = os.path.join(out, "figures_supplementary", f"{new}_{REPRESENTATIVE_SCALE}.png")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(f, dst)
            out_l.append((new, [dst], f"Per-instance output for representative instance {label}."))
    return out_l
