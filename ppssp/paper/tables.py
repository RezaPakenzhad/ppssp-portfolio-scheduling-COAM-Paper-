import ast
import collections
import math
import numpy as np
import os
import pandas as pd
import re
import traceback

from ..config import ALGOS, CRITERIA
from .common import (
    PRIMARY_MODE,
    SCALES,
    SCORER_NAME,
    SECOND_MODE,
    VARIANT_NAME,
    bootstrap_ci,
    fmt,
    fmt_ci,
    log_line,
    pct_change,
)
from .figures import ARM_NAME, CLAIM_NAME, claims_tables, verdict_key, weighting_effects


def tex_escape(s):
    mp = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
    }
    return re.sub(r"([\\&%$#_{}~^])", lambda m: mp[m.group(1)], str(s))


def df_to_tex(df, caption, label, align=None, wide=False):
    cols = list(df.columns)
    align = align or ("l" + "c" * (len(cols) - 1))
    L = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{tex_escape(caption)}}}",
        f"\\label{{{label}}}",
    ]
    if wide:
        L.append("\\resizebox{\\textwidth}{!}{%")
    L += [
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(tex_escape(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for row in df.itertuples(index=False):
        L.append(" & ".join(tex_escape(v) for v in row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if wide:
        L.append("}")
    L.append("\\end{table}")
    return "\n".join(L)


def best_alg(Dm):
    t = Dm["T"].get("T01_instances")
    if t is None or t.empty:
        return "GA"
    return t.best_algo.value_counts().idxmax()


def table_design(D):
    Dm = D[PRIMARY_MODE]
    t1 = Dm["T"].get("T01_instances")
    if t1 is None:
        return None
    sc = (Dm["cfg"] or {}).get("scale_config", {})
    rows = []
    for s in SCALES:
        sub = t1[t1.scale == s]
        if sub.empty:
            continue
        hs = [r["TB"] for r in Dm["R"] if r["scale"] == s]
        c = sc.get(str(s), {})
        reg = sub.synergy_regime.value_counts()
        rows.append(
            {
                "N": s,
                "T": int(sub["T"].iloc[0]),
                "H": f"{min(hs)}-{max(hs)}" if hs else "?",
                "Confirmatory / Earlier": f"{int((sub.instance_set == 'new').sum())} / {int((sub.instance_set != 'new').sum())}",
                "Synergy (None/Low/High)": f"{int(reg.get('none', 0))}/{int(reg.get('low', 0))}/{int(reg.get('high', 0))}",
                "Constant Criterion": int((sub.n_const_criteria > 0).sum()),
                "K*": f"{int(sub.K.min())}-{int(sub.K.max())}",
                "Silhouette": f"{sub.silhouette_K.min():.2f}-{sub.silhouette_K.max():.2f}",
                "Runs x Eval.": f"{c.get('num_runs', '?')} x {c.get('max_evals', '?')}",
                "MILP Limit (s)": c.get("milp_time", "?"),
                "Total Time (min)": f"{sub.runtime_min.median():.1f}",
            }
        )
    return pd.DataFrame(rows)


def table_main(D):
    rows = []
    for m in (PRIMARY_MODE, SECOND_MODE):
        Dm = D[m]
        t01, t02, t07 = (
            Dm["T"].get("T01_instances"),
            Dm["T"].get("T02_algorithm_performance"),
            Dm["T"].get("T07_bounds"),
        )
        if t01 is None or t02 is None:
            continue
        alg = best_alg(Dm)
        for s in SCALES + ["All"]:
            a = t02[(t02.algo == alg)] if s == "All" else t02[(t02.algo == alg) & (t02.scale == s)]
            b = t07 if (s == "All" or t07 is None) else t07[t07.scale == s]
            w = (t01 if s == "All" else t01[t01.scale == s]).best_algo.value_counts()
            if a.empty:
                continue
            c = lambda x, d=1: fmt_ci(*bootstrap_ci(x), d=d)
            rows.append(
                {
                    "Objective": "Value-aware" if m == PRIMARY_MODE else "Sum-of-scores",
                    "N": s,
                    "n": len(a),
                    "Winner counts": ", ".join(f"{k} {v}" for k, v in w.items()),
                    f"{alg} vs. strongest greedy, obj.": c(a.lift_obj_vs_STRONGEST_greedy_pct.values),
                    f"{alg} vs. best greedy, val.": c(a.lift_native_vs_BEST_greedy_pct.values),
                    "Best metaheuristic gap (%)": (
                        fmt(float(np.nanmean(b.gap_to_tightest_ub_pct)), 2) if b is not None else "n/a"
                    ),
                    "MILP gap (%)": fmt(float(np.nanmean(b.milp_gap_pct)), 2) if b is not None else "n/a",
                    "MILP vs. best metaheuristic": (
                        c(b.milp_vs_heuristic_pct.values) if b is not None else "n/a"
                    ),
                }
            )
    return pd.DataFrame(rows)


def table_claims(D):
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
    rows = []
    for tier, cl in (("Primary", prim), ("Secondary", sec)):
        for c in cl:
            for m in (PRIMARY_MODE, SECOND_MODE):
                if (c.startswith("G_") or c.startswith("K_")) and m == SECOND_MODE:
                    continue
                pooled, conf = claims_tables(D[m])
                if pooled is None:
                    continue
                r = pooled[pooled.claim == c]
                if r.empty:
                    continue
                r = r.iloc[0]
                row = {
                    "Tier": tier,
                    "Claim": CLAIM_NAME.get(c, c),
                    "Objective": (
                        "Both (scoring only)"
                        if (c.startswith("G_") or c.startswith("K_"))
                        else ("Value-aware" if m == PRIMARY_MODE else "Sum-of-scores")
                    ),
                    "n": int(r.n),
                    "Effect (%) [95% CI]": fmt_ci(r.mean_pct, r.ci_lo, r.ci_hi, 2, ""),
                    "Positive in": f"{int(r.n_positive)}/{int(r.n)}",
                    "Holm p": f"{r.p_holm:.2g}",
                    "Verdict": verdict_key(r.verdict).capitalize(),
                }
                if conf is not None and not conf[conf.claim == c].empty:
                    q = conf[conf.claim == c].iloc[0]
                    row.update(
                        {
                            "Confirmatory n": int(q.n),
                            "Confirmatory effect (%) [95% CI]": fmt_ci(q.mean_pct, q.ci_lo, q.ci_hi, 2, ""),
                            "Confirmatory verdict": verdict_key(q.verdict).capitalize(),
                        }
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def table_weighting(D):
    rows = []
    for v in (
        "CC_RandPartition",
        "CC_GlobalW",
        "CC_Equal",
        "CC_ShrinkLocal",
        "CC_LocalAnchor",
        "CC_Entropy",
        "CC_Euclid",
    ):
        row = {"Alternative to the proposed scoring": VARIANT_NAME[v]}
        for m in (PRIMARY_MODE, SECOND_MODE):
            we = weighting_effects(D[m])
            if we.empty:
                continue
            x = we[we.variant == v]
            tag = "Value-aware" if m == PRIMARY_MODE else "Sum-of-scores"
            row[f"{tag}: utility per funded project"] = fmt_ci(*bootstrap_ci(x.d_eq.values), d=2)
            row[f"{tag}: benchmark value"] = fmt_ci(*bootstrap_ci(x.d_nat.values), d=2)
        rows.append(row)
    return pd.DataFrame(rows)


def table_rank(D):
    R = D[PRIMARY_MODE]["R"]
    rows = []
    for sc in ("proposed", "shrink_local", "global_critic", "equal_weights", "euclid_l2", "local_anchor"):
        inst_mean, inst_worst, inst_top10 = [], [], []
        for r in R:
            df_rr = pd.DataFrame(r["rr"]["rows"])
            sub = df_rr[df_rr.scorer == sc]
            if not sub.empty:
                inst_mean.append(float(sub.spearman.mean()))
                inst_worst.append(float(sub.spearman.min()))
                inst_top10.append(float(sub.top10_jaccard.mean()))
        if inst_mean:
            rows.append(
                {
                    "Scoring variant": SCORER_NAME[sc],
                    "Mean Spearman": f"{np.mean(inst_mean):.4f}",
                    "Mean of per-instance worst": f"{np.mean(inst_worst):.3f}",
                    "Overall worst": f"{np.min(inst_worst):.3f}",
                    "Mean top-10% overlap": f"{np.mean(inst_top10):.3f}",
                }
            )
    return pd.DataFrame(rows)


def table_objective(D):
    t = D[PRIMARY_MODE]["T"].get("T17_objective_definition")
    if t is None or t.empty:
        return None
    base = t[t.objective == "sum_cc"].set_index("instance")
    rows = []
    for o in ("sum_cc", "cc_rescaled", "cc_x_value"):
        s = t[t.objective == o]
        if s.empty:
            continue
        dn = [
            pct_change(r.native_mean, base.loc[r.instance].native_mean)
            for r in s.itertuples()
            if r.instance in base.index
        ]
        df = [
            pct_change(r.funded_mean, base.loc[r.instance].funded_mean)
            for r in s.itertuples()
            if r.instance in base.index
        ]
        de = [
            pct_change(r.equal_util_per_project, base.loc[r.instance].equal_util_per_project)
            for r in s.itertuples()
            if r.instance in base.index
        ]
        rows.append(
            {
                "Scalar objective": {
                    "sum_cc": "Sum-of-scores (original)",
                    "cc_rescaled": "Rescaled score",
                    "cc_x_value": "Score x benchmark value",
                }[o],
                "n": len(s),
                "Benchmark value vs. sum-of-scores (%)": (
                    "reference" if o == "sum_cc" else fmt_ci(*bootstrap_ci(dn), d=1)
                ),
                "Funded projects vs. sum-of-scores (%)": (
                    "reference" if o == "sum_cc" else fmt_ci(*bootstrap_ci(df), d=1)
                ),
                "Utility per project vs. sum-of-scores (%)": (
                    "reference" if o == "sum_cc" else fmt_ci(*bootstrap_ci(de), d=2)
                ),
            }
        )
    return pd.DataFrame(rows)


def table_decomposition(D):
    t = D[PRIMARY_MODE]["T"].get("T10_signal_decomposition")
    if t is None or t.empty:
        return None
    rows = []
    for a in (
        "greedy_cc",
        "init_greedy",
        "opt_cc_no_synergy",
        "opt_cc_synergy",
        "opt_native_value",
        "greedy_shuffled",
        "opt_shuffled",
    ):
        s = t[t.arm == a]
        if s.empty:
            continue
        rows.append(
            {
                "Arm": ARM_NAME[a].replace("$", ""),
                "n": len(s),
                "Benchmark value vs. greedy (s_i) (%)": (
                    "reference" if a == "greedy_cc" else fmt_ci(*bootstrap_ci(s.vs_greedyCC_pct.values), d=1)
                ),
                "CC per funded project": f"{s.cc_per_project.mean():.3f}",
                "Funded projects": f"{s.funded_mean.mean():.1f}",
            }
        )
    return pd.DataFrame(rows)


def table_nsga(D):
    t = D[PRIMARY_MODE]["T"].get("T14_nsga")
    if t is None or t.empty:
        return None
    rows = []
    for o in ("2obj", "4obj", "4obj_nsga3", "7obj", "7obj_nsga3"):
        s = t[t.objectives == o]
        if s.empty:
            continue
        dom = s.scalarised_dominated_in_own_space.fillna(False).astype(bool).sum()
        rows.append(
            {
                "Objective space": o.split("_")[0].replace("obj", " objectives"),
                "Algorithm": "NSGA-III" if o.endswith("nsga3") else "NSGA-II",
                "Instances": len(s),
                "Nondominated share": f"{s.front_over_pop.mean():.2f}",
                "Scalarized dominated": f"{int(dom)}/{len(s)}",
                "Best scalar deficit (%)": f"{s.scalar_gap_vs_metaheuristic_pct.mean():.1f}",
                "Hypervolume fraction": (f"{s.hv_mc.mean():.3f}" if s.hv_mc.notna().any() else "n/a"),
            }
        )
    return pd.DataFrame(rows)


def table_weight_uncertainty(D):
    t18 = D[PRIMARY_MODE]["T"].get("T18_weight_perturbation")
    if t18 is None or t18.empty:
        return None
    rows = []
    for k, nmx in (
        ("local_critic", "Local CRITIC (proposed)"),
        ("global_critic", "Global CRITIC"),
        ("shrink_critic", "Shrinkage CRITIC"),
        ("equal", "Equal weights"),
    ):
        x = t18[t18.scheme == k]
        if x.empty:
            continue
        rows.append(
            {
                "Weighting scheme": nmx,
                "Instances": len(x),
                "Score Spearman": f"{x.spearman_mean.mean():.4f}",
                "Funded-set Jaccard": f"{x.jaccard_mean.mean():.3f}",
                "SD benchmark value (%)": f"{x.native_pct_sd.mean():.2f}",
                "SD utility per project (%)": f"{x.eqpp_pct_sd.mean():.2f}",
            }
        )
    return pd.DataFrame(rows)


def table_criteria_measurement(D):
    t19 = D[PRIMARY_MODE]["T"].get("T19_criteria_realism")
    if t19 is None or t19.empty:
        return None
    rows = []
    for k, nmx in (
        ("minmax_log_raw", "Min-max of log raw features"),
        ("likert_1_5", "Five-point Likert scale"),
        ("gaussian_noise_sd15", "Gaussian assessment noise (SD = 15 points)"),
    ):
        x = t19[t19.variant == k]
        if x.empty:
            continue
        rows.append(
            {
                "Criteria measurement": nmx,
                "Score Spearman vs. baseline": f"{x.spearman_vs_baseline.mean():.3f}",
                "Top-10% overlap": f"{x.top10_jaccard_vs_baseline.mean():.2f}",
                "vs. global CRITIC (%)": fmt(x.proposed_vs_global_eqpp_pct.mean(), 2, True),
                "vs. random partition (%)": fmt(x.proposed_vs_randpart_eqpp_pct.mean(), 2, True),
                "vs. shrinkage (%)": fmt(x.proposed_vs_shrink_eqpp_pct.mean(), 2, True),
            }
        )
    return pd.DataFrame(rows)


def tuning_rows(D):
    t = D[PRIMARY_MODE]["T"].get("T15_tuning")
    if t is None or t.empty:
        return []
    rows = []
    for sc in SCALES:
        for a in ALGOS:
            sub = t[(t.scale == sc) & (t.algo == a)]
            if sub.empty:
                continue
            top = collections.Counter(str(c) for c in sub.chosen).most_common(1)[0][0]
            edges = sorted(
                {
                    e
                    for v in sub.at_grid_boundary.astype(str)
                    for e in v.split(",")
                    if e and e != "-" and not (a == "SA" and e == "pf")
                }
            )
            rows.append(
                dict(
                    scale=sc,
                    algo=a,
                    source=str(sub.tuning_source.iloc[0]),
                    tried=int(sub.configs_tried.iloc[0]),
                    chosen=top.replace("'", ""),
                    edges=edges,
                )
            )
    return rows


def table_tuning(D):
    rows = tuning_rows(D)
    if not rows:
        return None
    return pd.DataFrame(
        [
            {
                "N": r["scale"],
                "Algorithm": r["algo"],
                "Tuned on": r["source"],
                "Configurations": r["tried"],
                "Selected configuration": r["chosen"],
                "Parameter at grid edge": ", ".join(r["edges"]) if r["edges"] else "none",
            }
            for r in rows
        ]
    )


def table_anytime(D):
    rows = []
    for m in (PRIMARY_MODE, SECOND_MODE):
        t = D[m]["T"].get("T07c_milp_anytime_summary")
        if t is None or t.empty:
            continue
        for r in t.itertuples():
            rows.append(
                {
                    "Objective": "Value-aware" if m == PRIMARY_MODE else "Sum-of-scores",
                    "N": r.scale,
                    "MILP time limit (s)": r.seconds,
                    "Instances": r.n_instances,
                    "Mean MILP advantage (%)": f"{r.mean_pct:+.2f}",
                    "Worst instance (%)": f"{r.min_pct:+.2f}",
                    "Share MILP better": f"{r.share_beating:.2f}",
                }
            )
    return pd.DataFrame(rows)


def table_instances(D):
    rows = []
    for m in (PRIMARY_MODE, SECOND_MODE):
        t = D[m]["T"].get("T01_instances")
        if t is None:
            continue
        s = t[
            [
                "scale",
                "instance",
                "instance_set",
                "synergy_regime",
                "n_const_criteria",
                "K",
                "silhouette_K",
                "best_algo",
                "funded",
                "runtime_min",
            ]
        ].copy()
        s.insert(0, "Objective", "Value-aware" if m == PRIMARY_MODE else "Sum-of-scores")
        s["silhouette_K"] = s.silhouette_K.map(lambda v: f"{v:.2f}")
        s["runtime_min"] = s.runtime_min.map(lambda v: f"{v:.1f}")
        rows.append(s)
    return pd.concat(rows, ignore_index=True) if rows else None


TABLE_SPECS = [
    (
        "Table01_study_design",
        table_design,
        "Study design: instance sets, budget horizons, synergy regimes, cluster structure, and computational settings.",
        "tab:design",
        True,
    ),
    (
        "Table02_main_performance",
        table_main,
        "Main performance results per objective and scale.",
        "tab:main",
        True,
    ),
    (
        "Table03_prespecified_claims",
        table_claims,
        "Prespecified claims (all instances and confirmatory instances).",
        "tab:claims",
        True,
    ),
    (
        "Table04_clustering_and_weighting",
        table_weighting,
        "Proposed scoring versus alternatives on neutral metrics.",
        "tab:weighting",
        True,
    ),
    (
        "Table05_rank_stability",
        table_rank,
        "Rank stability after refitting on reduced pools.",
        "tab:rank",
        False,
    ),
    (
        "Table06a_objective_definition",
        table_objective,
        "Effect of scalar objective definition.",
        "tab:objdef",
        False,
    ),
    (
        "Table06b_signal_decomposition",
        table_decomposition,
        "Signal decomposition of optimized schedules.",
        "tab:decomp",
        False,
    ),
    (
        "Table07_many_objective_baselines",
        table_nsga,
        "NSGA-II and NSGA-III baselines at matched budgets.",
        "tab:nsga",
        True,
    ),
    (
        "Table08a_weight_uncertainty",
        table_weight_uncertainty,
        "Robustness to Dirichlet weight uncertainty.",
        "tab:robustw",
        False,
    ),
    (
        "Table08b_criteria_measurement",
        table_criteria_measurement,
        "Robustness to criteria measurement scales.",
        "tab:robustc",
        True,
    ),
    (
        "Table09_tuned_parameters",
        table_tuning,
        "Pilot-tuned metaheuristic configurations.",
        "tab:tuning",
        True,
    ),
    (
        "Table10_milp_anytime_profile",
        table_anytime,
        "MILP anytime profile.",
        "tab:anytime",
        True,
    ),
    (
        "TableS1_instance_list",
        table_instances,
        "Full instance catalog.",
        "tab:instances",
        True,
    ),
]


TEMPLATES = {
    "tab_design": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Study design per scale: instance sets, budget horizons, synergy regimes, cluster structure, and computational settings.}\n"
            "\\label{tab:design}\n\\scriptsize\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{rrccccccccc}\n\\toprule\n"
            "$N$ & $T$ & $H$ & Confirmatory / Earlier & Synergy (None/Low/High) & Constant Criterion & $K^*$ & Silhouette & Runs $\\times$ Eval. & MILP Limit (s) & Total Time (min) \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}%\n}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} $T$: initiation window (years); $H$: extended budget horizon (years); $K^*$: selected cluster count range; "
            "MILP: mixed-integer linear programming; Eval.: decoder evaluations per run. Constant criterion counts instances where strategic alignment was constant ($M_{\\text{eff}}=6$). "
            "Total Time gives median wall-clock time per instance across all runs and ablations (single-run genetic algorithm times averaged __GA_TIMES__~s).\n\\end{table}"
        ),
    },
    "tab_main": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Main performance results per objective and scale. Gains of the genetic algorithm (GA) over greedy rules are means with 95\\% bootstrap confidence intervals (CIs) over instances; optimality gaps are instance means.}\n"
            "\\label{tab:main}\n\\small\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{lrcccccc}\n\\toprule\n"
            "Objective & $N$ & Best Method & GA vs. Strongest Greedy, Obj. (\\%) & GA vs. Best Greedy, Value (\\%) & Best Metaheuristic Gap (\\%) & MILP Gap (\\%) & MILP vs. Best Metaheuristic (\\%) \\\\\n\\midrule"
        ),
        "mids": ["\\midrule"],
        "tail": (
            "\\bottomrule\n\\end{tabular}%\n}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} GA: genetic algorithm; SA: simulated annealing; GRASP: greedy randomized adaptive search procedure; "
            "MILP: mixed-integer linear programming (HiGHS). Best Metaheuristic Gap and MILP vs. Best Metaheuristic compare against the single best run across all repetitions of all three metaheuristics (60, 45, and 30 runs per instance at $N=250, 500, 1000$).\n\\end{table}"
        ),
    },
    "tab_objdef": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Effect of the scalar objective definition for the same optimizer, relative to the sum-of-scores objective (mean and 95\\% bootstrap CI over 30 instances).}\n"
            "\\label{tab:objdef}\n\\small\n\\begin{tabular}{lccc}\n\\toprule\n"
            "Scalar Objective & Benchmark Value (\\%) & Funded Projects (\\%) & Utility per Project (\\%) \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": "\\bottomrule\n\\end{tabular}\n\\end{table}",
    },
    "tab_decomp": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Signal decomposition of the optimized schedules under the value-aware objective (30 instances). Benchmark value is relative to greedy sorting by score ($s_i$).}\n"
            "\\label{tab:decomp}\n\\small\n\\begin{tabular}{lccc}\n\\toprule\n"
            "Arm & Benchmark Value (\\%) & Mean Score ($CC_i$) per Project & Funded Projects \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": "\\bottomrule\n\\end{tabular}\n\\end{table}",
    },
    "tab_weighting": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Proposed scoring versus alternatives on neutral metrics (mean difference in percent and 95\\% bootstrap CI over 30 instances). Positive values favor the proposed scoring.}\n"
            "\\label{tab:weighting}\n\\small\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "& \\multicolumn{2}{c}{Value-Aware Objective} & \\multicolumn{2}{c}{Sum-of-Scores Objective} \\\\\n"
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n"
            "Alternative Scoring & Utility per Project & Benchmark Value & Utility per Project & Benchmark Value \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}%\n}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} CRITIC: Criteria Importance Through Intercriteria Correlation; TOPSIS: Technique for Order of Preference by Similarity to Ideal Solution.\n\\end{table}"
        ),
    },
    "tab_rank": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Rank stability after refitting the scoring layer on reduced pools (Spearman correlation with the full-pool ranking, 30 instances).}\n"
            "\\label{tab:rank}\n\\small\n\\begin{tabular}{lcccc}\n\\toprule\n"
            "Scoring Variant & Mean Spearman & Worst-Scenario Mean & Overall Min & Top-10\\% Overlap \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} Means are averaged uniformly across all stress-scenario draws per instance (reconciled with Table~\\ref{tab:claims}). "
            "Worst-scenario mean is the instance average of each instance's minimum Spearman correlation; Top-10\\% overlap is the Jaccard overlap of the top-10\\% ranked projects.\n\\end{table}"
        ),
    },
    "tab_nsga": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{NSGA-II and NSGA-III baselines at the same evaluation budget (instance means over 11 instances).}\n"
            "\\label{tab:nsga}\n\\small\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{llcccc}\n\\toprule\n"
            "Objective Space & Algorithm & Nondominated Share & Scalarized Dominated & Best Scalar Deficit (\\%) & Hypervolume Fraction \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}%\n}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} NSGA-II/III: Non-dominated Sorting Genetic Algorithm II/III (population sizes 300, 200, and 150; generations 49, 124, and 265 for $N=250, 500, 1000$). "
            "NSGA-III reference points (divisions) were 286 (10), 165 (8), and 120 (7) in 4 objectives and 210 (4), 84 (3), and 84 (3) in 7 objectives. "
            "Best Scalar Deficit measures the gap between the highest-scoring front member and the best scalarized metaheuristic mean.\n\\end{table}"
        ),
    },
    "tab_robust": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Robustness to weight uncertainty (top) and to criteria measurement scales (bottom). All entries are instance means; positive differences in the bottom panel favor the proposed scoring (\\% of utility per funded project).}\n"
            "\\label{tab:robust}\n\\small\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{lccccc}\n\\toprule\n"
            "\\multicolumn{6}{l}{\\textit{Weight perturbation (30 instances; Dirichlet concentration 100)}} \\\\\n"
            "Weighting Scheme & Score Spearman & Funded-Set Jaccard & SD Benchmark Value (\\%) & SD Utility/Project (\\%) & --- \\\\\n\\midrule"
        ),
        "mids": [
            "\\midrule\n\\multicolumn{6}{l}{\\textit{Criteria measurement}} \\\\\n"
            "Measurement Scale & Score Spearman & Top-10\\% Overlap & vs. Global CRITIC (\\%) & vs. Random Partition (\\%) & vs. Shrinkage (\\%) \\\\\n\\midrule"
        ],
        "tail": "\\bottomrule\n\\end{tabular}%\n}\n\\end{table}",
    },
    "tab_claims": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Primary prespecified claims. Effects are in percent and positive values support the claim (rank stability in Spearman points $\\times 100$). Verdicts follow Holm step-down adjustment within the primary tier.}\n"
            "\\label{tab:claims}\n\\small\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{p{0.31\\textwidth}lccc}\n\\toprule\n"
            "Claim & Objective & All Instances (30) [95\\% CI] & Confirmatory (25) [95\\% CI] & Verdict \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}%\n}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} GA: genetic algorithm; MILP: mixed-integer linear programming; CRITIC: Criteria Importance Through Intercriteria Correlation; "
            "CI: percentile bootstrap confidence interval ($B=5{,}000$). For the final claim (value-aware vs. sum-of-scores), each row reports that mode's internal objective-definition ablation using its per-instance winning metaheuristic (GA 28 / SA 2 under value-aware; GA 25 / GRASP 5 under sum-of-scores).\n\\end{table}"
        ),
    },
    "tab_tuning": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{Metaheuristic configurations selected on the pilot instance of each scale and parameters lying at a grid boundary.}\n"
            "\\label{tab:tuning}\n\\small\n\\begin{tabular}{rllc}\n\\toprule\n"
            "$N$ & Method & Selected Configuration & Parameter at Grid Edge \\\\\n\\midrule"
        ),
        "mids": [],
        "tail": (
            "\\bottomrule\n\\end{tabular}\n\n\\vspace{2pt}\n"
            "\\footnotesize \\textit{Note.} GRASP: greedy randomized adaptive search procedure (restricted candidate list size and local search steps); "
            "GA: genetic algorithm (population size and mutation probability); SA: simulated annealing (initial and final acceptance probabilities $p_0, p_f$). "
            "Pilot tuning was executed on the closeness-score objective ($CC_i$) on one excluded pilot instance per scale (PI\\_53, PI\\_916, PI\\_2206), and the resulting configurations were applied uniformly across both objective modes.\n\\end{table}"
        ),
    },
    "tab_anytime": {
        "head": (
            "\\begin{table}[htbp]\n\\centering\n"
            "\\caption{MILP anytime profile: advantage of the MILP incumbent over the best metaheuristic as a function of the MILP time limit (three instances per scale).}\n"
            "\\label{tab:anytime}\n\\small\n\\begin{tabular}{rrccccc}\n\\toprule\n"
            "& & \\multicolumn{3}{c}{Value-Aware Objective} & \\multicolumn{2}{c}{Sum-of-Scores Objective} \\\\\n"
            "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}\n"
            "$N$ & Limit (s) & Mean (\\%) & Worst (\\%) & Share Better & Mean (\\%) & Share Better \\\\\n\\midrule"
        ),
        "mids": ["\\midrule", "\\midrule"],
        "tail": "\\bottomrule\n\\end{tabular}\n\\end{table}",
    },
}


def latex_signed(x, d=2):
    return fmt(x, d, True).replace("-", "$-$")


def latex_ci(arr, d=1):
    m, lo, hi = bootstrap_ci(arr)
    if not np.isfinite(m):
        return "n/a"
    return f"{latex_signed(m, d)} [{latex_signed(lo, d)}, {latex_signed(hi, d)}]"


def assemble_table(name, blocks, ctx, replace=None):
    t = TEMPLATES[name]
    parts = [t["head"]]
    for k, b in enumerate(blocks):
        parts.append("\n".join(b))
        if k < len(blocks) - 1 and k < len(t["mids"]):
            parts.append(t["mids"][k])
    parts.append(t["tail"])
    txt = "\n".join(parts)
    txt = (
        txt.replace("30 instances", f"{ctx['n_all']} instances")
        .replace("(30)", f"({ctx['n_all']})")
        .replace("(25)", f"({ctx['n_conf']})")
        .replace("the 25 new instances", f"the {ctx['n_conf']} new instances")
    )
    for a, b in (replace or {}).items():
        txt = txt.replace(a, b)
    return txt


def tex_design(D, ctx):
    Dm = D[PRIMARY_MODE]
    t1 = Dm["T"].get("T01_instances")
    t2 = Dm["T"].get("T02_algorithm_performance")
    sc = (Dm["cfg"] or {}).get("scale_config", {})
    rows, ga_times = [], []
    for s in SCALES:
        sub = t1[t1.scale == s]
        if sub.empty:
            continue
        hs = [r["TB"] for r in Dm["R"] if r["scale"] == s]
        h_str = f"{min(hs)}--{max(hs)}" if hs else "?"
        c = sc.get(str(s), {})
        reg = sub.synergy_regime.value_counts()
        conf = int((sub.instance_set == "new").sum())
        ev = f"{int(c.get('max_evals', 0)):,}".replace(",", "{,}")
        if t2 is not None and not t2[(t2.scale == s) & (t2.algo == "GA")].empty:
            ga_times.append(f"{t2[(t2.scale == s) & (t2.algo == 'GA')].time_per_run_s.mean():.1f}")
        rows.append(
            f"{s:<4} & {int(sub['T'].iloc[0])} & {h_str} & {conf} / {len(sub) - conf} & "
            f"{int(reg.get('none', 0))}/{int(reg.get('low', 0))}/{int(reg.get('high', 0))} & "
            f"{int((sub.n_const_criteria > 0).sum())} & {int(sub.K.min())}--{int(sub.K.max())} & "
            f"{sub.silhouette_K.min():.2f}--{sub.silhouette_K.max():.2f} & "
            f"${c.get('num_runs', '?')} \\times {ev}$ & {c.get('milp_time', '?')} & {sub.runtime_min.median():.1f} \\\\"
        )
    ga_str = (
        f"{ga_times[0]}, {ga_times[1]}, and {ga_times[2]}" if len(ga_times) == 3 else "n/a"
    )
    return assemble_table("tab_design", [rows], ctx, replace={"__GA_TIMES__": ga_str})


def tex_main(D, ctx):
    blocks = []
    alg0 = best_alg(D[PRIMARY_MODE])
    for m, lab in ((PRIMARY_MODE, "Value-aware"), (SECOND_MODE, "Sum-of-scores")):
        t01, t02, t07 = (
            D[m]["T"].get("T01_instances"),
            D[m]["T"].get("T02_algorithm_performance"),
            D[m]["T"].get("T07_bounds"),
        )
        if t01 is None or t02 is None:
            blocks.append([])
            continue
        alg = best_alg(D[m])
        rows = []
        for s in SCALES + ["All"]:
            a = t02[t02.algo == alg] if s == "All" else t02[(t02.algo == alg) & (t02.scale == s)]
            b = t07 if s == "All" else t07[t07.scale == s]
            w = (t01 if s == "All" else t01[t01.scale == s]).best_algo.value_counts()
            if a.empty:
                continue
            rows.append(
                f"{lab} & {str(s):<4} & {', '.join(f'{k} {v}' for k, v in w.items())} & {latex_ci(a.lift_obj_vs_STRONGEST_greedy_pct.values)} & "
                f"{latex_ci(a.lift_native_vs_BEST_greedy_pct.values)} & {np.nanmean(b.gap_to_tightest_ub_pct):.2f} & {np.nanmean(b.milp_gap_pct):.2f} & "
                f"{latex_ci(b.milp_vs_heuristic_pct.values)} \\\\"
            )
        blocks.append(rows)
    return assemble_table("tab_main", blocks, ctx, replace={"GA vs.": f"{alg0} vs."})


def tex_objdef(D, ctx):
    t = D[PRIMARY_MODE]["T"].get("T17_objective_definition")
    base = t[t.objective == "sum_cc"].set_index("instance")
    rows = ["Sum-of-scores (original) & reference & reference & reference \\\\"]
    for o, lab in (("cc_rescaled", "Rescaled score"), ("cc_x_value", "Score $\\times$ benchmark value")):
        s = t[t.objective == o]
        s = s[s.instance.isin(base.index)]
        dn = [pct_change(r.native_mean, base.loc[r.instance].native_mean) for r in s.itertuples()]
        df = [pct_change(r.funded_mean, base.loc[r.instance].funded_mean) for r in s.itertuples()]
        de = [
            pct_change(r.equal_util_per_project, base.loc[r.instance].equal_util_per_project)
            for r in s.itertuples()
        ]
        rows.append(f"{lab} & {latex_ci(dn, 1)} & {latex_ci(df, 1)} & {latex_ci(de, 2)} \\\\")
    return assemble_table("tab_objdef", [rows], ctx)


def tex_decomp(D, ctx):
    t = D[PRIMARY_MODE]["T"].get("T10_signal_decomposition")
    names = [
        ("greedy_cc", "Greedy by score ($s_i$)"),
        ("init_greedy", "Best greedy rule (search start)"),
        ("opt_cc_no_synergy", "Optimized, score without synergy"),
        ("opt_cc_synergy", "Optimized, score with synergy"),
        ("opt_native_value", "Optimized, benchmark value objective"),
        ("greedy_shuffled", "Greedy, shuffled criteria"),
        ("opt_shuffled", "Optimized, shuffled criteria"),
    ]
    rows = []
    for a, lab in names:
        s = t[t.arm == a]
        val = "reference" if a == "greedy_cc" else latex_ci(s.vs_greedyCC_pct.values, 1)
        rows.append(f"{lab} & {val} & {s.cc_per_project.mean():.3f} & {s.funded_mean.mean():.1f} \\\\")
    return assemble_table("tab_decomp", [rows], ctx)


def tex_weighting(D, ctx):
    rows = []
    wes = {m: weighting_effects(D[m]) for m in (PRIMARY_MODE, SECOND_MODE)}
    for v in (
        "CC_RandPartition",
        "CC_GlobalW",
        "CC_Equal",
        "CC_ShrinkLocal",
        "CC_LocalAnchor",
        "CC_Entropy",
        "CC_Euclid",
    ):
        cells = []
        for m in (PRIMARY_MODE, SECOND_MODE):
            x = wes[m][wes[m].variant == v] if not wes[m].empty else wes[m]
            cells += [
                latex_ci(x.d_eq.values, 2) if len(x) else "n/a",
                latex_ci(x.d_nat.values, 2) if len(x) else "n/a",
            ]
        rows.append(f"{VARIANT_NAME[v]} & " + " & ".join(cells) + " \\\\")
    return assemble_table("tab_weighting", [rows], ctx)


def tex_rank(D, ctx):
    rows = []
    R = D[PRIMARY_MODE]["R"]
    labs = [
        ("proposed", "Proposed (local CRITIC, $K$-means)"),
        ("shrink_local", "Shrinkage CRITIC"),
        ("global_critic", "Global CRITIC"),
        ("equal_weights", "Equal weights"),
        ("euclid_l2", "Euclidean TOPSIS"),
        ("local_anchor", "Local anchors"),
    ]
    for sc, lab in labs:
        inst_mean, inst_worst, inst_top10 = [], [], []
        for r in R:
            df_rr = pd.DataFrame(r["rr"]["rows"])
            sub = df_rr[df_rr.scorer == sc]
            if not sub.empty:
                inst_mean.append(float(sub.spearman.mean()))
                inst_worst.append(float(sub.spearman.min()))
                inst_top10.append(float(sub.top10_jaccard.mean()))
        rows.append(
            f"{lab} & {np.mean(inst_mean):.4f} & {np.mean(inst_worst):.3f} & {np.min(inst_worst):.3f} & {np.mean(inst_top10):.3f} \\\\"
        )
    return assemble_table("tab_rank", [rows], ctx)


def tex_nsga(D, ctx):
    t = D[PRIMARY_MODE]["T"].get("T14_nsga")
    rows = []
    for o, sp, al in (
        ("2obj", "2 objectives", "NSGA-II"),
        ("4obj", "4 objectives", "NSGA-II"),
        ("4obj_nsga3", "4 objectives", "NSGA-III"),
        ("7obj", "7 objectives", "NSGA-II"),
        ("7obj_nsga3", "7 objectives", "NSGA-III"),
    ):
        s = t[t.objectives == o]
        if s.empty:
            continue
        dom = int(s.scalarised_dominated_in_own_space.fillna(False).astype(bool).sum())
        hv = f"{s.hv_mc.mean():.3f}" if s.hv_mc.notna().any() else "n/a"
        rows.append(
            f"{sp} & {al} & {s.front_over_pop.mean():.2f} & {dom}/{len(s)} & {s.scalar_gap_vs_metaheuristic_pct.mean():.1f} & {hv} \\\\"
        )
    return assemble_table(
        "tab_nsga", [rows], ctx, replace={"over 11 instances": f"over {t.instance.nunique()} instances"}
    )


def tex_robust(D, ctx):
    t18, t19 = D[PRIMARY_MODE]["T"].get("T18_weight_perturbation"), D[PRIMARY_MODE]["T"].get(
        "T19_criteria_realism"
    )
    b1, b2 = [], []
    for k, lab in (
        ("local_critic", "Local CRITIC (proposed)"),
        ("global_critic", "Global CRITIC"),
        ("shrink_critic", "Shrinkage CRITIC"),
        ("equal", "Equal weights"),
    ):
        x = t18[t18.scheme == k]
        b1.append(
            f"{lab} & {x.spearman_mean.mean():.4f} & {x.jaccard_mean.mean():.3f} & {x.native_pct_sd.mean():.2f} & {x.eqpp_pct_sd.mean():.2f} & --- \\\\"
        )
    for k, lab in (
        ("minmax_log_raw", "Min-max of log features"),
        ("likert_1_5", "Five-point Likert scale"),
        ("gaussian_noise_sd15", "Gaussian noise (SD = 15 points)"),
    ):
        x = t19[t19.variant == k]
        b2.append(
            f"{lab} & {x.spearman_vs_baseline.mean():.3f} & {x.top10_jaccard_vs_baseline.mean():.2f} & {latex_signed(x.proposed_vs_global_eqpp_pct.mean(), 2)} & "
            f"{latex_signed(x.proposed_vs_randpart_eqpp_pct.mean(), 2)} & {latex_signed(x.proposed_vs_shrink_eqpp_pct.mean(), 2)} \\\\"
        )
    return assemble_table("tab_robust", [b1, b2], ctx)


CLAIM_ROWS = [
    ("A_obj_GA", "Optimizer (GA) vs. strongest greedy, objective", "both"),
    ("B_native_GA", "Optimizer (GA) vs. best greedy, benchmark value", "both"),
    ("D_milp_vs_heuristic", "MILP vs. best metaheuristic", "both"),
    ("E_eqpp_vs_CC_RandPartition", "$K$-means vs. random partition, utility", "both"),
    ("F_real_vs_shuffled_ccpp", "Real vs. shuffled criteria, mean score", "both"),
    ("G_rank_stability_vs_global", "Local vs. global CRITIC, rank stability", "once"),
    ("J_ccxvalue_vs_sumcc_native", "Value-aware vs. sum-of-scores, benchmark value", "both"),
]


def tex_claims(D, ctx):
    rows = []
    for cl, lab, mode in CLAIM_ROWS:
        first = True
        for m, mname in ((PRIMARY_MODE, "Value-aware"), (SECOND_MODE, "Sum-of-scores")):
            if mode == "once" and m == SECOND_MODE:
                continue
            pooled, conf = claims_tables(D[m])
            r = pooled[pooled.claim == cl]
            if r.empty:
                continue
            r = r.iloc[0]
            cell = (
                lambda q: f"{latex_signed(q.mean_pct, 2)} [{latex_signed(q.ci_lo, 2)}, {latex_signed(q.ci_hi, 2)}]"
            )
            cc, vc = "n/a", ""
            if conf is not None and not conf[conf.claim == cl].empty:
                q = conf[conf.claim == cl].iloc[0]
                cc, vc = cell(q), verdict_key(q.verdict).capitalize()
            va = verdict_key(r.verdict).capitalize()
            verdict = va if (not vc or vc == va) else f"{va} / {vc}"
            rows.append(
                f"{lab if first else ''} & {'Both' if mode == 'once' else mname} & {cell(r)} & {cc} & {verdict} \\\\"
            )
            first = False
    return assemble_table("tab_claims", [rows], ctx)


def tex_tuning(D, ctx):
    t = D[PRIMARY_MODE]["T"].get("T15_tuning")
    edge_name = {
        "rcl_size": "list size",
        "max_local_search": "local search steps",
        "pop_size": "population size",
        "mutation_p": "mutation probability",
        "p0": "$p_0$",
    }
    rows = []
    for sc in SCALES:
        for a in ALGOS:
            sub = t[(t.scale == sc) & (t.algo == a)]
            if sub.empty:
                continue
            top = collections.Counter(str(c) for c in sub.chosen).most_common(1)[0][0]
            try:
                c = ast.literal_eval(top)
            except Exception:
                c = {}
            if a == "GRASP":
                txt = (
                    f"list size {c.get('rcl_size', '?')}, {c.get('max_local_search', '?')} local search steps"
                )
            elif a == "GA":
                txt = (
                    f"population {c.get('pop_size', '?')}, mutation {c.get('mutation_p', '?'):g}"
                    if c
                    else top
                )
            else:
                txt = f"$p_0 = {c['p0']:g}$, $p_f = 10^{{{int(round(math.log10(c['pf'])))}}}$" if c else top
            edges = sorted(
                {
                    e
                    for v in sub.at_grid_boundary.astype(str)
                    for e in v.split(",")
                    if e and e != "-" and not (a == "SA" and e == "pf")
                }
            )
            rows.append(
                f"{sc:<4} & {a:<5} & {txt} & {', '.join(edge_name.get(e, e) for e in edges) if edges else 'none'} \\\\"
            )
    return assemble_table("tab_tuning", [rows], ctx)


def tex_anytime(D, ctx):
    t1, t2 = D[PRIMARY_MODE]["T"].get("T07c_milp_anytime_summary"), D[SECOND_MODE]["T"].get(
        "T07c_milp_anytime_summary"
    )
    key = lambda df: {(int(r.scale), int(r.seconds)): r for r in df.itertuples()} if df is not None else {}
    k1, k2 = key(t1), key(t2)
    keys = sorted(set(k1) | set(k2))
    blocks = []
    for s in SCALES:
        rows = []
        for sc, sec in keys:
            if sc != s:
                continue
            a, b = k1.get((sc, sec)), k2.get((sc, sec))
            c1 = (
                f"{latex_signed(a.mean_pct, 2)} & {latex_signed(a.min_pct, 2)} & {a.share_beating:.2f}"
                if a is not None
                else "n/a & n/a & n/a"
            )
            c2 = f"{latex_signed(b.mean_pct, 2)} & {b.share_beating:.2f}" if b is not None else "n/a & n/a"
            rows.append(f"{sc:<4} & {sec:<3} & {c1} & {c2} \\\\")
        if rows:
            blocks.append(rows)
    tpl = TEMPLATES["tab_anytime"]
    parts = [tpl["head"]]
    for k, b in enumerate(blocks):
        parts.append("\n".join(b))
        if k < len(blocks) - 1:
            parts.append("\\midrule")
    parts.append(tpl["tail"])
    return "\n".join(parts)


LATEX_TABLES = [
    ("tab_design", tex_design, "Study Design"),
    ("tab_main", tex_main, "Main Performance Results"),
    ("tab_objdef", tex_objdef, "Scalar Objective Definition"),
    ("tab_decomp", tex_decomp, "Signal Decomposition"),
    ("tab_weighting", tex_weighting, "Clustering & Weighting Comparison"),
    ("tab_rank", tex_rank, "Rank Stability After Refitting"),
    ("tab_nsga", tex_nsga, "Many-Objective Baselines"),
    ("tab_robust", tex_robust, "Robustness to Weight & Criteria Perturbations"),
    ("tab_claims", tex_claims, "Primary Prespecified Claims"),
    ("tab_tuning", tex_tuning, "Pilot-Tuned Configurations"),
    ("tab_anytime", tex_anytime, "MILP Anytime Profile"),
]


def write_latex_tables(D, out):
    t1 = D[PRIMARY_MODE]["T"].get("T01_instances")
    ctx = dict(n_all=len(t1), n_conf=int((t1.instance_set == "new").sum()))
    os.makedirs(os.path.join(out, "tables_latex"), exist_ok=True)
    written = []
    integrated_blocks = [
        "% =============================================================================",
        "% all 11 tables (LaTeX / booktabs)",
        "% Generated automatically from verified checkpoints (boot_ci: B=5000, seed=0)",
        "% Required preamble packages: \\usepackage{booktabs,graphicx,amsmath}",
        "% =============================================================================",
        "",
    ]
    for name, fn, where in LATEX_TABLES:
        try:
            txt = fn(D, ctx)
            with open(os.path.join(out, "tables_latex", name + ".tex"), "w", encoding="utf-8") as f:
                f.write(txt + "\n")
            integrated_blocks.append(
                "% -----------------------------------------------------------------------------"
            )
            integrated_blocks.append(f"% {name.upper()}  |  {where}")
            integrated_blocks.append(
                "% -----------------------------------------------------------------------------"
            )
            integrated_blocks.append(txt)
            integrated_blocks.append("")
            written.append(name)
            log_line(f"  manuscript table: tables_latex/{name}.tex")
        except Exception:
            log_line(f"  MANUSCRIPT TABLE FAILED: {name}\n{traceback.format_exc()}")

    integrated_path = os.path.join(out, "ALL_MANUSCRIPT_TABLES_INTEGRATED.tex")
    with open(integrated_path, "w", encoding="utf-8") as f:
        f.write("\n".join(integrated_blocks))
    log_line(f"  integrated TeX tables saved: {integrated_path}")
    return written


def write_verification_summary(D, base, profile, out):
    L = []
    L.append("=" * 90)
    L.append("verification summary")
    L.append("=" * 90)

    L.append("\n[1] GLOBAL CRITIC WEIGHTS (from T12_scoring_diagnostics.csv)")
    t12 = D[PRIMARY_MODE]["T"].get("T12_scoring_diagnostics")
    if t12 is not None and "w_global" in t12.columns:
        weights = np.array([ast.literal_eval(str(s)) for s in t12["w_global"]], dtype=float)
        wdf = pd.DataFrame(weights, columns=CRITERIA)
        wdf.insert(0, "scale", t12["scale"].values)
        L.append("  Overall mean (n=30):")
        for c in CRITERIA:
            L.append(
                f"    {c:24s}: {100*wdf[c].mean():6.2f}% (min {100*wdf[c].min():5.2f}%, max {100*wdf[c].max():5.2f}%)"
            )
        L.append("  By scale (%):")
        g = (wdf.groupby("scale")[CRITERIA].mean() * 100.0).round(2)
        L.append(g.to_string())

    L.append("\n[2] PER-MODE LP STATUS, SINGLE-RUN TIMES, & PILOT TUNING CHECK")
    for m in (PRIMARY_MODE, SECOND_MODE):
        Dm = D[m]
        t07 = Dm["T"].get("T07_bounds")
        t02 = Dm["T"].get("T02_algorithm_performance")
        t15 = Dm["T"].get("T15_tuning")
        lp_ok = (
            int(t07["lp_status"].astype(str).str.startswith("0:").sum())
            if (t07 is not None and "lp_status" in t07)
            else -1
        )
        L.append(f"  Mode {m}: n={len(Dm['R'])} | LP optimal={lp_ok}/{len(t07) if t07 is not None else 0}")
        if t02 is not None:
            for s in SCALES:
                parts = []
                for a in ALGOS:
                    sub = t02[(t02.scale == s) & (t02.algo == a)]["time_per_run_s"]
                    if len(sub):
                        parts.append(f"{a}={sub.mean():.1f}±{sub.std(ddof=0):.1f}s")
                L.append(f"    N={s} single-run times: " + ", ".join(parts))
        if t15 is not None:
            for s in SCALES:
                cfg_s = [
                    f"{a}={t15[(t15.scale == s) & (t15.algo == a)]['chosen'].iloc[0]}"
                    for a in ALGOS
                    if len(t15[(t15.scale == s) & (t15.algo == a)])
                ]
                L.append(f"    N={s} pilot configs: " + "; ".join(cfg_s))

    L.append("\n[3] CLAIM VERDICTS & EXACT SIGN COUNTS (C01 all 30 | C02 confirmatory 25)")
    cols = ["tier", "claim", "n", "mean_pct", "ci_lo", "ci_hi", "n_positive", "p_holm", "verdict"]
    for m in (PRIMARY_MODE, SECOND_MODE):
        pooled, conf = claims_tables(D[m])
        if pooled is not None:
            L.append(f"\n  --- {m} | ALL (C01) ---")
            L.append(pooled[cols].to_string(index=False))
        if conf is not None:
            L.append(f"\n  --- {m} | CONFIRMATORY (C02) ---")
            L.append(conf[cols].to_string(index=False))

    x02_path = os.path.join(base, f"{profile}_cross_mode", "X02_cross_mode_tests.csv")
    L.append("\n[4] CROSS-MODE TESTS (X02_cross_mode_tests.csv)")
    if os.path.isfile(x02_path):
        x02 = pd.read_csv(x02_path)
        L.append(x02.to_string(index=False))
    else:
        L.append("  (X02_cross_mode_tests.csv not found)")

    L.append("\n[5] AUTOMATED CI PARITY CHECK (Tables vs. C01_claims_all_instances_full.csv)")
    try:
        c01 = D[PRIMARY_MODE]["T"].get("C01_claims_all_instances_full").set_index("claim")
        t02 = D[PRIMARY_MODE]["T"].get("T02_algorithm_performance")
        t07 = D[PRIMARY_MODE]["T"].get("T07_bounds")
        t17 = D[PRIMARY_MODE]["T"].get("T17_objective_definition")
        we = weighting_effects(D[PRIMARY_MODE])
        base17 = t17[t17.objective == "sum_cc"].set_index("instance")
        dn17 = [
            pct_change(r.native_mean, base17.loc[r.instance].native_mean)
            for r in t17[t17.objective == "cc_x_value"].itertuples()
            if r.instance in base17.index
        ]
        checks = [
            (
                "A_obj_GA (tab_main)",
                t02[t02.algo == "GA"].lift_obj_vs_STRONGEST_greedy_pct.values,
                "A_obj_GA",
            ),
            (
                "B_native_GA (tab_main)",
                t02[t02.algo == "GA"].lift_native_vs_BEST_greedy_pct.values,
                "B_native_GA",
            ),
            ("D_milp_vs_heuristic (tab_main)", t07.milp_vs_heuristic_pct.values, "D_milp_vs_heuristic"),
            (
                "E_eqpp_vs_RandPart (tab_weighting)",
                we[we.variant == "CC_RandPartition"].d_eq.values,
                "E_eqpp_vs_CC_RandPartition",
            ),
            ("J_ccxvalue_vs_sumcc (tab_objdef)", dn17, "J_ccxvalue_vs_sumcc_native"),
        ]
        for label, arr, cid in checks:
            m2, lo, hi = bootstrap_ci(arr)
            r = c01.loc[cid]
            dmax = max(abs(m2 - r.mean_pct), abs(lo - r.ci_lo), abs(hi - r.ci_hi))
            L.append(
                f"  {label:36s}: table={m2:+.2f} [{lo:+.2f}, {hi:+.2f}] | C01={r.mean_pct:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | max_diff={dmax:.2e}"
            )
    except Exception as e:
        L.append(f"  (parity check error: {e})")

    txt = "\n".join(L)
    out_p = os.path.join(out, "DISK_VERIFICATION_SUMMARY.txt")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n" + txt)
    return out_p
