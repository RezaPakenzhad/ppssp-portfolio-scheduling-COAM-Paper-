# tables, claim tests and text summaries across instances

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from scipy.stats import friedmanchisquare
from scipy.stats import wilcoxon

from .config import (
    ALGOS,
    CLAIM_ALPHA,
    CRITERIA,
    CRIT_CORR_WARN,
    EQUIV_MARGIN_PCT,
    EXPLORATORY_LABELS,
    OUTPUT_FOLDER_NAME,
    PRIMARY,
    PROFILE,
    SCORE_VARIANTS,
    VERBOSE,
    log,
    run_state,
)
from .stats import boot_ci, describe, holm, mean_list, mean_metric, min_instances_holm, pct_diff
from .plots import save_fig


def emit(tables, name, df, out_dir, show=True):
    tables[name] = df
    df.to_csv(os.path.join(out_dir, "tables", f"{name}.csv"), index=False)
    if show and VERBOSE:
        print(f"\n=== {name} ===")
        print(df.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))


def across_instance_tests(mat):

    algos = list(mat)
    n = len(next(iter(mat.values())))
    out = dict(n_instances=n, friedman_p=float("nan"), pairs=[])
    if n >= 3 and len(algos) >= 3:
        try:
            out["friedman_p"] = float(friedmanchisquare(*[mat[a] for a in algos]).pvalue)
        except Exception:
            pass
    rows = []
    for a, b in [("GA", "SA"), ("GRASP", "SA"), ("GA", "GRASP")]:
        if a in mat and b in mat and n >= 2:
            try:
                p = float(wilcoxon(mat[a], mat[b]).pvalue)
            except Exception:
                p = 1.0
            rows.append(
                dict(a=a, b=b, p_raw=p, median_diff=float(np.median(np.array(mat[a]) - np.array(mat[b]))))
            )
    if rows:
        for r, q in zip(rows, holm([r["p_raw"] for r in rows])):
            r["p_holm"] = float(q)
    out["pairs"] = rows
    out["min_attainable_p"] = float(2 * 0.5**n) if n >= 1 else float("nan")
    return out


def build_report(all_results, out_dir):
    tables = {}
    R = [(s, r) for s, lst in all_results.items() for r in lst]
    if not R:
        log("No results to report.")
        return tables

    rows = []
    for s, r in R:
        ex = r["exec"]
        rows.append(
            dict(
                scale=s,
                instance=r["label"],
                instance_set=("exploratory" if r["label"] in EXPLORATORY_LABELS else "new"),
                N=r["n"],
                T=r["T"],
                TB=r["TB"],
                synergy_regime=r["regime"],
                n_synergy_groups=r["n_groups_total"],
                n_const_criteria=len(r["crit"]["const_criteria"]),
                const_criteria=",".join(r["crit"]["const_criteria"]) or "-",
                K=r["K"],
                silhouette_K=r["sil_at_K"],
                max_abs_corr=r["crit"]["max_abs_offdiag"],
                max_corr_pair=" & ".join(r["crit"]["max_pair"]),
                n_redundant_pairs=len(r["crit"]["flagged"]),
                init=r["init_name"],
                best_algo=r["best_algo"],
                funded=ex["n_funded"],
                window_util=ex["window_utilisation"],
                horizon_util=ex["horizon_utilisation"],
                last_spend_year=ex["last_spend_year"],
                synergy_groups_realised=f"{ex['synergy_groups_realised']}/{ex['synergy_groups_total']}",
                feasibility_violations=r["n_infeasible"],
                runtime_min=r["runtime_s"] / 60,
            )
        )
    emit(tables, "T01_instances", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        g_cc, g_best = r["baselines"]["Greedy_CC"], r["baselines"][r["best_greedy"]]
        strongest_obj = max(b["objective"] for b in r["baselines"].values())
        g_best_eq = max(b["equal_util"] for b in r["baselines"].values())
        for a in ALGOS:
            d = describe(r["algos"][a]["scores"])
            nat = describe([m["native_value"] for m in r["algos"][a]["metrics"]])
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    synergy_regime=r["regime"],
                    algo=a,
                    params=str(r["algos"][a]["params"]),
                    runs=d["n"],
                    obj_mean=d["mean"],
                    obj_sd=d["std"],
                    obj_median=d["median"],
                    obj_iqr=d["q3"] - d["q1"],
                    obj_ci_lo=d["ci_lo"],
                    obj_ci_hi=d["ci_hi"],
                    lift_obj_vs_greedyCC_pct=100
                    * (d["mean"] - r["greedy_cc_objective"])
                    / r["greedy_cc_objective"],
                    lift_obj_vs_STRONGEST_greedy_pct=100 * (d["mean"] - strongest_obj) / strongest_obj,
                    native_mean=nat["mean"],
                    native_sd=nat["std"],
                    lift_native_vs_greedyCC_pct=100
                    * (nat["mean"] - g_cc["native_value"])
                    / g_cc["native_value"],
                    lift_native_vs_BEST_greedy_pct=100
                    * (nat["mean"] - g_best["native_value"])
                    / g_best["native_value"],
                    equal_util_mean=float(np.mean([m["equal_util"] for m in r["algos"][a]["metrics"]])),
                    equal_util_per_project=float(
                        np.mean([m["equal_util"] / max(m["n_funded"], 1) for m in r["algos"][a]["metrics"]])
                    ),
                    lift_equalutil_vs_BEST_greedy_pct=100
                    * (np.mean([m["equal_util"] for m in r["algos"][a]["metrics"]]) - g_best_eq)
                    / g_best_eq,
                    risk_per_project=float(
                        np.mean([m["risk"] / max(m["n_funded"], 1) for m in r["algos"][a]["metrics"]])
                    ),
                    time_per_run_s=float(np.mean(r["algos"][a]["times"])),
                )
            )
    T2 = pd.DataFrame(rows)
    emit(tables, "T02_algorithm_performance", T2, out_dir)

    rows = []
    for s, r in R:
        for tag, st in (("objective", r["stats_obj"]), ("native_value", r["stats_nat"])):
            pr, kw = st
            for p in pr:
                rows.append(
                    dict(
                        scale=s,
                        instance=r["label"],
                        metric=tag,
                        a=p["a"],
                        b=p["b"],
                        mannwhitney_p=p["p_raw"],
                        holm_p=p["p_holm"],
                        cliffs_delta=p["cliffs_delta"],
                        kruskal_p=kw,
                    )
                )
    emit(tables, "T03_within_instance_tests", pd.DataFrame(rows), out_dir)

    rows = []
    for s, lst in all_results.items():
        if not lst:
            continue
        for metric, getter in (
            ("objective_mean", lambda r, a: float(np.mean(r["algos"][a]["scores"]))),
            (
                "native_value_mean",
                lambda r, a: float(np.mean([m["native_value"] for m in r["algos"][a]["metrics"]])),
            ),
        ):
            mat = {a: [getter(r, a) for r in lst] for a in ALGOS}
            t = across_instance_tests(mat)
            ranks = pd.DataFrame(mat).rank(axis=1, ascending=False).mean().to_dict()
            rows.append(
                dict(
                    scale=s,
                    metric=metric,
                    n_instances=t["n_instances"],
                    friedman_p=t["friedman_p"],
                    min_attainable_wilcoxon_p=t["min_attainable_p"],
                    mean_rank=str({k: round(v, 2) for k, v in ranks.items()}),
                    **{f"{p['a']}_vs_{p['b']}_holm_p": p["p_holm"] for p in t["pairs"]},
                    **{f"{p['a']}_vs_{p['b']}_median_diff": p["median_diff"] for p in t["pairs"]},
                )
            )
    emit(tables, "T04_across_instance_tests", pd.DataFrame(rows), out_dir)

    sub = (
        T2.groupby(["scale", "algo"])
        .agg(
            n_instances=("instance", "nunique"),
            lift_native_vs_BEST_greedy_mean=("lift_native_vs_BEST_greedy_pct", "mean"),
            lift_equalutil_vs_BEST_greedy_mean=("lift_equalutil_vs_BEST_greedy_pct", "mean"),
            lift_native_vs_BEST_greedy_sd=("lift_native_vs_BEST_greedy_pct", "std"),
            lift_native_vs_greedyCC_mean=("lift_native_vs_greedyCC_pct", "mean"),
            lift_obj_vs_greedyCC_mean=("lift_obj_vs_greedyCC_pct", "mean"),
            lift_obj_vs_STRONGEST_greedy_mean=("lift_obj_vs_STRONGEST_greedy_pct", "mean"),
            time_per_run_s=("time_per_run_s", "mean"),
        )
        .reset_index()
    )
    emit(tables, "T05_lift_summary", sub, out_dir)
    strat = (
        T2.groupby(["scale", "synergy_regime", "algo"])
        .agg(
            n_instances=("instance", "nunique"),
            lift_obj_vs_STRONGEST_greedy_mean=("lift_obj_vs_STRONGEST_greedy_pct", "mean"),
            lift_native_vs_BEST_greedy_mean=("lift_native_vs_BEST_greedy_pct", "mean"),
            lift_equalutil_vs_BEST_greedy_mean=("lift_equalutil_vs_BEST_greedy_pct", "mean"),
        )
        .reset_index()
    )
    emit(tables, "T05b_lift_by_synergy_regime", strat, out_dir)

    rows = []
    for s, r in R:
        for k, b in r["baselines"].items():
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    baseline=k,
                    objective=b["objective"],
                    native_value=b["native_value"],
                    equal_util=b["equal_util"],
                    n_funded=b["n_funded"],
                    feasible=b["feasible"],
                )
            )
    emit(tables, "T06_greedy_baselines", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        b = r["bounds"]
        if not b:
            continue
        rows.append(
            dict(
                scale=s,
                instance=r["label"],
                best_heuristic=b.get("best_heuristic"),
                lp_upper_bound=b.get("lp_upper_bound"),
                milp_dual_bound=b.get("milp_dual_bound"),
                tightest_upper_bound=b.get("tightest_upper_bound"),
                gap_to_tightest_ub_pct=b.get("gap_pct"),
                milp_incumbent=b.get("milp_incumbent"),
                milp_gap_pct=b.get("milp_gap_pct"),
                milp_matched_seconds=b.get("milp_matched_seconds"),
                milp_matched_incumbent=b.get("milp_matched_incumbent"),
                milp_obj_consistent=b.get("milp_obj_consistent"),
                milp_vs_heuristic_pct=b.get("milp_vs_heuristic_pct"),
                milp_model_feasible=b.get("milp_feasible"),
                milp_status=b.get("milp_status"),
                lp_status=b.get("lp_status"),
                note=b.get("note", b.get("error", "")),
            )
        )
    if rows:
        emit(tables, "T07_bounds", pd.DataFrame(rows), out_dir)
    rows = []
    for s, r in R:
        b = r["bounds"]
        for sw in b.get("milp_sweep", []) if b else []:
            ub = b.get("tightest_upper_bound")
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    seconds=sw["seconds"],
                    incumbent=sw["incumbent"],
                    dual_bound=sw["dual"],
                    gap_to_tightest_ub_pct=(
                        (100 * (ub - sw["incumbent"]) / ub) if (ub and sw["incumbent"] is not None) else None
                    ),
                    vs_best_heuristic_pct=(
                        (100 * (sw["incumbent"] - b["best_heuristic"]) / b["best_heuristic"])
                        if sw["incumbent"] is not None
                        else None
                    ),
                )
            )
    if rows:
        T7b = pd.DataFrame(rows)
        emit(tables, "T07b_milp_anytime", T7b, out_dir)
        try:
            agg = (
                T7b.dropna(subset=["vs_best_heuristic_pct"])
                .groupby(["scale", "seconds"])
                .vs_best_heuristic_pct.agg(
                    n_instances="count",
                    mean_pct="mean",
                    min_pct="min",
                    share_beating=lambda x: float((x > 0).mean()),
                )
                .reset_index()
            )
            emit(tables, "T07c_milp_anytime_summary", agg, out_dir)
        except Exception as e:
            log(f"(T07c skipped: {e})")
    rows = []
    for s, r in R:
        for name, d in (r.get("wrob") or {}).items():
            rows.append(dict(scale=s, instance=r["label"], scheme=name, **d))
    if rows:
        emit(tables, "T18_weight_perturbation", pd.DataFrame(rows), out_dir)
    rows = []
    for s, r in R:
        for d in r.get("critsens") or []:
            rows.append(dict(scale=s, instance=r["label"], **d))
    if rows:
        T19 = pd.DataFrame(rows)
        emit(tables, "T19_criteria_realism", T19, out_dir)
        try:
            emit(
                tables,
                "T19b_criteria_realism_summary",
                T19.drop(columns=["instance", "scale", "seed"]).groupby("variant").mean().reset_index(),
                out_dir,
            )
        except Exception as e:
            log(f"(T19b skipped: {e})")

    rows = []
    for s, r in R:
        w = r["wab"]
        for v in SCORE_VARIANTS:
            nat = [m["native_value"] for m in w[v]["metrics"]]
            eq = [m["equal_util"] for m in w[v]["metrics"]]
            row = dict(
                scale=s,
                instance=r["label"],
                variant=v,
                native_mean=np.mean(nat),
                native_sd=np.std(nat),
                equal_util_mean=np.mean(eq),
                greedy_native=w[v]["greedy"]["native_value"],
            )
            if v != PRIMARY:
                pn = [p for p in w["stats_native_value"]["pairs"] if p["b"] == v][0]
                row.update(holm_p_vs_proposed=pn["p_holm"], cliffs_delta_vs_proposed=pn["cliffs_delta"])
            row["kruskal_p"] = w["stats_native_value"]["kruskal_p"]
            rows.append(row)
    T8 = pd.DataFrame(rows)
    emit(tables, "T08_weighting_ablation", T8, out_dir)
    rows = []
    for s, lst in all_results.items():
        if len(lst) >= 2:
            mat = {
                v: [np.mean([m["native_value"] for m in r["wab"][v]["metrics"]]) for r in lst]
                for v in SCORE_VARIANTS
            }
            ps = []
            for v in SCORE_VARIANTS:
                if v == PRIMARY:
                    continue
                try:
                    ps.append((v, float(wilcoxon(mat[PRIMARY], mat[v]).pvalue)))
                except Exception:
                    ps.append((v, 1.0))
            adj = holm([p for _, p in ps])
            for (v, p), q in zip(ps, adj):
                rows.append(
                    dict(
                        scale=s,
                        n_instances=len(lst),
                        proposed_vs=v,
                        wilcoxon_p=p,
                        holm_p=float(q),
                        median_native_diff=float(np.median(np.array(mat[PRIMARY]) - np.array(mat[v]))),
                    )
                )
    if rows:
        emit(tables, "T08b_weighting_across_instances", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        for k in r["ksens"]:
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    K=str(k["K"]),
                    selected=k["is_selected"],
                    spearman_vs_selected=k["spearman_vs_selected"],
                    top10_jaccard=k["top10_jaccard"],
                    greedy_native_value=k["greedy_native_value"],
                )
            )
    emit(tables, "T09a_K_sensitivity", pd.DataFrame(rows), out_dir)
    emit(
        tables,
        "T09b_cluster_stability",
        pd.DataFrame([dict(scale=s, instance=r["label"], K=r["K"], **r["stab"]) for s, r in R]),
        out_dir,
    )

    rows = []
    for s, r in R:
        d = r["decomp"]
        g = np.mean([m["native_value"] for m in mean_list(d["greedy_cc"]["metrics"])])
        for arm in (
            "greedy_cc",
            "init_greedy",
            "opt_cc_no_synergy",
            "opt_cc_synergy",
            "opt_native_value",
            "greedy_shuffled",
            "opt_shuffled",
        ):
            nat = [m["native_value"] for m in mean_list(d[arm]["metrics"])]
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    arm=arm,
                    n=len(nat),
                    native_mean=np.mean(nat),
                    native_sd=np.std(nat),
                    vs_greedyCC_pct=100 * (np.mean(nat) - g) / g,
                    equal_util_mean=float(np.mean([m["equal_util"] for m in mean_list(d[arm]["metrics"])])),
                    risk_mean=float(np.mean([m["risk"] for m in mean_list(d[arm]["metrics"])])),
                    equal_util_per_project=float(
                        np.mean(
                            [m["equal_util"] / max(m["n_funded"], 1) for m in mean_list(d[arm]["metrics"])]
                        )
                    ),
                    risk_per_project=float(
                        np.mean([m["risk"] / max(m["n_funded"], 1) for m in mean_list(d[arm]["metrics"])])
                    ),
                    funded_mean=float(np.mean([m["n_funded"] for m in mean_list(d[arm]["metrics"])])),
                    cc_per_project=float(
                        np.mean([m["cc_sum"] / max(m["n_funded"], 1) for m in mean_list(d[arm]["metrics"])])
                    ),
                    **{
                        f"crit_{c}": float(np.mean([m["crit_mean"][j] for m in mean_list(d[arm]["metrics"])]))
                        for j, c in enumerate(CRITERIA)
                    },
                    true_cc_objective_mean=float(np.mean(d[arm]["true_obj"])),
                )
            )
    T10 = pd.DataFrame(rows)
    emit(tables, "T10_signal_decomposition", T10, out_dir)

    rows = []
    for s, r in R:
        df = pd.DataFrame(r["rr"]["rows"])
        if df.empty:
            continue
        df["arg"] = df["arg"].astype(str)
        g = (
            df.groupby(["scenario", "arg", "scorer"])
            .agg(
                removed_frac=("removed_frac", "mean"),
                spearman_mean=("spearman", "mean"),
                spearman_min=("spearman", "min"),
                kendall_mean=("kendall", "mean"),
                top10_jaccard_mean=("top10_jaccard", "mean"),
            )
            .reset_index()
        )
        g.insert(0, "instance", r["label"])
        g.insert(0, "scale", s)
        g["frozen_scorer_max_abs_diff"] = r["rr"]["frozen_max_abs_diff"]
        g["pool_share_attaining_an_extreme"] = r["rr"]["extreme_frac"]
        rows.append(g)
    if rows:
        emit(tables, "T11_rank_reversal", pd.concat(rows, ignore_index=True), out_dir)

    rows = []
    for s, r in R:
        d = r["diag"]
        rows.append(
            dict(
                scale=s,
                instance=r["label"],
                rho_CC_vs_weighted_sum=d["rho_cc_vs_weighted_sum"],
                rho_Euclid_L2_vs_paper_L1=d["rho_euclid_vs_l1"],
                top10_jaccard_Euclid_vs_L1=d["top10_jaccard_euclid_vs_l1"],
                cc_mean=d["cc_stats"]["mean"],
                cc_sd=d["cc_stats"]["sd"],
                cc_cv=d["cc_stats"]["cv"],
                cc_min=d["cc_stats"]["min"],
                cc_max=d["cc_stats"]["max"],
                fpis_unique=str(sorted(set(round(v, 6) for v in d["anchors_fpis"]))),
                fnis_unique=str(sorted(set(round(v, 6) for v in d["anchors_fnis"]))),
                rho_eps0_vs_eps10=d["eps_rows"][0]["spearman_vs_eps10"],
                rho_eps20_vs_eps10=d["eps_rows"][-1]["spearman_vs_eps10"],
                w_global=str(np.round(d["w_global"], 3).tolist()),
            )
        )
    emit(tables, "T12_scoring_diagnostics", pd.DataFrame(rows), out_dir)
    rows = [
        dict(scale=s, instance=r["label"], dropped_criterion=c, spearman_vs_full=v)
        for s, r in R
        for c, v in r["diag"].get("loo_rho", {}).items()
    ]
    if rows:
        emit(tables, "T12b_leave_one_criterion_out", pd.DataFrame(rows), out_dir, show=False)

    rows = []
    for s, r in R:
        for m, b in sorted(r["budget"].items()):
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    budget_mult=m,
                    greedy_cc=b["greedy_cc"],
                    best_greedy=b["best_greedy"],
                    best_greedy_name=b["best_greedy_name"],
                    algo_mean=np.mean(b["algo_scores"]),
                    algo_sd=np.std(b["algo_scores"]),
                    init_greedy=b["init_greedy"],
                    lift_vs_best_greedy_pct=100
                    * (np.mean(b["algo_scores"]) - b["best_greedy"])
                    / b["best_greedy"],
                )
            )
    emit(tables, "T13_budget_sensitivity", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        base_nat = np.mean([m["native_value"] for m in r["objdef"]["sum_cc"]["metrics"]])
        for name, o in r["objdef"].items():
            ms = o["metrics"]
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    objective=name,
                    score_cv=o["cv"],
                    runs=len(ms),
                    native_mean=np.mean([m["native_value"] for m in ms]),
                    native_vs_sum_cc_pct=100
                    * (np.mean([m["native_value"] for m in ms]) - base_nat)
                    / base_nat,
                    equal_util_per_project=np.mean([m["equal_util"] / max(m["n_funded"], 1) for m in ms]),
                    risk_per_project=np.mean([m["risk"] / max(m["n_funded"], 1) for m in ms]),
                    cc_per_project=np.mean([m["cc_sum"] / max(m["n_funded"], 1) for m in ms]),
                    funded_mean=np.mean([m["n_funded"] for m in ms]),
                )
            )
    emit(tables, "T17_objective_definition", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        if r["nsga"]:
            best_alg = max(np.mean(r["algos"][a]["scores"]) for a in ALGOS)
            for name, e in r["nsga"].items():
                rows.append(
                    dict(
                        scale=s,
                        instance=r["label"],
                        objectives=name,
                        algorithm=e.get("algorithm", "nsga2"),
                        pop=e["pop"],
                        final_front=e["final_front"],
                        front_over_pop=e["front_frac"],
                        saturation_generation=e["saturation_generation"],
                        generations=e["n_generations"],
                        best_scalar_in_front=e["best_scalar_in_front"],
                        best_metaheuristic_mean=best_alg,
                        scalar_gap_vs_metaheuristic_pct=100
                        * (best_alg - e["best_scalar_in_front"])
                        / best_alg,
                        scalarised_dominated_in_own_space=e.get("scalarised_dominated_in_own_space"),
                        n_front_members_dominating_scalarised=e.get("n_dominating_scalarised"),
                        hv_mc=e.get("hv_mc"),
                        hv_mc_scalarised_point=e.get("hv_mc_scalarised_point"),
                        n_reference_points=e.get("n_reference_points"),
                        scalarised_schedule_dominated_by_2D_front=e.get("best_algo_dominated_by_front"),
                    )
                )
    if rows:
        emit(tables, "T14_nsga", pd.DataFrame(rows), out_dir)

    rows = []
    for s, r in R:
        for a in ALGOS:
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    algo=a,
                    tuning_source=r["tuning_source"],
                    chosen=str(r["tuning"][a]["params"]),
                    configs_tried=r["tuning"][a].get("n_configs"),
                    tune_evals_per_run=r["tuning"][a].get("tune_evals_per_run"),
                    tune_runs=r["tuning"][a].get("tune_runs"),
                    at_grid_boundary=",".join(r["tuning"][a].get("edge_params", [])) or "-",
                    grid_means=str([round(t[1], 3) for t in r["tuning"][a]["table"]]),
                )
            )
    emit(tables, "T15_tuning", pd.DataFrame(rows), out_dir, show=False)
    rows = []
    for s, r in R:
        for c in CRITERIA:
            rows.append(
                dict(
                    scale=s,
                    instance=r["label"],
                    criterion=c,
                    spearman_with_cost=r["crit"]["leak_cost"][c],
                    spearman_with_duration=r["crit"]["leak_duration"][c],
                )
            )
    emit(tables, "T16_criteria_leakage", pd.DataFrame(rows), out_dir, show=False)

    try:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
        for a in ALGOS:
            g2 = T2[T2.algo == a].groupby("scale")["lift_equalutil_vs_BEST_greedy_pct"]
            ax[2].errorbar(
                g2.mean().index,
                g2.mean().values,
                yerr=g2.std().fillna(0).values,
                marker="o",
                capsize=3,
                label=a,
            )
            g = T2[T2.algo == a].groupby("scale")["lift_native_vs_BEST_greedy_pct"]
            ax[0].errorbar(
                g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, marker="o", capsize=3, label=a
            )
            ax[1].plot(T2[T2.algo == a].groupby("scale")["time_per_run_s"].mean(), marker="s", label=a)
        ax[0].axhline(0, c="k", lw=0.5)
        ax[0].set_xlabel("N")
        ax[0].set_ylabel("lift in native value vs BEST greedy (%)")
        ax[0].legend()
        ax[1].set_xlabel("N")
        ax[1].set_ylabel("seconds per run")
        ax[1].legend()
        ax[2].axhline(0, c="k", lw=0.5)
        ax[2].set_xlabel("N")
        ax[2].set_ylabel("lift in equal-weight 7-criteria utility vs BEST greedy (%)")
        ax[2].legend()
        save_fig(fig, out_dir, "cross_scale_summary.png")
    except Exception as e:
        log(f"(cross-scale figure skipped: {e})")
        plt.close("all")
    return tables


def evidence_report(all_results, out_dir=None, echo=True, mode_label=None):

    L = []

    def P(s=""):
        L.append(str(s))
        if echo:
            print(s)

    mode_label = mode_label or run_state.objective_mode
    R = [(s, r) for s, lst in all_results.items() for r in lst]
    if not R:
        return ""
    n_new = sum(1 for _, r in R if r["label"] not in EXPLORATORY_LABELS)

    def ci(x):
        x = np.array([v for v in x if v is not None and np.isfinite(v)], float)
        if len(x) == 0:
            return "n/a"
        lo, hi = boot_ci(x, B=2000) if len(x) > 1 else (float(x[0]), float(x[0]))
        return f"{x.mean():+.2f}% [{lo:+.2f},{hi:+.2f}] (n={len(x)})"

    P("\n" + "=" * 78)
    P(
        f"story evidence | objective mode {mode_label} | {len(R)} instances ({n_new} new / {len(R) - n_new} exploratory) | code {run_state.code_version}"
    )
    P("=" * 78)
    P(
        "\n[1] scheduling layer: exact solver vs metaheuristics (relative %, mean [95% bootstrap CI over instances])"
    )
    for s in sorted(all_results):
        b = [r["bounds"] for r in all_results[s] if r.get("bounds")]
        if not b:
            continue
        P(
            f"  N={s}: MILP vs best metaheuristic {ci([x.get('milp_vs_heuristic_pct') for x in b])} | MILP gap to bound {ci([x.get('milp_gap_pct') for x in b])}"
            f" | best metaheuristic gap to bound {ci([x.get('gap_pct') for x in b])}"
        )
        mt = [
            pct_diff(x["milp_matched_incumbent"], x["best_heuristic"])
            for x in b
            if x.get("milp_matched_incumbent") is not None and x.get("best_heuristic")
        ]
        if mt:
            P(f"        MILP with the wall-clock of one metaheuristic run vs best metaheuristic: {ci(mt)}")
        sw = {}
        for x in b:
            for e in x.get("milp_sweep") or []:
                if e.get("incumbent") is not None and x.get("best_heuristic"):
                    sw.setdefault(e["seconds"], []).append(pct_diff(e["incumbent"], x["best_heuristic"]))
        for t in sorted(sw):
            P(
                f"        MILP capped at {t:>4}s: {np.mean(sw[t]):+.2f}% vs best metaheuristic (better in {sum(v > 0 for v in sw[t])}/{len(sw[t])} instances)"
            )
    P(
        "\n[2] clustering / weighting on neutral metrics of greedy-plus-search schedules (proposed minus alternative; positive = proposed better)"
    )
    for v in SCORE_VARIANTS:
        if v == PRIMARY:
            continue
        eq = [
            pct_diff(
                mean_metric(r["wab"][PRIMARY]["metrics"], "equal_util", True),
                mean_metric(r["wab"][v]["metrics"], "equal_util", True),
            )
            for _, r in R
        ]
        nat = [
            pct_diff(
                mean_metric(r["wab"][PRIMARY]["metrics"], "native_value"),
                mean_metric(r["wab"][v]["metrics"], "native_value"),
            )
            for _, r in R
        ]
        P(
            f"  vs {v.replace('CC_', ''):13s} 7-criteria utility per funded project {ci(eq)} | benchmark value {ci(nat)}"
        )
    P("\n[3] rank stability after re-fitting the whole scoring layer on reduced pools (Spearman)")
    per = {}
    for _, r in R:
        rr = pd.DataFrame(r["rr"]["rows"])
        if rr.empty:
            continue
        for sc, g in rr.groupby("scorer"):
            per.setdefault(sc, []).append((float(g.spearman.mean()), float(g.spearman.min())))
    for sc, v in per.items():
        P(
            f"  {sc:14s} mean over scenarios {np.mean([a for a, _ in v]):.4f} | mean of per-instance worst scenario {np.mean([b for _, b in v]):.3f} | overall worst {np.min([b for _, b in v]):.3f}"
        )
    P("\n[4] method diagnostics")
    rho = [r["diag"]["rho_cc_vs_weighted_sum"] for _, r in R]
    eu = [r["diag"]["rho_euclid_vs_l1"] for _, r in R]
    P(
        f"  TOPSIS closeness vs plain weighted sum: Spearman {min(rho):.5f}..{max(rho):.5f} | Euclidean-aggregated vs summed form: {np.nanmin(eu):.3f}..{np.nanmax(eu):.3f}"
    )
    P(
        f"  silhouette at chosen K: {min(r['sil_at_K'] for _, r in R):.2f}..{max(r['sil_at_K'] for _, r in R):.2f} | K-means ARI single start (min over seeds): "
        f"{min(r['stab']['ari_single_start_min'] for _, r in R):.2f}..{max(r['stab']['ari_single_start_min'] for _, r in R):.2f}"
    )
    P(
        f"  instances with a constant (degenerate) criterion: {sum(1 for _, r in R if r['crit']['const_criteria'])}/{len(R)}"
    )
    P(
        "\n[5] weight uncertainty (Dirichlet-perturbed weights; greedy schedule rebuilt each time; mean over instances)"
    )
    for name in ("local_critic", "global_critic", "shrink_critic", "equal"):
        rows = [r["wrob"][name] for _, r in R if r.get("wrob") and name in r["wrob"]]
        if rows:
            P(
                f"  {name:14s} funded-set Jaccard {np.mean([x['jaccard_mean'] for x in rows]):.3f} (worst {np.min([x['jaccard_min'] for x in rows]):.3f})"
                f" | score Spearman {np.mean([x['spearman_mean'] for x in rows]):.4f} | SD of benchmark value change {np.mean([x['native_pct_sd'] for x in rows]):.2f}%"
                f" | SD of utility/project change {np.mean([x['eqpp_pct_sd'] for x in rows]):.2f}%"
            )
    P(
        "\n[6] criteria realism (alternative measurement of the six proxies; scoring layer refitted; schedules judged on the original neutral metrics)"
    )
    cs = pd.DataFrame([x for _, r in R if r.get("critsens") for x in r["critsens"]])
    if not cs.empty:
        g = cs.drop(columns=["seed"]).groupby("variant").mean(numeric_only=True)
        for v, row in g.iterrows():
            P(
                f"  {v:20s} score Spearman vs baseline {row['spearman_vs_baseline']:.3f} | top-10% overlap {row['top10_jaccard_vs_baseline']:.2f} | proposed vs global (utility/project) "
                f"{row['proposed_vs_global_eqpp_pct']:+.2f}% | vs random partition {row['proposed_vs_randpart_eqpp_pct']:+.2f}% | vs shrinkage {row['proposed_vs_shrink_eqpp_pct']:+.2f}%"
            )
    P(
        "\n[7] many-objective baselines (NSGA-II and NSGA-III, same evaluation budget; only instances with an NSGA run)"
    )
    nr = [r for _, r in R if r.get("nsga")]
    if nr:
        for k in ("2obj", "4obj", "4obj_nsga3", "7obj", "7obj_nsga3"):
            es = [(r, r["nsga"][k]) for r in nr if k in r["nsga"]]
            if not es:
                continue
            line = f"  {k:11s} (n={len(es)}) front/pop {np.mean([e['front_frac'] for _, e in es]):.2f}"
            dm = [
                e["scalarised_dominated_in_own_space"]
                for _, e in es
                if e.get("scalarised_dominated_in_own_space") is not None
            ]
            if dm:
                line += f" | scalarised schedule dominated by this front in {sum(dm)}/{len(dm)}"
            gp = [
                100
                * (max(np.mean(r["algos"][a]["scores"]) for a in ALGOS) - e["best_scalar_in_front"])
                / max(np.mean(r["algos"][a]["scores"]) for a in ALGOS)
                for r, e in es
            ]
            line += f" | best scalar utility reachable from the front is {abs(np.mean(gp)):.1f}% {'below' if np.mean(gp) >= 0 else 'above'} the scalarised optimiser"
            hv = [e["hv_mc"] for _, e in es if e.get("hv_mc") is not None]
            if hv:
                line += f" | MC hypervolume fraction {np.mean(hv):.3f} (single scalarised schedule: {np.mean([e['hv_mc_scalarised_point'] for _, e in es if e.get('hv_mc') is not None]):.3f})"
            P(line)
        P(
            "  (front/pop = 1.00: the non-dominated set fills the population, i.e. dominance alone no longer discriminates; hypervolume fractions are"
            " comparable only between NSGA-II and NSGA-III of the same objective space.)"
        )
    else:
        P("  no NSGA runs recorded")
    P(
        "\nUse the claim tables (CLAIMS_VERDICT.txt, C02 = confirmatory) for significance statements; this file is descriptive."
    )
    if out_dir:
        with open(os.path.join(out_dir, "STORY_EVIDENCE.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(L))
    return "\n".join(L)


def headlines(all_results, out_dir=None):
    lines = []

    def P(s=""):
        lines.append(str(s))
        if VERBOSE:
            print(s)

    R = [(s, r) for s, lst in all_results.items() for r in lst]
    if not R:
        return
    P("\n" + "=" * 78 + "\nHEADLINES\n" + "=" * 78)
    P(
        f"* Feasibility violations found (decoder outputs + validator + random permutations): {sum(r['n_infeasible'] for _, r in R)}"
    )
    flagged = [
        f"{r['label']}: {[(a, b, round(c, 2)) for a, b, c in r['crit']['flagged']]}"
        for _, r in R
        if r["crit"]["flagged"]
    ]
    P(
        f"* Redundant criteria (|r| > {CRIT_CORR_WARN} after direction adjustment): "
        + ("none" if not flagged else "; ".join(flagged))
    )
    mx = max(r["crit"]["max_abs_offdiag"] for _, r in R)
    P(f"  largest |r| between two criteria over all instances: {mx:.2f}")
    rhos = [r["diag"]["rho_cc_vs_weighted_sum"] for _, r in R]
    P(
        f"* TOPSIS closeness vs plain weighted sum (same weights): Spearman {min(rhos):.5f} .. {max(rhos):.5f}"
        "  -> if ~1, the 'fuzzy TOPSIS' ranks exactly like a weighted sum; state this or change the method."
    )
    sil_max = [max(r["silhouette"].values()) for _, r in R]
    sil_rng = [max(r["silhouette"].values()) - min(r["silhouette"].values()) for _, r in R]
    ari = [r["stab"]["ari_init_mean"] for _, r in R]
    ari1 = [r["stab"]["ari_single_start_mean"] for _, r in R]
    P(
        f"* Cluster structure: best mean silhouette {min(sil_max):.2f} .. {max(sil_max):.2f} (range across K=2..8 only "
        f"{min(sil_rng):.2f} .. {max(sil_rng):.2f}); K-means ARI over seeds: pipeline setting (n_init=10) {min(ari):.2f} .. {max(ari):.2f}, single starts {min(ari1):.2f} .. {max(ari1):.2f}"
        + (
            "  -> silhouette < 0.25 means no substantial cluster structure: the K choice is close to arbitrary."
            if max(sil_max) < 0.25
            else ""
        )
    )
    shares = [r["rr"]["extreme_frac"] for _, r in R]
    P(
        f"* Rank-reversal: share of the pool attaining a global extreme on some NON-constant criterion (ties included): "
        f"{min(shares):.0%} .. {max(shares):.0%} (median {np.median(shares):.0%})"
        + (
            "  -> too large for a tie-inclusive 'remove the anchors' test; the raw-attribute boundary scenario is used instead."
            if np.median(shares) > 0.30
            else ""
        )
    )
    nconst = [len(r["crit"]["const_criteria"]) for _, r in R]
    from collections import Counter

    cc_count = Counter(c for _, r in R for c in r["crit"]["const_criteria"])
    P(
        f"* Degenerate criteria: {sum(1 for k in nconst if k > 0)} of {len(R)} instances have at least one CONSTANT criterion "
        f"(effective number of criteria {7 - max(nconst)}..{7 - min(nconst)}); counts per criterion: {dict(cc_count) or 'none'}"
    )
    reg = Counter(r["regime"] for _, r in R)
    P(
        f"* Synergy regimes among test instances (same filename signature!): {dict(reg)}  -> see T05b; pool results only with care."
    )
    P(
        "* Last year with spending vs initiation window T: "
        + "; ".join(
            f"N={s2}: {min(r['exec']['last_spend_year'] for r in l)}..{max(r['exec']['last_spend_year'] for r in l)} (T={l[0]['T']})"
            for s2, l in all_results.items()
            if l
        )
        + "  -> describe T as an initiation window, not a planning horizon."
    )
    e0 = [r["diag"]["eps_rows"][0]["spearman_vs_eps10"] for _, r in R]
    P(f"* Fuzzy spread (eps=0 crisp vs eps=0.10): Spearman {min(e0):.5f} .. {max(e0):.5f}")
    re = [r["diag"]["rho_euclid_vs_l1"] for _, r in R]
    rj = [r["diag"]["top10_jaccard_euclid_vs_l1"] for _, r in R]
    P(
        f"* Classical Euclidean-aggregated TOPSIS vs the summed-distance form: Spearman {min(re):.3f} .. {max(re):.3f}, "
        f"top-10% overlap {min(rj):.2f} .. {max(rj):.2f}  (only the Euclidean form is NOT a weighted sum; see CC_Euclid in T08)"
    )
    cvs = [r["diag"]["cc_stats"]["cv"] for _, r in R]
    P(
        f"* Dispersion of CC across projects: coefficient of variation {min(cvs):.0%} .. {max(cvs):.0%} "
        f"(mean CC {np.mean([r['diag']['cc_stats']['mean'] for _, r in R]):.3f})"
        + (
            "  -> low dispersion makes sum(CC) behave like a project count (see T17 and the per-project columns of T10)."
            if max(cvs) < 0.30
            else ""
        )
    )
    rr_rows = [
        dict(scorer=x["scorer"], scenario=x["scenario"], rho=x["spearman"])
        for _, r in R
        for x in r["rr"]["rows"]
    ]
    if rr_rows:
        rdf = pd.DataFrame(rr_rows)
        smooth = rdf[rdf.scenario.isin(["random", "random_rederived_pct"])]
        struct = rdf[~rdf.scenario.isin(["random", "random_rederived_pct"])]
        fmt = lambda d: ", ".join(
            f"{k} {g.rho.mean():.3f} (min {g.rho.min():.3f})" for k, g in d.groupby("scorer")
        )
        P("* Rank stability after re-fitting on a reduced pool, mean Spearman (min):")
        P(f"    random removals (1-30%): {fmt(smooth)}")
        P(
            f"    structural removals (best/worst tails, raw-extreme boundary projects, whole clusters): {fmt(struct)}"
        )
        P(
            "    -> if 'proposed' is not clearly above 'global_critic'/'equal_weights', clustering adds instability, not stability."
        )
    P(
        "* Tuning: "
        + "; ".join(sorted(set(r["tuning_source"] for _, r in R)))
        + f" | objective mode: {run_state.objective_mode}"
    )
    for s2, l in all_results.items():
        if l:
            t0 = l[0]["tuning"]
            P(
                f"    N={s2} tuned parameters: "
                + "; ".join(
                    f"{a}={t0[a]['params']}"
                    + (f" [at grid boundary: {t0[a]['edge_params']}]" if t0[a].get("edge_params") else "")
                    for a in ALGOS
                )
            )
    for s2, lst2 in all_results.items():
        if lst2:
            m_pairs, m_var = 3, len(SCORE_VARIANTS) - 1
            need3, need_v = min_instances_holm(m_pairs), min_instances_holm(m_var)
            P(
                f"* N={s2}: {len(lst2)} test instance(s). Exact Wilcoxon with Holm needs >= {need3} instances for the {m_pairs} algorithm pairs "
                f"and >= {need_v} for the {m_var} weighting comparisons to be able to reach p<0.05"
                + ("  -> NOT enough instances for that family." if len(lst2) < max(need3, need_v) else "")
            )
    for s, lst in all_results.items():
        if not lst:
            continue
        n = len(lst)
        best_obj = [max(np.mean(r["algos"][a]["scores"]) for a in ALGOS) for r in lst]
        strong = [max(b["objective"] for b in r["baselines"].values()) for r in lst]
        gcc = [r["greedy_cc_objective"] for r in lst]
        lift_s = 100 * (np.array(best_obj) - np.array(strong)) / np.array(strong)
        lift_g = 100 * (np.array(best_obj) - np.array(gcc)) / np.array(gcc)
        winners = pd.Series([r["best_algo"] for r in lst]).value_counts().to_dict()
        P(
            f"* N={s} ({n} instance(s)): best algorithm per instance {winners}; best optimiser vs Greedy_CC {lift_g.mean():+.1f}% "
            f"(sd {lift_g.std():.1f}); vs strongest greedy {lift_s.mean():+.1f}% (sd {lift_s.std():.1f})"
        )
        d_real = [np.mean([m["native_value"] for m in r["decomp"]["opt_cc_synergy"]["metrics"]]) for r in lst]
        d_shuf = [np.mean([m["native_value"] for m in r["decomp"]["opt_shuffled"]["metrics"]]) for r in lst]
        d_nosyn = [
            np.mean([m["native_value"] for m in r["decomp"]["opt_cc_no_synergy"]["metrics"]]) for r in lst
        ]
        d_g = [r["decomp"]["greedy_cc"]["metrics"][0]["native_value"] for r in lst]
        P(
            f"    native value: Greedy_CC {np.mean(d_g):,.0f} | optimiser w/o synergy term {np.mean(d_nosyn):,.0f} | "
            f"optimiser on SHUFFLED criteria {np.mean(d_shuf):,.0f} | optimiser on real criteria {np.mean(d_real):,.0f} "
            f"(real vs shuffled {100 * (np.mean(d_real) - np.mean(d_shuf)) / np.mean(d_shuf):+.1f}%)"
        )
        nat_best = [max(b["native_value"] for b in r["baselines"].values()) for r in lst]
        nat_opt = [np.mean([m["native_value"] for m in r["algos"][r["best_algo"]]["metrics"]]) for r in lst]
        nat_gcc = [r["baselines"]["Greedy_CC"]["native_value"] for r in lst]
        P(
            f"    neutral native value of the best optimiser: {100 * (np.mean(nat_opt) - np.mean(nat_gcc)) / np.mean(nat_gcc):+.1f}% vs Greedy_CC, "
            f"{100 * (np.mean(nat_opt) - np.mean(nat_best)) / np.mean(nat_best):+.1f}% vs the best greedy on that metric"
            "  (the scalar CC objective and native value need not move together)"
        )
        mg = [r["bounds"] for r in lst if r["bounds"].get("milp_incumbent") is not None]
        if mg:
            P(
                f"    MILP ({mg[0].get('milp_seconds')} s limit): incumbent is within {np.mean([b['milp_gap_pct'] for b in mg]):.2f}% of the proven bound and "
                f"{np.mean([b['milp_vs_heuristic_pct'] for b in mg]):+.1f}% vs the best metaheuristic on the scalar objective"
                "  -> if the MILP is competitive, the 'exact solvers fail at scale' motivation must be revised."
            )

        def _arm(arm, key, per_project=False):
            f = (lambda m: m[key] / max(m["n_funded"], 1)) if per_project else (lambda m: m[key])
            return np.mean([np.mean([f(m) for m in mean_list(r["decomp"][arm]["metrics"])]) for r in lst])

        P(
            f"    PRICE OF SCALARISATION (optimiser on CC vs optimiser on the benchmark's native value): "
            f"native value {100 * (_arm('opt_cc_synergy', 'native_value') - _arm('opt_native_value', 'native_value')) / _arm('opt_native_value', 'native_value'):+.1f}%, "
            f"equal-weight composite utility PER FUNDED PROJECT {100 * (_arm('opt_cc_synergy', 'equal_util', True) - _arm('opt_native_value', 'equal_util', True)) / _arm('opt_native_value', 'equal_util', True):+.1f}%, "
            f"risk PER FUNDED PROJECT {100 * (_arm('opt_cc_synergy', 'risk', True) - _arm('opt_native_value', 'risk', True)) / _arm('opt_native_value', 'risk', True):+.1f}%, "
            f"projects funded {_arm('opt_cc_synergy', 'n_funded'):.0f} vs {_arm('opt_native_value', 'n_funded'):.0f}"
        )
        arms = ("greedy_cc", "opt_cc_no_synergy", "opt_cc_synergy", "opt_native_value")
        cc_pp = [_arm(a2, "cc_sum", True) for a2 in arms]
        fund = [_arm(a2, "n_funded") for a2 in arms]
        P(
            f"    count effect: mean CC per funded project across arms {min(cc_pp):.3f} .. {max(cc_pp):.3f} "
            f"(spread {100 * (max(cc_pp) - min(cc_pp)) / min(cc_pp):.0f}%) while funded projects range {min(fund):.0f} .. {max(fund):.0f}"
        )
        od = {k: [r["objdef"][k] for r in lst] for k in ("sum_cc", "cc_rescaled", "cc_x_value")}
        od_nat = {
            k: np.mean([np.mean([m["native_value"] for m in o["metrics"]]) for o in v]) for k, v in od.items()
        }
        od_eq = {
            k: np.mean([np.mean([m["equal_util"] / max(m["n_funded"], 1) for m in o["metrics"]]) for o in v])
            for k, v in od.items()
        }
        od_n = {
            k: np.mean([np.mean([m["n_funded"] for m in o["metrics"]]) for o in v]) for k, v in od.items()
        }
        P(
            "    objective definition (exploratory, vs sum_cc): "
            + "; ".join(
                f"{k}: native {100 * (od_nat[k] - od_nat['sum_cc']) / od_nat['sum_cc']:+.1f}%, 7-criteria utility/project {100 * (od_eq[k] - od_eq['sum_cc']) / od_eq['sum_cc']:+.1f}%, funded {od_n[k]:.0f}"
                for k in od
                if k != "sum_cc"
            )
        )
        sw = lst[0]["bounds"].get("milp_sweep") if lst[0]["bounds"] else None
        if sw:
            P(
                "    MILP anytime profile (first instance): "
                + ", ".join(
                    f"{x['seconds']}s -> {x['incumbent']:.1f}" for x in sw if x["incumbent"] is not None
                )
            )
        pw = [np.mean([m["native_value"] for m in r["wab"][PRIMARY]["metrics"]]) for r in lst]
        pg = [np.mean([m["native_value"] for m in r["wab"]["CC_GlobalW"]["metrics"]]) for r in lst]
        prp = [np.mean([m["native_value"] for m in r["wab"]["CC_RandPartition"]["metrics"]]) for r in lst]
        P(
            f"    null control: local CRITIC on the real K-means partition vs on a random partition of the same sizes: "
            f"{100 * (np.mean(pw) - np.mean(prp)) / np.mean(prp):+.1f}% native value  (if ~0, the cluster STRUCTURE is not what matters)"
        )
        P(
            f"    local CRITIC (proposed) vs global CRITIC on native value: {100 * (np.mean(pw) - np.mean(pg)) / np.mean(pg):+.1f}% "
            f"(see T08/T08b for tests)"
        )
        gaps = [r["bounds"].get("gap_pct") for r in lst if r["bounds"].get("gap_pct") is not None]
        if gaps:
            P(
                f"    gap of best heuristic to the tightest proven upper bound: mean {np.mean(gaps):.1f}% (n={len(gaps)})"
            )
        dom = [r["nsga"]["2obj"]["best_algo_dominated_by_front"] for r in lst if r["nsga"]]
        if dom:
            P(
                f"    scalarised schedule dominated by the 2-objective NSGA-II front in {sum(dom)}/{len(dom)} instance(s)"
            )
        for k2 in ("4obj", "4obj_nsga3", "7obj", "7obj_nsga3"):
            d2 = [
                r["nsga"][k2]["scalarised_dominated_in_own_space"]
                for r in lst
                if r["nsga"] and k2 in r["nsga"]
            ]
            if d2:
                P(
                    f"    scalarised schedule dominated by the {k2} front (same objective space) in {sum(d2)}/{len(d2)} instance(s)"
                )
        if n < 6:
            P(
                f"    WARNING: only {n} instance(s): across-instance Wilcoxon cannot reach p<0.05 with n<6 (use >= 10 instances)."
            )
    P("=" * 78)
    if out_dir:
        with open(os.path.join(out_dir, "HEADLINES.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


ALGO_TEXT = {
    "A": ("improves the scalar objective over the strongest greedy rule"),
    "B": ("improves benchmark (native) value over the best greedy rule on that metric"),
    "C": ("improves the equal-weight 7-criteria utility over the best greedy rule on that metric"),
}


FIXED_CLAIMS = [
    (
        "D_milp_vs_heuristic",
        "The time-capped MILP incumbent beats the best metaheuristic (scalar objective)",
        "primary",
    ),
    ("E_native_vs_CC_GlobalW", "Local CRITIC (proposed) beats global CRITIC on benchmark value", "secondary"),
    (
        "E_eqpp_vs_CC_GlobalW",
        "Local CRITIC (proposed) beats global CRITIC on 7-criteria utility per funded project",
        "secondary",
    ),
    (
        "E_native_vs_CC_RandPartition",
        "Local CRITIC on the K-means partition beats a random partition (null) on benchmark value",
        "secondary",
    ),
    (
        "E_eqpp_vs_CC_RandPartition",
        "Local CRITIC on the K-means partition beats a random partition (null) on 7-criteria utility per project",
        "primary",
    ),
    (
        "F_real_vs_shuffled_native",
        "Real structural criteria beat shuffled criteria on benchmark value",
        "secondary",
    ),
    (
        "F_real_vs_shuffled_ccpp",
        "Real structural criteria beat shuffled criteria on closeness per funded project",
        "primary",
    ),
    (
        "G_rank_stability_vs_global",
        "The proposed scoring is more rank-stable than global CRITIC after re-fitting (Spearman x100)",
        "primary",
    ),
    (
        "H_cc_vs_native_obj_native",
        "Optimising the scalar score loses NO benchmark value relative to optimising benchmark value directly",
        "secondary",
    ),
    (
        "H_cc_vs_native_obj_eqpp",
        "Optimising the scalar score yields higher 7-criteria utility per project than optimising benchmark value",
        "secondary",
    ),
    (
        "J_ccxvalue_vs_sumcc_native",
        "The cc_x_value objective yields higher benchmark value than sum(CC)",
        "primary",
    ),
    (
        "J_ccxvalue_vs_sumcc_eqpp",
        "The cc_x_value objective yields higher 7-criteria utility per funded project than sum(CC)",
        "secondary",
    ),
    (
        "E_native_vs_CC_ShrinkLocal",
        "Unshrunk local CRITIC (proposed) beats shrinkage-CRITIC on benchmark value",
        "secondary",
    ),
    (
        "E_eqpp_vs_CC_ShrinkLocal",
        "Unshrunk local CRITIC (proposed) beats shrinkage-CRITIC on 7-criteria utility per funded project",
        "secondary",
    ),
    (
        "K_rank_stability_shrink_vs_proposed",
        "Shrinkage-CRITIC is more rank-stable than the unshrunk local CRITIC after re-fitting (Spearman x100)",
        "secondary",
    ),
    (
        "K_rank_stability_shrink_vs_global",
        "Shrinkage-CRITIC is more rank-stable than global CRITIC after re-fitting (Spearman x100)",
        "secondary",
    ),
    (
        "K_worstcase_rank_shrink_vs_proposed",
        "The worst-case re-fit Spearman of shrinkage-CRITIC exceeds that of the unshrunk local CRITIC (x100)",
        "secondary",
    ),
    (
        "K_worstcase_rank_global_vs_proposed",
        "The worst-case re-fit Spearman of global CRITIC exceeds that of the unshrunk local CRITIC (x100)",
        "secondary",
    ),
    (
        "M_milp_matched_vs_heuristic",
        "A MILP run with the wall-clock of one metaheuristic run beats the best metaheuristic (scalar objective)",
        "secondary",
    ),
]


def primary_algorithm(results):
    """optimiser with the best tuned objective on the pilot instances (majority over scales)"""
    votes, src = [], "pilot instance(s) (out-of-sample)"
    for lst in results.values():
        if not lst:
            continue
        r = lst[0]
        t = r["tuning"]
        if all(t[a].get("table") for a in ALGOS):
            if not str(r.get("tuning_source", "")).startswith("pilot"):
                src = "first test instance tuning table (in-sample)"
            votes.append(max(ALGOS, key=lambda a: max(x[1] for x in t[a]["table"])))
    if not votes:
        return ALGOS[0], "default (no tuning table)"
    return max(ALGOS, key=lambda a: (votes.count(a), -ALGOS.index(a))), src


def claim_list(primary):
    """(key, hypothesis, tier) for every claim"""
    reg = []
    for letter in ("A", "B", "C"):
        for a in ALGOS:
            key = {"A": "A_obj", "B": "B_native", "C": "C_equal"}[letter] + f"_{a}"
            tier = "primary" if (a == primary and letter in ("A", "B")) else "secondary"
            reg.append((key, f"{a} {ALGO_TEXT[letter]}", tier))
    reg += FIXED_CLAIMS
    return sorted(reg, key=lambda x: 0 if x[2] == "primary" else 1)


def instance_deltas(r):
    """effect of every claim on one instance, relative %, positive supports the claim"""
    e = {}
    strongest = max(b["objective"] for b in r["baselines"].values())
    best_nat = max(b["native_value"] for b in r["baselines"].values())
    best_eq = max(b["equal_util"] for b in r["baselines"].values())
    for a in ALGOS:
        ms = r["algos"][a]["metrics"]
        e[f"A_obj_{a}"] = pct_diff(float(np.mean(r["algos"][a]["scores"])), strongest)
        e[f"B_native_{a}"] = pct_diff(mean_metric(ms, "native_value"), best_nat)
        e[f"C_equal_{a}"] = pct_diff(mean_metric(ms, "equal_util"), best_eq)
    b = r["bounds"]
    if b and b.get("milp_vs_heuristic_pct") is not None:
        e["D_milp_vs_heuristic"] = float(b["milp_vs_heuristic_pct"])
    if b and b.get("milp_matched_incumbent") is not None and b.get("best_heuristic"):
        e["M_milp_matched_vs_heuristic"] = pct_diff(b["milp_matched_incumbent"], b["best_heuristic"])
    w = r["wab"]
    for alt in ("CC_GlobalW", "CC_RandPartition", "CC_ShrinkLocal"):
        if alt not in w:
            continue
        e[f"E_native_vs_{alt}"] = pct_diff(
            mean_metric(w[PRIMARY]["metrics"], "native_value"), mean_metric(w[alt]["metrics"], "native_value")
        )
        e[f"E_eqpp_vs_{alt}"] = pct_diff(
            mean_metric(w[PRIMARY]["metrics"], "equal_util", True),
            mean_metric(w[alt]["metrics"], "equal_util", True),
        )
    d = r["decomp"]
    e["F_real_vs_shuffled_native"] = pct_diff(
        mean_metric(d["opt_cc_synergy"]["metrics"], "native_value"),
        mean_metric(d["opt_shuffled"]["metrics"], "native_value"),
    )
    e["F_real_vs_shuffled_ccpp"] = pct_diff(
        mean_metric(d["opt_cc_synergy"]["metrics"], "cc_sum", True),
        mean_metric(d["opt_shuffled"]["metrics"], "cc_sum", True),
    )
    e["H_cc_vs_native_obj_native"] = pct_diff(
        mean_metric(d["opt_cc_synergy"]["metrics"], "native_value"),
        mean_metric(d["opt_native_value"]["metrics"], "native_value"),
    )
    e["H_cc_vs_native_obj_eqpp"] = pct_diff(
        mean_metric(d["opt_cc_synergy"]["metrics"], "equal_util", True),
        mean_metric(d["opt_native_value"]["metrics"], "equal_util", True),
    )
    rr = pd.DataFrame(r["rr"]["rows"])
    if not rr.empty:
        gp = rr.groupby("scorer").spearman.mean()
        if "proposed" in gp.index and "global_critic" in gp.index:
            e["G_rank_stability_vs_global"] = float(100 * (gp["proposed"] - gp["global_critic"]))
        gmin = rr.groupby("scorer").spearman.min()
        if "shrink_local" in gp.index and "proposed" in gp.index:
            e["K_rank_stability_shrink_vs_proposed"] = float(100 * (gp["shrink_local"] - gp["proposed"]))
            e["K_worstcase_rank_shrink_vs_proposed"] = float(100 * (gmin["shrink_local"] - gmin["proposed"]))
        if "shrink_local" in gp.index and "global_critic" in gp.index:
            e["K_rank_stability_shrink_vs_global"] = float(100 * (gp["shrink_local"] - gp["global_critic"]))
        if "global_critic" in gmin.index and "proposed" in gmin.index:
            e["K_worstcase_rank_global_vs_proposed"] = float(100 * (gmin["global_critic"] - gmin["proposed"]))
    od = r.get("objdef")
    if od and "cc_x_value" in od and "sum_cc" in od:
        e["J_ccxvalue_vs_sumcc_native"] = pct_diff(
            mean_metric(od["cc_x_value"]["metrics"], "native_value"),
            mean_metric(od["sum_cc"]["metrics"], "native_value"),
        )
        e["J_ccxvalue_vs_sumcc_eqpp"] = pct_diff(
            mean_metric(od["cc_x_value"]["metrics"], "equal_util", True),
            mean_metric(od["sum_cc"]["metrics"], "equal_util", True),
        )
    return e


def effect_test(vals):
    """Wilcoxon signed-rank on the instance-level effects, bootstrap CI of the mean"""
    x = np.array([v for v in vals if v is not None and np.isfinite(v)], float)
    n = len(x)
    out = dict(
        n=n,
        mean_pct=float("nan"),
        median_pct=float("nan"),
        ci_lo=float("nan"),
        ci_hi=float("nan"),
        n_positive=0,
        p_raw=float("nan"),
        min_attainable_p=float("nan"),
    )
    if n == 0:
        return out
    lo, hi = boot_ci(x, B=5000)
    out.update(
        mean_pct=float(x.mean()),
        median_pct=float(np.median(x)),
        ci_lo=lo,
        ci_hi=hi,
        n_positive=int((x > 0).sum()),
        min_attainable_p=float(min(1.0, 2 * 0.5**n)),
    )
    if n >= 2:
        try:
            out["p_raw"] = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
        except Exception:
            out["p_raw"] = 1.0
    return out


def verdict(row, m):
    if row["n"] < 2 or not np.isfinite(row["p_raw"]):
        return "NO DATA"
    if row["p_holm"] < CLAIM_ALPHA:
        return (
            "SUPPORTED"
            if row["mean_pct"] > 0
            else "CONTRADICTED (significant effect in the opposite direction)"
        )
    if row["ci_lo"] > -EQUIV_MARGIN_PCT and row["ci_hi"] < EQUIV_MARGIN_PCT:
        return f"EQUIVALENT (95% CI inside +-{EQUIV_MARGIN_PCT:g}%)"
    if row["min_attainable_p"] * m >= CLAIM_ALPHA:
        return "UNDERPOWERED (too few instances for Holm-adjusted significance in this tier)"
    return "INCONCLUSIVE"


def claims_table(results, label_filter=None):
    R = [r for lst in results.values() for r in lst if (label_filter is None or label_filter(r["label"]))]
    primary, psrc = primary_algorithm(results)
    eff = {r["label"]: instance_deltas(r) for r in R}
    rows = []
    for key, hyp, tier in claim_list(primary):
        t = effect_test([eff[r["label"]].get(key) for r in R])
        row = dict(tier=tier, claim=key, hypothesis=hyp, **t)
        for s in sorted(results):
            sv = [eff[r["label"]].get(key) for r in R if r["scale"] == s]
            sv = [v for v in sv if v is not None and np.isfinite(v)]
            row[f"mean_pct_N{s}"] = float(np.mean(sv)) if sv else float("nan")
            row[f"n_N{s}"] = len(sv)
        row["p_holm"] = float("nan")
        rows.append(row)
    m_tier = {}
    for tier in ("primary", "secondary"):
        idxs = [i for i, r in enumerate(rows) if r["tier"] == tier and np.isfinite(r["p_raw"])]
        m_tier[tier] = len(idxs)
        for i, q in zip(idxs, holm([rows[i]["p_raw"] for i in idxs]) if idxs else []):
            rows[i]["p_holm"] = float(q)
    for r in rows:
        r["verdict"] = verdict(r, max(m_tier[r["tier"]], 1))
    return pd.DataFrame(rows), len(R), m_tier, (primary, psrc)


def build_claims(results, out_dir, tables):
    lines = [
        "claim verdicts (pre-specified protocol; see PRESPECIFICATION.txt)",
        f"Holm-adjusted within tiers (primary / secondary); alpha={CLAIM_ALPHA}; equivalence margin +-{EQUIV_MARGIN_PCT}%; objective mode: {run_state.objective_mode}",
        "",
    ]
    show_cols = ["tier", "claim", "n", "mean_pct", "ci_lo", "ci_hi", "n_positive", "p_holm", "verdict"]
    sets = [("C01_claims_all_instances", None, "ALL test instances")]
    n_new = sum(1 for lst in results.values() for r in lst if r["label"] not in EXPLORATORY_LABELS)
    if n_new >= 4:
        sets.append(
            (
                "C02_claims_new_instances_only",
                lambda lab: lab not in EXPLORATORY_LABELS,
                "NEW (confirmatory) instances only",
            )
        )
    else:
        lines.append(
            f"NOTE: only {n_new} instance(s) are new relative to the exploratory run; the confirmatory table (C02) needs >= 4. "
            f"Add instances (ALLOW_MIXED_PARAMS / INSTANCE_PATH_OVERRIDES) to obtain independent confirmation.\n"
        )
        log(f"  NOTE: only {n_new} new instance(s) for the confirmatory claim table (needs >= 4).")
    for name, flt, title in sets:
        df, n_inst, m_tier, (palgo, psrc) = claims_table(results, flt)
        emit(tables, name, df[show_cols + [c for c in df.columns if c.startswith("mean_pct_N")]], out_dir)
        tables[name + "_full"] = df
        df.to_csv(os.path.join(out_dir, "tables", f"{name}_full.csv"), index=False)
        lines.append(
            f"=== {title}: {n_inst} instances; primary optimiser = {palgo} (chosen on {psrc}); "
            f"Holm within tiers: {m_tier['primary']} primary + {m_tier['secondary']} secondary claims ==="
        )
        for _, r in df.iterrows():
            lines.append(f"[{r['tier'].upper()}] [{r['verdict']}] {r['claim']}: {r['hypothesis']}")
            lines.append(
                f"      effect {r['mean_pct']:+.2f}% (95% CI {r['ci_lo']:+.2f} .. {r['ci_hi']:+.2f}), positive in {r['n_positive']}/{r['n']} instances, Holm p = {r['p_holm']:.4g}"
            )
        lines.append("")
    with open(os.path.join(out_dir, "CLAIMS_VERDICT.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    if VERBOSE:
        print("\n" + "\n".join(lines[:3]))
    return tables


def export_latex(tables, out_dir, names):
    os.makedirs(os.path.join(out_dir, "latex"), exist_ok=True)
    for name in names:
        df = tables.get(name)
        if df is None:
            continue
        try:
            s = df.to_latex(index=False, float_format="%.3f", escape=True)
        except Exception:
            s = df.to_string(index=False)
        with open(os.path.join(out_dir, "latex", f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(s)


def cross_mode_report(results_by_mode):

    modes = list(results_by_mode)
    if len(modes) < 2:
        return
    base = os.path.join(os.getcwd(), OUTPUT_FOLDER_NAME, PROFILE + "_cross_mode")
    os.makedirs(base, exist_ok=True)
    m0, m1 = modes[0], modes[1]
    idx = {m: {r["label"]: r for lst in res.values() for r in lst} for m, res in results_by_mode.items()}
    common = [l for l in idx[m0] if l in idx[m1]]
    if not common:
        return

    def stats(r):
        ms = r["algos"][r["best_algo"]]["metrics"]
        return dict(
            native=mean_metric(ms, "native_value"),
            eqpp=mean_metric(ms, "equal_util", True),
            riskpp=mean_metric(ms, "risk", True),
            funded=mean_metric(ms, "n_funded"),
        )

    rows = []
    for lab in common:
        r0 = idx[m0][lab]
        row = dict(
            instance=lab,
            scale=r0["scale"],
            regime=r0["regime"],
            instance_set="exploratory" if lab in EXPLORATORY_LABELS else "new",
        )
        for m in (m0, m1):
            row.update({f"{m}_{k}": v for k, v in stats(idx[m][lab]).items()})
            row[f"{m}_milp_gap_pct"] = (idx[m][lab]["bounds"] or {}).get("milp_gap_pct")
        rows.append(row)
    inst = pd.DataFrame(rows)
    inst.to_csv(os.path.join(base, "X01_cross_mode_instances.csv"), index=False)
    tests = []
    for k, desc in (
        ("native", "benchmark (native) value of the best optimiser"),
        ("eqpp", "7-criteria equal-weight utility per funded project"),
        ("riskpp", "risk exposure per funded project (lower is better)"),
        ("funded", "number of funded projects"),
    ):
        vals = [pct_diff(row[f"{m0}_{k}"], row[f"{m1}_{k}"]) for row in rows]
        t = effect_test(vals)
        t.update(metric=k, description=desc, comparison=f"{m0} vs {m1} (relative %, positive = {m0} higher)")
        for s in sorted(set(r["scale"] for r in rows)):
            sv = [v for v, rw in zip(vals, rows) if rw["scale"] == s and np.isfinite(v)]
            t[f"mean_pct_N{s}"] = float(np.mean(sv)) if sv else float("nan")
        tests.append(t)
    fin = [i for i, t in enumerate(tests) if np.isfinite(t["p_raw"])]
    for t in tests:
        t["p_holm"] = float("nan")
    for i, q in zip(fin, holm([tests[i]["p_raw"] for i in fin]) if fin else []):
        tests[i]["p_holm"] = float(q)
    td = pd.DataFrame(tests)
    td.to_csv(os.path.join(base, "X02_cross_mode_tests.csv"), index=False)
    lines = [
        f"cross-mode comparison ({m0} vs {m1}) on {len(common)} common instances (Holm over 4 metrics)",
        "",
    ]
    for t in tests:
        lines.append(
            f"{t['metric']:7s}: {t['mean_pct']:+7.2f}% (95% CI {t['ci_lo']:+.2f} .. {t['ci_hi']:+.2f}), {m0} higher in "
            f"{t['n_positive']}/{t['n']} instances, Holm p = {t['p_holm']:.4g}  -- {t['description']}"
        )
    lines.append("")
    lines.append(
        "Interpretation guide: if native value rises a lot while 7-criteria utility per project stays within the equivalence margin, "
        "the objective definition (not the weighting method) is what makes the scalarised schedule valuable. "
        "Report both modes; do not drop one after seeing the outcome."
    )
    with open(os.path.join(base, "CROSS_MODE.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    if VERBOSE:
        print("\n" + "=" * 78 + "\n" + "\n".join(lines) + "\n" + "=" * 78)
    export_latex({"X02_cross_mode_tests": td}, base, ["X02_cross_mode_tests"])
