# everything that is computed for one instance

import numpy as np
import os
import time

from .config import (
    ALGOS,
    ALGO_GRIDS,
    CODE_VERSION,
    CRIT_CORR_WARN,
    INIT_FROM,
    MILP_MAX_SCALE,
    PRIMARY,
    RANK_REMOVAL_RATES,
    RUN_LP_BOUND,
    RUN_MILP,
    RUN_NSGA2,
    RUN_TUNING,
    SELF_TESTS,
    log,
    run_state,
)
from .scoring import score_projects
from .data import (
    Problem,
    criteria_checks,
    external_vectors,
    load_instance,
    make_eval_fn,
    objective_vector,
    schedule_metrics,
    synergy_regime,
    verify_feasibility,
)
from .search import n_workers, run_batch, tune_algorithms
from .stats import pairwise_mwu
from .experiments import (
    budget_sensitivity,
    cluster_stability,
    criteria_scale_check,
    greedy_baselines,
    initial_order,
    k_sensitivity,
    objective_ablation,
    rank_reversal_suite,
    run_nsga_suite,
    schedule_summary,
    scoring_diagnostics,
    signal_decomposition,
    solve_bounds,
    weight_perturbation,
    weighting_ablation,
)
from .plots import (
    fig_algorithms,
    fig_budget,
    fig_clusters,
    fig_convergence,
    fig_criteria,
    fig_dashboard,
    fig_decomposition,
    fig_nsga,
    fig_rank_reversal,
    fig_weighting,
    safe_plot,
    try_call,
)
from .checks import run_checks


def tune_on_pilot(path, scale, cfg):
    """tune the three algorithms on the pilot instance"""
    df, raw, budgets, T, synergies = load_instance(path)
    prob = Problem(df, raw, budgets, T, synergies)
    df_scored, K, _, _ = score_projects(df)
    sv = df_scored[PRIMARY].values
    ef = make_eval_fn(prob, sv)
    _, init, base = initial_order(prob, df_scored, sv, ef)
    return tune_algorithms(init, base, ef, cfg["max_evals"], cfg)


def run_instance(path, scale, cfg, inst_idx, out_dir, tuning_override=None):
    t_all = time.time()
    label = f"N{scale}_{os.path.splitext(os.path.basename(path))[0]}"
    log(f"  --- {label} (instance {inst_idx + 1}) ---")
    df, raw, budgets, T, synergies = load_instance(path)
    prob = Problem(df, raw, budgets, T, synergies)
    log(
        f"  N={prob.N}, T={T}, budget horizon TB={prob.TB}, synergy groups={prob.n_groups}/{prob.n_groups_total}"
    )
    crit = criteria_checks(df)
    if crit["flagged"]:
        log(f"  WARNING redundant criteria (|r|>{CRIT_CORR_WARN}): {crit['flagged']}")
    df_scored, K, sil, scorer = score_projects(df)
    log(f"  K*={K}  silhouette={ {k: round(v, 3) for k, v in sil.items()} }")
    ext = external_vectors(prob, df_scored)
    sv = objective_vector(prob, df_scored[PRIMARY].values)
    ef = make_eval_fn(prob, sv)
    regime = synergy_regime(prob.n_groups_total, prob.N)
    log(
        f"  synergy regime: {regime} ({prob.n_groups_total} groups); objective mode: {run_state.objective_mode}; "
        f"constant (degenerate) criteria: {crit['const_criteria'] or 'none'}"
    )
    diag = scoring_diagnostics(df_scored, scorer)
    log(
        f"  TOPSIS closeness vs plain weighted sum: Spearman={diag['rho_cc_vs_weighted_sum']:.5f}; "
        f"fuzzy-spread rho (eps 0 vs 0.10)={diag['eps_rows'][0]['spearman_vs_eps10']:.5f}"
    )

    baselines, best_greedy = greedy_baselines(prob, df_scored, ext, ef)
    init_name, init, base = initial_order(prob, df_scored, sv, ef)
    log(
        f"  starting permutation for all optimisers: {init_name} (INIT_FROM={INIT_FROM}), objective={base:.3f}"
    )
    selftests = run_checks(prob, cfg, ef, init, base) if SELF_TESTS else {}
    log(
        "  greedy baselines (native value): "
        + ", ".join(f"{k.replace('Greedy_', '')}={v['native_value']:.0f}" for k, v in baselines.items())
    )

    if tuning_override is not None:
        tuning, tuning_source = tuning_override, "pilot instance (out-of-sample)"
    elif RUN_TUNING:
        log("  tuning on this instance (equal effort per algorithm; in-sample) ...")
        tuning, tuning_source = (
            tune_algorithms(init, base, ef, cfg["max_evals"], cfg),
            "per-instance (in-sample)",
        )
    else:
        tuning, tuning_source = {
            a: dict(params=ALGO_GRIDS[a][0], table=[], n_configs=0) for a in ALGOS
        }, "none (first grid entry)"
    log(f"  tuning source: {tuning_source}")
    log("  tuned: " + "; ".join(f"{a}={tuning[a]['params']}" for a in ALGOS))

    seeds = [1000 + i for i in range(cfg["num_runs"])]
    hist_every = max(1, cfg["max_evals"] // 100)
    algos, n_infeasible = {}, 0
    log(
        f"  running {'/'.join(ALGOS)} x{cfg['num_runs']} ({cfg['max_evals']} evals each, up to {n_workers()} parallel jobs) ..."
    )
    batch = run_batch(
        [
            dict(
                name=a,
                init=init,
                base=base,
                ef=ef,
                runs=cfg["num_runs"],
                evals=cfg["max_evals"],
                params=tuning[a]["params"],
                seeds=seeds,
                hist_every=hist_every,
            )
            for a in ALGOS
        ]
    )
    for a, res in zip(ALGOS, batch):
        mets, feas = [], []
        for p in res["best_priors"]:
            start, chosen = prob.decode(p)
            ok, _ = verify_feasibility(prob, start)
            feas.append(ok)
            mets.append(schedule_metrics(prob, chosen, ext))
        res["metrics"], res["feasible"] = mets, feas
        n_infeasible += sum(1 for f in feas if not f)
        algos[a] = res
        log(
            f"    {a}: mean={np.mean(res['scores']):.3f} sd={np.std(res['scores']):.3f}  time/run={np.mean(res['times']):.1f}s"
        )
    n_infeasible += sum(1 for b in baselines.values() if not b["feasible"]) + selftests.get(
        "random_perm_violations", 0
    )
    best_algo = max(ALGOS, key=lambda a: np.mean(algos[a]["scores"]))
    best_prior = algos[best_algo]["best_priors"][int(np.argmax(algos[best_algo]["scores"]))]
    params = tuning[best_algo]["params"]
    log(
        f"  best algorithm by mean objective: {best_algo}; feasibility violations found in this instance: {n_infeasible}"
    )
    strongest = max(baselines[n]["objective"] for n in baselines)
    best_mean = float(np.mean(algos[best_algo]["scores"]))
    if best_mean < strongest - 1e-9:
        log(
            f"  NOTE: the strongest greedy rule ({strongest:.3f}) beats the best optimiser mean ({best_mean:.3f}); "
            "the search adds nothing over greedy at this budget."
        )

    pairs = [("GA", "SA"), ("GRASP", "SA"), ("GA", "GRASP")]
    stats_obj = pairwise_mwu({a: algos[a]["scores"] for a in ALGOS}, pairs)
    stats_nat = pairwise_mwu({a: [m["native_value"] for m in algos[a]["metrics"]] for a in ALGOS}, pairs)

    bounds = {}
    if RUN_LP_BOUND or RUN_MILP:
        log("  LP bound / MILP ...")
        best_heur = max(max(algos[a]["scores"]) for a in ALGOS)
        run_milp = RUN_MILP and scale <= MILP_MAX_SCALE and cfg["milp_time"] > 0
        bounds = solve_bounds(
            prob,
            sv,
            cfg["lp_time"],
            cfg["milp_time"],
            run_lp=RUN_LP_BOUND,
            run_milp=run_milp,
            best_heur=best_heur,
        )
        bounds["best_heuristic"] = best_heur
        if bounds.get("milp_incumbent") is not None and bounds.get("milp_recomputed") is not None:
            bounds["milp_obj_consistent"] = bool(
                abs(bounds["milp_incumbent"] - bounds["milp_recomputed"])
                <= 1e-5 * max(1.0, abs(bounds["milp_incumbent"]))
            )
            if not bounds["milp_obj_consistent"] or not bounds.get("milp_feasible", True):
                log(
                    "  WARNING: MILP solution disagrees with the decoder's view of feasibility/objective - check the model."
                )
        if run_milp and inst_idx < cfg.get("sweep_instances", 1) and cfg.get("milp_sweep"):
            sweep = []
            for t_lim in cfg["milp_sweep"]:
                mb = solve_bounds(prob, sv, cfg["lp_time"], t_lim, run_lp=False, run_milp=True)
                sweep.append(
                    dict(seconds=t_lim, incumbent=mb.get("milp_incumbent"), dual=mb.get("milp_dual_bound"))
                )
            bounds["milp_sweep"] = sweep
        if run_milp:
            mt = max(5.0, float(np.mean(algos[best_algo]["times"])))
            if mt < 0.8 * cfg["milp_time"]:
                mb = solve_bounds(prob, sv, cfg["lp_time"], mt, run_lp=False, run_milp=True)
                if mb.get("milp_incumbent") is not None:
                    bounds.update(milp_matched_seconds=mt, milp_matched_incumbent=mb["milp_incumbent"])
        if bounds.get("tightest_upper_bound"):
            bounds["gap_pct"] = (
                100 * (bounds["tightest_upper_bound"] - best_heur) / bounds["tightest_upper_bound"]
            )
            if bounds.get("milp_incumbent") is not None:
                bounds["milp_gap_pct"] = (
                    100
                    * (bounds["tightest_upper_bound"] - bounds["milp_incumbent"])
                    / bounds["tightest_upper_bound"]
                )
                bounds["milp_vs_heuristic_pct"] = 100 * (bounds["milp_incumbent"] - best_heur) / best_heur
                bounds["milp_seconds"] = cfg["milp_time"]

    log("  weighting ablation ...")
    wab = weighting_ablation(prob, df_scored, ext, best_algo, params, cfg)
    log("  K sensitivity / cluster stability ...")
    ksens = k_sensitivity(prob, df, df_scored, ext, K)
    stab = cluster_stability(df, K, cfg["stab_seeds"])
    log("  rank-reversal stress tests ...")
    rr = rank_reversal_suite(df_scored, K, scorer, RANK_REMOVAL_RATES, cfg["rank_trials"], T)
    log("  signal decomposition (shuffle / no-synergy arms) ...")
    mkeys = ("native_value", "equal_util", "risk", "cost", "n_funded", "cc_sum", "crit_mean")
    decomp = signal_decomposition(
        prob,
        df,
        df_scored,
        ext,
        K,
        best_algo,
        params,
        cfg,
        dict(metrics=algos[best_algo]["metrics"], scores=algos[best_algo]["scores"]),
        {k: baselines["Greedy_CC"][k] for k in mkeys},
        dict(metrics={k: baselines[init_name][k] for k in mkeys}, objective=base),
        ef,
    )
    log("  budget sensitivity ...")
    budget = budget_sensitivity(prob, df_scored, ext, best_algo, params, cfg, baselines, init)
    log("  objective-definition ablation ...")
    objdef = objective_ablation(prob, df_scored, ext, best_algo, params, cfg)
    log("  weight-uncertainty study (Dirichlet perturbation of the weights) ...")
    wrob = try_call(weight_perturbation, prob, df_scored, ext, scorer, cfg.get("weight_draws", 20))
    log("  criteria-realism study (alternative measurement scales / assessment noise) ...")
    critsens = try_call(criteria_scale_check, prob, df_scored, ext, K, T, cfg.get("noise_draws", 3))
    nsga = None
    if RUN_NSGA2 and inst_idx < cfg["nsga2_instances"]:
        log("  NSGA-II (2 / 4 / 7 objectives) ...")
        nsga = run_nsga_suite(prob, df_scored, ext, init, ef, cfg, best_prior)

    ex = schedule_summary(prob, df_scored, ext, best_prior, init)
    ex["schedule"].to_csv(os.path.join(out_dir, "tables", f"schedule_{label}.csv"), index=False)

    if inst_idx == 0:
        safe_plot(fig_criteria, crit, out_dir, label)
        safe_plot(fig_clusters, df_scored, K, sil, out_dir, label)
        safe_plot(fig_algorithms, algos, baselines, best_greedy, out_dir, label)
        safe_plot(fig_convergence, algos, base, cfg["max_evals"], out_dir, label)
        safe_plot(fig_weighting, wab, out_dir, label)
        safe_plot(fig_decomposition, decomp, out_dir, label)
        safe_plot(fig_budget, budget, out_dir, label)
        safe_plot(fig_rank_reversal, rr, out_dir, label)
        safe_plot(fig_dashboard, ex, prob, out_dir, label)
        if nsga:
            safe_plot(fig_nsga, nsga, out_dir, label)

    for b in baselines.values():
        b.pop("order", None)
    for a in ALGOS:
        algos[a].pop("histories", None)
    ex_small = {k: v for k, v in ex.items() if k not in ("schedule", "spend_by_year")}
    return dict(
        code_version=CODE_VERSION,
        label=label,
        path=path,
        scale=scale,
        n=prob.N,
        T=T,
        TB=prob.TB,
        K=K,
        silhouette=sil,
        sil_at_K=sil[K],
        crit=crit,
        baselines=baselines,
        best_greedy=best_greedy,
        tuning=tuning,
        init_name=init_name,
        greedy_cc_objective=baselines["Greedy_CC"]["objective"],
        algos=algos,
        best_algo=best_algo,
        stats_obj=stats_obj,
        stats_nat=stats_nat,
        bounds=bounds,
        wab=wab,
        ksens=ksens,
        stab=stab,
        diag=diag,
        rr=rr,
        decomp=decomp,
        budget=budget,
        nsga=nsga,
        objdef=objdef,
        wrob=wrob,
        critsens=critsens,
        tuning_source=tuning_source,
        regime=regime,
        n_groups_total=prob.n_groups_total,
        objective_mode=run_state.objective_mode,
        selftests=selftests,
        exec=ex_small,
        n_infeasible=n_infeasible,
        base_objective=base,
        runtime_s=time.time() - t_all,
        cfg=dict(cfg),
        synergy_norm=prob.norm,
        n_synergy=prob.n_groups,
        synergy_value_total=float(prob.gval.sum()) if prob.G is not None else 0.0,
    )
