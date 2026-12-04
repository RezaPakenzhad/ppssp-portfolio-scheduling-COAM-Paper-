# self-tests and the pre-flight check

import math
import numpy as np
import os
import pandas as pd
import random
import time

from .config import (
    ALGOS,
    ALGO_GRIDS,
    ALLOW_MIXED_PARAMS,
    BUDGET_MULTIPLIERS,
    CLAIM_ALPHA,
    CODE_VERSION,
    DATA_ROOT,
    EXPLORATORY_LABELS,
    INIT_FROM,
    INSTANCE_POLICY,
    MILP_MAX_SCALE,
    OBJECTIVE_MODES,
    PRIMARY,
    PROFILE,
    RUN_LP_BOUND,
    RUN_MILP,
    RUN_NSGA3,
    RUN_SCALES,
    RUN_TUNING,
    SCALE_CONFIG,
    SCORE_VARIANTS,
    TUNING_MODE,
    log,
    run_state,
)
from .scoring import critic_weights, fuzzy_anchors, fuzzy_closeness, score_projects
from .data import (
    Problem,
    criteria_checks,
    load_instance,
    make_eval_fn,
    objective_vector,
    select_instances,
    synergy_regime,
    verify_feasibility,
)
from .search import das_dennis, n_workers, neighbour, nsga3_select, run_batch
from .stats import min_instances_holm
from .experiments import initial_order, solve_bounds


def naive_closeness(Xd, W, eps, FP, FN, agg="l1"):

    N, M = Xd.shape
    out = np.zeros(N)
    for i in range(N):
        sp = sm = 0.0
        for j in range(M):
            l, m, u = (1 - eps) * Xd[i, j], Xd[i, j], (1 + eps) * Xd[i, j]
            w = W[i, j]
            fp = FP[j] if FP.ndim == 1 else FP[i, j]
            fn = FN[j] if FN.ndim == 1 else FN[i, j]
            a = ((w * l - w * fp) ** 2 + (w * m - w * fp) ** 2 + (w * u - w * fp) ** 2) / 3.0
            b = ((w * l - w * fn) ** 2 + (w * m - w * fn) ** 2 + (w * u - w * fn) ** 2) / 3.0
            if agg == "l1":
                sp += math.sqrt(a)
                sm += math.sqrt(b)
            else:
                sp += a
                sm += b
        dp, dm = (sp, sm) if agg == "l1" else (math.sqrt(sp), math.sqrt(sm))
        den = dp + dm
        out[i] = dm / (den if den != 0 else 1e-9)
    return out


def check_topsis():
    rs = np.random.RandomState(5)
    Xd = rs.rand(60, 7)
    W = rs.rand(60, 7)
    W /= W.sum(axis=1, keepdims=True)
    FP, FN = fuzzy_anchors(Xd, 0.10)
    FPl, FNl = np.tile(FP, (60, 1)) * 0.97, np.tile(FN, (60, 1)) + 0.01
    worst = 0.0
    for agg in ("l1", "l2"):
        for fp, fn in ((FP, FN), (FPl, FNl)):
            worst = max(
                worst,
                float(
                    np.max(
                        np.abs(
                            naive_closeness(Xd, W, 0.10, fp, fn, agg)
                            - fuzzy_closeness(Xd, W, 0.10, fp, fn, agg)
                        )
                    )
                ),
            )
    return worst


def check_parallel(ef, init, base):
    jobs = [
        dict(
            name=n,
            init=init,
            base=base,
            ef=ef,
            runs=2,
            evals=60,
            params=ALGO_GRIDS[n][0],
            seeds=[11, 12],
            hist_every=10**9,
        )
        for n in ALGOS
    ]
    old = run_state.force_serial
    run_state.force_serial = True
    try:
        a = run_batch(jobs)
    finally:
        run_state.force_serial = old
    b = run_batch(jobs)
    return all(
        np.allclose(x["scores"], y["scores"]) and x["best_priors"] == y["best_priors"] for x, y in zip(a, b)
    )


def check_nsga3():

    ok = True
    for M, p in ((3, 4), (7, 3), (4, 5)):
        refs = das_dennis(M, p)
        ok = ok and len(refs) == math.comb(p + M - 1, M - 1) and bool(np.allclose(refs.sum(axis=1), 1.0))
    rs = np.random.RandomState(0)
    sel = nsga3_select(rs.rand(60, 5), 30, das_dennis(5, 3), rs)
    return bool(ok and len(sel) == 30 and len(set(sel)) == 30)


def run_checks(prob, cfg, ef, init, base):
    """cheap sanity checks on the first instance of a scale"""
    rng = random.Random(777)
    fails, checked = [], 0
    for k in range(cfg["perm_checks"]):
        perm = list(range(prob.N))
        rng.shuffle(perm)
        mult = BUDGET_MULTIPLIERS[k % len(BUDGET_MULTIPLIERS)]
        start, _ = prob.decode(perm, mult)
        ok, msg = verify_feasibility(prob, start, mult)
        checked += 1
        if not ok:
            fails.append(msg)
    W = critic_weights(np.column_stack([np.zeros(50), np.random.RandomState(0).rand(50, 6)]))
    topsis_diff = check_topsis()
    try:
        par_ok = check_parallel(ef, init, base)
    except Exception as e:
        par_ok = f"error: {e}"
    res = dict(
        random_perm_checked=checked,
        random_perm_violations=len(fails),
        violation_examples=fails[:3],
        critic_zero_variance_ok=bool(np.all(np.isfinite(W)) and abs(W.sum() - 1) < 1e-9),
        topsis_vectorised_vs_naive_max_diff=topsis_diff,
        parallel_equals_serial=par_ok,
        n_jobs_effective=n_workers(),
        nsga3_ok=check_nsga3(),
    )
    log(
        f"  self-tests: {checked} random permutations -> {len(fails)} violations; vectorised TOPSIS vs literal Eq.(16)-(18) "
        f"max diff {topsis_diff:.2e}; parallel==serial: {par_ok}; jobs={res['n_jobs_effective']}"
    )
    if topsis_diff > 1e-9 or par_ok is not True or res["nsga3_ok"] is not True:
        log("  WARNING: a self-test failed - do not trust this run until it is understood.")
    return res


def preflight_checks():
    import sys, scipy, sklearn

    L, fails = [], [0]

    def line(st, txt):
        L.append(f"[{st:4s}] {txt}")
        if st == "FAIL":
            fails[0] += 1

    line(
        "info",
        f"code {CODE_VERSION} | profile {PROFILE} | modes {OBJECTIVE_MODES} | init {INIT_FROM} | tuning {TUNING_MODE} | "
        f"instance policy {INSTANCE_POLICY} | mixed {ALLOW_MIXED_PARAMS}",
    )
    line(
        "info",
        f"python {sys.version.split()[0]} | numpy {np.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__}",
    )
    if PROFILE == "smoke":
        line("WARN", 'PROFILE is "smoke": tiny budgets, results are NOT for publication.')
    try:
        from scipy.optimize import milp  # noqa: F401

        line("PASS", "scipy.optimize.milp (HiGHS) available")
    except Exception as e:
        line("FAIL", f"scipy.optimize.milp unavailable ({e}); upgrade scipy >= 1.9")
    try:
        import joblib

        line(
            "PASS", f"joblib {joblib.__version__}; parallel jobs = {n_workers()} (cpu_count {os.cpu_count()})"
        )
    except Exception:
        line("WARN", "joblib missing: runs will be serial (much slower)")
    line("PASS" if check_nsga3() else "FAIL", "NSGA-III reference points and selection step")
    if not os.path.isdir(DATA_ROOT):
        line("FAIL", f"DATA_ROOT not found: {DATA_ROOT}")
        print("\n".join(L))
        return False
    est_cpu = est_solver = 0.0
    need = min_instances_holm(7)
    pooled_test = pooled_new = 0
    for scale in RUN_SCALES:
        cfg = SCALE_CONFIG[scale]
        n_want = cfg["n_instances"]
        pilot_mode = RUN_TUNING and TUNING_MODE == "pilot"
        test_paths, pilot_p, sel_note = select_instances(scale, n_want, pilot_mode)
        labels = [f"N{scale}_{os.path.splitext(os.path.basename(p))[0]}" for p in test_paths]
        n_new = sum(1 for l in labels if l not in EXPLORATORY_LABELS)
        pooled_test += len(test_paths)
        pooled_new += n_new
        line(
            "PASS" if len(test_paths) >= n_want else "WARN",
            f"N={scale}: {len(test_paths)}/{n_want} test instances | pilot {'yes' if pilot_p else ('NO -> in-sample tuning' if pilot_mode else 'n/a')} "
            f"| new/exploratory {n_new}/{len(test_paths) - n_new}",
        )
        line("info", f"N={scale}: {sel_note}")
        if not test_paths:
            continue
        try:
            df, raw, budgets, T, syn = load_instance(test_paths[0])
            prob = Problem(df, raw, budgets, T, syn)
            crit = criteria_checks(df)
            dfs, K, sil, scorer = score_projects(df)
            sv = objective_vector(prob, dfs[PRIMARY].values)
            ef = make_eval_fn(prob, sv)
            _, init, base = initial_order(prob, dfs, sv, ef)
        except Exception as e:
            line(
                "FAIL",
                f"N={scale}: could not load/score the first instance: {type(e).__name__}: {str(e)[:120]}",
            )
            continue
        bad, rng = 0, random.Random(5)
        for k in range(30):
            perm = list(range(prob.N))
            rng.shuffle(perm)
            mult = BUDGET_MULTIPLIERS[k % len(BUDGET_MULTIPLIERS)]
            ok2, _ = verify_feasibility(prob, prob.decode(perm, mult)[0], mult)
            bad += not ok2
        td = check_topsis()
        line(
            "FAIL" if (bad or td > 1e-9) else "PASS",
            f"N={scale}: decoder+validator on 30 random permutations: {bad} violations | vectorised TOPSIS vs literal Eq.(16)-(18): max diff {td:.1e}",
        )
        try:
            par = check_parallel(ef, init, base)
        except Exception as e:
            par = f"error {e}"
        line("PASS" if par is True else "WARN", f"N={scale}: parallel == serial results: {par}")
        random.seed(1)
        t0 = time.time()
        for _ in range(200):
            ef(neighbour(init))
        ms = (time.time() - t0) / 200 * 1000
        if RUN_LP_BOUND or RUN_MILP:
            mb = solve_bounds(prob, sv, 30, 5, run_lp=False, run_milp=True)
            if mb.get("milp_incumbent") is None:
                line(
                    "WARN",
                    f"N={scale}: MILP gave no solution in 5 s ({mb.get('milp_status', mb.get('error'))})",
                )
            else:
                cons = abs(mb["milp_incumbent"] - mb["milp_recomputed"]) <= 1e-5 * max(
                    1.0, abs(mb["milp_incumbent"])
                )
                line(
                    "PASS" if (cons and mb.get("milp_feasible")) else "FAIL",
                    f"N={scale}: MILP model vs decoder: objective consistent {cons}, solution feasible {mb.get('milp_feasible')} (5 s incumbent {mb['milp_incumbent']:.2f} vs start {base:.2f})",
                )
        line(
            "info",
            f"N={scale}: {prob.N} projects, {prob.n_groups_total} synergy groups ({synergy_regime(prob.n_groups_total, prob.N)}), "
            f"constant criteria {crit['const_criteria'] or 'none'}, max|r| {crit['max_abs_offdiag']:.2f}, K*={K}, best silhouette {max(sil.values()):.2f}, {ms:.2f} ms/evaluation",
        )
        E = cfg["max_evals"]
        n_alg, n_var = len(ALGOS), len(SCORE_VARIANTS)
        n_cfg = max(len(g) for g in ALGO_GRIDS.values())
        n_nsga = 3 + (2 if RUN_NSGA3 else 0)
        ev = (
            (
                n_alg * cfg["num_runs"]
                + n_var * cfg["ablation_runs"]
                + 2 * cfg["ablation_runs"]
                + cfg["shuffle_trials"]
                + 3 * cfg["ablation_runs"]
                + 3 * cfg["budget_runs"]
            )
            * E
            * n_want
            + n_nsga * E * cfg["nsga2_instances"]
            + n_alg * n_cfg * cfg["tune_runs"] * max(200, int(cfg["tune_frac"] * E))
        )
        est_cpu += ev * ms / 1000 / 3600
        if RUN_MILP or RUN_LP_BOUND:
            est_solver += (
                n_want
                * (
                    0.3 * cfg["lp_time"]
                    + (1.3 * cfg["milp_time"] if (RUN_MILP and scale <= MILP_MAX_SCALE) else 0)
                )
                + (
                    sum(cfg.get("milp_sweep", [])) * min(cfg.get("sweep_instances", 1), n_want)
                    if RUN_MILP
                    else 0
                )
            ) / 3600
    line(
        "PASS" if pooled_test >= need else "WARN",
        f"power: {pooled_test} pooled test instances vs {need} needed for the 7-claim primary tier to be able to reach Holm p<{CLAIM_ALPHA}",
    )
    line(
        "PASS" if pooled_new >= need else "WARN",
        f"confirmatory power: {pooled_new} NEW instances (not used in the exploratory run) vs {need} needed",
    )
    W = max(1, n_workers())
    one = est_cpu / W + est_solver
    line(
        "info",
        f"estimated runtime: {one:.1f} h per objective mode -> {one * len(OBJECTIVE_MODES):.1f} h for {len(OBJECTIVE_MODES)} mode(s) "
        f"(search {est_cpu / W:.1f} h with {W} jobs + serial solver {est_solver:.1f} h; real instances can be slower than this estimate). "
        "If the run is interrupted it picks up from its checkpoints when started again.",
    )
    ok = fails[0] == 0
    L.append("preflight " + ("ok" if ok else f"failed ({fails[0]} FAIL items), fix before running"))
    print("\n".join(L))
    return ok
