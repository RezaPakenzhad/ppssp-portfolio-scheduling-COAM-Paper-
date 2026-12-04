# driver: loops over scales and objective modes, with a checkpoint per instance

import hashlib
import json
import numpy as np
import os
import pandas as pd
import pickle
import traceback

from .config import (
    ALGOS,
    ALGO_GRIDS,
    ALLOW_MIXED_PARAMS,
    BUDGET_MULTIPLIERS,
    CODE_VERSION,
    CRITERIA,
    DATA_ROOT,
    DIRECTIONS,
    EPS_GRID,
    EXPLORATORY_LABELS,
    INIT_FROM,
    INSTANCE_POLICY,
    K_SENS_RANGE,
    MILP_MAX_SCALE,
    MIN_CLUSTER_FOR_LOCAL,
    NSGA2_WARM_START,
    N_JOBS,
    OBJECTIVE_MODES,
    OUTPUT_FOLDER_NAME,
    PROFILE,
    RUN_PREFLIGHT,
    STOP_ON_PREFLIGHT_FAIL,
    RANK_REMOVAL_RATES,
    RUN_LP_BOUND,
    RUN_MILP,
    RUN_NSGA2,
    RUN_NSGA3,
    RUN_SCALES,
    RUN_TUNING,
    SA_CAL_EVALS,
    SCALE_CONFIG,
    SCORE_VARIANTS,
    SELF_TESTS,
    SHRINK_KAPPA,
    TUNING_MODE,
    VERBOSE,
    WEIGHT_PERTURB_CONC,
    log,
    run_state,
)
from .checks import preflight_checks
from .data import file_md5, select_instances
from .search import n_workers
from .verify import verify_run
from .pipeline import run_instance, tune_on_pilot
from .reporting import build_claims, build_report, cross_mode_report, evidence_report, export_latex, headlines


def load_protocol():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "analysis_protocol.md"
    )
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return ""


def cache_key(path, cfg, tuning_tag=""):
    """changes whenever a setting that affects results changes, so stale checkpoints get recomputed"""
    st = os.stat(path)
    flags = dict(
        tune=RUN_TUNING,
        lp=RUN_LP_BOUND,
        milp=RUN_MILP,
        nsga=RUN_NSGA2,
        nsga3=RUN_NSGA3,
        warm=NSGA2_WARM_START,
        variants=list(SCORE_VARIANTS),
        mult=BUDGET_MULTIPLIERS,
        rates=RANK_REMOVAL_RATES,
        ks=K_SENS_RANGE,
        grids=str(ALGO_GRIDS),
        samin=MIN_CLUSTER_FOR_LOCAL,
        sacal=SA_CAL_EVALS,
        init=INIT_FROM,
        tuning=TUNING_MODE,
        tuning_tag=tuning_tag,
        objective=run_state.objective_mode,
        kappa=SHRINK_KAPPA,
        conc=WEIGHT_PERTURB_CONC,
        policy=INSTANCE_POLICY,
    )
    return hashlib.md5(
        json.dumps([CODE_VERSION, PROFILE, cfg, flags, st.st_size], sort_keys=True, default=str).encode()
    ).hexdigest()


def run_mode():
    out_dir = os.path.join(
        os.getcwd(),
        OUTPUT_FOLDER_NAME,
        PROFILE + ("" if run_state.objective_mode == "sum_cc" else "_" + run_state.objective_mode),
    )
    for sub in ("figures", "tables", "checkpoints"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    with open(os.path.join(os.path.dirname(out_dir), "PRESPECIFICATION.txt"), "w", encoding="utf-8") as f:
        f.write(load_protocol())
    print(
        f"PPSSP {CODE_VERSION} | profile {PROFILE} | objective {run_state.objective_mode} | output {out_dir}"
    )
    if PROFILE == "smoke":
        print("smoke profile: budgets are tiny, don't use these results")
    import platform, sys
    import scipy, sklearn

    cfg_dump = dict(
        code_version=CODE_VERSION,
        profile=PROFILE,
        objective_mode=run_state.objective_mode,
        allow_mixed_params=ALLOW_MIXED_PARAMS,
        run_scales=RUN_SCALES,
        scale_config=SCALE_CONFIG,
        init_from=INIT_FROM,
        flags=dict(
            tuning=RUN_TUNING,
            lp=RUN_LP_BOUND,
            milp=RUN_MILP,
            milp_max_scale=MILP_MAX_SCALE,
            nsga2=RUN_NSGA2,
            nsga3=RUN_NSGA3,
            nsga2_warm_start=NSGA2_WARM_START,
            self_tests=SELF_TESTS,
        ),
        algo_grids=ALGO_GRIDS,
        criteria=CRITERIA,
        directions=DIRECTIONS.tolist(),
        score_variants=SCORE_VARIANTS,
        budget_multipliers=BUDGET_MULTIPLIERS,
        rank_removal_rates=RANK_REMOVAL_RATES,
        k_sens_range=K_SENS_RANGE,
        eps_grid=EPS_GRID,
        min_cluster_for_local=MIN_CLUSTER_FOR_LOCAL,
        sa_cal_evals=SA_CAL_EVALS,
        instance_policy=INSTANCE_POLICY,
        shrink_kappa=SHRINK_KAPPA,
        weight_perturb_conc=WEIGHT_PERTURB_CONC,
        n_jobs_setting=N_JOBS,
        n_jobs_effective=n_workers(),
        cpu_count=os.cpu_count(),
        data_root=DATA_ROOT,
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        platform=platform.platform(),
    )
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(cfg_dump, f, indent=2, default=str)
    used = []
    all_results = {}
    for scale in RUN_SCALES:
        cfg = SCALE_CONFIG[scale]
        want = cfg["n_instances"]
        need_pilot = RUN_TUNING and TUNING_MODE == "pilot"
        paths, pilot, sel_note = select_instances(scale, want, need_pilot)
        log(f"instance selection (N={scale}): {sel_note}")
        if need_pilot and pilot is None:
            log(
                f"  NOTE scale {scale}: no spare instance for pilot tuning; tuning falls back to per-instance (in-sample). "
                f"Add one more instance of the same signature to enable pilot tuning."
            )
        if len(paths) < want:
            log(f"  WARNING scale {scale}: only {len(paths)} test instance(s) found (wanted {want}).")
        if not paths:
            log(f"No instance files found for scale {scale} (checked {DATA_ROOT}). Skipping.")
            continue
        log(f"scale {scale}: {len(paths)} instance(s)")
        for p in paths:
            lab = f"N{scale}_{os.path.splitext(os.path.basename(p))[0]}"
            used.append(
                dict(
                    scale=scale,
                    role="test",
                    label=lab,
                    instance_set="exploratory" if lab in EXPLORATORY_LABELS else "new",
                    md5=file_md5(p),
                    path=p,
                )
            )
        if pilot:
            used.append(
                dict(
                    scale=scale,
                    role="pilot (tuning only)",
                    label=f"N{scale}_{os.path.splitext(os.path.basename(pilot))[0]}",
                    instance_set="-",
                    md5=file_md5(pilot),
                    path=pilot,
                )
            )
        pd.DataFrame(used).to_csv(os.path.join(out_dir, "instances_used.csv"), index=False)
        all_results[scale] = []
        tuning_pilot, tag = None, ""
        if pilot:
            pck = os.path.join(out_dir, "checkpoints", f"PILOT_N{scale}_{os.path.basename(pilot)}.pkl")
            psig = cache_key(pilot, cfg, "pilot")
            if os.path.exists(pck):
                try:
                    with open(pck, "rb") as f:
                        blob = pickle.load(f)
                    if blob.get("sig") == psig:
                        tuning_pilot = blob["tuning"]
                        log(f"  loaded pilot tuning from checkpoint ({os.path.basename(pilot)})")
                except Exception:
                    tuning_pilot = None
            if tuning_pilot is None:
                log(f"  pilot tuning on {os.path.basename(pilot)} (excluded from the test set) ...")
                try:
                    tuning_pilot = tune_on_pilot(pilot, scale, cfg)
                    with open(pck, "wb") as f:
                        pickle.dump(dict(sig=psig, tuning=tuning_pilot), f)
                except Exception:
                    log(
                        f"  pilot tuning FAILED, falling back to per-instance tuning:\n{traceback.format_exc()}"
                    )
                    tuning_pilot = None
            if tuning_pilot is not None:
                tag = json.dumps({a: tuning_pilot[a]["params"] for a in ALGOS}, sort_keys=True)
                log(
                    "  pilot-tuned parameters: "
                    + "; ".join(f"{a}={tuning_pilot[a]['params']}" for a in ALGOS)
                )
        for k, path in enumerate(paths):
            ck = os.path.join(out_dir, "checkpoints", f"N{scale}_{os.path.basename(path)}.pkl")
            sig = cache_key(path, cfg, tag)
            res = None
            if os.path.exists(ck):
                try:
                    with open(ck, "rb") as f:
                        blob = pickle.load(f)
                    if blob.get("sig") == sig:
                        res = blob["result"]
                        log(f"checkpoint reused: {os.path.basename(path)}")
                except Exception:
                    res = None
            if res is None:
                try:
                    res = run_instance(path, scale, cfg, k, out_dir, tuning_override=tuning_pilot)
                    with open(ck, "wb") as f:
                        pickle.dump(dict(sig=sig, result=res), f)
                except Exception:
                    log(f"  FAILED on {path}:\n{traceback.format_exc()}")
                    continue
            all_results[scale].append(res)
            b = res.get("bounds") or {}
            g = b.get("milp_gap_pct")
            log(
                f"{res['label']}: {res['runtime_s'] / 60:.1f} min | best={res['best_algo']} | "
                f"MILP gap {'n/a' if g is None else format(g, '.2f') + '%'} | violations {res['n_infeasible']}"
            )
    tables = build_report(all_results, out_dir)
    if any(all_results.values()):
        try:
            build_claims(all_results, out_dir, tables)
        except Exception:
            log(f"  claim tests FAILED:\n{traceback.format_exc()}")
    headlines(all_results, out_dir)
    try:
        evidence_report(all_results, out_dir, echo=VERBOSE)
    except Exception:
        log(f"  story report FAILED:\n{traceback.format_exc()}")
    export_latex(
        tables,
        out_dir,
        [
            "T04_across_instance_tests",
            "T05_lift_summary",
            "T05b_lift_by_synergy_regime",
            "T08b_weighting_across_instances",
            "T07_bounds",
            "C01_claims_all_instances_full",
            "C02_claims_new_instances_only_full",
            "T07c_milp_anytime_summary",
            "T18_weight_perturbation",
            "T19b_criteria_realism_summary",
        ],
    )
    log(
        f"Done ({run_state.objective_mode}). Tables, figures, CLAIMS_VERDICT.txt and LaTeX tables are in {out_dir}"
    )
    return all_results, tables


def run_all():
    results_by_mode = {}
    try:
        for mode in OBJECTIVE_MODES:
            run_state.objective_mode = mode
            log(f"objective mode: {mode}")
            results_by_mode[mode], _ = run_mode()
    finally:
        run_state.objective_mode = OBJECTIVE_MODES[0]
    try:
        cross_mode_report(results_by_mode)
    except Exception:
        log(f"  cross-mode report FAILED:\n{traceback.format_exc()}")
    return results_by_mode


def run_everything():
    """preflight, full run for every objective mode, then check the saved results"""
    ok = preflight_checks() if RUN_PREFLIGHT else True
    if not ok and STOP_ON_PREFLIGHT_FAIL:
        print("preflight failed, fix the FAIL lines above and start again")
        return None
    results = run_all()
    print("\nrun finished, checking the results on disk")
    try:
        verification = verify_run()
    except Exception:
        print("verification could not run (results are saved anyway):\n" + traceback.format_exc())
        verification = None
    return results, verification
