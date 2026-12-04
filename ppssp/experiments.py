# baselines, MILP bound and the individual studies (ablations, rank reversal, ...)

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import MinMaxScaler

from .config import (
    BUDGET_MULTIPLIERS,
    CRITERIA,
    DIRECTIONS,
    EPS_GRID,
    INIT_FROM,
    K_SENS_RANGE,
    MIN_CLUSTER_FOR_LOCAL,
    NSGA2_WARM_START,
    PRIMARY,
    RUN_NSGA3,
    SCORE_VARIANTS,
    SOFT_CRITERIA,
    WEIGHT_PERTURB_CONC,
)
from .scoring import critic_weights, direction_adjust, fuzzy_anchors, fuzzy_closeness, score_projects
from .data import (
    RAW_FEATURES,
    derive_criteria,
    make_eval_fn,
    objective_vector,
    schedule_metrics,
    verify_feasibility,
)
from .search import dominated_by_front, hv_fraction, nsga2, nsga3, parallel_map, run_batch
from .stats import pairwise_mwu, pct_diff


def greedy_orders(prob, df_like, sv):
    """six greedy rules, only the first three use the closeness score"""
    cost = np.maximum(df_like["total_cost"].values.astype(float), 1e-9)
    share_raw = prob.synergy_share()
    share = share_raw / prob.norm
    val = df_like["total_value"].values.astype(float)
    keys = {
        "Greedy_CC": sv,  # only these three use the closeness score
        "Greedy_CC_per_cost": sv / cost,
        "Greedy_CC_plus_synergy": sv + share,
        "Greedy_CC_plus_synergy_per_cost": (sv + share) / cost,
        "Greedy_value_per_cost": val / cost,
        "Greedy_value_plus_synergy_per_cost": (val + share_raw) / cost,
    }
    return {name: prob.greedy_order(key) for name, key in keys.items()}


def initial_order(prob, df_like, sv, ef):

    orders = greedy_orders(prob, df_like, sv)
    if INIT_FROM == "greedy_cc":
        o = orders["Greedy_CC"]
        return "Greedy_CC", o, ef(o)
    scored = {n: ef(o) for n, o in orders.items()}
    n = max(scored, key=scored.get)
    return n, orders[n], scored[n]


def greedy_baselines(prob, df_scored, ext, ef_primary):
    out = {}
    for name, order in greedy_orders(
        prob, df_scored, objective_vector(prob, df_scored[PRIMARY].values)
    ).items():
        start, chosen = prob.decode(order)
        ok, msg = verify_feasibility(prob, start)
        m = schedule_metrics(prob, chosen, ext)
        m.update(objective=ef_primary(order), feasible=bool(ok), feasible_msg=msg, order=order)
        out[name] = m
    best = max(out, key=lambda k: out[k]["native_value"])
    return out, best


def solve_bounds(prob, sv, lp_time, milp_time, run_lp=True, run_milp=True, best_heur=None):
    """LP relaxation bound and a time-limited MILP (scipy / HiGHS)"""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import coo_matrix
    except Exception as e:
        return dict(error=f"scipy.optimize.milp unavailable ({e}); needs scipy >= 1.9")
    N, T, TB = prob.N, prob.T, prob.TB
    starts = {i: [t for t in range(T) if t + prob.dur[i] <= TB] for i in range(N)}
    xid = {}
    for i in range(N):
        for t in starts[i]:
            xid[(i, t)] = len(xid)
    nx, ng = len(xid), prob.n_groups
    nv = nx + ng
    c = np.zeros(nv)
    for (i, t), j in xid.items():
        c[j] = -sv[i]
    for k in range(ng):
        c[nx + k] = -prob.gval[k] / prob.norm
    rows, cols, vals, rhs = [], [], [], []

    def add_row(entries, b):
        r = len(rhs)
        for j, v in entries:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        rhs.append(b)

    for i in range(N):
        if not starts[i]:
            continue
        add_row([(xid[(i, t)], 1.0) for t in starts[i]], 0.0 if prob.blocked[i] else 1.0)
        for q in prob.prereq[i]:
            for t in starts[i]:
                feas = [tp for tp in starts[q] if tp + prob.dur[q] <= t]
                add_row([(xid[(i, t)], 1.0)] + [(xid[(q, tp)], -1.0) for tp in feas], 0.0)
    for i in range(N):
        for e in prob.excl[i]:
            if i < e and starts[i] and starts[e]:
                add_row(
                    [(xid[(i, t)], 1.0) for t in starts[i]] + [(xid[(e, t)], 1.0) for t in starts[e]], 1.0
                )
    for y in range(TB):
        ent = [
            (xid[(i, t)], prob.cost[i][y - t])
            for i in range(N)
            for t in starts[i]
            if t <= y < t + prob.dur[i]
        ]
        if ent:
            add_row(ent, prob.budgets[y])
    for k, (mem, _) in enumerate(prob.groups):
        for m in mem:
            add_row([(nx + k, 1.0)] + [(xid[(m, t)], -1.0) for t in starts[m]], 0.0)
    A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), nv)).tocsr()
    cons = LinearConstraint(A, -np.inf, np.array(rhs))
    const = prob.const_bonus / prob.norm
    out, ubs = {}, []
    if run_lp:
        try:
            res = milp(
                c,
                constraints=cons,
                integrality=np.zeros(nv),
                bounds=Bounds(0, 1),
                options=dict(time_limit=float(lp_time), disp=False),
            )
            out["lp_status"] = f"{res.status}: {res.message}"[:80]
            if res.status == 0 and res.fun is not None:
                out["lp_upper_bound"] = float(-res.fun + const)
                ubs.append(out["lp_upper_bound"])
            else:
                out["lp_upper_bound"] = None
        except Exception as e:
            out.update(lp_status=f"error: {e}", lp_upper_bound=None)
    if run_milp and milp_time and milp_time > 0:
        try:
            res = milp(
                c,
                constraints=cons,
                integrality=np.ones(nv),
                bounds=Bounds(0, 1),
                options=dict(time_limit=float(milp_time), disp=False),
            )
            out["milp_status"] = f"{res.status}: {res.message}"[:80]
            db = getattr(res, "mip_dual_bound", None)
            if db is not None and np.isfinite(db):
                out["milp_dual_bound"] = float(-db + const)
                ubs.append(out["milp_dual_bound"])
            if res.x is not None:
                start = [-1] * N
                for (i, t), j in xid.items():
                    if res.x[j] > 0.5:
                        start[i] = t
                ok, msg = verify_feasibility(prob, start)
                chosen = [i for i in range(N) if start[i] >= 0]
                rec = (float(sv[chosen].sum()) if chosen else 0.0) + prob.bonus_raw(chosen) / prob.norm
                out.update(
                    milp_incumbent=float(-res.fun + const),
                    milp_recomputed=float(rec),
                    milp_feasible=bool(ok),
                    milp_feasible_msg=msg,
                )
        except Exception as e:
            out["milp_status"] = f"error: {e}"
    if ubs:
        ub = min(ubs)
        if best_heur is not None and ub < best_heur - 1e-6 * max(1.0, abs(best_heur)):
            out["note"] = (
                "upper bound is BELOW a heuristic solution: model/decoder mismatch or numerical issue - do not report"
            )
        else:
            out["tightest_upper_bound"] = ub
    return out


def measure_results(prob, ext, res, ef_eval=None):

    mets, ref_obj = [], []
    for p in res["best_priors"]:
        start, chosen = prob.decode(p)
        mets.append(schedule_metrics(prob, chosen, ext))
        if ef_eval is not None:
            ref_obj.append(ef_eval(p))
    return dict(scores=res["scores"], metrics=mets, ref_obj=ref_obj, best_priors=res["best_priors"])


def weighting_ablation(prob, df_scored, ext, algo, params, cfg):
    """proposed weighting against global, equal, entropy, local-anchor and random-partition variants"""
    ef_primary = make_eval_fn(prob, objective_vector(prob, df_scored[PRIMARY].values))
    jobs, greedy_m = [], {}
    for variant in SCORE_VARIANTS:
        sv = objective_vector(prob, df_scored[variant].values)
        ef = make_eval_fn(prob, sv)
        _, init, base = initial_order(prob, df_scored, sv, ef)
        _, chosen0 = prob.decode(init)
        greedy_m[variant] = schedule_metrics(prob, chosen0, ext)
        jobs.append(
            dict(
                name=algo,
                init=init,
                base=base,
                ef=ef,
                runs=cfg["ablation_runs"],
                evals=cfg["max_evals"],
                params=params,
                seeds=[20000 + i for i in range(cfg["ablation_runs"])],
                hist_every=10**9,
            )
        )
    results = run_batch(jobs)
    out = {}
    for variant, res in zip(SCORE_VARIANTS, results):
        r = measure_results(prob, ext, res, ef_primary)
        r["greedy"] = greedy_m[variant]
        out[variant] = r
    pairs = [(PRIMARY, v) for v in SCORE_VARIANTS if v != PRIMARY]
    for metric in ("native_value", "equal_util"):
        groups = {v: [m[metric] for m in out[v]["metrics"]] for v in SCORE_VARIANTS}
        rows, kw = pairwise_mwu(groups, pairs)
        out[f"stats_{metric}"] = dict(pairs=rows, kruskal_p=kw)
    return out


def cluster_stability(df, K, n_seeds, rs=42):

    Xn = MinMaxScaler().fit_transform(df[CRITERIA].values.astype(float))
    ref = KMeans(K, random_state=rs, n_init=10).fit(Xn).labels_
    a_pipe = [
        adjusted_rand_score(ref, KMeans(K, random_state=1000 + s, n_init=10).fit(Xn).labels_)
        for s in range(n_seeds)
    ]
    a_single = [
        adjusted_rand_score(ref, KMeans(K, random_state=1000 + s, n_init=1).fit(Xn).labels_)
        for s in range(n_seeds)
    ]
    rng = np.random.RandomState(rs)
    aris_boot = []
    for s in range(n_seeds):
        idx = rng.choice(len(Xn), size=int(0.8 * len(Xn)), replace=False)
        km = KMeans(K, random_state=2000 + s, n_init=3).fit(Xn[idx])
        aris_boot.append(adjusted_rand_score(ref, km.predict(Xn)))
    return dict(
        ari_init_mean=float(np.mean(a_pipe)),
        ari_init_min=float(np.min(a_pipe)),
        ari_single_start_mean=float(np.mean(a_single)),
        ari_single_start_min=float(np.min(a_single)),
        ari_boot_mean=float(np.mean(aris_boot)),
        ari_boot_min=float(np.min(aris_boot)),
    )


def top_jaccard(a, b, frac=0.10):
    k = max(1, int(frac * len(a)))
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / len(ta | tb)


def k_sensitivity(prob, df, df_scored, ext, K_star, rs=42):

    rows = []
    ref = df_scored[PRIMARY].values
    for K in K_SENS_RANGE:
        if K >= len(df):
            continue
        ds, _, _, _ = score_projects(df, k=K, rs=rs)
        sv = ds[PRIMARY].values
        start, chosen = prob.decode(prob.greedy_order(sv))
        m = schedule_metrics(prob, chosen, ext)
        rows.append(
            dict(
                K=K,
                is_selected=(K == K_star),
                spearman_vs_selected=float(spearmanr(sv, ref).correlation),
                top10_jaccard=top_jaccard(sv, ref),
                greedy_native_value=m["native_value"],
                greedy_equal_util=m["equal_util"],
            )
        )
    sv = df_scored["CC_GlobalW"].values
    start, chosen = prob.decode(prob.greedy_order(sv))
    m = schedule_metrics(prob, chosen, ext)
    rows.append(
        dict(
            K="no clustering (global CRITIC)",
            is_selected=False,
            spearman_vs_selected=float(spearmanr(sv, ref).correlation),
            top10_jaccard=top_jaccard(sv, ref),
            greedy_native_value=m["native_value"],
            greedy_equal_util=m["equal_util"],
        )
    )
    return rows


def leave_one_criterion_out(df_scored, scorer):

    _, Xd, lab = scorer._prep(df_scored)
    base = df_scored[PRIMARY].values
    M = Xd.shape[1]
    out = {}
    for j, c in enumerate(CRITERIA):
        keep = [k for k in range(M) if k != j]
        Xj = Xd[:, keep]
        wg = critic_weights(Xj)
        wl = {
            cl: (critic_weights(Xj[lab == cl]) if (lab == cl).sum() >= MIN_CLUSTER_FOR_LOCAL else wg)
            for cl in np.unique(lab)
        }
        W = np.vstack([wl[l] for l in lab])
        FP, FN = fuzzy_anchors(Xj, scorer.eps)
        out[c] = float(spearmanr(fuzzy_closeness(Xj, W, scorer.eps, FP, FN), base).correlation)
    return out


def scoring_diagnostics(df_scored, scorer, eps_grid=EPS_GRID):

    _, Xd, lab = scorer._prep(df_scored)
    cc = df_scored[PRIMARY].values
    saw = df_scored["SAW_local"].values
    base = scorer.cc(Xd, lab, "critic_local", "global", eps=0.10)
    eps_rows = []
    for e in eps_grid:
        c = scorer.cc(Xd, lab, "critic_local", "global", eps=e)
        eps_rows.append(
            dict(
                eps=e,
                spearman_vs_eps10=float(spearmanr(c, base).correlation),
                top10_jaccard_vs_eps10=top_jaccard(c, base),
            )
        )
    per_cluster = {}
    for c in np.unique(lab):
        m = lab == c
        per_cluster[int(c)] = dict(
            n=int(m.sum()),
            cc_mean=float(cc[m].mean()),
            cc_std=float(cc[m].std()),
            saw_mean=float(saw[m].mean()),
        )
    cc_stats = dict(
        mean=float(cc.mean()),
        sd=float(cc.std()),
        cv=float(cc.std() / max(cc.mean(), 1e-12)),
        min=float(cc.min()),
        max=float(cc.max()),
        p05=float(np.percentile(cc, 5)),
        p95=float(np.percentile(cc, 95)),
    )
    rho_euclid = (
        float(spearmanr(df_scored["CC_Euclid"].values, cc).correlation)
        if "CC_Euclid" in df_scored
        else float("nan")
    )
    top_euclid = top_jaccard(df_scored["CC_Euclid"].values, cc) if "CC_Euclid" in df_scored else float("nan")
    return dict(
        rho_cc_vs_weighted_sum=float(spearmanr(cc, saw).correlation),
        cc_stats=cc_stats,
        loo_rho=leave_one_criterion_out(df_scored, scorer),
        rho_euclid_vs_l1=rho_euclid,
        top10_jaccard_euclid_vs_l1=top_euclid,
        anchors_fpis=[float(v) for v in scorer.FP],
        anchors_fnis=[float(v) for v in scorer.FN],
        eps_rows=eps_rows,
        per_cluster=per_cluster,
        w_global=scorer.w_global.tolist(),
        w_local=scorer.w_local.tolist(),
    )


def rank_reversal_suite(df_scored, K, scorer_full, rates, n_trials, planning_years, rs=42):
    """removes projects, refits the whole scoring layer and compares the new ranking with the old one"""
    rng = np.random.RandomState(rs)
    N = len(df_scored)
    X = MinMaxScaler().fit_transform(df_scored[CRITERIA].values.astype(float))
    Xd = direction_adjust(X)
    ext_mask = np.zeros(N, dtype=bool)
    n_const = 0
    for j in range(Xd.shape[1]):
        if np.ptp(Xd[:, j]) == 0:
            n_const += 1
            continue
        ext_mask |= (Xd[:, j] == Xd[:, j].max()) | (Xd[:, j] == Xd[:, j].min())
    extreme_frac = float(ext_mask.mean())

    def _raw_tail_keep(frac):

        raw_keys = [
            df_scored["total_value"].values,
            (df_scored["n_successors"] + 0.5 * df_scored["synergy_partners"]).values,
            df_scored["front_load"].values,
            df_scored["duration"].values,
            df_scored["cost_per_year"].values,
            (df_scored["n_prereq"] + df_scored["n_excl"]).values,
            df_scored["jaggedness"].values,
        ]
        kk = max(1, int(frac * N))
        drop = np.zeros(N, bool)
        for key in raw_keys:
            o = np.lexsort((np.arange(N), key))
            drop[o[:kk]] = True
            drop[o[-kk:]] = True
        return ~drop

    scenarios = [("random", r) for r in rates for _ in range(n_trials)]
    scenarios += [("random_rederived_pct", r) for r in (0.05, 0.10, 0.30) for _ in range(n_trials)]
    if all(c in df_scored.columns for c in RAW_FEATURES):
        scenarios += [("raw_extremes_rederived", f) for f in (0.01, 0.03)]
    for f in (0.05, 0.15):
        scenarios.append(("ideal_antiideal_tails", f))
    if extreme_frac <= 0.30:
        scenarios.append(("targeted_extremes", None))
    for c in range(K):
        scenarios.append(("cluster_removed", c))
    scorers = {
        "proposed": PRIMARY,
        "local_anchor": "CC_LocalAnchor",
        "global_critic": "CC_GlobalW",
        "equal_weights": "CC_Equal",
        "euclid_l2": "CC_Euclid",
        "shrink_local": "CC_ShrinkLocal",
    }
    labels = df_scored["cluster"].values
    rows = []
    for kind, arg in scenarios:
        if kind in ("random", "random_rederived_pct"):
            drop = rng.choice(N, size=max(1, int(arg * N)), replace=False)
            keep = np.ones(N, bool)
            keep[drop] = False
        elif kind == "ideal_antiideal_tails":
            order = np.argsort(df_scored[PRIMARY].values, kind="stable")
            kk = max(1, int(arg * N))
            keep = np.ones(N, bool)
            keep[order[:kk]] = False
            keep[order[-kk:]] = False
        elif kind == "raw_extremes_rederived":
            keep = _raw_tail_keep(arg)
        elif kind == "targeted_extremes":
            keep = ~ext_mask
        else:
            keep = labels != arg
        if keep.sum() < max(20, 3 * K):
            continue
        if kind in ("random_rederived_pct", "raw_extremes_rederived"):
            sub = df_scored.loc[keep, ["id", "total_value", "duration"] + RAW_FEATURES].reset_index(drop=True)
            soft = derive_criteria(sub, planning_years)
            for c in soft.columns:
                sub[c] = soft[c]
        else:
            sub = df_scored.loc[keep, CRITERIA + ["id"]].reset_index(drop=True)
        sub_sc, _, _, _ = score_projects(sub, k=K, rs=rs)
        for sname, col in scorers.items():
            before, after = df_scored.loc[keep, col].values, sub_sc[col].values
            rows.append(
                dict(
                    scenario=kind,
                    arg=arg,
                    scorer=sname,
                    removed_frac=float(1 - keep.mean()),
                    spearman=float(spearmanr(before, after).correlation),
                    kendall=float(kendalltau(before, after).correlation),
                    top10_jaccard=top_jaccard(before, after),
                )
            )
    keep = np.ones(N, bool)
    keep[rng.choice(N, size=max(1, int(0.1 * N)), replace=False)] = False
    sub = df_scored.loc[keep, CRITERIA + ["id"]].reset_index(drop=True)
    frozen = scorer_full.score_variants(sub)[PRIMARY]
    frozen_diff = float(np.max(np.abs(frozen - df_scored.loc[keep, PRIMARY].values)))
    return dict(
        rows=rows,
        frozen_max_abs_diff=frozen_diff,
        n_extreme_removed=int(ext_mask.sum()),
        extreme_frac=extreme_frac,
        n_const_criteria=n_const,
    )


def signal_decomposition(
    prob, df, df_scored, ext, K, algo, params, cfg, main_algo_res, greedy_cc, init_greedy, ef_true
):
    """how much of the gain over greedy comes from packing/synergy and how much from the criteria"""
    sv_true = objective_vector(prob, df_scored[PRIMARY].values)
    out = {
        "greedy_cc": dict(metrics=[greedy_cc], true_obj=[ef_true(prob.greedy_order(sv_true))]),
        "init_greedy": dict(metrics=[init_greedy["metrics"]], true_obj=[init_greedy["objective"]]),
    }
    ef0 = make_eval_fn(prob, sv_true, syn_weight=0.0)
    _, init0, base0 = initial_order(prob, df_scored, sv_true, ef0)
    jobs = [
        dict(
            name=algo,
            init=init0,
            base=base0,
            ef=ef0,
            runs=cfg["ablation_runs"],
            evals=cfg["max_evals"],
            params=params,
            seeds=[30000 + i for i in range(cfg["ablation_runs"])],
            hist_every=10**9,
        )
    ]

    sv_nat = prob.total_value / prob.norm
    ef_nat = make_eval_fn(prob, sv_nat)
    _, init_nat, base_nat = initial_order(prob, df_scored, sv_nat, ef_nat)
    jobs.append(
        dict(
            name=algo,
            init=init_nat,
            base=base_nat,
            ef=ef_nat,
            runs=cfg["ablation_runs"],
            evals=cfg["max_evals"],
            params=params,
            seeds=[40000 + i for i in range(cfg["ablation_runs"])],
            hist_every=10**9,
        )
    )
    greedy_shuf_metrics, greedy_shuf_true = [], []
    for s in range(cfg["shuffle_trials"]):
        dsh = df.copy()
        rng = np.random.RandomState(s)
        for col in SOFT_CRITERIA:
            dsh[col] = rng.permutation(dsh[col].values)
        sc_sh, _, _, _ = score_projects(dsh, k=K, rs=42)
        sv = objective_vector(prob, sc_sh[PRIMARY].values)
        ef = make_eval_fn(prob, sv)
        g_order = prob.greedy_order(sv)
        _, ch = prob.decode(g_order)
        greedy_shuf_metrics.append(schedule_metrics(prob, ch, ext))
        greedy_shuf_true.append(ef_true(g_order))
        _, init, base_s = initial_order(prob, sc_sh, sv, ef)
        jobs.append(
            dict(
                name=algo,
                init=init,
                base=base_s,
                ef=ef,
                runs=1,
                evals=cfg["max_evals"],
                params=params,
                seeds=[9000 + s],
                hist_every=10**9,
            )
        )
    results = run_batch(jobs)
    r2 = measure_results(prob, ext, results[0], ef_true)
    out["opt_cc_no_synergy"] = dict(metrics=r2["metrics"], true_obj=r2["ref_obj"])
    r3 = measure_results(prob, ext, results[1], ef_true)
    out["opt_native_value"] = dict(metrics=r3["metrics"], true_obj=r3["ref_obj"])
    out["opt_cc_synergy"] = dict(metrics=main_algo_res["metrics"], true_obj=main_algo_res["scores"])
    shuf_metrics, shuf_true = [], []
    for res in results[2:]:
        r = measure_results(prob, ext, res, ef_true)
        shuf_metrics += r["metrics"]
        shuf_true += r["ref_obj"]
    out["greedy_shuffled"] = dict(metrics=greedy_shuf_metrics, true_obj=greedy_shuf_true)
    out["opt_shuffled"] = dict(metrics=shuf_metrics, true_obj=shuf_true)
    return out


def budget_sensitivity(prob, df_scored, ext, algo, params, cfg, baselines, init_order):
    sv = objective_vector(prob, df_scored[PRIMARY].values)
    jobs, pre = [], {}
    for mult in BUDGET_MULTIPLIERS:
        ef = make_eval_fn(prob, sv, bmult=mult)
        base = ef(init_order)
        best_greedy = max((ef(b["order"]), n) for n, b in baselines.items())
        pre[mult] = (ef(baselines["Greedy_CC"]["order"]), base, best_greedy)
        jobs.append(
            dict(
                name=algo,
                init=init_order,
                base=base,
                ef=ef,
                runs=cfg["budget_runs"],
                evals=cfg["max_evals"],
                params=params,
                seeds=[8000 + i for i in range(cfg["budget_runs"])],
                hist_every=10**9,
            )
        )
    results = run_batch(jobs)
    out = {}
    for mult, res in zip(BUDGET_MULTIPLIERS, results):
        g_cc, base, best_greedy = pre[mult]
        nat = []
        for p in res["best_priors"]:
            _, ch = prob.decode(p, mult)
            nat.append(schedule_metrics(prob, ch, ext)["native_value"])
        out[mult] = dict(
            greedy_cc=g_cc,
            init_greedy=base,
            best_greedy=best_greedy[0],
            best_greedy_name=best_greedy[1],
            algo_scores=res["scores"],
            algo_native=nat,
        )
    return out


def objective_ablation(prob, df_scored, ext, algo, params, cfg):

    cc = df_scored[PRIMARY].values
    span = cc.max() - cc.min()
    variants = {
        "sum_cc": cc,
        "cc_rescaled": (cc - cc.min()) / span if span > 0 else np.zeros_like(cc),
        "cc_x_value": cc * df_scored["total_value"].values / prob.norm,
    }
    jobs, cv = [], {}
    for name, sv in variants.items():
        ef = make_eval_fn(prob, sv)
        _, init, base = initial_order(prob, df_scored, sv, ef)
        cv[name] = float(sv.std() / max(sv.mean(), 1e-12))
        jobs.append(
            dict(
                name=algo,
                init=init,
                base=base,
                ef=ef,
                runs=cfg["ablation_runs"],
                evals=cfg["max_evals"],
                params=params,
                seeds=[50000 + i for i in range(cfg["ablation_runs"])],
                hist_every=10**9,
            )
        )
    results = run_batch(jobs)
    return {
        name: dict(metrics=measure_results(prob, ext, res)["metrics"], cv=cv[name])
        for name, res in zip(variants, results)
    }


def nsga_task(init, prob, mat, senses, budget, pop, seed, warm, algo="nsga2"):
    fn = nsga3 if algo == "nsga3" else nsga2
    return fn(init, prob, mat, senses, 0, budget, pop, seed=seed, warm_start=warm, snapshot_evals=budget)


def schedule_vector(prob, mat, chosen, value_col=0):
    tot = np.array(mat[chosen].sum(axis=0), dtype=float) if len(chosen) else np.zeros(mat.shape[1])
    tot[value_col] += prob.bonus_raw(chosen)
    return tot


def run_nsga_suite(prob, df_scored, ext, init, ef, cfg, best_algo_best_prior, seed_base=500):
    """NSGA-II (2/4/7 objectives) and NSGA-III (4/7) with the same evaluation budget as the metaheuristics"""
    col = lambda c: df_scored[c].values.astype(float)
    risk = ext["risk"]
    specs = {
        "2obj": (np.column_stack([col("total_value"), risk]), ["max", "min"]),
        "4obj": (
            np.column_stack([col("total_value"), risk, col("strategic_alignment"), col("total_cost")]),
            ["max", "min", "max", "min"],
        ),
        "7obj": (
            np.column_stack([col(c) for c in CRITERIA]),
            ["max" if d == 1 else "min" for d in DIRECTIONS],
        ),
    }
    best_start, best_chosen = prob.decode(best_algo_best_prior)
    best_obj2 = np.array(
        [ext["native_value"][best_chosen].sum() + prob.bonus_raw(best_chosen), ext["risk"][best_chosen].sum()]
    )
    jobs = [
        (name, "nsga2", mat, senses, seed_base + k) for k, (name, (mat, senses)) in enumerate(specs.items())
    ]
    if RUN_NSGA3:
        for k, name in enumerate(("4obj", "7obj")):
            jobs.append((name + "_nsga3", "nsga3", specs[name][0], specs[name][1], seed_base + 10 + k))
    tasks = [
        (init, prob, mat, senses, cfg["max_evals"], cfg["nsga2_pop"], sd, NSGA2_WARM_START, algo)
        for (_, algo, mat, senses, sd) in jobs
    ]
    runs = parallel_map(nsga_task, tasks)
    out, in_space = {}, {}
    for (name, algo, mat, senses, _), r in zip(jobs, runs):
        fr = r["front_priors"]
        scal = [ef(p) for p in fr]
        hist = r["history"]
        sat_gen = next((g for g, s in hist if s >= cfg["nsga2_pop"]), None)
        sign = np.asarray(r["sign"], float)
        bvec = schedule_vector(prob, mat, best_chosen)
        Fm = np.asarray(r["front_objs"], float) * sign
        dom = (Fm <= bvec * sign).all(axis=1) & (Fm < bvec * sign).any(axis=1)
        entry = dict(
            algorithm=algo,
            pop=cfg["nsga2_pop"],
            final_front=len(fr),
            front_frac=len(fr) / cfg["nsga2_pop"],
            saturation_generation=sat_gen,
            n_generations=hist[-1][0],
            history=hist,
            best_scalar_in_front=float(max(scal)),
            mean_scalar_in_front=float(np.mean(scal)),
            front_objs=r["front_objs"],
            scalarised_dominated_in_own_space=bool(dom.any()),
            n_dominating_scalarised=int(dom.sum()),
            scalarised_point=bvec,
        )
        if algo == "nsga3":
            entry.update(n_reference_points=r.get("n_ref"), divisions=r.get("divisions"))
        if name == "2obj":
            entry["best_algo_point"] = best_obj2
            entry["best_algo_dominated_by_front"] = dominated_by_front(
                best_obj2 * np.array([-1.0, 1.0]), r["front_objs"] * np.array([-1.0, 1.0])
            )
        out[name] = entry
        in_space.setdefault(name.replace("_nsga3", ""), {})[name] = (Fm, bvec * sign)
    for space in ("4obj", "7obj"):
        grp = in_space.get(space)
        if not grp:
            continue
        pt = next(iter(grp.values()))[1]
        fronts = {n: v[0] for n, v in grp.items()}
        fronts["scalarised_point"] = pt[None, :]
        hv = hv_fraction(fronts, seed=seed_base)
        for n in grp:
            out[n]["hv_mc"] = hv[n]
            out[n]["hv_mc_scalarised_point"] = hv["scalarised_point"]
    return out


def schedule_summary(prob, df_scored, ext, best_prior, greedy_order, bmult=1.0):
    start, chosen = prob.decode(best_prior, bmult)
    g_start, g_chosen = prob.decode(greedy_order, bmult)
    used = prob.used_by_year(start)
    realised = [gi for gi, (mem, _) in enumerate(prob.groups) if all(start[m] >= 0 for m in mem)]
    rows = []
    for i in chosen:
        rows.append(
            dict(
                id=prob.ids[i],
                name=df_scored["name"].iloc[i] or f"Project {prob.ids[i]}",
                start_year=start[i],
                end_year=start[i] + prob.dur[i],
                total_cost=ext["total_cost"][i],
                total_value=ext["native_value"][i],
                CC=float(df_scored[PRIMARY].iloc[i]),
                cluster=int(df_scored["cluster"].iloc[i]),
            )
        )
    sched = pd.DataFrame(rows).sort_values("total_cost", ascending=False).reset_index(drop=True)
    only_opt, only_greedy = set(chosen) - set(g_chosen), set(g_chosen) - set(chosen)
    return dict(
        n_funded=len(chosen),
        n_funded_greedy=len(g_chosen),
        spend_by_year=used,
        window_utilisation=float(used[: prob.T].sum() / max(sum(prob.budgets[: prob.T]), 1e-9)),
        horizon_utilisation=float(used.sum() / max(sum(prob.budgets), 1e-9)),
        last_spend_year=int(np.max(np.nonzero(used)[0])) if used.any() else -1,
        synergy_groups_realised=len(realised),
        synergy_groups_total=prob.n_groups,
        synergy_value_realised=float(sum(prob.groups[g][1] for g in realised)),
        n_only_in_optimised=len(only_opt),
        n_only_in_greedy=len(only_greedy),
        mean_cost_only_opt=float(ext["total_cost"][list(only_opt)].mean()) if only_opt else float("nan"),
        mean_cost_only_greedy=(
            float(ext["total_cost"][list(only_greedy)].mean()) if only_greedy else float("nan")
        ),
        schedule=sched,
    )


def greedy_for_cc(prob, df_like, ext, cc):

    sv = objective_vector(prob, cc)
    ef = make_eval_fn(prob, sv)
    _, order, _ = initial_order(prob, df_like, sv, ef)
    _, chosen = prob.decode(order)
    return set(chosen), schedule_metrics(prob, chosen, ext)


def util_per_project(m):
    return m["equal_util"] / max(m["n_funded"], 1)


def weight_perturbation(prob, df_scored, ext, scorer, n_draws, conc=None, seed=77):
    """Dirichlet-perturbed weights, greedy schedule rebuilt each time"""
    conc = WEIGHT_PERTURB_CONC if conc is None else conc
    _, Xd, lab = scorer._prep(df_scored)
    N = Xd.shape[0]
    rng = np.random.RandomState(seed)
    out = {}
    for name, scheme in (
        ("local_critic", "critic_local"),
        ("global_critic", "critic_global"),
        ("shrink_critic", "critic_shrink"),
        ("equal", "equal"),
    ):
        tab = scorer.cluster_weight_table(scheme)
        cc0 = fuzzy_closeness(Xd, tab[lab], scorer.eps, scorer.FP, scorer.FN, "l1")
        set0, m0 = greedy_for_cc(prob, df_scored, ext, cc0)
        jac, rho, dn, de = [], [], [], []
        for _ in range(n_draws):
            if scheme in ("critic_global", "equal"):
                Wd = np.tile(rng.dirichlet(conc * tab[0] + 1e-3), (N, 1))
            else:
                Wd = np.vstack([rng.dirichlet(conc * tab[c] + 1e-3) for c in range(len(tab))])[lab]
            cc = fuzzy_closeness(Xd, Wd, scorer.eps, scorer.FP, scorer.FN, "l1")
            s, m = greedy_for_cc(prob, df_scored, ext, cc)
            jac.append(len(s & set0) / max(len(s | set0), 1))
            rho.append(float(spearmanr(cc, cc0).correlation))
            dn.append(pct_diff(m["native_value"], m0["native_value"]))
            de.append(pct_diff(util_per_project(m), util_per_project(m0)))
        out[name] = dict(
            n_draws=int(n_draws),
            jaccard_mean=float(np.nanmean(jac)),
            jaccard_min=float(np.nanmin(jac)),
            spearman_mean=float(np.nanmean(rho)),
            spearman_min=float(np.nanmin(rho)),
            native_pct_mean=float(np.nanmean(dn)),
            native_pct_sd=float(np.nanstd(dn)),
            eqpp_pct_mean=float(np.nanmean(de)),
            eqpp_pct_sd=float(np.nanstd(de)),
        )
    return out


def criteria_variant(df_like, planning_years, mode, seed=0):

    base = derive_criteria(df_like, planning_years)
    out = base.astype(float).copy()
    rng = np.random.RandomState(seed)
    if mode == "gaussian_noise_sd15":
        for c in base.columns:
            out[c] = np.clip(base[c].values + rng.normal(0.0, 15.0, len(base)), 1, 100)
    elif mode == "likert_1_5":
        for c in base.columns:
            out[c] = np.clip(np.ceil(base[c].values / 20.0), 1, 5)
    elif mode == "minmax_log_raw":
        raw = {
            "strategic_alignment": (df_like["n_successors"] + 0.5 * df_like["synergy_partners"], False),
            "technological_access": (df_like["front_load"], False),
            "scheduling_congruence": (df_like["duration"] / max(planning_years, 1), True),
            "skilled_labor_access": (df_like["cost_per_year"], True),
            "execution_risk": (df_like["n_prereq"] + df_like["n_excl"], False),
            "technical_failure_risk": (df_like["jaggedness"], False),
        }
        for c, (s, inv) in raw.items():
            x = np.log1p(np.asarray(s, float))
            span = x.max() - x.min()
            z = (x - x.min()) / span if span > 0 else np.zeros_like(x)
            out[c] = 1 + 99 * ((1 - z) if inv else z)
    else:
        raise ValueError(mode)
    return out


def criteria_scale_check(prob, df_scored, ext, K, planning_years, n_noise=3, rs=42):
    """refit with other measurement scales / noise on the criteria"""
    schemes = {
        "proposed": PRIMARY,
        "global_critic": "CC_GlobalW",
        "rand_partition": "CC_RandPartition",
        "shrink": "CC_ShrinkLocal",
    }
    base = {k: greedy_for_cc(prob, df_scored, ext, df_scored[col].values)[1] for k, col in schemes.items()}
    variants = [("baseline_repeat", 0), ("minmax_log_raw", 0), ("likert_1_5", 0)] + [
        ("gaussian_noise_sd15", s) for s in range(n_noise)
    ]
    rows = []
    for vname, seed in variants:
        dfv = df_scored.copy()
        if vname != "baseline_repeat":
            soft = criteria_variant(df_scored, planning_years, vname, seed)
            for c in soft.columns:
                dfv[c] = soft[c].values
        sc, _, _, _ = score_projects(dfv, k=K, rs=rs)
        mets = {k: greedy_for_cc(prob, sc, ext, sc[col].values)[1] for k, col in schemes.items()}
        cc_v, cc_0 = sc[PRIMARY].values, df_scored[PRIMARY].values
        rows.append(
            dict(
                variant=vname,
                seed=seed,
                spearman_vs_baseline=float(spearmanr(cc_v, cc_0).correlation),
                top10_jaccard_vs_baseline=top_jaccard(cc_v, cc_0),
                proposed_native_vs_baseline_pct=pct_diff(
                    mets["proposed"]["native_value"], base["proposed"]["native_value"]
                ),
                proposed_eqpp_vs_baseline_pct=pct_diff(
                    util_per_project(mets["proposed"]), util_per_project(base["proposed"])
                ),
                proposed_vs_global_eqpp_pct=pct_diff(
                    util_per_project(mets["proposed"]), util_per_project(mets["global_critic"])
                ),
                proposed_vs_randpart_eqpp_pct=pct_diff(
                    util_per_project(mets["proposed"]), util_per_project(mets["rand_partition"])
                ),
                proposed_vs_shrink_eqpp_pct=pct_diff(
                    util_per_project(mets["proposed"]), util_per_project(mets["shrink"])
                ),
                proposed_vs_global_native_pct=pct_diff(
                    mets["proposed"]["native_value"], mets["global_critic"]["native_value"]
                ),
            )
        )
    return rows
