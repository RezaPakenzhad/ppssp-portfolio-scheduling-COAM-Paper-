# GRASP / GA / SA over priority permutations, plus NSGA-II and NSGA-III

import math
import numpy as np
import os
import random
import time

from .config import ALGO_GRIDS, N_JOBS, SA_CAL_EVALS, log, run_state


def n_workers():
    if run_state.force_serial:
        return 1
    if N_JOBS == "auto":
        return max(1, min(16, (os.cpu_count() or 2) - 2))
    return max(1, int(N_JOBS))


def parallel_map(fn, tasks):
    """joblib/loky when more than one worker is allowed, plain loop otherwise"""
    nj = n_workers()
    if nj > 1 and len(tasks) > 1:
        try:
            from joblib import Parallel, delayed

            return Parallel(n_jobs=min(nj, len(tasks)), backend="loky")(delayed(fn)(*t) for t in tasks)
        except Exception as e:
            log(f"  (parallel backend failed: {type(e).__name__}: {str(e)[:150]} -> running serially)")
    return [fn(*t) for t in tasks]


def neighbour(cand):
    """adjacent swap, random swap or insertion"""
    n = len(cand)
    mv = random.random()
    new = cand[:]
    if mv < 1 / 3:  # adjacent swap
        i = random.randint(0, n - 2)
        new[i], new[i + 1] = new[i + 1], new[i]
    elif mv < 2 / 3:  # random swap
        i, j = random.sample(range(n), 2)
        new[i], new[j] = new[j], new[i]
    else:
        i, j = random.randint(0, n - 1), random.randint(0, n - 1)
        new.insert(j, new.pop(i))
    return new


def grasp_run(init, base_score, eval_fn, max_evals, params, hist_every):
    rcl_size, max_local_search = params["rcl_size"], params["max_local_search"]
    t0 = time.time()
    best_s, best_p, evals, hist = base_score, init[:], 0, []
    while evals < max_evals:
        pool, cand = init[:], []
        while pool:
            cand.append(pool.pop(random.randint(0, min(rcl_size, len(pool)) - 1)))
        cs = eval_fn(cand)
        evals += 1
        loc = 0
        while loc < max_local_search and evals < max_evals:
            nb = neighbour(cand)
            s = eval_fn(nb)
            evals += 1
            loc += 1
            if s > cs:
                cand, cs, loc = nb, s, 0
            if evals % hist_every == 0:
                hist.append((evals, max(best_s, cs)))
        if cs > best_s:
            best_s, best_p = cs, cand[:]
    hist.append((evals, best_s))
    return best_s, time.time() - t0, hist, best_p


def ga_run(init, base_score, eval_fn, max_evals, params, hist_every):
    pop_size, mutation_p = params["pop_size"], params["mutation_p"]
    tournament_k, n_elite = params.get("tournament_k", 3), params.get("n_elite", 2)
    n = len(init)
    t0 = time.time()
    pop = [init[:]] + [
        random.sample(init, n) for _ in range(pop_size - 1)
    ]  # greedy order seeds the population
    scored = [(eval_fn(p), p) for p in pop]
    evals = len(scored)
    best_s, best_p, hist, last_h = base_score, init[:], [], 0
    while evals < max_evals:
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored[0][0] > best_s:
            best_s, best_p = scored[0][0], scored[0][1][:]
        nxt = scored[:n_elite]  # elites keep their scores
        children = []
        for _ in range(min(pop_size - n_elite, max_evals - evals)):
            p1 = max(random.sample(scored, tournament_k), key=lambda x: x[0])[1]
            p2 = max(random.sample(scored, tournament_k), key=lambda x: x[0])[1]
            a, b = sorted(random.sample(range(n), 2))
            child = [None] * n
            child[a:b] = p1[a:b]
            taken = set(child[a:b])
            rest = iter([x for x in p2 if x not in taken])
            for k in range(n):
                if child[k] is None:
                    child[k] = next(rest)
            if random.random() < mutation_p:
                m1, m2 = random.sample(range(n), 2)
                child[m1], child[m2] = child[m2], child[m1]
            children.append((eval_fn(child), child))
            evals += 1
        scored = nxt + children
        if evals // hist_every > last_h:
            last_h = evals // hist_every
            hist.append((evals, max(best_s, max(s for s, _ in scored))))
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored[0][0] > best_s:
        best_s, best_p = scored[0][0], scored[0][1][:]
    hist.append((evals, best_s))
    return best_s, time.time() - t0, hist, best_p


def sa_delta_scale(init, base_score, eval_fn, n_cal=SA_CAL_EVALS, seed=424242):
    """median size of a worsening move at the start solution, so the temperature doesn't depend on the score scale"""
    random.seed(seed)
    worse = []
    for _ in range(n_cal):
        d = eval_fn(neighbour(init)) - base_score
        if d < -1e-12:
            worse.append(-d)
    return float(np.median(worse)) if worse else max(1e-6, 1e-3 * abs(base_score))


def sa_run(init, base_score, eval_fn, sa_pack, hist_every):

    T0, alpha, n_steps, n_cal = sa_pack
    t0 = time.time()
    cur_p, cur_s, best_s, best_p, temp, hist = init[:], base_score, base_score, init[:], T0, []
    for ev in range(1, n_steps + 1):
        nb = neighbour(cur_p)
        s = eval_fn(nb)
        d = s - cur_s
        if d >= 0 or random.random() < math.exp(d / temp):
            cur_p, cur_s = nb, s
            if s > best_s:
                best_s, best_p = s, nb[:]
        temp *= alpha
        if (ev + n_cal) % hist_every == 0:
            hist.append((ev + n_cal, best_s))
    hist.append((n_steps + n_cal, best_s))
    return best_s, time.time() - t0, hist, best_p


def single_run(name, init, base_score, eval_fn, max_evals, params, seed, hist_every, sa_pack):
    if seed is not None:
        random.seed(seed)
    if name == "GRASP":
        return grasp_run(init, base_score, eval_fn, max_evals, params, hist_every)
    if name == "GA":
        return ga_run(init, base_score, eval_fn, max_evals, params, hist_every)
    return sa_run(init, base_score, eval_fn, sa_pack, hist_every)


def run_batch(jobs):
    """all repetitions of all jobs go into one parallel map. The SA calibration is subtracted from the SA budget."""
    tasks, owner, extras = [], [], []
    for ji, j in enumerate(jobs):
        sa_pack, extra = None, {}
        if j["name"] == "SA":
            p0, pf = j["params"]["p0"], j["params"]["pf"]
            n_cal = min(SA_CAL_EVALS, max(10, j["evals"] // 5))
            ds = sa_delta_scale(j["init"], j["base"], j["ef"], n_cal)
            T0, Tf = ds / math.log(1.0 / p0), ds / math.log(1.0 / pf)
            n_steps = max(1, j["evals"] - n_cal)
            sa_pack = (T0, (Tf / T0) ** (1.0 / n_steps), n_steps, n_cal)
            extra = dict(delta_scale=ds, T0=T0, Tf=Tf, n_cal=n_cal)
        extras.append(extra)
        seeds = j.get("seeds")
        for r in range(j["runs"]):
            tasks.append(
                (
                    j["name"],
                    j["init"],
                    j["base"],
                    j["ef"],
                    j["evals"],
                    j["params"],
                    None if seeds is None else seeds[r],
                    j.get("hist_every", 500),
                    sa_pack,
                )
            )
            owner.append(ji)
    outs = parallel_map(single_run, tasks)
    results = []
    for ji, j in enumerate(jobs):
        rows = [o for o, w in zip(outs, owner) if w == ji]
        pk = dict(j["params"])
        if j["name"] == "GA":
            pk.setdefault("tournament_k", 3)
        results.append(
            dict(
                scores=[o[0] for o in rows],
                times=[o[1] for o in rows],
                histories=[o[2] for o in rows],
                best_priors=[o[3] for o in rows],
                params=pk,
                **extras[ji],
            )
        )
    return results


def run_algo(name, init, base_score, eval_fn, num_runs, max_evals, params, seeds, hist_every=500):
    return run_batch(
        [
            dict(
                name=name,
                init=init,
                base=base_score,
                ef=eval_fn,
                runs=num_runs,
                evals=max_evals,
                params=params,
                seeds=seeds,
                hist_every=hist_every,
            )
        ]
    )[0]


def tune_algorithms(init, base_score, eval_fn, max_evals, cfg):
    """same number of configurations, runs, budget and seeds for every algorithm"""
    t_evals = max(200, int(cfg["tune_frac"] * max_evals))
    seeds = [70000 + i for i in range(cfg["tune_runs"])]
    jobs, keys = [], []
    for name, grid in ALGO_GRIDS.items():
        for params in grid:
            jobs.append(
                dict(
                    name=name,
                    init=init,
                    base=base_score,
                    ef=eval_fn,
                    runs=cfg["tune_runs"],
                    evals=t_evals,
                    params=params,
                    seeds=seeds,
                    hist_every=10**9,
                )
            )
            keys.append((name, params))
    res = run_batch(jobs)
    out = {}
    for name, grid in ALGO_GRIDS.items():
        table = [(dict(p), float(np.mean(r["scores"]))) for (n, p), r in zip(keys, res) if n == name]
        best = max(table, key=lambda x: x[1])
        gv = {k: sorted({g[k] for g in grid}) for k in grid[0]}
        edge = [k for k, v in best[0].items() if len(gv[k]) > 1 and (v == gv[k][0] or v == gv[k][-1])]
        out[name] = dict(
            params=best[0],
            table=table,
            tune_evals_per_run=t_evals,
            tune_runs=cfg["tune_runs"],
            n_configs=len(grid),
            edge_params=edge,
        )
    return out


def nd_sort(F):

    n = len(F)
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dom = le & lt
    counts = dom.sum(axis=0).astype(int)
    remaining = np.ones(n, dtype=bool)
    fronts = []
    while remaining.any():
        cur = np.where(remaining & (counts == 0))[0]
        if cur.size == 0:
            cur = np.where(remaining)[0]
        fronts.append(cur)
        remaining[cur] = False
        counts = counts - dom[cur].sum(axis=0)
    return fronts


def crowding_distance(F, idx):
    n = len(idx)
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for k in range(F.shape[1]):
        order = np.argsort(F[idx, k], kind="stable")
        vals = F[idx[order], k]
        rng = vals[-1] - vals[0]
        d[order[0]] = d[order[-1]] = np.inf
        if rng > 0:
            d[order[1:-1]] += (vals[2:] - vals[:-2]) / rng
    return d


def nsga2(
    init,
    prob,
    obj_mat,
    senses,
    value_col,
    budget,
    pop_size,
    mutation_p=0.1,
    seed=None,
    warm_start=True,
    snapshot_evals=None,
):
    """obj_mat is (N, K): per-project contribution to each objective; value_col gets the synergy bonus"""
    if seed is not None:
        random.seed(seed)
    n = len(init)
    sign = np.array([-1.0 if s == "max" else 1.0 for s in senses])

    def evaluate(perm):
        _, chosen = prob.decode(perm)
        tot = obj_mat[chosen].sum(axis=0) if chosen else np.zeros(obj_mat.shape[1])
        tot = np.array(tot, dtype=float)
        tot[value_col] += prob.bonus_raw(chosen)
        return tot

    pop = ([init[:]] if warm_start else []) + [
        random.sample(init, n) for _ in range(pop_size - (1 if warm_start else 0))
    ]
    objs = np.array([evaluate(p) for p in pop])
    evals = pop_size
    n_gen = max(1, (budget - pop_size) // pop_size)
    snap_gen = None if snapshot_evals is None else max(0, (snapshot_evals - pop_size) // pop_size)
    history, snapshot = [], None
    for gen in range(n_gen + 1):
        F = objs * sign
        fronts = nd_sort(F)
        history.append((gen, int(len(fronts[0]))))
        if snap_gen is not None and gen == snap_gen:
            snapshot = dict(priors=[pop[i][:] for i in fronts[0]], objs=objs[fronts[0]].copy(), gen=gen)
        if gen == n_gen:
            break
        rank, crowd = np.zeros(len(pop), dtype=int), np.zeros(len(pop))
        for fi, fr in enumerate(fronts):
            rank[fr] = fi
            crowd[fr] = crowding_distance(F, fr)

        def tournament():
            i, j = random.sample(range(len(pop)), 2)
            if rank[i] != rank[j]:
                return pop[i] if rank[i] < rank[j] else pop[j]
            return pop[i] if crowd[i] >= crowd[j] else pop[j]

        kids = []
        while len(kids) < pop_size:
            p1, p2 = tournament(), tournament()
            a, b = sorted(random.sample(range(n), 2))
            child = [None] * n
            child[a:b] = p1[a:b]
            taken = set(child[a:b])
            rest = iter([x for x in p2 if x not in taken])
            for k in range(n):
                if child[k] is None:
                    child[k] = next(rest)
            if random.random() < mutation_p:
                m1, m2 = random.sample(range(n), 2)
                child[m1], child[m2] = child[m2], child[m1]
            kids.append(child)
        kobjs = np.array([evaluate(c) for c in kids])
        evals += len(kids)
        allp, allo = pop + kids, np.vstack([objs, kobjs])
        Fa = allo * sign
        sel = []
        for fr in nd_sort(Fa):
            if len(sel) + len(fr) <= pop_size:
                sel.extend(fr.tolist())
            else:
                cd = crowding_distance(Fa, fr)
                sel.extend(fr[np.argsort(-cd, kind="stable")][: pop_size - len(sel)].tolist())
                break
        pop, objs = [allp[i] for i in sel], allo[sel]
    fronts = nd_sort(objs * sign)
    return dict(
        front_priors=[pop[i][:] for i in fronts[0]],
        front_objs=objs[fronts[0]].copy(),
        history=history,
        snapshot=snapshot,
        evals=evals,
        pop_size=pop_size,
        sign=sign,
    )


def dominated_by_front(point_min, front_min):

    le = (front_min <= point_min).all(axis=1)
    lt = (front_min < point_min).any(axis=1)
    return bool((le & lt).any())


def das_dennis(M, p):

    out = []

    def rec(prefix, left, k):
        if k == M - 1:
            out.append(prefix + [left / p])
            return
        for i in range(left + 1):
            rec(prefix + [i / p], left - i, k + 1)

    rec([], p, 0)
    return np.array(out, dtype=float)


def choose_divisions(M, pop):

    p = 1
    while math.comb(p + M, M - 1) <= pop:
        p += 1
    return p


def nsga3_normalise(F, first_front_pos):

    M = F.shape[1]
    Ft = F - F.min(axis=0)
    ext_idx = []
    for j in range(M):
        w = np.full(M, 1e-6)
        w[j] = 1.0
        ext_idx.append(int(np.argmin((Ft / w).max(axis=1))))
    intercept = None
    try:
        a = np.linalg.solve(Ft[ext_idx], np.ones(M))
        if np.all(np.isfinite(a)) and np.all(a > 1e-9):
            intercept = 1.0 / a
    except np.linalg.LinAlgError:
        intercept = None
    if intercept is None:
        intercept = Ft[first_front_pos].max(axis=0)
    intercept = np.where(intercept > 1e-12, intercept, 1.0)
    return Ft / intercept


def associate(Fn, refs):

    r = refs / np.linalg.norm(refs, axis=1, keepdims=True)
    proj = Fn @ r.T
    d = np.sqrt(np.maximum((Fn**2).sum(axis=1)[:, None] - proj**2, 0.0))
    j = d.argmin(axis=1)
    return j, d[np.arange(len(Fn)), j]


def nsga3_select(allo_min, pop_size, refs, rs):

    fronts = nd_sort(allo_min)
    sel, last = [], None
    for fr in fronts:
        if len(sel) + len(fr) <= pop_size:
            sel.extend(fr.tolist())
            if len(sel) == pop_size:
                break
        else:
            last = fr
            break
    if last is None:
        return sel[:pop_size]
    St = np.array(sel + last.tolist())
    pos0 = np.where(np.isin(St, fronts[0]))[0]
    Fn = nsga3_normalise(allo_min[St], pos0)
    j, dist = associate(Fn, refs)
    n_sel = len(sel)
    rho = np.bincount(j[:n_sel], minlength=len(refs)).astype(int)
    cand_j, cand_d = j[n_sel:], dist[n_sel:]
    avail = np.ones(len(last), dtype=bool)
    chosen = []
    while len(chosen) < pop_size - n_sel:
        has = np.zeros(len(refs), dtype=bool)
        has[cand_j[avail]] = True
        if not has.any():
            break
        rmin = rho[has].min()
        jj = int(rs.choice(np.where(has & (rho == rmin))[0]))
        members = np.where(avail & (cand_j == jj))[0]
        pick = int(members[np.argmin(cand_d[members])]) if rho[jj] == 0 else int(rs.choice(members))
        chosen.append(int(last[pick]))
        avail[pick] = False
        rho[jj] += 1
    return sel + chosen


def nsga3(
    init,
    prob,
    obj_mat,
    senses,
    value_col,
    budget,
    pop_size,
    mutation_p=0.1,
    seed=None,
    warm_start=True,
    snapshot_evals=None,
    divisions=None,
):
    """same interface and budget as nsga2, reference-point selection instead of crowding distance"""
    if seed is not None:
        random.seed(seed)
    rs = np.random.RandomState(0 if seed is None else int(seed))
    n, M = len(init), obj_mat.shape[1]
    sign = np.array([-1.0 if s == "max" else 1.0 for s in senses])
    p_div = divisions or choose_divisions(M, pop_size)
    refs = das_dennis(M, p_div)

    def evaluate(perm):
        _, chosen = prob.decode(perm)
        tot = obj_mat[chosen].sum(axis=0) if chosen else np.zeros(M)
        tot = np.array(tot, dtype=float)
        tot[value_col] += prob.bonus_raw(chosen)
        return tot

    pop = ([init[:]] if warm_start else []) + [
        random.sample(init, n) for _ in range(pop_size - (1 if warm_start else 0))
    ]
    objs = np.array([evaluate(p) for p in pop])
    evals = pop_size
    n_gen = max(1, (budget - pop_size) // pop_size)
    snap_gen = None if snapshot_evals is None else max(0, (snapshot_evals - pop_size) // pop_size)
    history, snapshot = [], None
    for gen in range(n_gen + 1):
        F = objs * sign
        fronts = nd_sort(F)
        history.append((gen, int(len(fronts[0]))))
        if snap_gen is not None and gen == snap_gen:
            snapshot = dict(priors=[pop[i][:] for i in fronts[0]], objs=objs[fronts[0]].copy(), gen=gen)
        if gen == n_gen:
            break
        kids = []
        while len(kids) < pop_size:
            p1, p2 = random.sample(pop, 2)  # random mating, as in NSGA-III
            a, b = sorted(random.sample(range(n), 2))
            child = [None] * n
            child[a:b] = p1[a:b]
            taken = set(child[a:b])
            rest = iter([x for x in p2 if x not in taken])
            for k in range(n):
                if child[k] is None:
                    child[k] = next(rest)
            if random.random() < mutation_p:
                m1, m2 = random.sample(range(n), 2)
                child[m1], child[m2] = child[m2], child[m1]
            kids.append(child)
        kobjs = np.array([evaluate(c) for c in kids])
        evals += len(kids)
        allp, allo = pop + kids, np.vstack([objs, kobjs])
        sel = nsga3_select(allo * sign, pop_size, refs, rs)
        pop, objs = [allp[i] for i in sel], allo[sel]
    fronts = nd_sort(objs * sign)
    return dict(
        front_priors=[pop[i][:] for i in fronts[0]],
        front_objs=objs[fronts[0]].copy(),
        history=history,
        snapshot=snapshot,
        evals=evals,
        pop_size=pop_size,
        sign=sign,
        n_ref=int(len(refs)),
        divisions=int(p_div),
    )


def hv_fraction(fronts_min, n_samples=20000, seed=0):
    """share of the [ideal, nadir] box dominated by each front (Monte Carlo). Only comparable within one instance and objective space."""
    allp = np.vstack(list(fronts_min.values()))
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    X = lo + np.random.RandomState(seed).rand(n_samples, allp.shape[1]) * span
    out = {}
    for k, Fm in fronts_min.items():
        dom = np.zeros(n_samples, dtype=bool)
        for a in range(0, len(Fm), 25):
            dom |= (Fm[a : a + 25][None, :, :] <= X[:, None, :]).all(axis=2).any(axis=1)
        out[k] = float(dom.mean())
    return out
