# instance loading, criteria, and the schedule decoder

import glob
import hashlib
import heapq
import json
import numpy as np
import os
import pandas as pd
import re
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler

from .config import (
    ALLOW_MIXED_PARAMS,
    CRITERIA,
    CRIT_CORR_WARN,
    DATA_ROOT,
    EXPLORATORY_LABELS,
    INSTANCE_PATH_OVERRIDES,
    INSTANCE_POLICY,
    OBJECTIVE_MODES,
    OUTPUT_FOLDER_NAME,
    PRIMARY,
    PROFILE,
    REFERENCE_INSTANCES,
    log,
    run_state,
)
from .scoring import direction_adjust

FILE_RE = re.compile(r"^PI_(\d+)_(\d+)_(\d+)_([\d.]+)_([\d.]+)_([\d.]+)\.json$")


def parse_instance_name(path):
    m = FILE_RE.match(os.path.basename(path))
    if not m:
        return None
    seed, n, t, a, b, c = m.groups()
    return dict(seed=int(seed), N=int(n), T=int(t), sig=(int(n), int(t), a, b, c))


def discover_instances(scale, n_wanted, quiet=False):
    """reference instance first, then the others with the same generator signature"""
    if scale in INSTANCE_PATH_OVERRIDES:
        return list(INSTANCE_PATH_OVERRIDES[scale])[:n_wanted]
    folder = os.path.join(DATA_ROOT, str(scale))
    ref = os.path.join(folder, REFERENCE_INSTANCES.get(scale, ""))
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    chosen = []
    if os.path.isfile(ref):
        chosen.append(ref)
    ref_info = parse_instance_name(ref) if chosen else None
    parsed = {f: parse_instance_name(f) for f in files}
    if ref_info is None and parsed:
        sigs = [p["sig"] for p in parsed.values() if p]
        if sigs:
            top = max(set(sigs), key=sigs.count)
            ref_info = dict(sig=top)
    same = [
        f for f in files if f not in chosen and parsed[f] and ref_info and parsed[f]["sig"] == ref_info["sig"]
    ]
    same.sort(key=lambda f: parsed[f]["seed"])
    chosen += same
    if (
        len(chosen) < n_wanted
        and ALLOW_MIXED_PARAMS == "same_T"
        and ref_info is not None
        and "sig" in ref_info
    ):
        n0, t0 = ref_info["sig"][0], ref_info["sig"][1]
        extra = [f for f in files if f not in chosen and parsed[f] and parsed[f]["sig"][:2] == (n0, t0)]
        extra.sort(key=lambda f: parsed[f]["seed"])
        chosen += extra
        if not quiet:
            log(
                f"  NOTE scale {scale}: filled with {len(extra)} instance(s) of the same N and T but different generator parameters."
            )
    elif len(chosen) < n_wanted and ALLOW_MIXED_PARAMS is True:
        chosen += [f for f in files if f not in chosen]
    if len(chosen) < n_wanted and not quiet:
        log(
            f"  WARNING scale {scale}: only {len(chosen)} instance(s) with a matching generator signature "
            f"were found (wanted {n_wanted}). Set ALLOW_MIXED_PARAMS='same_T' / True or INSTANCE_PATH_OVERRIDES to add more."
        )
    return chosen[:n_wanted]


def earlier_run_files():

    pilots, tests = set(), set()
    root = os.path.join(os.getcwd(), OUTPUT_FOLDER_NAME)
    for f in glob.glob(os.path.join(root, "*", "instances_used.csv")):
        try:
            d = pd.read_csv(f)
            base = lambda col: {os.path.basename(str(p).replace("\\", "/")) for p in col}
            pilots |= base(d[d["role"].astype(str).str.startswith("pilot")]["path"])
            if not os.path.basename(os.path.dirname(f)).startswith(PROFILE):
                tests |= base(d[d["role"].astype(str) == "test"]["path"])
        except Exception:
            pass
    return pilots, tests


def frozen_selection(scale):

    root = os.path.join(os.getcwd(), OUTPUT_FOLDER_NAME)
    for m in OBJECTIVE_MODES:
        d = os.path.join(root, PROFILE + ("" if m == "sum_cc" else "_" + m))
        f = os.path.join(d, "instances_used.csv")
        if not os.path.isfile(f):
            continue
        try:
            u = pd.read_csv(f)
            u = u[u["scale"] == scale]
            tests = [str(p) for p in u[u["role"] == "test"]["path"]]
            pil = [str(p) for p in u[u["role"].astype(str).str.startswith("pilot")]["path"]]
            if tests and all(os.path.exists(p) for p in tests):
                return tests, (pil[0] if pil and os.path.exists(pil[0]) else None), os.path.basename(d)
        except Exception:
            pass
    return None


def select_instances(scale, want, need_pilot):
    """returns (test paths, pilot path, note). Reuses the list of an earlier run of the same profile if there is one."""
    frozen = frozen_selection(scale)
    if frozen is not None:
        tests, pil, folder = frozen
        return (
            tests,
            (pil if need_pilot else None),
            f"reusing the instance list already fixed by this profile ({folder}): {len(tests)} test instance(s)",
        )
    if INSTANCE_POLICY != "confirmatory":
        allp = [p for p in discover_instances(scale, want + (1 if need_pilot else 0)) if os.path.exists(p)]
        if need_pilot and len(allp) > want:
            return allp[:want], allp[-1], 'policy "any": reference signature first'
        return allp[:want], None, 'policy "any": reference signature first'
    pool = [p for p in discover_instances(scale, 10**6, quiet=True) if os.path.exists(p)]
    pil_prev, tests_prev = earlier_run_files()
    lab = lambda p: f"N{scale}_{os.path.splitext(os.path.basename(p))[0]}"
    bn = os.path.basename
    seen = lambda p: lab(p) in EXPLORATORY_LABELS or bn(p) in tests_prev
    new = [p for p in pool if not seen(p) and bn(p) not in pil_prev]
    old = [p for p in pool if seen(p) and bn(p) not in pil_prev]
    pilots_prev = [p for p in pool if bn(p) in pil_prev]
    test = new[:want]
    note = (
        f"confirmatory policy: {len(test)} new test instance(s) from {len(new)} new candidates "
        f"({len(old)} analysed before and {len(pilots_prev)} earlier pilot instance(s) excluded)"
    )
    if len(test) < want:
        fill = old[: want - len(test)]
        test += fill
        note += f"; WARNING only {len(new)} new instances available, filled with {len(fill)} instance(s) analysed before (labelled 'exploratory')"
    pilot = None
    if need_pilot:
        spare = [p for p in new if p not in test]
        pilot = pilots_prev[0] if pilots_prev else (spare[0] if spare else None)
    return test, pilot, note


def pct_rank(series, invert=False):

    r = series.rank(pct=True, method="average")
    if invert:
        r = 1.0 - r
    return (1 + 99 * r).round().astype(int)


RAW_FEATURES = [
    "n_successors",
    "n_prereq",
    "n_excl",
    "front_load",
    "jaggedness",
    "cost_per_year",
    "synergy_partners",
]


def derive_criteria(raw_df, planning_years):
    """six criteria from structural features of each project, as percentile ranks on a 1..100 scale"""
    out = pd.DataFrame(index=raw_df.index)
    out["strategic_alignment"] = pct_rank(raw_df["n_successors"] + 0.5 * raw_df["synergy_partners"])
    out["technological_access"] = pct_rank(raw_df["front_load"])
    out["scheduling_congruence"] = pct_rank(raw_df["duration"] / max(planning_years, 1), invert=True)
    out["skilled_labor_access"] = pct_rank(raw_df["cost_per_year"], invert=True)
    out["execution_risk"] = pct_rank(raw_df["n_prereq"] + raw_df["n_excl"])
    out["technical_failure_risk"] = pct_rank(raw_df["jaggedness"])
    return out


def load_instance(file_path):
    """reads one instance file and builds the project table"""
    with open(file_path, "r") as f:
        data = json.load(f)
    projects = data["projects"]
    budgets = [float(b) for b in data["budget"]]
    planning_years = int(data["periods"])
    synergies = data.get("synergies", [])

    ids = [p["id"] for p in projects]
    succ_derived = {pid: 0 for pid in ids}
    for p in projects:
        for q in p.get("prerequisites", []):
            if q in succ_derived:
                succ_derived[q] += 1
    syn_n = {pid: 0 for pid in ids}
    for sg in synergies:
        for pid in set(sg.get("project_ids", [])):
            if pid in syn_n:
                syn_n[pid] += 1

    rows = []
    for p in projects:
        dur = int(p["duration"])
        cl = [float(x) for x in p["cost"]]
        if len(cl) < dur:
            raise ValueError(f"Project {p['id']}: cost list shorter than duration")
        cost = sum(cl)
        half = max(1, dur // 2)
        rows.append(
            dict(
                id=p["id"],
                name=str(p.get("name", "")).strip(),
                duration=dur,
                total_cost=cost,
                total_value=float(sum(p["value"])),
                n_successors=len(p["successors"]) if "successors" in p else succ_derived[p["id"]],
                n_prereq=len(p.get("prerequisites", [])),
                n_excl=len(p.get("mutual_exclusions", [])),
                front_load=(sum(cl[:half]) / cost) if cost > 0 else 0.0,
                jaggedness=(float(np.std(np.diff(cl))) / (float(np.mean(cl)) + 1e-9)) if dur > 1 else 0.0,
                cost_per_year=cost / max(dur, 1),
                synergy_partners=syn_n[p["id"]],
                prerequisites=list(p.get("prerequisites", [])),
                mutual_exclusions=list(p.get("mutual_exclusions", [])),
            )
        )
    raw_df = pd.DataFrame(rows)
    df = raw_df[
        ["id", "name", "duration", "total_cost", "total_value", "prerequisites", "mutual_exclusions"]
    ].copy()
    soft = derive_criteria(raw_df, planning_years)
    for c in soft.columns:
        df[c] = soft[c]
    df["synergy_partner_count"] = raw_df["synergy_partners"]
    for c in RAW_FEATURES:
        df[c] = raw_df[c]
    return df, {p["id"]: p for p in projects}, budgets, planning_years, synergies


def criteria_checks(df):
    """correlations between criteria, constant columns, link to cost and duration"""
    X = MinMaxScaler().fit_transform(df[CRITERIA].values.astype(float))
    Xd = direction_adjust(X)
    C = np.nan_to_num(np.corrcoef(Xd, rowvar=False))
    np.fill_diagonal(C, 1.0)
    iu = np.triu_indices(len(CRITERIA), 1)
    flagged = [
        (CRITERIA[i], CRITERIA[j], float(C[i, j])) for i, j in zip(*iu) if abs(C[i, j]) > CRIT_CORR_WARN
    ]
    k = int(np.argmax(np.abs(C[iu])))
    leak_cost = {c: float(spearmanr(df[c], df["total_cost"]).correlation) for c in CRITERIA}
    leak_dur = {c: float(spearmanr(df[c], df["duration"]).correlation) for c in CRITERIA}
    const = [c for c in CRITERIA if df[c].nunique() <= 1]
    return dict(
        corr_dir=pd.DataFrame(C, index=CRITERIA, columns=CRITERIA),
        flagged=flagged,
        const_criteria=const,
        max_abs_offdiag=float(abs(C[iu][k])),
        max_pair=(CRITERIA[iu[0][k]], CRITERIA[iu[1][k]]),
        leak_cost=leak_cost,
        leak_duration=leak_dur,
    )


class Problem:
    """one instance. decode() turns a priority list into a feasible schedule (serial schedule generation)."""

    def __init__(self, df, raw, budgets, planning_years, synergies):
        self.ids = df["id"].tolist()
        self.N = len(self.ids)
        self.idx = {pid: i for i, pid in enumerate(self.ids)}
        self.T = int(planning_years)
        self.budgets = [float(b) for b in budgets]
        self.TB = len(self.budgets)
        self.dur = [int(raw[pid]["duration"]) for pid in self.ids]
        self.cost = [[float(x) for x in raw[pid]["cost"]][:d] for pid, d in zip(self.ids, self.dur)]
        self.total_value = df["total_value"].values.astype(float)
        self.blocked = [False] * self.N
        self.prereq = [[] for _ in range(self.N)]
        self.succ = [[] for _ in range(self.N)]
        self.base_indeg = [0] * self.N
        for i, pid in enumerate(self.ids):
            for q in raw[pid].get("prerequisites", []):
                if q in self.idx:
                    self.prereq[i].append(self.idx[q])
                    self.succ[self.idx[q]].append(i)
                    self.base_indeg[i] += 1
                else:
                    self.blocked[i] = True  # unknown prerequisite, can never be funded
        ex = [set() for _ in range(self.N)]
        for i, pid in enumerate(self.ids):
            for e in raw[pid].get("mutual_exclusions", []):
                if e in self.idx:
                    ex[i].add(self.idx[e])
                    ex[self.idx[e]].add(i)
        self.excl = [sorted(s) for s in ex]
        groups, self.const_bonus = [], 0.0
        for sg in synergies:
            mem, val = set(sg.get("project_ids", [])), float(sg.get("value", 0.0))
            if not mem:
                self.const_bonus += val
            elif all(m in self.idx for m in mem):
                groups.append(([self.idx[m] for m in mem], val))
        self.groups = groups
        self.n_groups, self.n_groups_total = len(groups), len(synergies)
        if groups:
            G = np.zeros((len(groups), self.N))
            for g, (mem, _) in enumerate(groups):
                G[g, mem] = 1.0
            self.G, self.gsize = G, G.sum(axis=1)
            self.gval = np.array([v for _, v in groups], dtype=float)
        else:
            self.G = None
        self.norm = max(float(np.mean(self.total_value)), 1e-9)  # scales the synergy bonus to score units
        self._B = {}

    def _budget(self, mult):
        if mult not in self._B:
            self._B[mult] = [b * mult for b in self.budgets]
        return self._B[mult]

    def greedy_order(self, score_vec):
        return [int(i) for i in np.argsort(-np.asarray(score_vec, float), kind="stable")]

    def synergy_share(self):

        if self.G is None:
            return np.zeros(self.N)
        return (self.gval / self.gsize) @ self.G

    def bonus_raw(self, chosen):
        if self.G is None:
            return self.const_bonus
        mask = np.zeros(self.N)
        if len(chosen):
            mask[list(chosen)] = 1.0
        full = (self.G @ mask) >= self.gsize - 0.5  # a group pays only when all its members are funded
        return self.const_bonus + float(self.gval[full].sum())

    def topo_repair(self, perm):
        rank = [0] * self.N
        for r, i in enumerate(perm):
            rank[i] = r
        indeg = self.base_indeg[:]
        heap = [(rank[i], i) for i in range(self.N) if indeg[i] == 0]
        heapq.heapify(heap)
        order = []
        while heap:
            _, i = heapq.heappop(heap)
            order.append(i)
            for ch in self.succ[i]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    heapq.heappush(heap, (rank[ch], ch))
        return order

    def decode(self, perm, bmult=1.0):
        B, T, TB = self._budget(bmult), self.T, self.TB
        dur, cost, prereq, excl, blocked = self.dur, self.cost, self.prereq, self.excl, self.blocked
        used = [0.0] * TB
        start = [-1] * self.N
        chosen = []
        for i in self.topo_repair(perm):
            if blocked[i]:
                continue
            ex = excl[i]
            if ex and any(start[e] >= 0 for e in ex):
                continue
            es, ok = 0, True
            for q in prereq[i]:
                sq = start[q]
                if sq < 0:
                    ok = False
                    break
                e2 = sq + dur[q]
                if e2 > es:
                    es = e2
            if not ok or es >= T:
                continue
            d, c = dur[i], cost[i]
            tmax = min(T - 1, TB - d)
            t = es
            while t <= tmax:
                y = 0
                while y < d and used[t + y] + c[y] <= B[t + y]:
                    y += 1
                if y == d:
                    start[i] = t
                    chosen.append(i)
                    for y in range(d):
                        used[t + y] += c[y]
                    break
                t += 1
        return start, chosen

    def used_by_year(self, start):
        used = np.zeros(self.TB)
        for i, s in enumerate(start):
            if s >= 0:
                used[s : s + self.dur[i]] += np.array(self.cost[i])
        return used


def objective_vector(prob, cc):
    """per-project coefficients of the scalar objective for the current objective mode"""
    cc = np.asarray(cc, float)
    if run_state.objective_mode == "sum_cc":
        return cc
    if run_state.objective_mode == "cc_x_value":
        return cc * prob.total_value / prob.norm
    if run_state.objective_mode == "cc_rescaled":
        span = cc.max() - cc.min()
        return (cc - cc.min()) / span if span > 0 else np.zeros_like(cc)
    raise ValueError(f"unknown objective mode {run_state.objective_mode!r}")


def make_eval_fn(prob, score_vec, bmult=1.0, syn_weight=1.0):
    """objective of a permutation: scores of the funded projects plus the synergy bonus"""
    sv = np.asarray(score_vec, float)

    def f(perm):
        _, chosen = prob.decode(perm, bmult)
        s = float(sv[chosen].sum()) if chosen else 0.0
        if syn_weight and (prob.G is not None or prob.const_bonus):
            s += syn_weight * prob.bonus_raw(chosen) / prob.norm
        return s

    return f


def verify_feasibility(prob, start, bmult=1.0, tol=1e-6):
    """separate feasibility check, does not share code with decode()"""
    B = np.array(prob._budget(bmult))
    used = np.zeros(prob.TB)
    for i, s in enumerate(start):
        if s < 0:
            continue
        d, pid = prob.dur[i], prob.ids[i]
        if prob.blocked[i]:
            return False, f"project {pid} has an unknown prerequisite but is funded"
        if not (0 <= s <= prob.T - 1):
            return False, f"project {pid} starts at {s}, outside [0, T-1]"
        if s + d > prob.TB:
            return False, f"project {pid} ends beyond the budget horizon"
        for q in prob.prereq[i]:
            if start[q] < 0 or s < start[q] + prob.dur[q]:
                return False, f"precedence violated: {pid} starts before prerequisite {prob.ids[q]} completes"
        for e in prob.excl[i]:
            if start[e] >= 0:
                return False, f"mutual exclusion violated: {pid} and {prob.ids[e]} both funded"
        used[s : s + d] += np.array(prob.cost[i][:d])
    over = np.where(used > B + tol)[0]
    if len(over):
        return False, f"annual budget exceeded in year {int(over[0])}"
    return True, "ok"


def external_vectors(prob, df_scored):
    """per-project vectors for judging schedules on metrics that no scoring variant optimises"""
    X = MinMaxScaler().fit_transform(df_scored[CRITERIA].values.astype(float))
    Xd = direction_adjust(X)
    return dict(
        native_value=df_scored["total_value"].values.astype(float),
        risk=(df_scored["execution_risk"] + df_scored["technical_failure_risk"]).values.astype(float),
        equal_util=Xd.mean(axis=1),
        total_cost=df_scored["total_cost"].values.astype(float),
        cc=df_scored[PRIMARY].values.astype(float),
        Xd=Xd,
    )


def schedule_metrics(prob, chosen, ext):
    ch = list(chosen)
    return dict(
        native_value=(
            float(ext["native_value"][ch].sum() + prob.bonus_raw(ch)) if ch else float(prob.bonus_raw(ch))
        ),
        equal_util=float(ext["equal_util"][ch].sum()) if ch else 0.0,
        risk=float(ext["risk"][ch].sum()) if ch else 0.0,
        cost=float(ext["total_cost"][ch].sum()) if ch else 0.0,
        cc_sum=float(ext["cc"][ch].sum()) if ch else 0.0,
        crit_mean=([float(v) for v in ext["Xd"][ch].mean(axis=0)] if ch else [0.0] * ext["Xd"].shape[1]),
        n_funded=len(ch),
    )


def synergy_regime(n_groups, n):

    if n_groups == 0:
        return "none"
    return "low" if n_groups / max(n, 1) < 0.09 else "high"


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
