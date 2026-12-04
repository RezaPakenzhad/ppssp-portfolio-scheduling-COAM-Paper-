# re-checks a finished run from the checkpoints and the raw instance files

import glob
import hashlib
import json
import numpy as np
import os
import pandas as pd
import pickle
import re
import time
from collections import Counter

from .config import OUTPUT_FOLDER_NAME, ALGOS, ALGO_GRIDS, EXPLORATORY_LABELS, PRIMARY, run_state
from .scoring import score_projects
from .data import (
    Problem,
    external_vectors,
    file_md5,
    load_instance,
    make_eval_fn,
    objective_vector,
    schedule_metrics,
    verify_feasibility,
)
from .stats import mean_list, min_instances_holm
from .experiments import greedy_baselines
from .reporting import claim_list, claims_table, evidence_report, instance_deltas, primary_algorithm

BASE_DIR_OVERRIDE = None


PROFILE_OVERRIDE = os.environ.get("PPSSP_PROFILE", "full")


DATA_ROOT_OVERRIDE = None


REVERIFY = True


REVERIFY_MAX_INSTANCES = None


def fmt_num(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return format(x, ("+." if sign else ".") + str(nd) + "f")


VERDICT_CODE = {
    "SUPPORTED": "S",
    "CONTRADICTED": "C",
    "EQUIVALENT": "E",
    "UNDERPOWERED": "U",
    "INCONCLUSIVE": "I",
    "NO DATA": "-",
}


def verdict_cell(v):
    return VERDICT_CODE.get(str(v).split(" ")[0], "?")


def build_digest(write=True):
    L, attention = [], []

    def add(s=""):
        L.append(s)

    def chk(st, txt, mode=None):
        add(f"[{st:4s}] {('(' + mode + ') ') if mode else ''}{txt}")
        if st in ("WARN", "FAIL"):
            attention.append(f"{st}: {('(' + mode + ') ') if mode else ''}{txt}")

    modes = [m for m in OBJECTIVE_MODES if os.path.isdir(mode_dir(m))]
    data = {m: load_mode(m) for m in modes}
    add(
        f"PPSSP DIGEST | code {CODE_VERSION} | profile {PROFILE} | modes found: {modes or 'NONE'} | init {INIT_FROM} | tuning {TUNING_MODE}"
    )
    if not modes or not any(data[m] for m in modes):
        add(
            "No valid results found for this code version/profile (run not finished, or settings changed). Nothing to digest."
        )
        txt = "\n".join(L)
        print(txt)
        return txt

    add("\n[1] integrity checks")
    need = min_instances_holm(7)
    for m in modes:
        res = data[m]
        allr = [r for s in sorted(res) for r in res[s]]
        u, exp = expected_instances(m)
        if exp is not None:
            miss = {s: (exp[s], len(res.get(s, []))) for s in exp if len(res.get(s, [])) < exp[s]}
            chk(
                "FAIL" if miss else "PASS",
                (
                    "all test instances completed"
                    if not miss
                    else f"missing results (expected, found) per scale: {miss}"
                ),
                m,
            )
            if u is not None:
                t = u[u.role == "test"]
                chk(
                    "PASS" if t.md5.nunique() == len(t) else "FAIL",
                    f"{len(t)} test instances, {t.md5.nunique()} distinct files (checksums)",
                    m,
                )
                pil = u[u.role.astype(str).str.startswith("pilot")]
                clash = set(pil.md5) & set(t.md5)
                chk(
                    "PASS" if (len(pil) >= len(exp) and not clash) else "WARN",
                    f"pilot instances: {len(pil)} (one per scale needed), overlap with test set: {len(clash)}",
                    m,
                )
        viol = sum(r["n_infeasible"] for r in allr)
        chk(
            "PASS" if viol == 0 else "FAIL",
            f"feasibility violations over all schedules/baselines/random permutations: {viol}",
            m,
        )
        st_bad = [
            r["label"]
            for r in allr
            if not r.get("selftests")
            or r["selftests"].get("topsis_vectorised_vs_naive_max_diff", 1) > 1e-9
            or r["selftests"].get("parallel_equals_serial") is not True
            or r["selftests"].get("random_perm_violations", 1) > 0
            or not r["selftests"].get("critic_zero_variance_ok", False)
            or r["selftests"].get("nsga3_ok", True) is not True
        ]
        chk(
            "PASS" if not st_bad else "FAIL",
            "self-tests (TOPSIS=literal Eq.16-18, parallel==serial, random-perm feasibility, CRITIC zero-variance, NSGA-III reference points/selection): "
            + ("all passed" if not st_bad else f"failed/missing in {len(st_bad)} instance(s)"),
            m,
        )
        bd = [r["bounds"] for r in allr if r.get("bounds")]
        if bd:
            inc = [b for b in bd if b.get("milp_incumbent") is not None]
            bad_c = sum(
                1 for b in inc if b.get("milp_obj_consistent") is False or b.get("milp_feasible") is False
            )
            bad_n = sum(1 for b in bd if b.get("note"))
            chk(
                "PASS" if (bad_c == 0 and bad_n == 0) else "FAIL",
                f"MILP model == decoder in {len(inc) - bad_c}/{len(inc)} instances; upper bounds valid (>= best heuristic) in {len(bd) - bad_n}/{len(bd)}",
                m,
            )
        else:
            chk(
                "WARN",
                "no LP/MILP bounds recorded (RUN_LP_BOUND/RUN_MILP off?) -> 'near-optimal' cannot be claimed",
                m,
            )
        runs_ok = all(len({len(r["algos"][a]["scores"]) for a in ALGOS}) == 1 for r in allr)
        chk(
            "PASS" if runs_ok else "FAIL",
            "equal number of runs and identical evaluation budget for all optimisers (SA calibration charged to its budget)",
            m,
        )
        srcs = Counter(r.get("tuning_source") for r in allr)
        chk(
            "PASS" if all(str(k).startswith("pilot") for k in srcs) else "WARN",
            f"tuning source: {dict(srcs)}",
            m,
        )
        edge = []
        for s in sorted(res):
            t0 = res[s][0]["tuning"]
            for a in ALGOS:
                for k, v in t0[a]["params"].items():
                    vals = sorted({g[k] for g in ALGO_GRIDS[a]})

                    if len(vals) > 1 and v in (vals[0], vals[-1]) and not (a == "SA" and k == "pf"):
                        edge.append(f"N{s}/{a}:{k}")
        chk(
            "INFO" if not edge else "WARN",
            "tuned value at the extreme end of its grid (a wider grid might help): "
            + (", ".join(edge) if edge else "none"),
            m,
        )
        deg = Counter(c for r in allr for c in r["crit"]["const_criteria"])
        n_deg = sum(1 for r in allr if r["crit"]["const_criteria"])
        chk(
            "INFO",
            f"instances with constant (degenerate) criteria: {n_deg}/{len(allr)} {dict(deg) or ''}; synergy regimes: {dict(Counter(r['regime'] for r in allr))}",
            m,
        )
        flat = {
            a: sum(
                1
                for r in allr
                if max(r["algos"][a]["scores"]) <= r["base_objective"] + 1e-9 * abs(r["base_objective"])
            )
            for a in ALGOS
        }
        chk(
            "WARN" if any(v > 0.25 * len(allr) for v in flat.values()) else "INFO",
            f"optimisers that never improved on their starting solution (instances): {flat} of {len(allr)}",
            m,
        )
        eff = {r["label"]: instance_deltas(r) for r in allr}
        miss_k = [
            k
            for k, _, _ in claim_list(ALGOS[0])
            if sum(1 for r in allr if np.isfinite(eff[r["label"]].get(k, np.nan))) < len(allr)
        ]
        chk(
            "PASS" if not miss_k else "WARN",
            (
                "all claim effects computed for every instance"
                if not miss_k
                else f"claims with missing data: {miss_k}"
            ),
            m,
        )
        n_new = sum(1 for r in allr if r["label"] not in EXPLORATORY_LABELS)
        chk(
            "PASS" if len(allr) >= need else "WARN",
            f"{len(allr)} pooled test instances (>= {need} needed for primary-tier significance); per scale "
            + str({s: len(res[s]) for s in sorted(res)}),
            m,
        )
        chk(
            "PASS" if n_new >= need else "WARN",
            f"{n_new} NEW (confirmatory) instances (>= {need} needed for confirmatory significance)",
            m,
        )
        n_wr = sum(1 for r in allr if r.get("wrob"))
        n_cs = sum(1 for r in allr if r.get("critsens"))
        chk(
            "PASS" if (n_wr == len(allr) and n_cs == len(allr)) else "WARN",
            f"weight-uncertainty study recorded in {n_wr}/{len(allr)} and criteria-realism study in {n_cs}/{len(allr)} instances",
            m,
        )
        hrs = sum(r["runtime_s"] for r in allr) / 3600
        chk(
            "INFO",
            f"compute time {hrs:.1f} h (slowest instance {max(r['runtime_s'] for r in allr) / 60:.1f} min)",
            m,
        )

    add(
        "\n[2] main results  (relative %, instance means; optimiser = primary optimiser chosen on the pilot instance)"
    )
    add(
        f"{'mode':11s}{'scale':>6s}{'n':>3s}  {'winner (count)':18s}{'obj vs strongest greedy':>26s}{'native vs best greedy':>24s}{'heur gap to UB':>16s}{'MILP gap':>10s}{'MILP vs heur':>14s}"
    )
    for m in modes:
        res = data[m]
        pa, _ = primary_algorithm(res)
        groups = [(str(s), res[s]) for s in sorted(res)] + [("ALL", [r for s in res for r in res[s]])]
        for name, rs in groups:
            ef = [instance_deltas(r) for r in rs]
            a2 = np.array([e[f"A_obj_{pa}"] for e in ef])
            b2 = np.array([e[f"B_native_{pa}"] for e in ef])
            bds = [r["bounds"] for r in rs if r.get("bounds")]
            gap = [b["gap_pct"] for b in bds if b.get("gap_pct") is not None]
            mg = [b["milp_gap_pct"] for b in bds if b.get("milp_gap_pct") is not None]
            mv = [b["milp_vs_heuristic_pct"] for b in bds if b.get("milp_vs_heuristic_pct") is not None]
            win = ", ".join(f"{k} {v}" for k, v in Counter(r["best_algo"] for r in rs).most_common())
            add(
                f"{m:11s}{name:>6s}{len(rs):>3d}  {win:18s}{fmt_num(a2.mean(), 1, True):>9s} [{fmt_num(a2.min(), 1, True)},{fmt_num(a2.max(), 1, True)}]".ljust(
                    66
                )
                + f"{fmt_num(b2.mean(), 1, True):>8s} [{fmt_num(b2.min(), 0, True)},{fmt_num(b2.max(), 0, True)}]".ljust(
                    24
                )
                + f"{fmt_num(np.mean(gap) if gap else None, 1):>8s}%{fmt_num(np.mean(mg) if mg else None, 2):>9s}%{fmt_num(np.mean(mv) if mv else None, 1, True):>12s}%"
            )

    add(
        "\n[3] claim verdicts  (S supported, C contradicted, E equivalent within +-1%, U underpowered, I inconclusive; Holm within tier)"
    )
    for m in modes:
        res = data[m]
        df, n_inst, m_tier, (pa, psrc) = claims_table(res)
        add(
            f"mode {m}: {n_inst} instances | primary optimiser {pa} ({psrc}) | tiers: {m_tier['primary']} primary + {m_tier['secondary']} secondary"
        )
        n_new = sum(1 for s in res for r in res[s] if r["label"] not in EXPLORATORY_LABELS)
        dn = None
        if n_new >= 4:
            dn, _, _, _ = claims_table(res, lambda lab: lab not in EXPLORATORY_LABELS)
        pri = df[df.tier == "primary"]
        for _, r in pri.iterrows():
            vn = verdict_cell(dn[dn.claim == r["claim"]].iloc[0]["verdict"]) if dn is not None else "."
            add(
                f"  [{verdict_cell(r['verdict'])}|new:{vn}] {r['claim']:28s} {fmt_num(r['mean_pct'], 2, True):>8s}% [{fmt_num(r['ci_lo'], 1, True)},{fmt_num(r['ci_hi'], 1, True)}]  "
                f"+ in {int(r['n_positive'])}/{int(r['n'])}  p_holm={fmt_num(r['p_holm'], 4)}"
            )
        sec = Counter(verdict_cell(v) for v in df[df.tier == "secondary"].verdict)
        add(
            f"  secondary tier verdicts: {dict(sec)}   (full table: {os.path.join(mode_dir(m), 'CLAIMS_VERDICT.txt')})"
        )

    f = os.path.join(base_dir(), PROFILE + "_cross_mode", "X02_cross_mode_tests.csv")
    if os.path.exists(f):
        add(
            "\n[4] cross-mode ("
            + OBJECTIVE_MODES[0]
            + " vs "
            + OBJECTIVE_MODES[1]
            + ", relative %, positive = "
            + OBJECTIVE_MODES[0]
            + " higher)"
        )
        for _, r in pd.read_csv(f).iterrows():
            add(
                f"  {r['metric']:7s} {fmt_num(r['mean_pct'], 2, True):>8s}% [{fmt_num(r['ci_lo'], 1, True)},{fmt_num(r['ci_hi'], 1, True)}]  higher in {int(r['n_positive'])}/{int(r['n'])}  p_holm={fmt_num(r['p_holm'], 4)}"
            )

    m = modes[0]
    allr = [r for s in data[m] for r in data[m][s]]
    add(f"\n[5] method diagnostics ({m}, {len(allr)} instances)")
    rho = [r["diag"]["rho_cc_vs_weighted_sum"] for r in allr]
    cv = [r["diag"]["cc_stats"]["cv"] for r in allr]
    sil = [max(r["silhouette"].values()) for r in allr]
    ari = [r["stab"]["ari_init_mean"] for r in allr]
    ari1 = [r["stab"]["ari_single_start_mean"] for r in allr]
    add(
        f"  TOPSIS closeness vs weighted sum: Spearman {min(rho):.5f}..{max(rho):.5f} | Euclid-L2 vs paper form: {min(r['diag']['rho_euclid_vs_l1'] for r in allr):.3f}..{max(r['diag']['rho_euclid_vs_l1'] for r in allr):.3f}"
    )
    add(
        f"  CC dispersion (CV): {min(cv):.0%}..{max(cv):.0%} | best silhouette {min(sil):.2f}..{max(sil):.2f} | K-means ARI pipeline {min(ari):.2f}..{max(ari):.2f}, single-start {min(ari1):.2f}..{max(ari1):.2f}"
    )
    rr = pd.DataFrame(
        [
            dict(scorer=x["scorer"], scenario=x["scenario"], rho=x["spearman"])
            for r in allr
            for x in r["rr"]["rows"]
        ]
    )
    if not rr.empty:
        g = rr.groupby("scorer").rho.agg(["mean", "min"])
        add(
            "  rank stability after refit (mean/min Spearman): "
            + ", ".join(f"{k} {v['mean']:.3f}/{v['min']:.3f}" for k, v in g.iterrows())
        )
    loo = pd.DataFrame([r["diag"]["loo_rho"] for r in allr]).mean().sort_values()
    add(
        "  leave-one-criterion-out (mean Spearman vs full ranking; lowest = most influential): "
        + ", ".join(f"{k} {v:.3f}" for k, v in loo.head(3).items())
    )
    dec = {
        a: np.mean(
            [np.mean([mm["native_value"] for mm in mean_list(r["decomp"][a]["metrics"])]) for r in allr]
        )
        for a in ("greedy_cc", "opt_cc_synergy", "opt_shuffled", "opt_native_value")
    }
    add("  native value by arm (mean): " + ", ".join(f"{k} {v:,.0f}" for k, v in dec.items()))
    nsg = [r["nsga"] for r in allr if r.get("nsga")]
    if nsg:
        add(
            f"  NSGA-II ({len(nsg)} instances): front/pop at the end: "
            + ", ".join(
                f"{k} {np.mean([n[k]['front_frac'] for n in nsg]):.2f}" for k in ("2obj", "4obj", "7obj")
            )
            + f" | scalarised schedule dominated by the 2-obj front in {sum(1 for n in nsg if n['2obj'].get('best_algo_dominated_by_front'))}/{len(nsg)}"
        )

    for m2 in modes:
        try:
            add("\n[6] story evidence (recomputed from the checkpoints)" if m2 == modes[0] else "")
            add(evidence_report(data[m2], None, False, m2))
        except Exception as e2:
            add(f"  (story evidence for {m2} could not be computed: {e2})")

    add("\n[7] attention list" + ("  (nothing needs action)" if not attention else ""))
    for a2 in attention:
        add("  - " + a2)
    cnt = Counter(l[1:5].strip() for l in L if l.startswith("[") and l[5:6] == "]")
    L.insert(
        1,
        f"SUMMARY: FAIL {cnt.get('FAIL', 0)} | WARN {cnt.get('WARN', 0)} | PASS {cnt.get('PASS', 0)}  "
        + (
            "-> integrity problems: do NOT use these results"
            if cnt.get("FAIL", 0)
            else "-> no integrity failures"
        ),
    )
    add("\n(also written to the DIGEST file in the results folder)")
    txt = "\n".join(L)
    print(txt)
    if write:
        with open(os.path.join(base_dir(), f"DIGEST_{PROFILE}.txt"), "w", encoding="utf-8") as fh:
            fh.write(txt)
    return txt


INIT_FROM = "(from run_config.json)"


TUNING_MODE = "(see tuning source in checks)"


MODE_ORDER = ["cc_x_value", "sum_cc", "cc_rescaled"]


BASE = None


PROFILE = None


OBJECTIVE_MODES = []


CODE_VERSION = None


STALE = {}


def version_key(v):
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(v) or "")
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)


def find_results_dir():
    if BASE_DIR_OVERRIDE:
        return BASE_DIR_OVERRIDE if os.path.isdir(BASE_DIR_OVERRIDE) else None
    here = os.getcwd()
    for _ in range(5):
        cand = os.path.join(here, OUTPUT_FOLDER_NAME)
        if os.path.isdir(cand):
            return cand
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return None


def scan_results(base):
    info = {}
    for d in sorted(os.listdir(base)):
        if os.path.isdir(os.path.join(base, d, "checkpoints")):
            m = re.match(r"^(.*)_(cc_x_value|cc_rescaled)$", d)
            info[d] = (m.group(1), m.group(2)) if m else (d, "sum_cc")
    return info


def base_dir():
    return BASE


def mode_dir(mode):
    return os.path.join(BASE, PROFILE + ("" if mode == "sum_cc" else "_" + mode))


def load_mode(mode):

    raw = []
    for f in sorted(glob.glob(os.path.join(mode_dir(mode), "checkpoints", "N*.pkl"))):
        try:
            with open(f, "rb") as fh:
                raw.append((f, pickle.load(fh)["result"]))
        except Exception:
            continue
    raw = [(f, r) for f, r in raw if r.get("objective_mode") == mode]
    if not raw:
        return {}
    newest = max((r.get("code_version") for _, r in raw), key=version_key)
    STALE[mode] = sum(1 for _, r in raw if r.get("code_version") != newest)
    res = {}
    for f, r in raw:
        if r.get("code_version") == newest:
            r["_file"] = f
            res.setdefault(r["scale"], []).append(r)
    for s in res:
        res[s].sort(key=lambda r: r["label"])
    return res


def expected_instances(mode):
    f = os.path.join(mode_dir(mode), "instances_used.csv")
    if not os.path.exists(f):
        return None, None
    u = pd.read_csv(f)
    return u, {int(s): int(n) for s, n in u[u.role == "test"].groupby("scale").size().items()}


def sha256_of(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(n), b""):
            h.update(chunk)
    return h.hexdigest()


def run_state_report(data):

    L, missing_total, manifest = [], 0, {}
    L.append(f"recovery | results folder: {BASE}")
    L.append(
        f"profile {PROFILE} | modes found {OBJECTIVE_MODES} | code version used {CODE_VERSION} | stale checkpoints ignored {STALE or 0}"
    )
    all_hash = hashlib.sha256()
    for m in OBJECTIVE_MODES:
        res, d = data[m], mode_dir(m)
        u, exp = expected_instances(m)
        cfgf = os.path.join(d, "run_config.json")
        rc = json.load(open(cfgf)) if os.path.exists(cfgf) else {}
        planned = (
            {int(k): v.get("n_instances") for k, v in (rc.get("scale_config") or {}).items()} if rc else {}
        )
        scales = sorted(set(list(planned) + list(exp or {}) + list(res)))
        parts, miss_lab = [], []
        for s in scales:
            have = len(res.get(s, []))
            listed = (exp or {}).get(s)
            tot = listed if listed is not None else planned.get(s, "?")
            parts.append(
                f"N{s} {have}/{tot}"
                + (f" (config plans {planned[s]})" if planned.get(s) not in (None, tot) else "")
            )
            if u is not None and listed is not None:
                labs = set(u[(u.role == "test") & (u.scale == s)].label)
                miss_lab += sorted(labs - {r["label"] for r in res.get(s, [])})
            elif isinstance(tot, int) and have < tot:
                miss_lab.append(f"N{s}: {tot - have} unknown")
        scales_not_started = [s for s in planned if s not in (exp or {}) and s not in res]
        art = {
            k: os.path.exists(os.path.join(d, p))
            for k, p in (
                ("claims_table", os.path.join("tables", "C01_claims_all_instances_full.csv")),
                ("CLAIMS_VERDICT", "CLAIMS_VERDICT.txt"),
                ("HEADLINES", "HEADLINES.txt"),
            )
        }
        last = max([os.path.getmtime(r["_file"]) for s in res for r in res[s]] or [0])
        L.append(
            f"  {m}: "
            + " | ".join(parts)
            + f" | finished-run files: {'yes' if all(art.values()) else 'NO (' + ','.join(k for k, v in art.items() if not v) + ' missing)'}"
            + (f" | last checkpoint {time.strftime('%Y-%m-%d %H:%M', time.localtime(last))}" if last else "")
        )
        if miss_lab:
            L.append(
                f"      missing instances ({len(miss_lab)}): "
                + ", ".join(miss_lab[:4])
                + (" ..." if len(miss_lab) > 4 else "")
            )
        if scales_not_started:
            L.append(f"      scales never started: {scales_not_started}")
        missing_total += len(miss_lab) + len(scales_not_started)
        for s in res:
            for r in res[s]:
                h = sha256_of(r["_file"])
                manifest[os.path.relpath(r["_file"], BASE)] = h
                all_hash.update((r["label"] + h).encode())
        if u is not None:
            for _, row in u.iterrows():
                all_hash.update((str(row.get("md5")) + str(row.get("label"))).encode())
    fp = all_hash.hexdigest()[:12]
    L.append(
        f"RESULT FINGERPRINT: {fp}   (sha256 over every checkpoint file and input-file checksum; identical evidence => identical fingerprint)"
    )
    cm = os.path.exists(os.path.join(BASE, PROFILE + "_cross_mode", "X02_cross_mode_tests.csv"))
    L.append(f"cross-mode comparison files: {'present' if cm else 'absent'}")
    state = (
        "COMPLETE"
        if missing_total == 0 and all(data[m] for m in OBJECTIVE_MODES)
        else f"INCOMPLETE ({missing_total} instance(s)/scale(s) missing)"
    )
    L.append(f"STATE: {state}")
    with open(os.path.join(BASE, f"RECOVERY_MANIFEST_{PROFILE}.json"), "w") as f:
        json.dump(
            dict(fingerprint=fp, profile=PROFILE, code_version=CODE_VERSION, files=manifest), f, indent=1
        )
    return L, state, fp


def remap_path(path, scale):

    base = os.path.basename(path or "")
    if DATA_ROOT_OVERRIDE:
        c = os.path.join(DATA_ROOT_OVERRIDE, str(scale), base)
        if os.path.isfile(c):
            return c
    if path and os.path.isfile(path):
        return path
    rc = stored_data_root()
    if rc:
        c = os.path.join(rc, str(scale), base)
        if os.path.isfile(c):
            return c
    return None


def stored_data_root():
    for m in OBJECTIVE_MODES:
        f = os.path.join(mode_dir(m), "run_config.json")
        if os.path.exists(f):
            return json.load(open(f)).get("data_root")
    return None


def recompute_from_raw(data):
    o = dict(
        inst=0,
        found=0,
        md5_ok=0,
        md5_checked=0,
        perms=0,
        bad_perm=0,
        infeasible=0,
        nat=0,
        nfund=0,
        obj=0,
        max_obj=0.0,
        bl=0,
        bl_bad=0,
        ex=[],
    )
    cache = {}
    t0 = time.time()
    for m in OBJECTIVE_MODES:
        run_state.objective_mode = m
        u, _ = expected_instances(m)
        md5 = dict(zip(u.label, u.md5)) if u is not None else {}
        done = 0
        for s in sorted(data[m]):
            for r in data[m][s]:
                if REVERIFY_MAX_INSTANCES is not None and done >= REVERIFY_MAX_INSTANCES:
                    break
                done += 1
                o["inst"] += 1
                p = remap_path(r.get("path"), s)
                if p is None:
                    continue
                o["found"] += 1
                if r["label"] in md5:
                    o["md5_checked"] += 1
                    o["md5_ok"] += int(file_md5(p) == md5[r["label"]])
                if r["label"] not in cache:
                    df, raw, budgets, T, syn = load_instance(p)
                    prob = Problem(df, raw, budgets, T, syn)
                    dfs, K, _, _ = score_projects(df)
                    cache[r["label"]] = (prob, dfs, external_vectors(prob, dfs))
                prob, dfs, ext = cache[r["label"]]
                sv = objective_vector(prob, dfs[PRIMARY].values)
                ef = make_eval_fn(prob, sv)
                bl, _ = greedy_baselines(prob, dfs, ext, ef)
                for name, b in r["baselines"].items():
                    o["bl"] += 1
                    if (
                        name not in bl
                        or abs(bl[name]["objective"] - b["objective"]) > 1e-6 * max(1, abs(b["objective"]))
                        or abs(bl[name]["native_value"] - b["native_value"])
                        > 1e-9 * max(1, abs(b["native_value"]))
                    ):
                        o["bl_bad"] += 1
                        o["ex"].append(f"{m}/{r['label']}: baseline {name} differs")
                for a in ALGOS:
                    st = r["algos"][a]
                    for i, perm in enumerate(st["best_priors"]):
                        o["perms"] += 1
                        if sorted(perm) != list(range(prob.N)):
                            o["bad_perm"] += 1
                            continue
                        start, chosen = prob.decode(perm)
                        ok, msg = verify_feasibility(prob, start)
                        if not ok:
                            o["infeasible"] += 1
                            o["ex"].append(f"{m}/{r['label']}/{a}[{i}]: INFEASIBLE {msg}")
                        mt = schedule_metrics(prob, chosen, ext)
                        sm = st["metrics"][i]
                        if abs(mt["native_value"] - sm["native_value"]) > 1e-9 * max(
                            1, abs(sm["native_value"])
                        ):
                            o["nat"] += 1
                            o["ex"].append(
                                f"{m}/{r['label']}/{a}[{i}]: native value {mt['native_value']:.3f} vs stored {sm['native_value']:.3f}"
                            )
                        if mt["n_funded"] != sm["n_funded"]:
                            o["nfund"] += 1
                        d = abs(ef(perm) - st["scores"][i])
                        o["max_obj"] = max(o["max_obj"], d)
                        if d > 1e-6 * max(1, abs(st["scores"][i])):
                            o["obj"] += 1
                            o["ex"].append(
                                f"{m}/{r['label']}/{a}[{i}]: objective {ef(perm):.6f} vs stored {st['scores'][i]:.6f}"
                            )
    run_state.objective_mode = OBJECTIVE_MODES[0]
    o["secs"] = time.time() - t0
    return o


def compare_saved_tables(data):

    out = []
    for m in OBJECTIVE_MODES:
        f = os.path.join(mode_dir(m), "tables", "C01_claims_all_instances_full.csv")
        _u, _exp = expected_instances(m)
        if _exp is not None and any(len(data[m].get(s, [])) < n for s, n in _exp.items()):
            out.append(
                (
                    m,
                    None,
                    "skipped: some instances are missing, so the saved table (computed from all instances) cannot be compared",
                )
            )
            continue
        if not os.path.exists(f):
            out.append((m, None, "saved claim table not found (run did not reach its final step)"))
            continue
        saved = pd.read_csv(f).set_index("claim")
        new, _, _, _ = claims_table(data[m])
        new = new.set_index("claim")
        bad = [
            c
            for c in new.index
            if c not in saved.index
            or abs(new.loc[c, "mean_pct"] - saved.loc[c, "mean_pct"])
            > 1e-9 * max(1, abs(new.loc[c, "mean_pct"]))
            or (
                np.isfinite(new.loc[c, "p_holm"])
                and abs(new.loc[c, "p_holm"] - saved.loc[c, "p_holm"]) > 1e-9
            )
        ]
        out.append(
            (
                m,
                not bad,
                f"{len(new) - len(bad)}/{len(new)} claims identical"
                + (f"; differing: {bad[:3]}" if bad else ""),
            )
        )
    return out


def verify_run():
    global BASE, PROFILE, OBJECTIVE_MODES, CODE_VERSION
    BASE = find_results_dir()
    if BASE is None:
        print(
            "Results folder not found. Set BASE_DIR_OVERRIDE in verify.py or run from the folder that contains it."
        )
        return None
    info = scan_results(BASE)
    if not info:
        print(f"No checkpoint folders found under {BASE}.")
        return None
    if PROFILE_OVERRIDE:
        PROFILE = PROFILE_OVERRIDE
    else:
        profs = {}
        for d, (p, _) in info.items():
            profs[p] = max(profs.get(p, 0), os.path.getmtime(os.path.join(BASE, d)))
        PROFILE = max(profs, key=profs.get)
    OBJECTIVE_MODES = [m for m in MODE_ORDER if any(p == PROFILE and mm == m for p, mm in info.values())]
    data = {m: load_mode(m) for m in OBJECTIVE_MODES}
    if not any(data.values()):
        print(f"Profile '{PROFILE}': no readable checkpoint results found.")
        return None
    CODE_VERSION = run_state.code_version = max(
        (r.get("code_version") for m in data for s in data[m] for r in data[m][s]), key=version_key
    )
    for m in OBJECTIVE_MODES:
        STALE.setdefault(m, 0)
    for m in OBJECTIVE_MODES:
        f = os.path.join(mode_dir(m), "run_config.json")
        if os.path.exists(f):
            global INIT_FROM
            INIT_FROM = json.load(open(f)).get("init_from", INIT_FROM)
            break
    L, state, fp = run_state_report(data)
    ok_all = True
    if REVERIFY:
        print(
            "Re-verifying every stored permutation from the raw instance files (a few minutes for N=1000; please wait) ...",
            flush=True,
        )
        o = recompute_from_raw(data)
        bad = o["bad_perm"] + o["infeasible"] + o["nat"] + o["nfund"] + o["obj"] + o["bl_bad"]
        ok_all = ok_all and bad == 0
        L.append("")
        L.append(
            "re-verification from raw instance files (scoring -> baselines -> decoder -> metrics, every stored permutation)"
        )
        if o["found"] == 0:
            L.append(
                f"[WARN] instance files not found ({o['inst']} instances); set DATA_ROOT_OVERRIDE to the folder containing 250/500/1000. Skipped."
            )
        else:
            L.append(
                f"[{'PASS' if o['md5_ok'] == o['md5_checked'] else 'FAIL'}] input files: {o['found']}/{o['inst']} found, checksums unchanged {o['md5_ok']}/{o['md5_checked']}"
            )
            L.append(
                f"[{'PASS' if bad == 0 else 'FAIL'}] {o['perms']} stored permutations re-decoded: invalid {o['bad_perm']}, infeasible {o['infeasible']}, "
                f"native-value mismatches {o['nat']}, funded-count mismatches {o['nfund']}, objective mismatches {o['obj']} (max |diff| {o['max_obj']:.1e}); "
                f"{o['bl']} greedy baselines recomputed: {o['bl_bad']} differ  [{o['secs']:.0f}s]"
            )
            for e in o["ex"][:3]:
                L.append("      " + e)
    saved = compare_saved_tables(data)
    L.append("")
    for m, ok, msg in saved:
        L.append(
            f"[{'INFO' if ok is None else ('PASS' if ok else 'FAIL')}] ({m}) saved claim table vs recomputation: {msg}"
        )
        ok_all = ok_all and (ok is not False)
    nfail = sum(1 for l in L if l.startswith("[FAIL]"))
    L.append("")
    L.append(
        f"OVERALL: {'all checks passed' if nfail == 0 else str(nfail) + ' check(s) FAILED -> do not use these results'}"
        f" | evidence {'COMPLETE' if state == 'COMPLETE' else 'INCOMPLETE'}"
    )
    txt_rec = "\n".join(L)
    print(txt_rec)
    print("\n" + "-" * 78)
    txt_dig = build_digest(write=False)
    dfp = hashlib.sha256(txt_dig.encode()).hexdigest()[:12]
    steps = ["", "-" * 78, f"DIGEST FINGERPRINT: {dfp} | RESULT FINGERPRINT: {fp}", "NEXT STEPS:"]
    if state != "COMPLETE":
        steps.append(
            "  1. The run is incomplete. Start the run again without changing any setting: finished instances are"
        )
        steps.append(
            "     reused from the checkpoints and only the missing ones are computed; this verification runs again at the end."
        )
    elif not ok_all:
        steps.append("  1. Some verification FAILED: do not use these results.")
    else:
        steps.append("  1. The evidence for this profile is complete and verified.")
        steps.append("  2. Other profiles write to their own folder and never overwrite this one.")
    out = "\n".join(steps)
    print(out)
    with open(os.path.join(BASE, f"RECOVERY_REPORT_{PROFILE}.txt"), "w", encoding="utf-8") as f:
        f.write(txt_rec + "\n\n" + txt_dig + "\n" + out)
    return dict(state=state, fingerprint=fp, ok=ok_all, data=data)
