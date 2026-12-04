import glob
import numpy as np
import os
import pandas as pd
import shutil
import sys
import traceback
from .common import (
    EXPECTED_FIGURES,
    LOG_LINES,
    PAPER_OUTPUT_FOLDER,
    PRIMARY_MODE,
    REPRESENTATIVE_SCALE,
    SECOND_MODE,
    find_results_dir,
    get_table,
    load_mode_results,
    log_line,
    mode_folder,
    new_instance_map,
    pick_profile,
)
from .figures import (
    copy_instance_png,
    fig_budget_tightness,
    fig_claims,
    fig_clustering,
    fig_exact_vs_heuristic,
    fig_gains,
    fig_many_objective,
    fig_objective_definition,
    fig_rank_stability,
    fig_robustness,
    fig_signal_decomposition,
    fig_supp_leakage_loo,
    fig_supp_rank_instance,
    fig_supp_runtime,
    fig_weighting_forest,
)
from .tables import TABLE_SPECS, df_to_tex, write_latex_tables, write_verification_summary


def pick_instance(D):
    t = get_table(D, PRIMARY_MODE, "T07_bounds")
    if t is not None:
        sub = t[t.scale == REPRESENTATIVE_SCALE]
        nm = new_instance_map(D[PRIMARY_MODE])
        mask = np.array([bool(nm.get(i, True)) for i in sub.instance], dtype=bool)
        sub_new = sub[mask]
        sub = sub_new if len(sub_new) else sub
        sub = sub[sub.milp_vs_heuristic_pct.notna()]
        if len(sub):
            med = sub.milp_vs_heuristic_pct.median()
            return sub.iloc[int((sub.milp_vs_heuristic_pct - med).abs().values.argmin())].instance
    for r in D[PRIMARY_MODE]["R"]:
        if r["scale"] == REPRESENTATIVE_SCALE:
            return r["label"]
    return None


def make_paper_outputs():
    """figures, LaTeX / CSV tables and a verification summary, written to ./paper_output/"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    base = find_results_dir()
    profile = pick_profile(base)
    out = os.path.join(os.getcwd(), PAPER_OUTPUT_FOLDER)
    for sub in (
        "figures_main",
        "figures_supplementary",
        "tables_latex",
        "tables_latex_extra",
        "tables_csv",
        "all_raw_tables",
    ):
        shutil.rmtree(os.path.join(out, sub), ignore_errors=True)
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    log_line(f"results folder: {base} | profile: {profile}")
    log_line(f"writing to: {out}")

    D = {}
    for m in (PRIMARY_MODE, SECOND_MODE):
        md = mode_folder(base, profile, m)
        D[m] = load_mode_results(md) if os.path.isdir(md) else dict(dir=md, T={}, R=[], cfg={}, used=None)
        log_line(f"  {m}: {len(D[m]['R'])} instances, {len(D[m]['T'])} tables ({md})")
    if not D[PRIMARY_MODE]["R"] and not D[PRIMARY_MODE]["T"]:
        raise SystemExit("no results found for the primary mode")

    rep = pick_instance(D)
    log_line(f"representative instance (N={REPRESENTATIVE_SCALE}): {rep}")

    figs = []
    plan = [
        fig_exact_vs_heuristic,
        fig_gains,
        fig_weighting_forest,
        fig_rank_stability,
        fig_objective_definition,
        fig_signal_decomposition,
        fig_many_objective,
        fig_robustness,
        fig_claims,
        fig_budget_tightness,
        fig_clustering,
        fig_supp_leakage_loo,
        fig_supp_runtime,
    ]
    for fn in plan:
        try:
            for key, paths, cap in fn(D, out):
                figs.append((key, paths, cap))
                log_line(f"  figure: {key}")
        except Exception:
            log_line(f"  figure failed: {fn.__name__}\n{traceback.format_exc()}")
    if rep:
        for fn in (fig_supp_rank_instance, copy_instance_png):
            try:
                for key, paths, cap in fn(D, out, rep):
                    figs.append((key, paths, cap))
                    log_line(f"  figure: {key}")
            except Exception:
                log_line(f"  figure failed: {fn.__name__}\n{traceback.format_exc()}")

    for key, builder, cap, lab, wide in TABLE_SPECS:
        try:
            df = builder(D)
            if df is None or df.empty:
                continue
            df.to_csv(os.path.join(out, "tables_csv", f"{key}.csv"), index=False)
            with open(os.path.join(out, "tables_latex_extra", f"{key}.tex"), "w", encoding="utf-8") as f:
                f.write(df_to_tex(df, cap, lab, wide=wide))
            log_line(f"  table: {key} ({len(df)} rows)")
        except Exception:
            log_line(f"  table failed: {key}\n{traceback.format_exc()}")

    try:
        latex_tables = write_latex_tables(D, out)
    except Exception:
        latex_tables = []
        log_line(f"  latex tables failed\n{traceback.format_exc()}")

    missing = [
        n for n in EXPECTED_FIGURES if not os.path.exists(os.path.join(out, "figures_main", n + ".pdf"))
    ]
    log_line("main figures: " + ("all produced" if not missing else "missing " + ", ".join(missing)))

    # raw tables of both modes, plus one workbook with everything
    sheets = {}
    for m in (PRIMARY_MODE, SECOND_MODE):
        tag = "ccxv" if m == PRIMARY_MODE else "sumcc"
        for name, df in D[m]["T"].items():
            df.to_csv(os.path.join(out, "all_raw_tables", f"{tag}__{name}.csv"), index=False)
            sheets[f"{tag}_{name}"[:31]] = df
        for fname in (
            "CLAIMS_VERDICT.txt",
            "STORY_EVIDENCE.txt",
            "HEADLINES.txt",
            "run_config.json",
            "instances_used.csv",
        ):
            f = os.path.join(D[m]["dir"], fname)
            if os.path.exists(f):
                shutil.copy(f, os.path.join(out, "all_raw_tables", f"{tag}__{fname}"))
    cross = os.path.join(base, f"{profile}_cross_mode")
    if os.path.isdir(cross):
        for f in glob.glob(os.path.join(cross, "*")):
            if os.path.isfile(f):
                shutil.copy(f, os.path.join(out, "all_raw_tables", "cross_mode__" + os.path.basename(f)))
                if f.endswith(".csv"):
                    try:
                        sheets[("x_" + os.path.basename(f)[:-4])[:31]] = pd.read_csv(f)
                    except Exception:
                        pass
    try:
        with pd.ExcelWriter(os.path.join(out, "all_raw_tables", "ALL_TABLES.xlsx")) as xw:
            for sheet, df in sheets.items():
                df.to_excel(xw, sheet_name=sheet, index=False)
    except Exception as e:
        log_line(f"  (excel file skipped: {e})")

    index = ["figures and tables", "=" * 60, "", "main figures (figures_main/, pdf + png)"]
    index += [f"  {key}" for key, _, _ in figs if key.startswith("Fig")]
    index += ["", "latex tables (tables_latex/, and all in ALL_MANUSCRIPT_TABLES_INTEGRATED.tex)"]
    index += [f"  {name}.tex" for name in latex_tables]
    index += ["", "log", "-" * 60] + LOG_LINES
    with open(os.path.join(out, "FIGURE_AND_TABLE_INDEX.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(index))

    try:
        write_verification_summary(D, base, profile, out)
    except Exception:
        print(f"  verification summary failed\n{traceback.format_exc()}")

    n_main = sum(1 for key, _, _ in figs if key.startswith("Fig"))
    print(f"\ndone: {n_main} main figures, {len(latex_tables)} latex tables in {out}")
    return out
