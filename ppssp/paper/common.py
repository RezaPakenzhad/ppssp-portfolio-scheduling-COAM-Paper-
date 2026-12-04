import glob
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import pickle
from matplotlib.lines import Line2D

from ..config import OUTPUT_FOLDER_NAME

RESULTS_DIR_OVERRIDE = None


PROFILE_OVERRIDE = None


PRIMARY_MODE = "cc_x_value"


SECOND_MODE = "sum_cc"


REPRESENTATIVE_SCALE = 1000


PAPER_OUTPUT_FOLDER = "paper_output"


FIG_DPI = 300


SHOW_INLINE = False


C = dict(
    blue="#0072B2",
    orange="#E69F00",
    green="#009E73",
    red="#D55E00",
    purple="#CC79A7",
    sky="#56B4E9",
    yellow="#F0E442",
    black="#222222",
    grey="#8C8C8C",
    navy="#1F3B73",
)


ALGO_COL = {"GRASP": C["green"], "GA": C["blue"], "SA": C["red"]}


SCALE_COL = {250: C["sky"], 500: C["blue"], 1000: C["navy"]}


MODE_COL = {PRIMARY_MODE: C["blue"], SECOND_MODE: C["orange"]}


MODE_NAME = {
    PRIMARY_MODE: "Value-aware objective (CC x value)",
    SECOND_MODE: "Sum-of-scores objective (sum of CC)",
}


SCORER_NAME = {
    "proposed": "Proposed (local CRITIC, K-means)",
    "global_critic": "Global CRITIC",
    "equal_weights": "Equal weights",
    "shrink_local": "Shrinkage CRITIC",
    "euclid_l2": "Euclidean TOPSIS",
    "local_anchor": "Local anchors",
}


SCORER_COL = {
    "proposed": C["red"],
    "global_critic": C["blue"],
    "equal_weights": C["green"],
    "shrink_local": C["purple"],
    "euclid_l2": C["orange"],
    "local_anchor": C["sky"],
}


SCORER_MARK = {
    "proposed": "o",
    "global_critic": "s",
    "equal_weights": "^",
    "shrink_local": "D",
    "euclid_l2": "v",
    "local_anchor": "P",
}


VARIANT_NAME = {
    "CC_GlobalW": "Global CRITIC",
    "CC_Equal": "Equal weights",
    "CC_Entropy": "Entropy weights",
    "CC_LocalAnchor": "Local anchors",
    "CC_RandPartition": "Random partition (null)",
    "CC_Euclid": "Euclidean TOPSIS",
    "CC_ShrinkLocal": "Shrinkage CRITIC",
}


PRIMARY_VARIANT = "CC_Fuzzy_10"


SCALES = [250, 500, 1000]


EXPECTED_FIGURES = [
    "Fig02_exact_vs_heuristic_scheduling",
    "Fig03_metaheuristic_gains_over_greedy",
    "Fig04_clustering_and_weighting_comparison",
    "Fig05_rank_stability_after_refit",
    "Fig06_objective_definition_tradeoff",
    "Fig07_where_does_the_gain_come_from",
    "Fig08_many_objective_baselines",
    "Fig09_robustness_weights_and_criteria",
    "Fig10_prespecified_claims_overview",
    "Fig11_budget_tightness",
    "Fig12_cluster_structure_and_stability",
]


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": FIG_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


set_style()


LOG_LINES = []


def log_line(msg):
    print(msg)
    LOG_LINES.append(str(msg))


def bootstrap_ci(x, B=5000, seed=0):

    x = np.asarray([v for v in np.asarray(x, float).ravel() if np.isfinite(v)], float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    if len(x) == 1:
        return (float(x[0]), float(x[0]), float(x[0]))
    m = np.random.RandomState(seed).choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return (float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def pct_change(a, b):
    return 100.0 * (a - b) / abs(b) if (b is not None and np.isfinite(b) and b != 0) else np.nan


def fmt(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    x = round(float(x), d) + 0.0
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def fmt_ci(m, lo, hi, d=2, unit="%"):
    if not np.isfinite(m):
        return "n/a"
    m, lo, hi = (round(float(v), d) + 0.0 for v in (m, lo, hi))
    return f"{m:+.{d}f}{unit} [{lo:+.{d}f}, {hi:+.{d}f}]"


def label_panel(ax, s, dx=-0.16, dy=1.02):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def legend_under(fig, handles, ncol, y=-0.02):
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol,
        bbox_to_anchor=(0.5, y),
        columnspacing=1.4,
        handletextpad=0.5,
    )


def mean_metric(ms, key, per_project=False):
    ms = [ms] if isinstance(ms, dict) else ms
    if per_project:
        return float(np.mean([m[key] / max(m["n_funded"], 1) for m in ms]))
    return float(np.mean([m[key] for m in ms]))


def instance_legend():
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=C["grey"],
            markeredgecolor="white",
            markersize=6,
            label="Confirmatory instance",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor=C["grey"],
            markersize=6,
            label="Instance analyzed in an earlier run",
        ),
    ]


def box_with_points(
    ax, data, positions, color, newflags=None, width=0.55, jitter=0.10, seed=0, ms=14, marker="o"
):
    rng = np.random.RandomState(seed)
    cols = color if isinstance(color, (list, tuple)) else [color] * len(data)
    flgs = newflags if newflags is not None else [None] * len(data)
    for vals, pos, col, flags in zip(data, positions, cols, flgs):
        vals = np.asarray(vals, float)
        ok = np.isfinite(vals)
        if ok.sum() == 0:
            continue
        v = vals[ok]
        bp = ax.boxplot(
            [v],
            positions=[pos],
            widths=width,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            medianprops=dict(color=C["black"], lw=1.1),
            whiskerprops=dict(color=C["grey"], lw=0.8),
            capprops=dict(color=C["grey"], lw=0.8),
            boxprops=dict(edgecolor=C["grey"], lw=0.8),
        )
        bp["boxes"][0].set_facecolor(col)
        bp["boxes"][0].set_alpha(0.28)
        x = pos + rng.uniform(-jitter, jitter, size=len(v))
        fl = np.ones(len(v), bool) if flags is None else np.asarray(flags, bool)[ok]
        ax.scatter(x[fl], v[fl], s=ms, color=col, edgecolor="white", linewidth=0.4, zorder=3, marker=marker)
        if (~fl).any():
            ax.scatter(
                x[~fl], v[~fl], s=ms, facecolor="white", edgecolor=col, linewidth=0.9, zorder=3, marker=marker
            )


def save_figure(fig, folder, name, show=False):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(folder, f"{name}.{ext}")
        fig.savefig(p, dpi=FIG_DPI, bbox_inches="tight")
        paths.append(p)
    if show and SHOW_INLINE:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return paths


def find_results_dir():
    cands = [RESULTS_DIR_OVERRIDE] if RESULTS_DIR_OVERRIDE else []
    d = os.getcwd()
    for _ in range(6):
        cands.append(os.path.join(d, OUTPUT_FOLDER_NAME))
        d = os.path.dirname(d)
    for c in cands:
        if c and os.path.isdir(c) and glob.glob(os.path.join(c, "*", "checkpoints")):
            return os.path.abspath(c)
    raise SystemExit("results folder not found, set RESULTS_DIR_OVERRIDE in ppssp/paper/common.py")


def pick_profile(base):
    if PROFILE_OVERRIDE:
        return PROFILE_OVERRIDE
    profs = {}
    for d in glob.glob(os.path.join(base, "*")):
        nm = os.path.basename(d)
        if not os.path.isdir(os.path.join(d, "checkpoints")):
            continue
        p = nm[: -len("_" + PRIMARY_MODE)] if nm.endswith("_" + PRIMARY_MODE) else nm
        profs[p] = max(profs.get(p, 0), os.path.getmtime(d))
    if not profs:
        raise SystemExit("No result folders with checkpoints found.")
    return "full" if "full" in profs else max(profs, key=profs.get)


def mode_folder(base, profile, mode):
    return os.path.join(base, profile + ("" if mode == SECOND_MODE else "_" + mode))


def load_mode_results(mdir):
    T = {}
    for f in sorted(glob.glob(os.path.join(mdir, "tables", "*.csv"))):
        nm = os.path.basename(f)[:-4]
        if not nm.startswith("schedule_"):
            try:
                T[nm] = pd.read_csv(f)
            except Exception:
                pass
    R = []
    for f in sorted(glob.glob(os.path.join(mdir, "checkpoints", "*.pkl"))):
        if os.path.basename(f).startswith("PILOT_"):
            continue
        try:
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            R.append(d["result"] if isinstance(d, dict) and "result" in d else d)
        except Exception as e:
            log_line(f"  (could not read {os.path.basename(f)}: {e})")

    t1 = T.get("T01_instances")
    if t1 is not None and "instance" in t1.columns:
        order = {lab: idx for idx, lab in enumerate(t1["instance"].tolist())}
        R.sort(key=lambda r: order.get(r["label"], 10**9))
    cfg = {}
    try:
        with open(os.path.join(mdir, "run_config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        pass
    inst_used = None
    try:
        inst_used = pd.read_csv(os.path.join(mdir, "instances_used.csv"))
    except Exception:
        pass
    return dict(dir=mdir, T=T, R=R, cfg=cfg, used=inst_used)


def new_instance_map(Dm):
    t1 = Dm["T"].get("T01_instances")
    if t1 is not None and "instance_set" in t1:
        return {r.instance: (str(r.instance_set) == "new") for r in t1.itertuples()}
    return {r["label"]: True for r in Dm["R"]}


def new_instance_flags(df, newmap):
    return np.array([bool(newmap.get(i, True)) for i in df["instance"]])


def get_table(D, m, name):
    return D[m]["T"].get(name)
