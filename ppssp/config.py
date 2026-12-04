# settings for the PPSSP experiments. DATA_ROOT, PROFILE, VERBOSE and N_JOBS can also be set with PPSSP_* environment variables.

import numpy as np
import os
import time
import warnings
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")


for category in (RuntimeWarning, FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=category)


CODE_VERSION = "3.1.0-full-confirmatory"


# one line per instance unless this is on
VERBOSE = os.environ.get("PPSSP_VERBOSE", "0") == "1"


# smoke: quick environment check. standard: a few hours. full: the study itself, a day or more (resumable)
PROFILE = os.environ.get("PPSSP_PROFILE", "full")


RUN_SCALES = [250, 500, 1000]


OUTPUT_FOLDER_NAME = "results"


# folder with the 250 / 500 / 1000 subfolders of the Harrison et al. instances
DATA_ROOT = os.environ.get("PPSSP_DATA_ROOT", os.path.join("data", "project_instances"))


# first instance used for each scale
REFERENCE_INSTANCES = {
    250: "PI_98_250_15_1.0_1.0_0.01.json",
    500: "PI_952_500_15_1.0_1.0_0.0.json",
    1000: "PI_2212_1000_20_0.25_0.75_0.0.json",
}


# False: same generator signature only, "same_T": same N and T, True: anything in the folder
ALLOW_MIXED_PARAMS = "same_T"


# {scale: [paths]} skips the instance discovery
INSTANCE_PATH_OVERRIDES = {}


# "confirmatory": only instances that were not used in earlier runs. "any": reference instance and its neighbours first
INSTANCE_POLICY = "confirmatory"


# starting permutation shared by all optimisers: best of the six greedy rules, or plain sort by closeness ("greedy_cc")
INIT_FROM = "best_greedy"


# scalar objective the optimisers maximise: sum_cc, cc_x_value (closeness * value) or cc_rescaled.
# every mode gets a full pass, the first one is the primary mode
OBJECTIVE_MODES = ["cc_x_value", "sum_cc"]


# parallel repetitions. "auto" is cpu_count - 2 (max 16), use 1 for clean timings
N_JOBS = os.environ.get("PPSSP_N_JOBS", "auto")


RUN_TUNING = True


# "pilot": tune once per scale on a separate instance. "per_instance": tune on each test instance (in-sample)
TUNING_MODE = "pilot"


RUN_LP_BOUND = True


RUN_MILP = True


# no MILP above this N, the LP bound still runs
MILP_MAX_SCALE = 1000


RUN_NSGA2 = True


RUN_NSGA3 = True


NSGA2_WARM_START = True


SELF_TESTS = True


BUDGET_MULTIPLIERS = [0.75, 1.0, 1.25]


RANK_REMOVAL_RATES = [0.01, 0.05, 0.10, 0.20, 0.30]


K_SENS_RANGE = [2, 3, 4, 5, 6]


EPS_GRID = [0.0, 0.05, 0.10, 0.20]


CRIT_CORR_WARN = 0.90


MIN_CLUSTER_FOR_LOCAL = 10


# evaluations used to calibrate the SA temperature, taken out of its budget
SA_CAL_EVALS = 100


# shrinkage of local CRITIC weights: lambda = n / (n + kappa). fixed, not tuned
SHRINK_KAPPA = 50.0


# Dirichlet concentration for the weight perturbation study
WEIGHT_PERTURB_CONC = 100.0


# budgets per scale for each profile
PROFILES = {
    "smoke": {
        s: dict(
            n_instances=1,
            num_runs=2,
            max_evals=300,
            tune_runs=1,
            tune_frac=0.4,
            shuffle_trials=2,
            rank_trials=2,
            ablation_runs=2,
            budget_runs=2,
            nsga2_pop=16,
            nsga2_instances=1,
            milp_time=20,
            lp_time=60,
            perm_checks=20,
            stab_seeds=5,
            milp_sweep=[5],
        )
        for s in (250, 500, 1000)
    },
    "standard": {
        250: dict(
            n_instances=8,
            num_runs=6,
            max_evals=6000,
            tune_runs=2,
            tune_frac=0.15,
            shuffle_trials=4,
            rank_trials=5,
            ablation_runs=5,
            budget_runs=4,
            nsga2_pop=100,
            nsga2_instances=3,
            milp_time=120,
            lp_time=120,
            perm_checks=100,
            stab_seeds=10,
            milp_sweep=[10, 30, 60],
        ),
        500: dict(
            n_instances=8,
            num_runs=5,
            max_evals=10000,
            tune_runs=2,
            tune_frac=0.15,
            shuffle_trials=4,
            rank_trials=5,
            ablation_runs=4,
            budget_runs=3,
            nsga2_pop=100,
            nsga2_instances=3,
            milp_time=180,
            lp_time=180,
            perm_checks=100,
            stab_seeds=10,
            milp_sweep=[10, 30, 60],
        ),
        1000: dict(
            n_instances=8,
            num_runs=4,
            max_evals=15000,
            tune_runs=2,
            tune_frac=0.15,
            shuffle_trials=3,
            rank_trials=4,
            ablation_runs=3,
            budget_runs=3,
            nsga2_pop=100,
            nsga2_instances=3,
            milp_time=600,
            lp_time=300,
            perm_checks=50,
            stab_seeds=10,
            milp_sweep=[10, 30, 60, 180],
        ),
    },
    "full": {
        250: dict(
            n_instances=10,
            num_runs=20,
            max_evals=15000,
            tune_runs=3,
            tune_frac=0.20,
            shuffle_trials=10,
            rank_trials=10,
            ablation_runs=8,
            budget_runs=6,
            nsga2_pop=300,
            nsga2_instances=4,
            milp_time=120,
            lp_time=120,
            perm_checks=200,
            stab_seeds=20,
            milp_sweep=[10, 30, 60, 120],
        ),
        500: dict(
            n_instances=10,
            num_runs=15,
            max_evals=25000,
            tune_runs=3,
            tune_frac=0.20,
            shuffle_trials=8,
            rank_trials=10,
            ablation_runs=6,
            budget_runs=5,
            nsga2_pop=200,
            nsga2_instances=4,
            milp_time=180,
            lp_time=180,
            perm_checks=200,
            stab_seeds=20,
            milp_sweep=[10, 30, 60, 180],
        ),
        1000: dict(
            n_instances=10,
            num_runs=10,
            max_evals=40000,
            tune_runs=2,
            tune_frac=0.15,
            shuffle_trials=5,
            rank_trials=8,
            ablation_runs=4,
            budget_runs=4,
            nsga2_pop=150,
            nsga2_instances=3,
            milp_time=600,
            lp_time=300,
            perm_checks=100,
            stab_seeds=20,
            milp_sweep=[10, 30, 60, 180, 600],
        ),
    },
}


for prof, extra in (
    ("smoke", dict(sweep_instances=1, weight_draws=4, noise_draws=1)),
    ("standard", dict(sweep_instances=2, weight_draws=20, noise_draws=3)),
    ("full", dict(sweep_instances=3, weight_draws=40, noise_draws=5)),
):
    for s in PROFILES[prof]:
        PROFILES[prof][s].update(extra)


assert PROFILE in PROFILES, "PROFILE must be 'smoke', 'standard' or 'full'"


SCALE_CONFIG = PROFILES[PROFILE]


# family-wise level for the Holm correction
CLAIM_ALPHA = 0.05


# a 95% CI inside +-1% is called equivalent
EQUIV_MARGIN_PCT = 1.0


# instances already analysed in the earlier standard run. reported separately from the new ones
EXPLORATORY_LABELS = {
    "N1000_PI_2161_1000_20_0.25_0.75_0.0",
    "N1000_PI_2164_1000_20_0.25_0.75_0.0",
    "N1000_PI_2167_1000_20_0.25_0.75_0.0",
    "N1000_PI_2170_1000_20_0.25_0.75_0.0",
    "N1000_PI_2173_1000_20_0.25_0.75_0.0",
    "N1000_PI_2212_1000_20_0.25_0.75_0.0",
    "N250_PI_11_250_15_1.0_1.0_0.01",
    "N250_PI_14_250_15_1.0_1.0_0.01",
    "N250_PI_17_250_15_1.0_1.0_0.01",
    "N250_PI_20_250_15_1.0_1.0_0.01",
    "N250_PI_2_250_15_1.0_1.0_0.01",
    "N250_PI_5_250_15_1.0_1.0_0.01",
    "N250_PI_8_250_15_1.0_1.0_0.01",
    "N250_PI_98_250_15_1.0_1.0_0.01",
    "N500_PI_865_500_15_1.0_1.0_0.0",
    "N500_PI_868_500_15_1.0_1.0_0.0",
    "N500_PI_871_500_15_1.0_1.0_0.0",
    "N500_PI_874_500_15_1.0_1.0_0.0",
    "N500_PI_877_500_15_1.0_1.0_0.0",
    "N500_PI_880_500_15_1.0_1.0_0.0",
    "N500_PI_883_500_15_1.0_1.0_0.0",
    "N500_PI_952_500_15_1.0_1.0_0.0",
} | {
    "N250_PI_23_250_15_1.0_1.0_0.01",
    "N500_PI_886_500_15_1.0_1.0_0.0",
    "N1000_PI_2176_1000_20_0.25_0.75_0.0",
    "N1000_PI_2179_1000_20_0.25_0.75_0.0",
    "N1000_PI_2182_1000_20_0.25_0.75_0.0",
}


CRITERIA = [
    "total_value",
    "strategic_alignment",
    "technological_access",
    "scheduling_congruence",
    "skilled_labor_access",
    "execution_risk",
    "technical_failure_risk",
]


# +1 benefit, -1 cost
DIRECTIONS = np.array([1, 1, 1, 1, 1, -1, -1])


SOFT_CRITERIA = CRITERIA[1:]


# name -> (weights, anchors, aggregation). CC_Fuzzy_10 is the proposed method, the others are ablations and controls
SCORE_VARIANTS = {
    "CC_Fuzzy_10": ("critic_local", "global", "l1"),
    "CC_GlobalW": ("critic_global", "global", "l1"),
    "CC_Equal": ("equal", "global", "l1"),
    "CC_Entropy": ("entropy_global", "global", "l1"),
    "CC_LocalAnchor": ("critic_local", "local", "l1"),
    "CC_RandPartition": ("critic_randpart", "global", "l1"),
    "CC_Euclid": ("critic_local", "global", "l2"),
    "CC_ShrinkLocal": ("critic_shrink", "global", "l1"),
}


PRIMARY = "CC_Fuzzy_10"


# tuning grids, seven configurations per algorithm
GRASP_GRID = [
    dict(rcl_size=3, max_local_search=50),
    dict(rcl_size=2, max_local_search=100),
    dict(rcl_size=5, max_local_search=200),
    dict(rcl_size=8, max_local_search=400),
    dict(rcl_size=5, max_local_search=800),
    dict(rcl_size=1, max_local_search=200),
    dict(rcl_size=12, max_local_search=400),
]


GA_GRID = [
    dict(pop_size=50, mutation_p=0.05),
    dict(pop_size=30, mutation_p=0.10),
    dict(pop_size=100, mutation_p=0.20),
    dict(pop_size=200, mutation_p=0.20),
    dict(pop_size=100, mutation_p=0.40),
    dict(pop_size=20, mutation_p=0.20),
    dict(pop_size=300, mutation_p=0.30),
]


SA_GRID = [
    dict(p0=0.8, pf=1e-3),
    dict(p0=0.5, pf=1e-3),
    dict(p0=0.2, pf=1e-3),
    dict(p0=0.05, pf=1e-3),
    dict(p0=0.01, pf=1e-4),
    dict(p0=0.003, pf=1e-4),
    dict(p0=0.001, pf=1e-5),
]


ALGO_GRIDS = {"GRASP": GRASP_GRID, "GA": GA_GRID, "SA": SA_GRID}


ALGOS = ["GRASP", "GA", "SA"]


ALWAYS_PRINT = ("WARNING", "NOTE", "FAILED", "failed", "Error", "error")


# indented messages are only shown with VERBOSE, warnings always are
def log(msg):

    if not VERBOSE and msg.startswith("  ") and not any(k in msg for k in ALWAYS_PRINT):
        return
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


RUN_PREFLIGHT = True


STOP_ON_PREFLIGHT_FAIL = True


run_state = SimpleNamespace(objective_mode=OBJECTIVE_MODES[0], force_serial=False, code_version=CODE_VERSION)
