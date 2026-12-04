# PPSSP: capability portfolio selection and scheduling

Code for the project portfolio selection and scheduling study: clustered CRITIC weights, globally anchored fuzzy TOPSIS, and
metaheuristic search (GRASP, GA, SA) over priority permutations with a serial schedule-generation decoder. The study compares these with greedy
rules, an LP bound / time-limited MILP and NSGA-II/III on the Harrison et al. benchmark instances.

## Layout

```
ppssp/
  config.py       settings, run profiles, scoring variants, tuning grids
  scoring.py      CRITIC / entropy weights, fuzzy TOPSIS
  data.py         instance discovery and loading, criteria, schedule decoder, feasibility check
  search.py       GRASP / GA / SA, NSGA-II, NSGA-III, tuning, parallel runner
  stats.py        small statistics helpers
  experiments.py  greedy baselines, MILP bound, ablations, rank reversal, other studies
  plots.py        figures
  checks.py       self-tests and preflight
  pipeline.py     everything computed for one instance
  reporting.py    tables, claim tests, text summaries
  run.py          driver (checkpoint per instance)
  verify.py       re-checks a finished run
  paper/          figures and LaTeX / CSV tables from a finished run (common, figures, tables, export)
docs/analysis_protocol.md
notebooks/run_study.ipynb
```

## Running

1. Download the benchmark instances and put them in `data/project_instances/{250,500,1000}/` (or set `PPSSP_DATA_ROOT`).
2. `pip install -r requirements.txt`
3. Open `notebooks/run_study.ipynb`, or from a shell:

```
PPSSP_PROFILE=smoke python -c "from ppssp.run import run_everything; run_everything()"
```

Profiles: `smoke` (minutes, only checks the environment), `standard` (a few hours), `full` (the complete study, a day or more).
Every instance is checkpointed; starting the run again resumes where it stopped. Output goes to `results/<profile>[_<mode>]/`
(`figures/`, `tables/`, `checkpoints/`, plus `HEADLINES.txt`, `CLAIMS_VERDICT.txt`, `STORY_EVIDENCE.txt`).

Figures and tables: `from ppssp.paper.export import make_paper_outputs; make_paper_outputs()` reads `results/` and writes
`paper_output/` (11 main figures as pdf + png, LaTeX tables, CSVs, a verification summary).

Other environment variables: `PPSSP_VERBOSE=1`, `PPSSP_N_JOBS=1` (serial, clean timings).

The analysis protocol (claims, tiers, what was decided before and after the exploratory run) is in `docs/analysis_protocol.md`.
