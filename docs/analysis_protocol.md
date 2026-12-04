# Analysis protocol

Written into the code before the confirmatory run. The run copies this file to the results folder as `PRESPECIFICATION.txt`.

## Unit of analysis and tests

The unit is the problem instance: instance-level means over repeated optimiser runs. Runs are repetitions, not independent samples.
Effects are relative differences in %, signed so that a positive value supports the stated hypothesis.

Each claim is tested with a two-sided Wilcoxon signed-rank test on the instance-level effects, together with a 95% bootstrap CI of the
mean effect and the number of instances with a positive sign. Holm correction is applied within two tiers (see `claim_list` in
`ppssp/reporting.py`):

- **primary** (7 claims): primary optimiser vs the strongest greedy rule on the scalar objective and on benchmark value; MILP vs the
  best metaheuristic; local CRITIC on the K-means partition vs a random partition on criteria quality; real vs shuffled criteria on
  closeness per funded project; rank stability vs global CRITIC; `cc_x_value` vs `sum_cc` on benchmark value.
- **secondary**: all other comparisons.

The primary optimiser is the one with the best tuned objective on the pilot instances (majority vote over scales), so it is chosen
out of sample. Holm over 7 primary claims needs at least 9 instances to be able to reach significance; the code says when a tier is
underpowered.

Verdicts, fixed in advance:

| verdict | rule |
|---|---|
| SUPPORTED | Holm p < 0.05 and mean > 0 |
| CONTRADICTED | Holm p < 0.05 and mean < 0 |
| EQUIVALENT | 95% CI inside +-1% |
| UNDERPOWERED | too few instances for Holm significance |
| INCONCLUSIVE | none of the above |

No claim is removed or redefined after seeing outcomes. The full claim table is reported whatever it says.

## Metrics

Schedules are judged on metrics that no scoring variant optimises directly: benchmark (native) value including synergy bonuses, the
equal-weight 7-criteria utility per funded project, risk per funded project, and the number of funded projects. The scalar objective
each method optimises is reported but not used to compare scoring variants.

## Objective definition

Two objective modes are run in full and reported side by side. `cc_x_value` (closeness * value / mean value) is the primary mode: it
is on the same scale as the synergy bonus, and the dispersion diagnostic (computed before any optimisation) shows that sum of
closeness has low dispersion and behaves like a project count.

This choice was made after an exploratory run on the instances in `EXPLORATORY_LABELS`, so the confirmatory evidence is the claim
table restricted to new instances (`C02`). Both modes are reported.

## Design choices fixed before the confirmatory run

Pilot-instance tuning with 7 configurations per algorithm, equal budget for all optimisers, the same starting permutation for all
optimisers, five weighting variants plus a random-partition control, the rank-reversal scenarios in `rank_reversal_suite`, and
instances of one generator family (same N and T, chosen by `ALLOW_MIXED_PARAMS`). Synergy density (none / low / high) varies inside
the family and is reported as a stratum.

## Post-hoc additions

Added after the exploratory standard run. All of them are secondary and outside the primary Holm family.

1. In the standard run (22 instances, both objective modes) the K-means partition was statistically equivalent to a random partition,
   local CRITIC weights were less rank-stable than global CRITIC weights, fuzzy TOPSIS ranked almost exactly like a weighted sum, and
   a time-capped MILP beat every metaheuristic. The hypotheses in the claim list were kept unchanged (they are stated neutrally and a
   contradicted claim is a legitimate result).
2. Added: (a) `CC_ShrinkLocal`, local CRITIC weights shrunk towards the global weights with lambda = n_c / (n_c + kappa), kappa fixed
   a priori and not tuned; (b) the weight-perturbation study; (c) the criteria-realism study (min-max/log scale, 5-point Likert
   scale, Gaussian assessment noise); (d) the MILP anytime profile on several instances and a time-matched MILP claim; (e) wider
   tuning grids with 7 configurations per algorithm; (f) NSGA-III as a many-objective baseline (descriptive only: front sizes,
   dominance in the same objective space, best scalar utility reachable by a-posteriori selection, Monte Carlo hypervolume).
3. With `INSTANCE_POLICY = "confirmatory"` the test set consists of instances that were never analysed and never used as pilots.
   Table `C02` (new instances only) is the confirmatory table. Exploratory instances used to fill the test set are labelled in every
   table.
4. The primary claims, their tiers, the verdict rules and the primary-optimiser rule are unchanged.
5. Found during the full run: five of the 30 test instances had already been used in the standard run (the pilots of N=250 and N=500
   and, at N=1000, two standard-run test instances and the pilot). The full run tuned on its own, different pilots, so no tuned
   parameter leaks. These five are labelled `exploratory` in every table and `C02` uses the remaining 25. Instance lists are frozen
   per profile (`instances_used.csv`) so restarts and both objective modes use identical instances.
