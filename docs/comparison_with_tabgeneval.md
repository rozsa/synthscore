# TabGenEval comparison

We ran [TabGenEval](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/index.html)
at commit
[`2c66c1f7`](https://github.com/granica-ai/tabgen-eval/tree/2c66c1f7f2b238bf8a8994f69f83340311b28760)
(package metadata `0.1.1`, `__version__` `0.1.0`) on simulated tables with
tail shifts, smeared atoms, flipped XOR parity, missing data, and training
copies. The main experiment uses one fixture family and seed 1309, so the
results describe these inputs.

The script uses the public `evaluate` and `diagnose` APIs and saves the
actual reports. [Comparison script](../benchmarks/compare_tabgeneval.py)

```sh
python -m pip install -e .
python -m pip install 'git+https://github.com/granica-ai/tabgen-eval.git@2c66c1f7f2b238bf8a8994f69f83340311b28760'
TABGEN_EVAL_CPU_CACHE=/tmp/tabgeneval-cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/compare_tabgeneval.py /tmp/tabgeneval-comparison-1309
```

The recorded run used Python 3.10.13, Torch 2.10.0+cu128 on CPU, XGBoost
3.2.0, PyArrow 25.0.1, and seed 1309. The fixture has 480 training, 480
test, and 240 generated rows, with independent draws for the baseline. All
selectors run with five paired repetitions in `both` mode. No external
generator is trained. [Install notes](https://www.granica.ai/large-tabular-models/tabgen-eval/getting-started/installation.html)

| Question | TabGenEval | SynthScore |
|---|---|---|
| How close are column and pair shapes? | Shape and Trend: equal-weight means of `1 − KS`, `1 − TVD`, and Pearson/contingency complements. [Fidelity guides](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/fidelity/index.html) | Per-type marginals, Spearman / Cramér's V / η gaps, all-pair and strong-pair joint TVD, signed cell contributions. |
| Where did the discrepancy land? | Column, pair, conditional-slice, and concentration-radius detail tables. Fidelity detail is the first repetition. [Report API](https://www.granica.ai/large-tabular-models/tabgen-eval/reference/reports.html) | Rank-region Wasserstein contributions, atom-aware signed cells, fixed-reference tails, grid and boundary profiles. |
| Are rare slices covered? | Conditional Shape/Trend and Recovery over rare observed slices; missing generated slices score 0. [Conditional fidelity](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/fidelity/conditional.html) | Opt-in `rare_slices`: reference-rare signed gaps; observation classes `real_only`/`unobserved`/`synth_only`/`both_observed`; descriptive missed-rate over real-observed levels only; companion-slice TVD. Not a calibrated failure score; see [rare_event_observation.md](rare_event_observation.md). Off by default. |
| Is multivariate geometry wrong? | Precision, recall, density, coverage, and concentration in a shared encoded neighborhood. [PRDC](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/geometric-fidelity/prdc.html) | Geometry remains a separate pilot. Production scores are column- and pair-level. |
| Can a detector separate sources? | Linear and nonlinear C2ST AUCs with real–real bands. [Detection](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/detection/index.html) | Opt-in predictive C2ST appendix; pair permutation tests a fitted partition under exchangeability. |
| Is three-way XOR broken? | Unconditional Shape/Trend stay near null; conditional Trend and nonlinear C2ST can flag when three categoricals are present. | Opt-in `higher_order` triple and `Z\|X,Y` TVD; pair TVD stays near null. |
| Does the generator reproduce training records? | DCR ratio, near-match rate, and reverse replication under training-fitted distance. [Memorization](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/memorization/index.html) | Exact and near-copy rates with holdout adjustment after schema normalization. |
| Is downstream utility preserved? | Matched XGBoost MLE on the same held-out real rows. [MLE](https://www.granica.ai/large-tabular-models/tabgen-eval/metrics/utility/mle.html) | No train-on-synthetic suite. Fair CRPS scores generated predictive draws for known inputs. |
| How are scores calibrated? | Repeated subset draws with candidate/reference means and 2.5–97.5 percentile bands. Memorization is point-only. [Methodology](https://www.granica.ai/large-tabular-models/tabgen-eval/methodology.html) | Opt-in bootstrap bands and fixed-reference permutation; coverage counts applicable components. |

TabGenEval puts most scores beside a sampled real–real reference. SynthScore
is strongest when the question is which values, tails, atoms, groups, or
pair cells changed, and whether the same failure repeats across saved runs
or folds.

## Metrics with the same calculation

On identical selected rows and category treatment, subtracting the TabGenEval
similarity from 1 matches the SynthScore distance for these components:

| TabGenEval | SynthScore |
|---|---|
| Numeric Shape component (`1 − KS`) | `marginal.num_ks` |
| Categorical Shape component (`1 − TVD`) | `marginal.cat_tvd` |
| Categorical–categorical Trend component (`1 − TVD`) | `joint.pair_tvd` |

A separate adapter check on the same rows confirmed exact agreement
([aligned results](results/tabgeneval_comparison/aligned_complements.json)):

| Comparison | 1 − TabGenEval | SynthScore |
|---|---:|---:|
| Numeric KS, `x` | 0.052083 | 0.052083 |
| Categorical TVD, `parity` | 0.010417 | 0.010417 |
| Categorical pair TVD, `a × parity` | 0.050000 | 0.050000 |

## Method differences

| Topic | TabGenEval | SynthScore |
|---|---|---|
| Numeric pairs | `1 − \|ΔPearson\| / 2` | Spearman MAE; joint TVD on all pair types |
| Mixed pairs | up to ten shared real quantile bins, then contingency TVD | real-fitted bins, plus bias-adjusted η |
| Which pairs count | all defined pairs, equal weight | all pairs, and separately strong pairs |
| Missing values in shapes | dropped componentwise before KS / TVD | dropped before KS / TVD; separate `missing_rate_gap` |
| Aggregation | Shape and Trend overall similarities | separate scores, no overall number |
| Sampling | equal-sized subset draws for most fidelity metrics | full eligible tables unless the caller subsets |
| Geometry / detection / MLE | production PRDC, C2ST, and XGBoost utility | no production equivalents |

The registry has 16 public selectors and 43 registered scalar keys
(`selector/stat`). A registered output can be unavailable, such as one of
the two task-specific MLE prediction comparisons.
[Selector registry](https://github.com/granica-ai/tabgen-eval/blob/2c66c1f7f2b238bf8a8994f69f83340311b28760/src/tabgen_eval/registry/selection.py)

## Scores on the simulated data

TabGenEval selects 120 rows per comparison role for most fidelity and utility
metrics here. Complete-case metrics select 90 per role in the 25%-missing
fixture. SynthScore compares the full 480 test and 240 generated rows,
subject to each metric's eligibility rule. The scores are therefore behavior
checks as each package runs normally.
[All statistics CSV](results/tabgeneval_comparison/tabgeneval_stats.csv) ·
[How to reproduce](results/tabgeneval_comparison/README.md)

### TabGenEval (1 = best for Shape/Trend/PRDC; AUC near 0.5 = chance)

| | Independent | Upper tail shifted | Zero atom smeared | XOR parity flipped | 25% of `x` missing | Training copies |
|---|---:|---:|---:|---:|---:|---:|
| Shape | 0.9174 | 0.9174 | 0.8712 | 0.9221 | 0.9180 | 0.9176 |
| Trend | 0.8474 | 0.8439 | 0.8474 | 0.8530 | 0.8428 | 0.8590 |
| Conditional Shape | 0.8200 | 0.8199 | 0.7888 | 0.8258 | 0.8154 | 0.8238 |
| Conditional Trend | 0.7007 | 0.6974 | 0.6998 | 0.6704 | 0.6892 | 0.7036 |
| Slice recovery | 0.9961 | 0.9938 | 0.9961 | 0.9942 | 0.9916 | 1.0182 |
| Precision | 0.9700 | 0.9033 | 0.9700 | 0 | 0.9778 | 0.9900 |
| Recall | 0.9800 | 0.9833 | 0.9800 | 0 | 0.9733 | 0.9817 |
| Density | 0.9990 | 0.9607 | 0.9990 | 0 | 0.9684 | 1.0403 |
| Neighborhood coverage | 0.9450 | 0.9433 | 0.9450 | 0 | 0.9578 | 0.9567 |
| Concentration (mean at real q05 radius) | 1.0835 | 1.0423 | 1.0835 | 1.0835 | 0.9308 | 1.1531 |
| Linear C2ST AUC | 0.5334 | 0.5646 | 0.5334 | 0.5300 | 0.6211 | 0.5063 |
| Nonlinear C2ST AUC | 0.5464 | 0.5537 | 0.7861 | 0.6692 | 0.6688 | 0.5334 |
| DCR ratio | 1.0054 | 1.0345 | 1.0054 | 22.579 | 1.0213 | 0 |
| Near-match rate | 0 | 0 | 0 | 0 | 0 | 1 |
| Replication ratio | 0 | 0 | 0 | 0 | 0 | 0.50 |
| MLE regression MAE | 0.3969 | 0.4025 | 0.3969 | 0.3983 | 0.4179 | 0.4415 |
| MLE regression MAE ratio | 1.0130 | 1.0271 | 1.0130 | 1.0165 | 1.0655 | 1.1205 |
| MLE prediction MSE | 0.2118 | 0.2121 | 0.2118 | 0.2142 | 0.2170 | 0.2449 |

### What changed, and what SynthScore saw

- **Tail displacement.** Adding 5 to generated `y` above 1.65 left Shape at
  0.9174; precision fell from 0.9700 to 0.9033. On the full tables, SynthScore
  `y` Wasserstein rose from 0.0688 to 0.3655. The top 5% of ranks contributed
  0.2429 (66.5% of the shifted distance).
- **Atom smear.** Moving exact zeroes to 0.001 lowered Shape to 0.8712 and
  raised nonlinear AUC to 0.7861; Trend stayed 0.8474. SynthScore's
  atom-aware TVD for `atom × a` rose from 0.1271 to 0.5083, with signed
  zero-cell deficits −0.1979 and −0.2271 across the two `a` levels.
- **Three-way parity.** Flipping `a XOR b` preserves population marginals and
  the three parity pairs. Shape and Trend stayed near baseline; SynthScore
  legacy pair TVD moved only from 0.1401 to 0.1414; nonlinear AUC rose from
  0.5464 to 0.6692. All four PRDC metrics were zero in this encoding.
- **Missing data.** With a quarter of `x` missing, Shape stayed near baseline
  and PRDC excluded 60 generated rows. With all of `x` missing, Shape still
  returned 0.9528 because it omitted the undefined `x` component. SynthScore
  coverage showed 3/4 real-applicable numeric KS scores available; the
  full-table mean missing-rate gap was 0.0357 (partial) and 0.1429
  (all-missing), diluted over seven columns.
- **Training copies.** Supplying 240 distinct training rows as generated
  output gave near-match 1, replication 0.50, and DCR ratio 0. SynthScore
  exact and near excess were 1 and 0.95 (holdout near rate 0.05 by the
  empirical threshold). Shape alone stayed close to the independent baseline.
- **Utility.** Independent regression: generated MAE 0.3969 vs real-trained
  0.3981, paired ratio 1.0130. Classification AUROC 0.9578 vs 0.9583,
  ratio 0.9996, hard agreement 0.9267. Declare integer-coded class labels
  categorical to request AUROC.
- **Omitted rare slice.** `segment=rare` had 17 of 500 real rows and zero
  generated rows. TabGenEval assigned 0 to its conditional Shape, Trend, and
  Recovery components; rare aggregates were 0.5841, 0.4326, and 0.6967
  because eligible rare numeric intervals also contributed. The six
  full-suite runs had no eligible rare slices at their smaller resolution.

## 2026-11-30 rare / XOR follow-up

Matched Rev 7 rare-category deletion and XOR parity flip (n=1000, 20 trials,
seed 20261130) across TabGenEval `2c66c1f7`, SDMetrics 0.33.1, and SynthScore.
[Reproduction script](../benchmarks/compare_rare_higher_order.py)

```sh
TABGEN_EVAL_CPU_CACHE=/tmp/tabgeneval-cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/compare_rare_higher_order.py /tmp/synthscore-rare-xor
```

### Rare category (2% level deleted)

| | severity 0 | severity 1 |
|---|---:|---:|
| TabGenEval Shape | 0.971 | 0.973 |
| TabGenEval Trend | 0.948 | 0.948 |
| TabGenEval `recovery_rare` | 0.825 | **0.000** |
| TabGenEval `cond_shape_rare` | 0.875 | **0.000** |
| SynthScore `rare.missed_rate` | 0.000 | **1.000** |
| SynthScore `rare.max_abs_gap` | 0.005 | 0.021 |
| SynthScore `marginal.cat_tvd` | 0.017 | 0.022 |

Rare absence needs recovery/coverage-style scores, not average TVD:
Shape/Trend and SynthScore `cat_tvd` barely moved, while `recovery_rare` /
`cond_shape_rare` went to 0 and SynthScore `rare.missed_rate` went to 1.
TabGenEval already covers this well when the rare slice is eligible. At
smaller effective samples (`n_eff≈100`), `min_count=10` often marks a 2% cell
ineligible, so rare aggregates become `NOT_APPLICABLE`; the n=1000 pools here
usually kept the slice eligible.

### XOR parity flip

| | severity 0 | severity 1 |
|---|---:|---:|
| TabGenEval Shape | 0.975 | 0.975 |
| TabGenEval Trend | 0.957 | 0.957 |
| TabGenEval `cond_trend_all` | 0.965 | **0.000** |
| TabGenEval nonlinear C2ST AUC | 0.512 | **1.000** |
| TabGenEval linear C2ST AUC | 0.511 | 0.525 |
| SynthScore `joint.pair_tvd` | 0.030 | 0.030 |
| SynthScore `higher_order.max_triple_tvd` | 0.030 | **1.000** |
| SynthScore `higher_order.max_pair_contrast` | 0.000 | **0.963** |

XOR needs conditional/within-slice trend, a nonlinear detector, or an
explicit triple probe; unconditional pairs miss it by design. Trend stayed
0.957 and SynthScore `pair_tvd` stayed 0.030, while `cond_trend_all` went to
0, nonlinear C2ST AUC went to 1.0, and SynthScore triple/conditional TVD went
to 1.0 (pair contrast ≈ 0.96). Linear C2ST barely moved (0.511 → 0.525).
TabGenEval can already flag this XOR via conditional Trend or nonlinear C2ST
when three categoricals are present; SynthScore's opt-in `higher_order`
matches that failure with an explicit triple contrast.

## Reports, roles, and raw diagnosis

- **Inputs.** TabGenEval `train` is the generator's training set. Fidelity
  uses held-out `test` and `generated`. Shape/Trend drop missing cells
  componentwise; PRDC, concentration, and memorization exclude incomplete
  distance rows. SynthScore `reference` may supply training rows for copy
  checks or a fixed partition, depending on the analysis.
  [Data roles](https://www.granica.ai/large-tabular-models/tabgen-eval/reference/data.html)
- **Uncertainty.** TabGenEval repeats equal-sized subset draws; `both` pairs
  generated–real and real–real on a shared real draw. The `ci_*` fields are
  descriptive bands, not formal confidence intervals. SynthScore's bootstrap
  resamples whole rows from a reference; its permutation option returns
  unadjusted per-pair p-values.
- **Raw diagnosis.** TabGenEval `diagnose` profiles missing cells, duplicates,
  dtypes, absent/extra fields, novel categories, and range violations without
  requiring a declared schema. SynthScore's score API requires declared
  columns and then exposes grids, boundaries, atoms, and missing-rate gaps.

## Other TabGenEval features

- Real–real reference bands for most selectors.
- Built-in Plotly, DataFrame, Markdown, and JSON report exports.
- Production geometry, detection, memorization, and MLE suites.
- Conditional rare-slice Shape, Trend, and Recovery aggregates.

## Design implications

Use TabGenEval for multivariate geometry, source detection, built-in rare-slice
recovery / conditional Shape, XOR flagging via conditional Trend or nonlinear
C2ST, and downstream utility. Use SynthScore for values and signed
discrepancies under a fixed reference, opt-in rare-level / higher-order probes
that match those same failure modes, or for comparing multiple saved generators
across matched runs. Report TabGenEval's selected row counts and
real–real bands alongside values; keep SynthScore's applicability
denominator and distance conventions visible. Neither a good fidelity score
nor a low training-copy rate establishes a privacy guarantee. These fixtures
are seeded checks at one set of sizes and five repetitions.
