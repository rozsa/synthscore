# SDMetrics 0.33.1 comparison

We ran [SDMetrics 0.33.1](https://github.com/sdv-dev/SDMetrics) on tables with
shuffled columns, shifted values, and missing data. We picked these cases
after reading the source. The main experiment uses one simulated dataset and
one seed, so the results describe these inputs.

The script uses `QualityReport` and `DiagnosticReport` from
`sdmetrics.reports.single_table`. The sections below name any standalone
metrics used as well.

```sh
pip install -e . "sdmetrics==0.33.1"
python benchmarks/compare_sdmetrics.py
```

## 2026-11-30 rare / XOR follow-up

We ran matched rare-category deletion and XOR parity-flip simulators against
SDMetrics 0.33.1 and SynthScore's opt-in `rare_slices` / `higher_order` probes
(n=1000, 20 trials, seed 20261130). [Reproduction script](../benchmarks/compare_rare_higher_order.py)

| Question | SDMetrics 0.33.1 | SynthScore |
|---|---|---|
| Was a rare category dropped? | `CategoryCoverage` falls when any real level is absent (here 1.000 → 0.667 for a three-level column). No rare-only aggregate. [CategoryCoverage](https://docs.sdv.dev/sdmetrics/data-metrics/quality/categorycoverage) | Opt-in `rare.missed_rate` / `rare.level_coverage` restrict coverage to reference-rare levels (0 → 1 and 1 → 0 here). |
| Did rare mass change? | `TVComplement` dilutes the 2% cell into the full categorical TVD (0.982 → 0.970). Quality overall barely moves (0.983 → 0.978). | `rare.max_abs_gap` tracks the rare cell (0.005 → 0.021) while `marginal.cat_tvd` stays near null. |
| Is three-way XOR broken? | Quality Report skips pairs without strong real association; standalone `ContingencySimilarity` on all three pairs stays ≈ 0.970 under null and flip. FAQ: no explicit 3+ column similarity. [ContingencySimilarity](https://docs.sdv.dev/sdmetrics/data-metrics/quality/contingencysimilarity) | Opt-in `higher_order.max_triple_tvd` and conditional `Z\|X,Y` go 0.03 → 1.0 and 0 → 1.0 while `joint.pair_tvd` stays ≈ 0.030. |

Means from the recorded run:

| | rare null | rare severe | XOR null | XOR severe |
|---|---:|---:|---:|---:|
| SDMetrics Quality overall | 0.983 | 0.978 | 0.983 | 0.982 |
| SDMetrics CategoryCoverage (`c`) | 1.000 | 0.667 | — | — |
| SDMetrics TVComplement (`c`) | 0.982 | 0.970 | — | — |
| SDMetrics mean ContingencySimilarity | — | — | 0.970 | 0.970 |
| SynthScore `rare.missed_rate` | 0.000 | 1.000 | — | — |
| SynthScore `rare.max_abs_gap` | 0.005 | 0.021 | — | — |
| SynthScore `joint.pair_tvd` | 0.031 | 0.043 | 0.030 | 0.030 |
| SynthScore `higher_order.max_triple_tvd` | — | — | 0.030 | 1.000 |

Rare absence needs a coverage-style score, not average TVD: `TVComplement`
barely moved (0.982 → 0.970) while `CategoryCoverage` fell (1.000 → 0.667)
and SynthScore `rare.missed_rate` went 0 → 1. XOR needs a triple or other
higher-order probe; unconditional pairs miss it by design (mean
ContingencySimilarity stayed 0.970; SynthScore triple TVD went 0.03 → 1.0).
CategoryCoverage detects absence without isolating rarity. SynthScore's
opt-in scores are distances (lower better), not Quality-style similarities.

## 2026-11-29 follow-up

The original script still reproduces the tables below with SDMetrics 0.33.1.
Its `sdmetrics.reports.single_table` imports are deprecated. The current
`sdmetrics.reports` API accepts a dictionary of named tables and metadata in
the corresponding multi-table format. We reran the all-missing and affine-shift
fixtures through this unified API. [Quality Report API](https://docs.sdv.dev/sdmetrics/data-metrics/quality/quality-report-api.md)
[Diagnostic Report API](https://docs.sdv.dev/sdmetrics/data-metrics/diagnostic/diagnostic-report-api.md)

- Setting all of `x` to missing still gives the unified Quality Report an
  overall score of **1.000**. The per-column details expose the undefined KS
  score. The Diagnostic Report gives **0.800** for Data Validity and **1.000**
  for Data Structure. Standalone `MissingValueSimilarity` for `x` is **0.000**,
  the complement of its absolute missing-rate gap. In SynthScore with
  `coverage=True`, both KS and normalized Wasserstein report **2/3** applicable
  numeric columns scored and one with insufficient synthetic support.
  [MissingValueSimilarity](https://docs.sdv.dev/sdmetrics/data-metrics/quality/missingvaluesimilarity)
- After `z → 3z+10`, the unified report still scores both eligible mixed pairs
  **1.000**. The existing script's standalone `ContingencySimilarity` with
  shared continuous bins gives **0.028** and **0.038**. Use a shared partition
  when the question concerns joint fidelity in the original units.
  [ContingencySimilarity](https://docs.sdv.dev/sdmetrics/data-metrics/quality/contingencysimilarity)

| Question | SDMetrics / SDV | SynthScore |
|---|---|---|
| Does the sample satisfy structural requirements? | The Diagnostic Report checks schema, value and key validity, relationship integrity, and supplied constraints. [Diagnostic Report](https://docs.sdv.dev/sdmetrics/data-metrics/diagnostic/diagnostic-report-api.md) | A numeric/categorical single-table schema, plus grid, atom and reference-boundary diagnostics. |
| Which discrepancy caused a low score? | Quality properties, per-column and per-pair detail, and interactive distribution plots. [Visualization utilities](https://docs.sdv.dev/sdmetrics/getting-started/visualization-utilities) | Signed contingency-cell contributions reconstruct atom-aware binned TVD. Empirical rank-region contributions reconstruct Wasserstein distance. Reference fit and permutation assumptions are explicit. |
| Which generator is better on matched runs? | The documented report evaluates one real/synthetic comparison and exposes detail rows for custom aggregation. [Quality Report API](https://docs.sdv.dev/sdmetrics/data-metrics/quality/quality-report-api.md) | Saved-run and CV comparison APIs carry real-applicable, valid and matched counts for marginal and conditional details. Legacy score views remain available. |
| Can the tool generate or evaluate conditional rows? | SDV generates rows from specified conditions. SDMetrics provides downstream utility metrics. [SDV conditional sampling](https://docs.sdv.dev/sdv/sampling/conditional/single-table) [SDMetrics ML efficacy](https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/ml-efficacy-single-table) | Evaluates saved conditional samples, including within-group distribution comparisons and per-input fair CRPS for numeric targets. |
| Does the generator reproduce training records? | NewRowSynthesis uses a configurable numeric tolerance. DCROverfittingProtection compares closeness to training and validation. DisclosureProtection uses an attribute-inference model. [NewRowSynthesis](https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/newrowsynthesis) [DCROverfittingProtection](https://docs.sdv.dev/sdmetrics/data-metrics/privacy/dcroverfittingprotection) [DisclosureProtection](https://docs.sdv.dev/sdmetrics/data-metrics/privacy/disclosureprotection) | Exact copies are defined after schema normalization. Exact and near-copy rates use a holdout adjustment. A copy diagnostic does not establish privacy. |

SDMetrics' standalone `CorrelationSimilarity` can use Spearman and returns
`1 − |rho_synthetic − rho_real| / 2`. On identical valid rows and pairs,
twice its complement is the per-pair error that SynthScore aggregates.
Standalone `ContingencySimilarity` already supports real-fitted shared
bin edges. SynthScore adds an integrated independent reference, reference
quantiles, exact atom cells, and signed contributions. The partitioned
joint distance can increase because of marginal or dependence changes.
[CorrelationSimilarity](https://docs.sdv.dev/sdmetrics/data-metrics/quality/correlationsimilarity)
[Shared-bin source in SDMetrics 0.33.1](https://github.com/sdv-dev/SDMetrics/blob/319fbaa106ecc75c61bb146ee2ee6611d5fb81fd/sdmetrics/utils.py#L131)

SDMetrics offers an experimental categorical chi-square test. SynthScore's
fixed-reference pair permutation test answers a different question about
the distribution on a fitted partition. It requires exchangeable pooled
evaluation rows and returns unadjusted per-pair p-values. Its separate
real-reference bootstrap bands are descriptive, especially with sparse bins.
[CSTest](https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/cstest)

SDV supplies synthesizers, metadata, constraints and sampling for single-table,
relational and sequential data. SynthScore evaluates generated samples from any
model within its single-table schema. Its calibration and localization APIs
are opt-in, and its geometry checks are currently a simulator benchmark.
[SDV overview](https://docs.sdv.dev/sdv)

## Metrics with the same calculation

For the cases printed by the script, subtracting the SDMetrics score from 1
gives the synthscore distance to floating-point precision. SDMetrics smooths
the categorical frequencies when synthetic data introduces a new category,
which can produce small differences on other inputs.

| SDMetrics | synthscore |
|---|---|
| `KSComplement` | `marginal.num_ks` |
| `TVComplement` | `marginal.cat_tvd` |
| `ContingencySimilarity` (two categorical columns) | `joint.pair_tvd` |

## Method differences

| Topic | SDMetrics `QualityReport` | synthscore |
|---|---|---|
| Numerical pairs | Pearson correlation | Spearman rank correlation |
| Categorical pairs | TVD of the contingency table | same (`pair_tvd`), plus bias-corrected Cramér's V |
| Mixed pairs | numerical column binned, then contingency TVD | `pair_tvd` with bins from the **real** data, plus bias-adjusted correlation ratio η |
| Which pairs count | by default only pairs with real \|correlation\| > 0.5 or Cramér's V > 0.3 | all pairs, **and** separately strong pairs (default threshold 0.3) |
| Missing values in column shapes | dropped before KS / TVD | dropped before KS / TVD and scored by `missing_rate_gap` |
| Aggregation | one overall similarity score | separate scores, no overall number |

For categorical TVD, synthscore reports `NaN` if either side has no observed
values. SDMetrics' direct `TVComplement` raises `IncomputableMetricError` in
that case. Its Quality Report records the error and omits the score from the
average.

## Scores on the simulated data

The table has 3,000 rows. `x` and `y` are correlated, `c` and `d` are
associated, and `z` is associated with both `c` and `d`. The fresh real sample is an independent draw of
3,000 rows from the same process.

### SDMetrics 0.33.1 `QualityReport` (1 = best)

| | fresh real sample | columns shuffled | `z → 3z+10` | `x` constant | `x` all missing | `x`, `c` 40% missing |
|---|---|---|---|---|---|---|
| overall | 0.948 | 0.827 | 0.906 | 0.950 | **1.000** | 0.900 |
| Column Shapes | 0.977 | 1.000 | 0.813 | 0.900 | **1.000** | 0.997 |
| Column Pair Trends | 0.919 | 0.654 | **1.000** | **1.000** | **1.000** | 0.804 |

In this run, the Quality Report scores the constant and all-missing cases
above the fresh real sample overall.

### synthscore (0 = best)

| | fresh real sample | columns shuffled | `z → 3z+10` | `x` constant | `x` all missing | `x`, `c` 40% missing |
|---|---|---|---|---|---|---|
| `joint.pair_tvd` | 0.061 | 0.175 | 0.351 | 0.360 | 0.400 | 0.274 |
| `joint.pair_tvd_strong` | 0.051 | 0.345 | 0.441 | 0.225 | 0.250 | 0.294 |
| `joint.num_num_spearman_mae` | 0.017 | 0.267 | 0.000 | 0.263 | 0.263 | 0.007 |
| `joint.num_num_spearman_mae_strong` | 0.007 | 0.776 | 0.000 | 0.784 | 0.784 | 0.003 |
| `joint.num_cat_eta_mae_strong` | 0.005 | 0.665 | 0.000 | 0.000 | 0.000 | 0.077 |
| `joint.cat_cat_cramers_v_mae_strong` | 0.001 | 0.795 | 0.000 | 0.000 | 0.000 | 0.191 |
| `marginal.num_wasserstein` | 0.039 | 0.000 | 2.377 | 0.267 | inf | 0.007 |
| `marginal.num_ks` | 0.023 | 0.000 | 0.312 | 0.167 | 0.000 | 0.004 |
| `marginal.missing_rate_gap` | 0.000 | 0.000 | 0.000 | 0.000 | 0.200 | 0.157 |

- Shifting and rescaling `z` leaves the association scores at 0.
  Pair TVD and the marginal distances increase.
- Shuffling columns changes the pair scores. The marginal scores stay at 0
  because each column still has the same values.
- The η and Cramér's V scores do not move when `x` is broken, because `x` has
  no real dependence on a categorical column.
- `pair_tvd_strong` is not always larger than `pair_tvd`. `pair_tvd` also
  reflects marginal errors, and only one of the four strong pairs involves `x`.

## Which SDMetrics scores changed

**Shifted or rescaled column.** The single-table `QualityReport`'s
`ColumnPairTrends` property calls
its `_discretize_column` helper on the real and the synthetic table separately
without passing bin edges, so each is binned over its own range. For
numerical–categorical pairs, a shift or positive rescaling then leaves the bin
labels essentially unchanged. The standalone metric
`ContingencySimilarity(..., continuous_column_names=[...])` shares the bin edges
and does detect it: on `z → 3z+10` it scores the `z`–`c` and `z`–`d` pairs 0.028
and 0.038, where the report scores both 1.000.

**Constant column.** `CorrelationSimilarity` raises `ConstantInputError` for
constant input. The pair gets a NaN score, which the average skips, so the
number of scored pairs drops from 4 to 3.

**All-missing column.** `KSComplement` returns NaN when no synthetic values
remain after dropping missing ones, and the correlation pair is not scored
either. Both averages skip these entries.

The single-table APIs give the following results on the same data:

| Synthetic input | `QualityReport` overall | `DiagnosticReport` Data Structure | `DiagnosticReport` Data Validity |
|---|---:|---:|---:|
| `x` present and all null | 1.000 | 1.000 | 0.800 |
| `x` absent | `KeyError` | 0.800 | 1.000 |

synthscore penalizes the all-missing column in this benchmark. Its undefined
synthetic associations count as 0, its bounded dispersion gaps take their worst
value, and its unbounded gaps become `inf`. KS for the all-missing column is
undefined, so the aggregate KS of 0 reflects the unchanged observed columns.
For sparse data, fewer than two usable synthetic observations can occur by
chance. The affected scores are
skipped when the probability of seeing that count or fewer is at least 5% under
a binomial model using the real usable-row rate and synthetic row count. For an
association, the rate counts rows usable by that statistic. The missing-rate
gap and pair TVD still measure the resulting distributions. A required column
absent from the table raises a schema error.

## Numeric point masses

For a column with many exact zeros, `point_mass` shows the fraction of zeros
in each table and the fraction of values just outside zero. It also measures
values past a floor or cap inferred from the reference. In SDMetrics,
`KSComplement` measures the overall CDF difference and `BoundaryAdherence`
measures the fraction within bounds.

## Directional numeric shape

Synthscore's `numeric_shape` reports signed quantile gaps and measures how
often values cross fixed real-reference cutoffs in each tail. It also reports
asymmetry between p05, p50, and p95. SDMetrics' KS reports the maximum CDF
gap, and RangeCoverage compares extrema.

The comparison script starts with integers from −100 through 100 and moves
the values 80 through 99 to 75. The median and extrema stay the same.
SDMetrics 0.33.1 reports 1.000 for median similarity, RangeCoverage, and
BoundaryAdherence, and 0.900 for KSComplement. Synthscore locates the
discrepancy above the real p90 cutoff of 80. Observed mass there falls from
9.95% to 0.50%, and p90 itself falls from 80 to 75. The lower tail is unchanged.

## Numeric grids

SDMetrics 0.33.1's `FixedIncrements` checks exact divisibility by a declared
whole-number increment. Synthscore can infer common recording grids from a
real reference or use declared fractional steps and origins. It reports the
off-grid fraction and distance to the nearest allowed value. The same
rules can score raw and snapped outputs.

## Other SDMetrics features

- A single overall score and built-in plots.
- Further diagnostics, such as boundary adherence, range coverage and a
  new-row check.
- Datetime columns and multi-table data.
- Privacy, detection and efficacy metrics (not assessed here).

## Strong pairs

SDMetrics' pair filtering prompted synthscore's `_strong` scores. In the
shuffle experiment, Spearman error is 0.776 for the strong pair and 0.267
when averaged across all three numeric pairs.
