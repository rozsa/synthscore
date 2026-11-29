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
