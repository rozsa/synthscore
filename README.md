# synthscore

Compare synthetic tables with real data. Use the per-column and per-pair
results to find where a generator changes category frequencies, loses
relationships, blurs repeated values, or misses a tail. Compare models and
settings across repeated data splits, and export the results as PDF reports.

The project is pre-alpha.

## Install

Run this from a checkout with Python 3.10 or later.

```sh
pip install -e .
```

For PDF reports, install the `reporting` extra:

```sh
pip install -e ".[reporting]"
```

## Example

Load a real holdout and a synthetic sample as pandas DataFrames. List the
numeric and categorical columns you want to score.

```python
import pandas as pd

import synthscore as ss

real = pd.read_csv("real_test.csv")
synthetic = pd.read_csv("synthetic.csv")
schema = ss.TableSchema(numerical=["age", "income"], categorical=["education"])

report = ss.marginal.evaluate(real, synthetic, schema)
print(report.scores)
print(report.details["numerical"])

pairs = ss.joint.evaluate(real, synthetic, schema)
print(pairs.details["pairs"])
```

Modules with aggregate scores export `SCORES` with their bounds and direction.
Run the same metrics on two real samples of comparable size to see how much
variation to expect from sampling.

## Run diagnostics

```python
reference = pd.read_csv("real_train.csv")
report = ss.diagnose(real, synthetic, schema, reference=reference)
print(report.details["checks"])
print(report.details["groups"])
```

`diagnose` reports the marginal and pairwise scores. For numerical columns with
a KS distance above a cutoff, it also reports shape and spike details. It checks
KS within each group too, even when the overall column or pair score is zero.
The `checks` and `groups` tables show the KS cutoff, what was skipped, and
where data was missing.

`report.details["spikes"]` has one row per detected value. A negative
`mass_gap` means the generator produced that exact value less often than the
real data. The table appears only if at least one column gets detailed checks.
Use `full=True` to run them on every numerical column.

The default cutoff is the 95th percentile of 199 KS distances between
samples drawn with replacement from the real reference. The draws match
the usable counts in the two tables being compared. Without a separate
reference, they come from the real comparison table. There is no cutoff if the
reference has fewer than 20 usable values or either comparison sample has fewer
than two. Detailed checks are then skipped only for an exact match.

With `full=True`, `diagnose` skips the cutoffs and reports all available
details. The aggregate scores are the same either way.

## Compare runs across seeds

Generate every run from the same training data, and score all runs against one
fixed real holdout. Pass the generated tables by generator name and seed.

```python
comparison = ss.compare_runs(
    real,
    {"model_a": {0: sample_a0, 1: sample_a1},
     "model_b": {0: sample_b0, 1: sample_b1}},
    schema,
    reference=reference,
)
print(comparison.summary)
```

The summary gives the mean, median, sample standard deviation, and worst
score with its seed, for each generator and metric. Runs have equal weight.
Undefined scores are counted and excluded from averages. Infinite penalties
are counted and kept in the mean and worst score. Use `comparison.per_seed`
for the individual scores or `comparison.reports["model_a"][0]` to inspect a
run's diagnostic details.

Set `baseline="model_a"` to also get per-seed differences in
`comparison.paired` when the runs have matched seeds. A positive
`error_delta` means the run performed worse than the baseline.

For a real-data baseline, add independent real samples as another named
series. Match their sample sizes to the generated runs when possible, and keep
them separate from the evaluation holdout. With simulated data, use fresh
draws from the known process.

### PDF report

```python
ss.reporting.write_comparison_report(comparison, "comparison.pdf")
```

The report shows the mean and sample standard deviation across runs for each
available score and numeric diagnostic. Within each section, the plots where
the series differ most, relative to that spread, come first. If every run has the
same holdout value, the report draws it as a dashed line on the matching
generated plot. Dotted lines mark the perfect value on signed gap
and retention plots.

Set `skip_perfect=True` to leave out score and gap plots that are perfect in
every run, along with other diagnostic plots that show the same value in every
run. A plot of generated values is left out only if that value also matches the
holdout. The end of the report lists what was left out or undefined, along with
text and true/false fields.

## Evaluate across repeated splits

With little data, a single holdout gives a noisy result. Evaluate every model on
the same repeated train and holdout splits instead:

| Step | What happens | Needs the model? |
|---|---|---|
| Generate | Your code, or any other tool, saves one samples table per model | Yes |
| Evaluate | `ss.evaluate_samples` scores the saved samples | No |
| Report | `ss.reporting.write_cross_validation_report` writes a PDF | No |

The columns in the schema are generated. All other columns are inputs.

### 1. Make the splits

Make the splits once, and use them for every model.

```python
splits = ss.make_splits(len(data), folds=5, repeats=3, stratify=labels)
splits.to_csv("run/splits.csv", index=False)
```

The default is 5 shuffled folds, repeated 3 times. Folds are stratified only if
you pass `stratify` labels. The library does not create labels or bin
continuous values.

For a fixed test set, or for grouped or time-ordered rows, pass your own
`splits`. This replaces `folds`, `repeats` and `stratify`. Give a list of
groups, each a list of `(train_positions, holdout_positions)` pairs. Positions
are distinct integers, and no row can be on both sides. synthscore does not
check groups or time order, so your splits need to respect them. With
scikit-learn, for example:

```python
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

# Rows from one customer stay on the same side.
grouped = [list(GroupKFold(5).split(data, groups=data["customer"]))]

# data must already be sorted by time. Training rows come before holdout rows.
ordered = [list(TimeSeriesSplit(5).split(data))]

splits = ss.make_splits(len(data), splits=grouped)
```

### 2. Generate samples

For every `(repeat, fold)`, fit each model and its preprocessing on the `train`
rows only, then sample for the `holdout` rows once per seed. The model must not
see the held-out values of the schema columns. All other columns, including a
group column such as `customer`, are available as inputs.

Save one table per model, in any format pandas can read:

| Column | Meaning |
|---|---|
| `repeat`, `fold` | The split, as in the splits table |
| `seed` | The run number. All models need the same set |
| `row` | Position in `data`, from 0, of the held-out row behind this sample. Optional unless you score individual inputs |
| schema columns | The generated values |

All models need the same splits, seeds and number of samples per split. If you
use CSV with pandas older than 3.1, read it with
`float_precision="round_trip"` to get back the exact numbers. pandas 3.1 and
later do this by default.

### 3. Evaluate

```python
report = ss.evaluate_samples(
    data, {"model_a": samples_a, "model_b": samples_b}, schema, splits=splits,
)
print(report.summary)
differences = report.paired("model_a")
```

`evaluate_samples` rejects missing or unknown splits, mismatched seeds, uneven
sample counts and rows that were not held out. It cannot tell which data or
model produced a table, or whether held-out values were hidden from the model.
Keep each run in a clearly named folder with a record of its settings.

Training rows set the tail cutoffs and point masses. Seeds are averaged within
each split. `summary` averages the splits within each repeat, then averages the
repeats. `repeat_std` is the standard deviation of those repeat averages. It is
not an uncertainty range for new data: splits reuse the same rows, so do not
treat them as independent in a significance test.

By default, each split is scored against its held-out rows. If you know the
true process, for example in a simulation, pass a large sample from it as
`target`: a table with `repeat`, `fold` and the schema columns, drawn
independently of the models. If your samples are generated for particular inputs,
include a `row` column that says which input each one is for. It's required for
per-input scores. Leave it out when generating whole tables. For known inputs,
draw the same number of target rows for each held-out input. Without `row`, the
library can't check this. To see how the true process itself scores at the
models' sample size, also include samples of that size in `samples`. Do not
compare scores across different targets, because some scores are scaled or
binned using the target table.

### 4. Write the report

```python
ss.reporting.write_cross_validation_report(
    report, "report.pdf", references=["True process"], baseline="model_a",
)
```

Series listed in `references`, such as a true-process baseline, are shown
beside the models but do not affect the ranking. With `baseline`, the report
also plots how each other model's overall scores differ from the baseline's on
each split.

The report starts with two summary tables, one for overall scores and one for
detailed gaps. A model's **error** is its distance from the perfect value, such
as 0 for a gap or 1 for a ratio. It is measured for each run, then averaged over
runs, over the splits in each repeat or custom group, and over those repeats or
groups. Each group counts equally, so a split in a smaller group carries more
weight. Split wins count every split once.
Each row shows:

- every series' average error;
- how many splits each of the two compared models won;
- the difference between their average errors;
- that difference as a percentage of the higher error.

With more than two models, each row compares the models with the lowest and
highest average error. Their difference tends to grow as you add models. The
report orders rows and plots by the percentage. This order is not a significance
test, and it does not show which difference matters most: a large percentage
can come from a tiny difference, and measures have different units.

A split that none of the compared models can be scored on is left out of that
row and plot, which show how many splits they use. A split that only some models
cannot be scored on counts against those models.

To mark differences too small to matter for your use, set a limit for each
measure in its own units. Rows below their limit are listed last. There are no
limits by default.

```python
ss.reporting.write_cross_validation_report(
    report, "report.pdf",
    negligible={"spikes.mass_gap": 0.01, "marginal.num_ks": 0.005},
)
```

In the plots, each small dot is one split, averaged over seeds, and the diamond
is the average. Detailed gap dots keep their sign, so runs that miss in opposite
directions can average to zero there, while the summary tables still count both
errors. Each type of measure has a minimum y-axis range, so that tiny values do
not fill the plot. Set `skip_perfect=True` to leave out plots that are perfect
in every split.

### Compare settings

Each series can be a model, or a model with a particular setting, such as a
column order or a preprocessing choice. Save samples for each series on the same
splits and seeds, then use `comparisons` to ask one question at a time:

```python
report = ss.evaluate_samples(data, {
    "model_a": samples_a,
    "model_a, no indicator": samples_a_plain,
    "model_b": samples_b,
}, schema, splits=splits)

ss.reporting.write_cross_validation_report(
    report, "settings.pdf",
    comparisons={
        "Does the indicator help?": ["model_a", "model_a, no indicator"],
        "Which model?": ["model_a", "model_b"],
    },
)
```

Each question gets its own summary tables and plots, and its first series is
the baseline. Change only one thing within a question, so that a difference has
one explanation. The more questions you ask, the more likely it is that one
shows a large difference by chance.

### Score individual inputs

Most scores pool all held-out rows, so a model can match the overall
distribution and still be wrong for individual inputs. Pass `per_input=True` to
`evaluate_samples` to also score each input's predicted distribution. Every
samples table, including `target`, then needs the `row` column, and each model
needs at least two samples per input:

```python
import numpy as np

values = sample(train, inputs, seed, draws=48)  # shape (48, len(inputs))
table = pd.DataFrame({
    "repeat": repeat, "fold": fold, "seed": run,
    "row": np.tile(holdout_rows, 48), "payout": values.ravel(),
})
```

| Score | Meaning |
|---|---|
| `per_input.crps` | CRPS of each input's samples, in training standard deviations. Works with a holdout or a true process. Lower is better, but even a correct model does not reach zero |
| `per_input.atom_error` | Difference between generated and target rates of each point mass found in training, input by input. Needs several target samples per input. It includes sampling noise, so compare it with a true-process baseline |

Both cover numerical columns only. CRPS skips columns that are constant in
training. The point-mass error covers columns with a point mass in training and
several target samples per input. A model's score is undefined if the model
cannot be scored on one of the covered columns.

### Example benchmarks

Both use a simulated payout with a known process. Each script has a `generate`
command that saves samples and a `report` command that reads them.
`generate` needs `tabpfn` and the model files. See the top of each script for
usage.

- **Whole tables (experimental):**
  [`benchmarks/tabpfn_order.py`](benchmarks/tabpfn_order.py) generates every
  column with the unsupervised sampler from `tabpfn-extensions`, which follows
  the table's column order. It tests whether generating the payout before or
  after the other two columns changes the results, for TabPFN v2 and v3.
- **Prediction from known inputs:**
  [`benchmarks/tabpfn_payout.py`](benchmarks/tabpfn_payout.py) generates only
  the payout. It compares TabPFN v2 and v3, with and without an indicator column
  for exact values.

## Marginal and pairwise scores

| Score | Ideal | Definition |
|---|---|---|
| `marginal.num_wasserstein` | 0 | W1(real, synth) / sd(real), averaged over numerical columns |
| `marginal.num_ks` | 0 | two-sample Kolmogorov–Smirnov statistic |
| `marginal.num_mean_shift` | 0 | \|Δ mean\| / sd(real) |
| `marginal.num_{std,iqr,tail}_gap` | 0 | 1 − min/max of sd, IQR, and q01–q99 range |
| `marginal.cat_tvd` | 0 | total variation distance of observed category frequencies |
| `marginal.cat_entropy_gap` | 0 | 1 − min/max of Shannon entropies |
| `marginal.cat_coverage` | 1 | share of real categories produced by the generator |
| `marginal.cat_novel_mass` | 0 | synthetic mass on categories absent from real |
| `marginal.missing_rate_gap` | 0 | \|Δ missing rate\| |
| `joint.num_num_spearman_mae` | 0 | mean \|Δ Spearman ρ\| over numerical pairs |
| `joint.cat_cat_cramers_v_mae` | 0 | mean \|Δ V\| over categorical pairs (bias-corrected) |
| `joint.num_cat_eta_mae` | 0 | mean \|Δ η\| over mixed pairs (bias-adjusted correlation ratio) |
| `joint.pair_tvd` | 0 | TVD of bivariate distributions (numerical columns cut at real quantiles) |

Each `joint` score also has a `_strong` variant (for example
`joint.num_num_spearman_mae_strong`), averaged only over pairs whose absolute
**real** association exceeds 0.3 (configurable through `strong_thresholds`).
This helps when most columns are unrelated, because an average over all pairs
can hide large errors in the few strong ones.
`details["strong_summary"]` reports how many pairs qualified.

See [how synthscore differs from SDMetrics](docs/comparison_with_sdmetrics.md).

## Point-mass diagnostics

If a column contains many zeros, check how many exact zeros the generator
produces and whether it puts extra values just above or below zero.

```python
spikes = ss.point_mass.evaluate(real, synthetic, schema, reference=reference)
print(spikes.details["spikes"])
```

By default, a reference value qualifies as a spike if it occurs at least
twice and accounts for at least 5% of the observed values. The default
tolerance is zero, so only exact matches count. The nearby band extends to
0.25 reference standard deviations. Set `min_mass`, `tolerance`, and
`band_width` to change these rules. If file conversion changes the precision,
choose a tolerance before comparing generators and use the same reference
throughout. When bands overlap, each observation counts toward the nearest spike.

- `point_mass.mass_gap` measures the absolute error in spike frequency.
  The retention ratio in the details is synthetic frequency divided by
  real frequency.
- `point_mass.excess_smear` measures extra mass near the spike.
- `point_mass.excess_leakage` measures extra mass past a floor or cap
  inferred from the reference. Check the real holdout for leakage before
  treating that bound as a domain constraint.

Scores average eligible spikes within each column and weight columns equally.

### Snap values marked by an indicator

For a zero-heavy column, train your generator with an extra binary column
that marks exact zeros. Ask the generator to emit that flag along with the
numeric value.

```python
rules = {"income": ss.point_mass.Indicator("is_zero", boundary="floor")}
training = ss.point_mass.add_indicators(reference, rules)

generated = pd.read_csv("synthetic_with_indicators.csv")
variants = {
    "raw": generated,
    "snap": ss.point_mass.snap(generated, rules),
    "snap_and_clip": ss.point_mass.snap(generated, rules, clip=True),
}

for name, sample in variants.items():
    report = ss.point_mass.evaluate(real, sample, schema, reference=reference)
    print(name, report.scores)
```

By default, `snap` writes the atom only in rows whose flag marks it. With
`clip=True`, it also clips rows flagged as other values to the declared floor or
cap. Clipping can put more values on the boundary, so score that variant
separately. Rows with a null flag do not change. Use `at_value=0` for TabICL-style
presence flags and `atom` to snap to a value other than zero. The scoring
schema can omit the indicator columns.

## Numeric shape diagnostics

```python
shape = ss.numeric_shape.evaluate(real, synthetic, schema, reference=reference)
print(shape.details["quantiles"])
print(shape.details["tails"])
print(shape.details["asymmetry"])
```

The quantile table reports synthetic minus real at p01, p05, p50, p95, and
p99 in the column's own units. Pass `quantiles` to use different levels.
The tail table gives the fraction strictly below or above each reference
cutoff. A negative signed gap means too few synthetic values reached that
tail. The aggregate scores average absolute gaps across distinct cutoffs
within each column, then weight columns equally.

The asymmetry table compares the distances from p50 to p05 and p95.
Positive values mean the upper side is wider, and negative values mean the
lower side is wider. `numeric_shape.asymmetry_gap` averages the absolute
real-to-synthetic change. A zero p05–p95 width leaves asymmetry undefined.

## Conditional numeric profiles

```python
groups = ss.conditional.evaluate(real, synthetic, schema, reference=reference)
print(groups.details["groups"])
```

The report has one row per category for each categorical and numeric column
pair. For example, it can show that incomes in one education group are too
concentrated, even when overall income looks right. It reports signed
median and IQR gaps in the original units and tail-mass gaps at the group's
reference p05 and p95. The group's KS distance can reveal differences that these
summaries miss.

The report shows total and usable row counts and flags absent groups. A group
needs at least 20 observed numeric values in a table to contribute
statistics from that table. Set `min_count` to change this. Missing category
labels are excluded. There is no aggregate score, so check each group's results.

## Numeric grids

Check whether a generator produces values such as fractional counts or
amounts that fall between cents. Score the raw sample first, then see what
rounding changes.

```python
inferred = ss.numeric_grid.infer(reference, schema)
declared = {**inferred, "income": ss.numeric_grid.Grid(step=0.01)}
variants = {
    "raw": synthetic,
    "inferred_snap": ss.numeric_grid.snap(synthetic, inferred),
    "declared_snap": ss.numeric_grid.snap(synthetic, declared),
}

for name, sample in variants.items():
    report = ss.diagnose(real, sample, schema, reference=reference, grids=declared)
    print(name, report.details["grids"])
```

Use the same scoring rules for each variant. To run just the grid checks,
call `ss.numeric_grid.evaluate(real, sample, schema, grids=declared)`.
The report gives the off-grid fraction and mean distance to the nearest
allowed value. Inference tries common increments from coarsest to finest
using only the reference. A declared grid can supply a fractional step,
an origin, a tolerance, and bounds. Snapping returns a copy and preserves
nulls. The grid report uses observed values, so check missingness separately.

## Training transforms

Fit on real training rows and use the same fitted transform to decode the
generator's numeric output. Keep the columns in the same order.

```python
columns = list(schema.numerical)
preprocessor = ss.preprocessing.fit_numeric(reference[columns], "quantile")
training_values = preprocessor.training_values
encoded_holdout = preprocessor.transform(real[columns])
decoded_holdout = preprocessor.inverse_transform(encoded_holdout)
```

- `standard` uses the mean and population standard deviation.
- `robust` centers at the median and divides by the IQR adjusted to give a
  standard normal distribution unit variance. It uses the standard
  deviation when the IQR is zero.
- `quantile` gives tied values the same empirical midrank. It interpolates
  between those ranks, or between their normal scores by default. Set
  `output_distribution="uniform"` to use the ranks directly. Values beyond
  the fitted range map to the endpoints.
- `quantile_rtdl` fits a smaller quantile grid with seeded Gaussian jitter
  and standardizes the resulting normal scores. Jitter applies only while
  fitting the grid, so equal inputs still get equal scores. Set `random_state` for
  repeatable fitting or `noise=0` to disable jitter.
- `power` fits a Yeo–Johnson exponent between 0 and 2, then standardizes.
- `off` leaves the values as supplied.

NaNs are preserved. A column with no observed training values passes through.
The `quantile_rtdl` recipe comes from TabICL's `RTDLQuantileTransformer`.
TabICL credits the TabR implementation and PyTabKit. Synthscore implements
the recipe with its own interpolation and fixed training endpoints.

The grid and point-mass indicator helpers are also available from
`ss.preprocessing`.

Use `fit_pipeline` to stack numeric transforms. Each step fits on the
previous step's training output. Decoding runs the steps in reverse.

```python
amounts = reference[["income"]]
pipeline = ss.preprocessing.fit_pipeline(amounts, ["power", "robust"])
encoded = pipeline.transform(real[["income"]])
decoded = pipeline.inverse_transform(encoded)
bounded = ss.preprocessing.clip_bounds(decoded, {0: (0, None)})
```

Pass a `NumericStep` to configure a step, for example
`NumericStep("quantile_rtdl", noise=0, random_state=42)`. In the example,
clipping declares that income cannot be negative. Bounds use column indices
and the original units. Apply them only when they describe a rule for the
data. The decoded and clipped arrays are both available for scoring.

To learn bounds from the training table, add `ClipBoundsStep()` before numeric
transforms in a table pipeline.

```python
pipeline = ss.preprocessing.fit_table_pipeline(
    reference, schema, [ss.preprocessing.ClipBoundsStep(), "robust"],
)
encoded = pipeline.transform(real)
decoded = pipeline.inverse_transform(encoded)
```

The step clips decoded numeric values to each column's observed training
minimum and maximum. Encoding leaves values alone. Nulls stay null, and
columns with no observed training values have no fitted bounds.

Use a table pipeline when a step adds a column. For instance, put a
zero-indicator step before scaling so the flag describes the original value.

```python
zero_step = ss.preprocessing.IndicatorStep({
    "income": ss.preprocessing.Indicator("is_zero", boundary="floor"),
})
table_pipeline = ss.preprocessing.fit_table_pipeline(reference, schema, [zero_step, "power", "robust"])
training_table = table_pipeline.training_values

# A generator would emit the same columns as this encoded holdout.
encoded_table = table_pipeline.transform(real)
decoded_table = table_pipeline.inverse_transform(encoded_table)
```

Numeric steps use the schema's numeric columns. The generator emits flags
as binary values. During decoding the indicator step snaps the flagged
values and removes its flag columns. Set `clip=True` on the step to also
apply a declared floor or cap.

Use `AtomIndicatorStep` for several exact values in the same column.
A payout with exact zeros and an exact 1,000-unit cap can use one
categorical flag with states `zero`, `cap`, and `ordinary`.

```python
atom_step = ss.preprocessing.AtomIndicatorStep({
    "income": ss.preprocessing.AtomIndicator("income_state", {"zero": 0, "cap": 1000}),
})
atom_pipeline = ss.preprocessing.fit_table_pipeline(reference, schema, [atom_step, "robust"])
```

A generated `cap` flag snaps the value to 1,000. An `ordinary` flag leaves
the decoded value as it is, so 999.90 stays 999.90. Declare numeric bounds
separately if ordinary values must respect them too.

To discover point masses from the training table, use
`AtomIndicatorStep(min_mass=0.05)`. In each nonconstant numeric column, it
selects exact values that occur at least twice and make up at least 5% of
observed values. For `income`, the new column is `income_state`, with
labels such as `"0.0"`, `"1000.0"`, and `"ordinary"`. The fitted labels
are reused on new data. Put the step before numeric transforms to discover
atoms in the original units.

### Categorical encoding

Use `CategoricalEncodingStep` to encode selected columns and decode generated
values back to their original categories. Select a numeric
column when the generator should sample only its observed training values,
such as package sizes of 1, 2, 5, and 10. Use an atom indicator when only a
few values are discrete and the rest of the column should still be numeric.

```python
train = pd.DataFrame({
    "package_size": [1, 2, 5, 10],
    "region": ["north", "south", "north", "south"],
    "weight": [0.4, 1.1, 2.6, 5.3],
})
schema = ss.TableSchema(numerical=["package_size", "weight"], categorical=["region"])
pipeline = ss.preprocessing.fit_table_pipeline(
    train, schema, [ss.preprocessing.CategoricalEncodingStep(["package_size", "region"]), "standard"],
)
encoded = pipeline.training_values
decoded = pipeline.inverse_transform(encoded)
```

The generator should treat `package_size` and `region` as categorical.
Codes start at zero and follow first appearance in the training data.
Later numeric steps skip the encoded columns, so only `weight` is
standardized here. Nulls pass through. Unseen values at encoding and invalid
codes at decoding raise an error.

Set `max_unique=4` to also select numeric columns with one to four distinct
observed values at that step. The selection is fitted on training rows and
reused on new data. Explicitly named columns are encoded regardless of their
number of distinct values.

The default `encoding="ordinal"` keeps one categorical column per feature.
With `encoding="onehot"`, each selected column is replaced by binary columns
such as `region__0`, `region__1`, and `region__missing`. The decoder requires
exactly one active flag per row in each group.

## Missing values

Required columns must be present. Numeric KS, categorical marginal TVD, and
the spike and shape diagnostics use observed values. Their scores are undefined
if either table has no observed values. Check
`marginal.missing_rate_gap` for differences in how often values are missing.

Numerical spread and association scores can penalize a synthetic table with
fewer than two usable observations. A score is skipped instead if so few could
easily occur by chance: a probability of at least 5% of seeing that many or
fewer. This uses a binomial model with the real table's rate of usable rows and
the number of synthetic rows. The details flag skipped scores.

## Scope

synthscore does not yet include sample-level quality (precision and recall),
detection, downstream utility or privacy metrics.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT
