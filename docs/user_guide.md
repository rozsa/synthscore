# SynthScore user guide

API reference for installing SynthScore, running diagnostics, comparing
generators, and writing PDF reports. For a short project introduction, see the
root [README.md](../README.md). Implemented vs experimental features:
[status.md](status.md). Limitations: [limitations.md](limitations.md).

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

The cutoff estimates how large the KS distance can be from sampling variation
alone. By default, `diagnose` calculates it as follows:

1. Draw two samples with replacement from the reference. Their sizes match the
   numbers of non-missing values in the real and synthetic data being compared.
2. Compute the KS distance between the two samples.
3. Repeat this 199 times and take the 95th percentile of the distances.

If you don't pass `reference`, the samples are drawn from `real`.

Some data is too small for a cutoff. Calculating one takes at least 20
non-missing values in the reference, and at least 2 each in the real and
synthetic data. Without a cutoff, any KS distance above zero gets detailed
checks. If the real or synthetic data has no values to compare, there is no KS
distance and no detailed checks.

With `full=True`, `diagnose` skips the cutoffs, runs detailed checks on every
numerical column, and reports all available details. The aggregate scores are
the same either way.

`report.details["spikes"]` has one row per detected value. A negative
`mass_gap` means the generator produced that exact value less often than the
real data. The table appears only if at least one column gets detailed checks.
Pass `follow_up_columns` to force spike and shape detail for named numeric
columns; those checks are marked `evaluated_shared`.

## Copy checks

A generator that repeats its training rows can score very well on every
distribution score. These checks compare how often synthetic rows copy training
rows with how often held-out real rows do:

```python
report = ss.copies.evaluate(real, synthetic, schema, reference=reference)
print(report.scores)
print(report.details["copies"])
```

`reference` holds the generator's training rows, and `real` holds rows that the
generator never saw. `diagnose` runs these checks whenever you pass a
`reference`. `evaluate_samples` compares with each split's held-out rows, also
when you give a `target`.

| Score | Meaning |
|---|---|
| `copies.exact_excess` | Share of synthetic rows identical to a training row, minus the same share for held-out rows |
| `copies.near_excess` | The same for near copies: rows at least as close to a training row as the closest 5% of held-out rows |

Lower is better. A score is 0 when synthetic rows copy no more often than
held-out rows. A generator that does not copy can still score slightly above 0
by chance.

The held-out rate matters because, with few distinct values, many fresh rows
match a training row too. It also limits the score. For example, if 20% of
held-out rows count as copies, even a table made only of copies can score at
most 0.8. A score is undefined with fewer than two columns, or when every
held-out row already counts as a copy.

The distance between two rows is the average of the distances in each schema
column:

| Column values | Distance |
|---|---|
| Numbers | Absolute difference divided by the training range |
| Categories | 0 if they match, 1 if they differ |
| Missing in one row only | 1 |
| Missing in both rows | 0 |

The details also include a distance ratio: the median distance from synthetic
rows to their closest training row, divided by the same median for held-out
rows. A ratio well below 1 points to copying.

By default, at most 2,000 synthetic and 2,000 held-out rows are scored, against
every training row. To change this, call `ss.copies.evaluate` with `max_rows`.
`diagnose` and `evaluate_samples` use the default.

In cross-validation reports, an error of 0 counts as 100% lower than even a tiny
one, so check the error difference or set a `negligible` limit.

These checks find rows that were repeated or barely changed. A copy altered
further than that can pass, and a low score does not show that data is private.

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

The report starts by drawing each column's target and generated distributions
over each other. Numeric columns show the share of rows at or below each value,
so a repeated value appears as a jump. Categorical columns show the share of rows
in each category. All runs are pooled.

It then shows the mean and sample standard deviation across runs for each
available score and numeric diagnostic. Within each section, plots with the
largest differences between series come first. For this order, each difference
is measured relative to the variation across runs. If every run has the same
holdout value, the report draws it as a dashed line on the matching generated
plot. Dotted lines mark the perfect value on signed gap and retention plots.

Set `skip_perfect=True` to leave out some plots:

- score and gap plots that are perfect in every run;
- other diagnostic plots that show the same value in every run. A plot of
  generated values must also match the holdout to be left out.

The end of the report lists what was left out or undefined. It also lists text
and true/false fields.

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

Each split's training rows set the tail cutoffs and point masses. Results are
averaged in this order:

1. Average the seeds within each split.
2. Average the splits within each repeat.
3. Average the repeats. This gives the results in `summary`.

`repeat_std` is the standard deviation of the repeat averages. It is not an
uncertainty range for new data. Splits reuse the same rows, so do not treat
them as independent in a significance test.

By default, each split is scored against its held-out rows. If you know the
true process, for example in a simulation, you can score against it instead.
Pass a large sample from it as `target`: a table with `repeat`, `fold` and the
schema columns, drawn independently of the models. Do not compare scores
across different targets, because some scores are scaled or binned using the
target table.

The `row` column links a generated row to the input it was generated for:

- **Rows generated for particular inputs:** include `row`, in both samples and
  `target`. Per-input scores require it. In `target`, draw the same number of
  rows for each held-out input. The library can only check this if `row` is
  there.
- **Whole generated tables:** leave `row` out.

To see how the true process itself scores at the models' sample size, also add
samples of that size from it to `samples`.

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
detailed gaps. They compare models by **error**: the distance from the perfect
value, such as 0 for a gap or 1 for a ratio. A model's average error is
calculated in steps:

1. Measure the error of each run.
2. In each split, average over the runs.
3. In each repeat or custom group, average over its splits.
4. Average over the repeats or groups.

Each repeat or group counts equally in the last step, so a split in a smaller
group carries more weight.

Each table row compares the two models with the lowest and highest average
error for that measure. It shows:

- every series' average error;
- how many splits each of the two compared models won, counting every split
  once;
- the difference between their average errors;
- that difference as a percentage of the higher error.

The report orders rows and plots by the percentage, largest first. This order
is not a significance test or a measure of importance: measures have different
units.

Some splits may have no score:

- **None of the compared models has a score:** the split is left out of that
  table row and plot. Both show how many splits they use.
- **Only some of them have a score:** the split stays in. A model without a
  score has no finite average, so it ranks as the worst. When it is compared
  with a model that has a score, the other model wins the split.

To mark differences too small to matter for your use, set a limit for each
measure in its own units. Rows below their limit are listed last. There are no
limits by default.

```python
ss.reporting.write_cross_validation_report(
    report, "report.pdf",
    negligible={"spikes.mass_gap": 0.01, "marginal.num_ks": 0.005},
)
```

After the summary tables, the report plots each column's distributions as the
comparison report does, with all splits and runs pooled. Scores are still
computed split by split.

In the score and gap plots, each small dot is one split, averaged over seeds, and
a short horizontal mark is the average. Detailed gap dots keep their sign, so runs
that miss in opposite directions can average to zero there, while the summary
tables still count both errors. Each type of measure has a minimum y-axis range,
so that tiny values do not fill the plot. Set `skip_perfect=True` to leave out
plots that are perfect in every split.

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
the baseline.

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
| `per_input.brier` | Brier score of each input's generated categories, divided by the Brier score of the training class rates. 1 means no better than the marginal rates and 0 is perfect. It is the fair form, so it does not depend on the number of draws. Missing is its own level |
| `per_input.atom_error` | Difference between generated and target rates of each point mass found in training, input by input. Needs several target samples per input. It includes sampling noise, so compare it with a true-process baseline |

CRPS and the point-mass error cover numerical columns. The Brier score covers
categorical columns, and `per_input_categorical` lists it per column, raw and
scaled. CRPS skips columns that are constant in training, and the Brier score
skips categorical columns with one training level. The point-mass error covers columns with a point mass in training and
several target samples per input. A model's score is undefined if the model
cannot be scored on one of the covered columns.

### Summarize a benchmark across datasets

Use `ss.reporting.summarize_benchmark(scores, baseline="reference")` with
one value per dataset, generator, and metric. Reduce seeds and folds within
each dataset first. Include missing values for unscorable datasets so the
report can show coverage. Add a `family` column for a family breakdown.

The main summary compares continuous effects on matched datasets, with equal
weight per dataset. The dataset table contains the individual pairs, including
unscorable pairs. Pass `screens` with columns `dataset`, `generator`, `rule`,
and `flag` to add sensitivity counts. A rule identifies one cutoff configuration,
and a true flag indicates failure. Missing flags mark ineligible datasets.
These counts are descriptive and are reported separately from effect sizes.

For recurrence of diagnostic types, pass one diagnosis report per dataset to
`ss.reporting.summarize_weaknesses`:

```python
reports = {
    name: ss.diagnose(real, synth, schema, reference=reference,
                      rare_slices=True, higher_order=True, joint_tails=True)
    for name, (real, synth, schema, reference) in benchmark.items()
}
recurrence = ss.reporting.summarize_weaknesses(reports)
print(recurrence.summary)
print(recurrence.dataset_findings)
```

Each dataset contributes its strongest localized finding once per diagnostic
family, so datasets with many columns do not dominate. The summary leads with
per-dataset severity, but selecting the maximum can favor datasets with more
eligible findings; inspect `n_findings` and support, and run the same screens on
each dataset. If you need threshold counts, pass a predeclared
`min_severity` mapping with a threshold for each diagnostic family you want to
count. Thresholds and severity scales are family-specific; do not compare
severity across families. Positive-gap rates are descriptive, not evidence of
recurrence or statistical significance. Reduce repeated samples or seeds within
each dataset before calling the function.

Use `ss.reporting.write_benchmark_report(report, "benchmark.pdf")` to render
the matched summary, individual dataset effects, optional family breakdown,
and threshold sensitivity. Install the `reporting` extra for PDF rendering.

### Screen for narrow continuous clumps

Pass `continuous_clumps=True` and an independent `reference` table to
`diagnose` or `compare_runs`. The `continuous_clumps` detail table fixes value
bounds and quantile levels on the reference, then compares holdout and
generated mass, center, and width. Use `rank_weaknesses` to inspect the gaps
across runs. This is a descriptive density screen.

The whole-column window defaults to 10% of observed reference rows. Pass
`continuous_clumps={"column_mass": 0.02}` to look for smaller clumps in a large
table. Reference windows require 10 distinct values by default. The mapping
also accepts `group_mass`, `min_count`, `min_window_count`, and
`max_relative_width` from `ss.numeric_profiles.clumps`. A shift in quantile width
can also reflect a change in which values occupy that quantile interval.

### Compare two models on the same inputs

Use `ss.per_input.compare` when both models produce multiple draws for each
held-out input. Index each outcome and draw by its input label. Optional slices
use the same labels.

```python
deltas = ss.per_input.compare(
    holdout, candidate_draws, baseline_draws, schema,
    reference=training, slices={"rare_group": rare_group_input_labels},
)
```

The table compares CRPS and predictive rank calibration by numerical column,
the scaled Brier score by categorical column, plus joint energy and variogram
scores. Both model means use the same scorable inputs and
the table reports coverage before and after matching. Negative score deltas
favor the candidate. Rank calibration deltas are signed shifts, and zero is the
target for either model's tail excess and imbalance.

Intervals are approximate and pointwise. They assume independent inputs,
condition on the supplied draws and reference, and do not adjust across the
metrics or slices inspected.

The table also gives each model's own mean score with its own interval
(`candidate_ci_lower`, `candidate_ci_upper`, `baseline_ci_lower`,
`baseline_ci_upper`). Both models are scored on the same inputs and inputs differ
in difficulty for both, so the two scores usually move together. The paired
interval of the difference is then narrower than either own interval, and
overlapping own intervals do not make the models indistinguishable. Use the
paired `ci_lower` and `ci_upper` to compare the models.

Plot the table with `ss.reporting.plot_paired_deltas`. For each score it draws two
panels side by side, one row per column, each with its own key above the figure.
The left panel shows each model's own score with its interval (candidate in blue,
baseline in amber). The right panel shows the paired difference: each mean
difference is a point and its interval is a bar. A row is green when the whole
interval lies below zero (the candidate scores lower, which is better) and red
when it lies above zero. It is grey when the interval includes zero or is
unavailable. The two sets of colours differ on purpose, so a model colour is never
read as a verdict. An interval of zero width is labelled "zero spread". The figure
is a reading of the supplied intervals, so it carries the same limits as the table.

```python
fig = ss.reporting.plot_paired_deltas(deltas, candidate="DiT", baseline="TabPFN")
fig.savefig("paired_deltas.png")
```

By default it draws the scores where lower is better (CRPS, Brier, energy,
variogram). A score with no scorable row is named in the footer, not drawn. Pass
`slice=` to pick a slice and `metrics=` to choose scores, including the signed
tail scores, which are drawn in grey.

### More plots

All of these draw from tables the library already produces, so the figure shows the same numbers as the
scores, and all follow `paper_style` (see below).

```python
R = ss.reporting
R.plot_association_heatmaps(report)                       # joint details["pairs"]: real, synthetic, difference
R.plot_ecdf_comparison(real, {"DiT": a, "TabPFN": b}, schema)   # empirical CDFs, KS gap marked
R.plot_category_shares(real, {"DiT": a, "TabPFN": b}, schema)   # level shares and TVD per categorical column
R.plot_rare_levels(rare_report)                           # rare_slices details["rare_levels"], log shares
R.plot_joint_tails(tail_report, mode="reference")         # joint_tails details["joint_tail_pairs"]
R.plot_paired_summary(per_table, candidate="DiT", baseline="TabPFN")  # many tables: dataset, metric, delta
```

For a whole benchmark, pass the report of `summarize_benchmark` straight in (this is the figure for a paper):

```python
report = ss.reporting.summarize_benchmark(scores, baseline="TabPFN")
with ss.reporting.paper_style("double"):
    fig = ss.reporting.plot_paired_summary(report, generator="DiT")
ss.reporting.save_figure(fig, "benchmark.pdf")
print(fig.synthscore_note)            # for the caption: counts of tables won per score
```

To summarise the per-input comparison over many tables instead, reduce each table first with
`ss.reporting.per_table_deltas({name: compare_table, ...})`, which averages the columns with equal weight.

`plot_paired_summary` takes one row per table and score (`dataset`, `metric`, `delta`, and optionally
`ci_lower`, `ci_upper`). Its bottom row is the mean over tables, each weighted equally, with a t-interval
across tables: it speaks about tables like yours, not about any one of them. Association cells of different
pair kinds (Spearman, Cramér's V, correlation ratio) are on different scales, so compare cells of one kind.

### Figures for a paper

Every figure helper (`plot_paired_deltas`, `plot_score_overview`, `plot_rank_histograms` and the structural
plots) draws the screen look by default. For a paper, wrap the calls in `paper_style` and save with
`save_figure`:

```python
import synthscore as ss

with ss.reporting.paper_style("column"):  # "column" 3.4 in, "text" 5.5 in, "double" 7.0 in, or inches
    fig = ss.reporting.plot_paired_deltas(table, candidate="DiT", baseline="TabPFN")
ss.reporting.save_figure(fig, "paired.pdf")  # TrueType fonts, vector
print(fig.synthscore_note)  # the explanation, for the caption
```

The figure is drawn at the page width, so type sizes are the sizes on the page (nothing under 6 pt), on a
white background with a colour-blind-safe palette. Position relative to the zero line carries the verdict
as well as colour, so greyscale prints read correctly. Pass inches if your template's width differs.
The paired plot keeps only the difference panel below 5 inches; the score overview needs at least 5.

### Example benchmarks

Both use a simulated payout with a known process. Each script has a `generate`
command that saves samples and a `report` command that reads them.
`generate` needs `tabpfn` and the model files. See the top of each script for
usage.

- **Whole tables (experimental):**
  [`benchmarks/tabpfn_order.py`](../benchmarks/tabpfn_order.py) generates every
  column with the unsupervised sampler from `tabpfn-extensions`, which follows
  the table's column order. It tests whether generating the payout before or
  after the other two columns changes the results, for TabPFN v2 and v3.
- **Prediction from known inputs:**
  [`benchmarks/tabpfn_payout.py`](../benchmarks/tabpfn_payout.py) generates only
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

See the comparisons with [SDMetrics](comparison_with_sdmetrics.md) and [TabGenEval](comparison_with_tabgeneval.md).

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
labels are excluded. There is no aggregate score.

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

To run just the grid checks,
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
- `quantile` maps values according to their rank in the training data, to a
  normal distribution by default. Set `output_distribution="uniform"` to get
  ranks between 0 and 1 instead. Tied values share their average rank
  (midrank). Values between training values are interpolated, and values
  beyond the fitted range map to the endpoints.
- `quantile_rtdl` is a variant that fits on fewer quantile points and
  standardizes the resulting normal scores. While fitting those points, it
  adds a small amount of random noise (Gaussian jitter) to the values. No noise
  is added when transforming, so equal inputs still get equal scores. Set
  `random_state` for repeatable fitting, or `noise=0` to turn the noise off.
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

In this example, clipping declares that income cannot be negative. Bounds use
column indices and the original units.

Pass a `NumericStep` to configure a step, for example
`NumericStep("quantile_rtdl", noise=0, random_state=42)`.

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

A numerical column or pair may have fewer than two usable synthetic
observations, too few to compute its spread or association scores.
`synthscore` then checks whether chance could explain the shortage. It assumes
each synthetic row is usable at the same rate as in the real table, and finds
the probability of getting that few usable rows or fewer.

- If the probability is at least 5%, the affected score skips that column or
  pair, and the details flag it.
- Otherwise, the synthetic table is penalized wherever the real data allows the
  score to be calculated:

| Score | Penalty |
|---|---|
| Wasserstein distance and mean shift | Infinite |
| Standard deviation, IQR and tail-range gaps | 1 |
| Pairwise association | The synthetic association counts as 0 |

## Scope

synthscore does not yet include sample-level quality (precision and recall),
detection, downstream utility or privacy metrics. The copy checks are not a
privacy test.

## Metric coverage

Pass `coverage=True` to `diagnose`, `compare_runs`, or `evaluate_samples`
to see how many marginal columns and conditional groups each metric could
score. The real target defines what applies. Conditional tail metrics also
need a real reference cutoff. Legacy scores keep their existing values.

PDFs highlight incomplete coverage as **valid / applicable** or
**matched / applicable**. Use `report.coverage` for per-run counts in a
comparison. With a baseline, `report.coverage_paired` gives differences on
shared valid rows and matched seeds. For cross-validation, use
`report.paired_coverage(baseline)`. Match seeds only for genuinely paired runs.
`compare_runs` and `evaluate_samples` use KS screening by default. If any
run triggers numeric follow-up for a column, that column's shape and spike
detail are computed for every run in the comparison (status
`evaluated_shared` when that run alone would have skipped). Pass
`full=True` to skip screening and compute all numeric detail.

## Localized diagnostics

Select a pair or numeric column to see where its discrepancy comes from:

```python
report = ss.diagnose(
    real, synthetic, schema, reference=reference,
    pair_partition="atom_aware_v1",
    localized_pairs=[("income", "occupation")],
    profile_columns=["income"],
)
report.details["joint_cells"]
report.details["wasserstein_regions"]
```

Signed cell contributions sum to pair TVD on the fitted partition. Rank-region
contributions sum to empirical Wasserstein distance. The legacy scores keep
their original definitions.

Set `pair_tvd_resamples=199` for descriptive bootstrap ranges. Sparse references
can understate sampling noise. Set `pair_permutations=999, exchangeable=True`
only when the evaluation rows are exchangeable conditional on an independent
reference. These p-values are unadjusted.

### Experimental predictive diagnostics

A standalone, opt-in research prototype is available as `synthscore.predictive`
(`c2st` and `utility`). It does not change the existing diagnostic/report defaults.
Permutation p-values require `exchangeable=True` and are refused when duplicate /
near-duplicate train–test contamination is detected (override only with
`allow_dependent_rows=True`). AUC is a discovery pointer, not a quality grade.

For one reconstruction per input, use `ss.predictive.c2st(..., paired=True)`
with the same unique input IDs as both DataFrame indexes. The classifier split
keeps each original and its reconstruction together. Evaluate separate draws
as separate runs. To refit after dropping a feature, repeat the call with a
reduced schema and the same seed, row order and sample sizes. Paired mode
reports descriptive AUC and importance.

For descriptive cross-validation on saved tables, create the classifier folds
once and reuse them across checkpoints:

```python
splits = ss.make_splits(min(len(real), len(synthetic)), folds=3, repeats=2)
report = ss.predictive.c2st(real, synthetic, schema, learners=("forest",), splits=splits)
```

Keep row order and sample sizes consistent across comparisons. For one
reconstruction per input, also pass `paired=True` to align rows by input index.
`report.per_fold` contains the individual classifier scores. `report.scores`
averages fold AUCs within each repeat and then averages the repeats. This differs
from computing one AUC over pooled out-of-fold predictions. Permutation p-values
are available only with the single holdout protocol.

To append an experimental C2ST page to a comparison PDF (still off by default):

```python
ss.reporting.write_comparison_report(
    report, "compare.pdf", predictive_c2st=True,  # schema from report.schema
)
# Optional: predictive_c2st={"n_permutations": 199, "exchangeable": True, "by_seed": True}
```

The appendix is experimental. Review the [interpretation guidance](limitations.md)
before enabling permutation p-values.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT
