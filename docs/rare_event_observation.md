# Rare-event observation and coverage

Opt-in API: `synthscore.metrics.rare_slices` and `diagnose(..., rare_slices=True)`.
Implementation: [`src/synthscore/metrics/rare_slices.py`](../src/synthscore/metrics/rare_slices.py).

This note records **statistical interpretation**. The four-way classification is a
standard presence–absence distinction on evaluation counts. It is more informative
than a binary present/missing flag, but it is **not** a novel statistical method and
it does **not** by itself solve rare-event calibration.

## Defining rare levels

Rare categorical levels are identified on a **definition** table: a separate
reference when supplied, otherwise the real evaluation table. A level is eligible
when its definition mass is in `(0, max_mass]` (default `0.05`). Missingness is
handled by the marginal/missing metrics and is excluded here.

## Observation classes

For each reference-rare level, counts in the real and synthetic **evaluation**
samples are classified as:

| Observation | Real count | Synthetic count | Meaning |
| --- | --- | --- | --- |
| `real_only` | Positive | Zero | Seen in real evaluation, absent from synthetic |
| `unobserved` | Zero | Zero | Neither evaluation sample provides direct frequency evidence |
| `synth_only` | Zero | Positive | Seen in synthetic evaluation, absent from real evaluation |
| `both_observed` | Positive | Positive | Frequency comparison possible with positive counts on both sides |

These classes describe **observed sample support**, not population-level
distributional differences.

- `real_only` is a **candidate** rare-event reproduction failure, not established
  generator loss. A perfect generator can omit a rare category by chance.
- `synth_only` does **not** mean the generator invented a category. Eligible
  levels were discovered on the definition/reference table; they may simply be
  missing from the real evaluation draw.
- `unobserved` means both evaluation samples missed the level; it is not a
  quality score by itself.

### Separate discovery reference

The four-way classification is most useful when rare levels are defined on a
**separate discovery reference**. If the real evaluation table itself is the
definition table, every selected level necessarily has a positive real count, so
`unobserved` and `synth_only` cannot occur for those levels. Only `real_only` and
`both_observed` remain possible.

## Scores and context (three layers)

SynthScore separates observation, effect size, and statistical evidence:

| Layer | What is reported |
| --- | --- |
| Observation | `observation` on `rare_levels`; aggregates in `rare_context` |
| Effect size | Signed/abs mass gaps; `rare.mean_abs_gap`, `rare.max_abs_gap` |
| Statistical evidence | Descriptive null tables when `n_resamples≥20`; formal count-based or permutation tests remain open |

### Missed rate (descriptive coverage)

\[
\text{missed rate}
= \frac{\#\{a : c_r(a)>0,\; c_s(a)=0\}}{\#\{a : c_r(a)>0\}}.
\]

Only reference-rare levels with a positive **real evaluation** count enter the
denominator. Levels absent from both samples are **not** counted as misses; their
share appears as `unobserved_rate` in `rare_context` (not a ranking `ScoreSpec`).

Missed rate and `rare.level_coverage` are valid **descriptive, sample-size-dependent**
coverage statistics. They are **not** unbiased measures of generator failure.
Their expectation under a perfect generator depends on synthetic sample size and
category probabilities; the denominator set also depends on real sample size.

### Sampling limitations

Even when real and synthetic distributions are identical, rare categories may be
absent from either evaluation sample. For a category with population probability
\(p\), under independent draws,

\[
P(N=0)=(1-p)^n.
\]

Example: \(p=0.01\), \(n=100\) gives \(P(N=0)\approx 36.6\%\). A perfect generator
producing 100 rows can therefore yield a nonzero missed rate whenever the real
evaluation sample happens to contain that category and the synthetic sample does
not.

### `low_power` and calibration

`low_power` flags levels whose **expected** count under the definition mass is
below `low_power_expected` on **either** the real or the synthetic evaluation
size. It is a support warning, not a significance test.

Optional `n_resamples≥20` adds descriptive matched-size null summaries
(`rare_calibration`) for missed rate and mean absolute gap. That is still not a
formal hypothesis test with multiplicity control. Stronger count-based or
permutation evidence remains a separate extension.

### Relation to other coverage metrics

Unlike aggregate category coverage or TVD, this path (1) selects levels on a
reference mass threshold, (2) localizes signed mass gaps per rare level, and
(3) separates real-only absence from both-absent sampling. Companion-slice TVD
(`rare.slice_tvd`) further characterizes structure **inside** rare levels when
counts allow. TabGenEval-style recovery over rare observed slices addresses a
related detection question; SynthScore’s emphasis here is localization and
explicit observation classes.

## Promotion guidance

Keep rare diagnostics **opt-in** until sample-size-aware calibration is validated
more broadly. Do not let observation labels or missed rate independently determine
generator quality rankings. Document these limitations in any default-path
proposal.
