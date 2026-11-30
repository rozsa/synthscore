# Case studies

**Find, localize, and understand weaknesses in tabular generative models.**

These notebooks are controlled experiments motivated by practical generator
failures. Each starts from a familiar score or plot, then shows what a more
targeted SynthScore check adds — and where the conclusion stops.

[Main README](../../README.md)

> Structural probes in notebooks 02–04 are experimental (descriptive screens,
> not formal confirmation). Fixtures live in
> [benchmarks/localization](../../benchmarks/localization/).

## Notebooks

| Notebook | Research question | What the diagnostic adds |
| --- | --- | --- |
| [01 — Exact-zero smearing](01_exact_zero_smearing.ipynb) | Where did the exact zeros go? | Exact-zero deficit and nearby excess after KS flags a gap (`compare_runs` shares follow-up across models). |
| [02 — Tail attribution](02_tail_attribution.ipynb) | Where did the Pearson gain come from? | Central vs overall Pearson and an exact regional split of the early→late change. |
| [03 — Cluster geometry](03_cluster_geometry.ipynb) | Are the two groups still separate? | Wide-table pair screen, then bridge mass vs minority-core frequency under a fixed reference fit. |
| [04 — Conditional variance](04_conditional_variance.ipynb) | Did the group structure survive? | Report `cat_tvd` / `num_ks` screens, then common-weight within/between variance and a frequency-shift negative control. |

## Why these examples?

### Exact values can disappear while an aggregate score barely moves

[Notebook 01](01_exact_zero_smearing.ipynb) isolates exact-zero smearing.
KS rises, and the spike details locate the deficit at zero and the excess
just above it. The TabPFN benchmark below shows why preserving exact values
matters in a trained model.

### A better correlation can hide an unchanged bulk dependency

[02](02_tail_attribution.ipynb): mean overall Pearson moves from **0.261** to
**0.358** (reference **0.400**), while central Pearson stays near **0.05**
(reference **0.339**). Almost all of the gain is in the tails.

### Similar Pearson / KS can hide between-mode leakage

[03](03_cluster_geometry.ipynb): overall association can look right while rows
fill the gap between clusters, or while only mode frequencies change. Localized
bridge and minority-core mass separate those failures.

### Similar marginals can hide lost conditional structure

[04](04_conditional_variance.ipynb): late can look better on `y` KS while
retaining little between-group variance under common weights; `freq_shift` can
look worse on KS / `cat_tvd` while keeping conditional structure. Marginal
screens alone are the wrong ranking for that choice.

## TabPFN benchmark

Across 15 splits, TabPFN v3 generated simulated payments with exact values
at zero (no payment) and 1,000 (the cap). The experiment compared direct
regression with a configuration that predicts whether a payment is zero,
capped, or in between before sampling an amount. [Benchmark script](../../benchmarks/tabpfn_payout.py)

| Metric | Direct regression | With an explicit spike indicator |
| --- | ---: | ---: |
| Exact-zero retention | 52% | 104% |
| Exact-cap retention | 56% | 92% |
| KS distance | 0.186 | 0.0374 |
| Per-input spike error | 0.179 | 0.0518 |
| Per-input CRPS (rounded) | 0.262 | 0.262 |

Retention is the generated frequency divided by the reference frequency
for that exact value. The indicator recovered much of the missing mass
at both values while rounded CRPS stayed the same.

## Run locally

From the repository root:

```sh
python -m pip install -e '.[reporting]'
python -m pip install notebook
jupyter notebook notebooks/case_studies/
```

The notebooks load the package and fixtures from this checkout.

## Verification note

`python -m pytest -q` last recorded **346 passed** after the shared
`compare_runs` follow-up change. Re-run notebooks after pulling; figures and
printed tables are sample-specific under the fixed seeds in each notebook.
