# SynthScore

**Pinpoint weaknesses in tabular generative models.**

SynthScore is an open-source Python library for finding which features,
relationships, or regions a generator fails to reproduce and checking whether a
model change fixes the problem.

[Quickstart](#quickstart) · [Case studies](#case-studies) · [Sample reports](#sample-reports) · [User guide](docs/user_guide.md)

## Why diagnose generator failures?

An aggregate score can tell you that a run improved while leaving the next
decision open. In a 15-split TabPFN v3 experiment, the model generated only
**52% of the expected exact zeros** for a simulated payment amount. Adding an
explicit indicator brought that to **104%**, while CRPS rounded to **0.262**
with either setting. If zero means no payment, exact-zero frequency is the
behavior to track. [Benchmark results](notebooks/case_studies/README.md#tabpfn-benchmark)

The same issue comes up when comparing checkpoints. In the tail-attribution
example, overall Pearson improves because the extreme values line up better,
while the relationship among typical rows barely changes.
[Tail-attribution notebook](notebooks/case_studies/02_tail_attribution.ipynb)

## Quickstart

From a checkout with Python 3.10 or later, run the self-contained example:

```sh
python -m pip install -e .
python examples/quickstart.py
```

The example simulates a payment amount, where zero means no payment. We draw
a reference sample to identify common exact values, a holdout to measure their
frequency, and a candidate sample whose zeros we replace with small positive
amounts.

For your own pandas DataFrames, define the schema and inspect the spike table:

```python
import synthscore as ss

schema = ss.TableSchema(numerical=["payout"])
report = ss.diagnose(holdout, synthetic, schema, reference=reference, full=True)
print(report.details["spikes"].to_string(index=False))
```

In the simulation, KS flags a distribution gap. The spike table locates it
at **exactly zero**, where the candidate has a **36.6 percentage-point
deficit**, and just above zero, where it has **33.9 points of excess mass**.

![Payment distributions and signed mass gaps near zero](docs/assets/point_mass_smearing.png)

### Rank weaknesses

```python
findings = ss.rank_weaknesses(report, top_k=3)
print(findings[["family", "rank", "columns", "region", "severity"]])
```

Rankings use discrepancies from the holdout within each diagnostic family.
For a comparison or cross-validation report, pass `generator="candidate"`
and optionally `baseline="baseline"` for differences on matched runs.
Use `coverage=True` during evaluation to include pair support counts.

## Case studies

| Notebook | What SynthScore helps investigate |
| --- | --- |
| [01 · Exact-zero smearing](notebooks/case_studies/01_exact_zero_smearing.ipynb) | Follow the payment example from KS screening to spike localization. |
| [02 · Tail attribution](notebooks/case_studies/02_tail_attribution.ipynb) | Find out whether a Pearson gain came from typical rows or the extremes. |
| [03 · Cluster geometry](notebooks/case_studies/03_cluster_geometry.ipynb) | Find a feature pair worth inspecting and distinguish between-group leakage from changes in group frequency. |
| [04 · Conditional variance](notebooks/case_studies/04_conditional_variance.ipynb) | Check whether similar overall spread hides lost differences between groups. |

## Sample reports

- [Point-mass smearing (PDF)](examples/reports/point_mass_smearing.pdf) shows an exact-value deficit and excess nearby mass.
- [Comparing generators (PDF)](examples/reports/compare_generators.pdf) compares two configurations across matched seeds.

Generate both reports from a checkout:

```sh
python -m pip install -e '.[reporting]'
python examples/point_mass_smearing.py
python examples/compare_generators.py
```

## Documentation

SynthScore is pre-alpha research software. The structural and predictive
probes are experimental. See the [feature status](docs/status.md) and
[limitations](docs/limitations.md) for scope and interpretation.

- [User guide](docs/user_guide.md) covers the API, matched comparisons, and reporting.
- [Metric reference](docs/metrics.md) lists the diagnostic families and definitions.
- [Changelog](CHANGELOG.md) tracks changes across revisions.

To run the tests, install with `python -m pip install -e '.[dev]'` and run
`python -m pytest -q`.

## Citation and license

Cite SynthScore using [CITATION.cff](CITATION.cff). Released under the [MIT license](LICENSE).
