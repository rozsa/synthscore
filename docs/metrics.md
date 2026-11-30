# Metrics overview

SynthScore groups diagnostics by what they ask. Prefer detail tables over a
single leaderboard number. See the [user guide](user_guide.md) for metric interpretation and examples.

## Core (implemented)

| Family | What it asks | Typical outputs |
| --- | --- | --- |
| Marginal | Do one-column distributions match? | KS, Wasserstein, categorical TVD, missingness |
| Joint | Do pairs match in association and joint mass? | Spearman / Cramér / η MAE, pair TVD |
| Conditional | Do numeric laws given categories match? | Group KS and gaps |
| Point mass | Are exact repeated values kept or smeared? | `spikes` mass / smear / retention |
| Copies | Does synth repeat training rows more than holdout? | Exact / near excess |
| Coverage | Which checks were applicable and valid? | `metric_coverage` when `coverage=True` |

## Opt-in experimental

| Family | Flag | Notes |
| --- | --- | --- |
| Rare levels | `rare_slices=True` | Reference-rare categories; absence can be sampling |
| Higher-order categorical | `higher_order=True` | Triple / conditional TVD; `pair_contrast` ≠ pure interaction |
| Joint tails | `joint_tails=True` | Finite-q co-exceedance; not asymptotic tail dependence |

## Research prototypes (not production defaults)

Predictive utility / C2ST / dependency profiles (`synthscore.metrics.predictive`),
conditional-variance pilots (`conditional_variance_v2/`), and geometry / manifold
benchmarks. See [status.md](status.md).
