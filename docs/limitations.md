# Limitations

- SynthScore is an **early-stage research library**. APIs and score names can
  change before a stable 1.0.
- Aggregate scores summarize many cells; always read detail tables
  (`spikes`, `groups`, `pairs`, coverage) before concluding a generator is fine.
- Reference-resampling KS cutoffs and descriptive calibration tables are **not**
  formal hypothesis tests or confidence intervals. Non-significance is not
  equivalence. PDF notes repeat this wording for calibration and permutation
  panels.
- Spike findings select on mean absolute mass / retention gaps and mean positive
  near-spike excess across pooled folds/runs so opposing signed mass errors do
  not cancel a weakness out of view; smear stays excess-oriented. Displayed
  signed gaps use the majority-sign mean when signs disagree, and the report
  flags fold-level sign conflicts with mean absolute mass so instability is not
  hidden.
- Finding **severity ranks within a failure kind for display only**. Do not
  compare severity across spike vs tail vs cluster vs conditional findings, or
  treat it as a calibrated quality score.
- Structural findings in CV PDFs (`structural_findings=True`, default) are
  descriptive screens integrated into reporting, not formal confirmation.
  Persistence uses overlapping CV folds. Discovery assumptions are restrictive:
  cluster geometry uses a supplied two-component GMM plus corridor rule (not
  automatic multimodal search); tail attribution uses a fixed absolute-max
  quantile threshold on selected numeric pairs; conditional screens use a small
  set of declared outcomes and leading categoricals. Broader geometry /
  conditional-variance pilots remain research-only — see [status.md](status.md).
- Missing or undefined components should be read from coverage tables when
  `coverage=True`; do not treat NaN averages as zero error.
- Opt-in rare / higher-order / joint-tail probes can be sparse; insufficient
  conditioning is coverage, not automatic failure.
- Experimental predictive utility and manifold / multiscale geometry work lives
  outside production defaults — see [status.md](status.md).
- Copy checks detect exact/near repeats of training rows; they are not a privacy
  guarantee.
