# Feature availability

SynthScore is pre-alpha research software. The features below are available in
the Python package. The [user guide](user_guide.md) shows how to run them, and
the [metric reference](metrics.md) explains what the scores measure.

## Core diagnostics and reporting

| Use case | Python API |
| --- | --- |
| Compare numerical and categorical distributions and their relationships | `ss.diagnose` provides marginal, joint, and conditional diagnostics. |
| Locate distribution errors | Read the shape, tail, and spike detail tables from `ss.diagnose`. For selected regions or pairs, use `ss.numeric_profiles` and `ss.pair_localization`. |
| Check for exact and near copies | Use `ss.copies` with generator training rows as the reference. |
| Compare runs and cross-validation splits | Use `ss.compare_runs` for repeated runs and `ss.evaluate_samples` for saved split-based samples. |
| Inspect metric coverage | Pass `coverage=True` to `ss.diagnose`, `ss.compare_runs`, or `ss.evaluate_samples`. |
| Generate a PDF | Install the `reporting` extra and use `ss.reporting.write_comparison_report` or `ss.reporting.write_cross_validation_report`. |

Cross-validation PDFs can highlight spike errors and selected structural
patterns. Structural findings are shown by default when the descriptive
screens find a candidate. Set `structural_findings=False` to omit them. These
screens summarize evidence across overlapping folds, so interpret them as
leads for further investigation. The [case studies](../notebooks/case_studies/)
show the kinds of patterns they can surface.

## Experimental diagnostics

| Feature | How to enable it |
| --- | --- |
| Rare levels and their companion slices | `ss.diagnose(..., rare_slices=True)` |
| Higher-order categorical dependencies | `ss.diagnose(..., higher_order=True)` |
| Joint exceedances at finite tail thresholds | `ss.diagnose(..., joint_tails=True)` |
| Predictive utility and classifier two-sample tests | `ss.metrics.predictive` |
| Classifier two-sample tests in comparison PDFs | `ss.reporting.write_comparison_report(..., predictive_c2st=True)` |

Use the experimental diagnostics as follow-up probes and review their sample
support and assumptions. General-purpose manifold diagnostics, automatic
dependency profiling, and continuous conditional-variance diagnostics remain
research areas. See [limitations](limitations.md) for interpretation guidance.
