# Changelog

All notable releases will be listed here.

## Unreleased

- `rank_weaknesses`: descriptive prioritization of localized findings from a
  diagnose, comparison, or CV report, ranked within each diagnostic family.
  Optional baseline comparison reports excess severity on matched runs; support
  counts need `coverage=True` for pair metrics.
- `reporting.summarize_benchmark` / `write_benchmark_report`: paired
  dataset-level effect summaries with equal weight per dataset, optional family
  breakdown and threshold-sensitivity counts, plus PDF rendering.
  `BenchmarkReport.consistent_effects` selects descriptive majority-direction
  highlights (not significance tests).
- `reporting.summarize_weaknesses`: across-dataset recurrence of the strongest
  localized finding per diagnostic family, with optional predeclared
  `min_severity` thresholds.
- `continuous_clumps`: opt-in screen (`diagnose` / `compare_runs`, or
  `numeric_profiles.clumps`) for narrow continuous reference windows; compares
  fixed-window mass and fixed-quantile center/width. Descriptive density screen
  only.
- `per_input.brier`: fair multiclass Brier score of each input's categorical
  draws, divided by the Brier score of the training class rates. Added to
  `per_input.evaluate`, `per_input.compare`, and the `per_input_categorical`
  detail table. Constant training columns are left out.
- `per_input.energy` / `per_input.variogram`: joint numerical scores over
  complete vectors (fair energy; bias-corrected variogram). Detail table
  `per_input_joint`; also in `per_input.compare`.
- `per_input.compare`: paired candidate-vs-baseline deltas with approximate
  pointwise intervals on shared inputs, optional named slices, and arm-mean
  intervals (`candidate_ci_*`, `baseline_ci_*`).
- More plots, all drawn from the library's own detail tables and all aware of `paper_style`:
  `plot_association_heatmaps` (real, synthetic and synthetic-minus-real association of every column pair,
  from `joint` details), `plot_ecdf_comparison` and `plot_category_shares` (standalone marginal comparisons
  for one or several models, with the KS statistic and TVD), `plot_rare_levels` (rare-level shares on a log
  scale, absent levels on a labelled 0 line, from `rare_slices` details), `plot_joint_tails` (real against
  synthetic tail dependence per pair, from `joint_tails` details) and `plot_paired_summary` (paired
  differences over many tables, one row per table, with the mean over tables and its t-interval).
- `plot_paired_summary` takes a `summarize_benchmark` report directly (its matched per-dataset error
  differences, ties in grey, `generator=` to pick the candidate), and `per_table_deltas` reduces
  `per_input.compare` results to one equally weighted difference per table.
- Paper figures now have an even 0.05 inch margin on all four sides at the exact requested width, and
  panels are laid out without empty cells where a tidier layout exists (four panels go two by two).
- `reporting.paper_style(width)` and `reporting.save_figure`: draw every figure helper for a paper. Inside
  `with paper_style("column" | "text" | "double" | inches):` figures are drawn at the page width (3.4, 5.5 or
  7.0 in), with no text under 6 pt, a white background, the Okabe-Ito colour-blind-safe palette, a serif font
  that ships with Matplotlib, and short axis wording. The explanatory footer is not drawn; it is stored as
  `figure.synthscore_note` for the caption. `save_figure` writes PDF/SVG/PNG with TrueType fonts embedded
  (Matplotlib's default is Type 3, which many journals reject). `plot_paired_deltas` drops the per-model
  panel below 5 in; `plot_score_overview` refuses figures narrower than 5 in.
- `reporting.plot_rank_histograms`: rank histogram of the observed values among each input's draws, one panel
  per numerical column, with a pointwise band and the bottom/top-fifth rates of `per_input_calibration`.
- `reporting.plot_score_overview`: one row per score and one dot per model, grouped by score family. Each dot
  is the model's distance from the score's ideal, as a share of the library's typical range for that score,
  so left is always better. Exact values are printed per model, an optional real-vs-real floor is drawn as a
  tick, and scores nobody has a value for are named in the footer.
- `reporting.plot_paired_deltas`: figure of a `per_input.compare` table—one row
  per column; each score shows both arms with intervals (blue and amber)
  beside the paired difference (green, red or grey by whether it clears zero),
  each side with its own key. Unscorable scores are named in the footer.
- `joint_tails.paired_inference` (experimental): simultaneous
  multiplier-bootstrap uncertainty for paired fixed-reference co-exceedance
  gaps across a prespecified family of directions, sides, and quantiles.
- `predictive.c2st`: `paired=True` keeps matched input reconstructions together;
  optional `splits` from `make_splits` for descriptive classifier CV
  (`per_fold` scores). Permutations stay single-holdout only. Cross-table exact
  overlap joins the dependence guard. CV reports can append a descriptive C2ST
  appendix via `predictive_c2st`.
- Predictive utility with `dependency_profile=True` reserves the selection
  sample before choosing the default fit size when support allows.
- Marginal reports expose a per-column `missingness` detail table (rates and
  row counts) used by ranking.
- CV reports lead with shared findings: spikes plus fold-screened structural
  kinds (tail attribution, cluster geometry, conditional variance); descriptive
  cutoffs and overlapping-fold persistence, not formal confirmation; no new
  scores.
- Exact empirical ECDF staircases (and knot-aligned ΔCDF) replace quantile-grid
  approximations in distribution and spike-zoom plots.
- Spike findings surface fold-level sign conflicts with mean absolute mass
  alongside majority-sign display; severity is within-kind only.
- Localization benchmark for weakness-ID recovery on structural analogues.
- Purpose-first README with visual assets and TabPFN retention case study;
  examples; notebooks under `notebooks/case_studies/`; `docs/user_guide.md`,
  `metrics.md`, `status.md`, `limitations.md`; `CITATION.cff`.
- Spike findings select on mean absolute gaps so opposing fold signs do not
  cancel weaknesses out of view.
- Predictive audit copies numeric arrays before in-place scaling (read-only
  views under newer pandas/numpy).
- Opt-in rare-level, higher-order, and finite-q joint-tail diagnostics.
- Experimental predictive utility / dependency-profile prototype.

## 0.1.0.dev0

- Pre-alpha research library: marginal/joint/conditional screens, point-mass
  diagnostics, copy checks, seeded and CV comparisons, PDF reporting.
