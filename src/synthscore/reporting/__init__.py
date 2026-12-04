"""Benchmark summaries, PDF reports and structural diagnostic plot helpers.

Plot helpers are the same routines CV reports use for structural findings.
They do not change scores or generated samples.
"""

from ._association_plots import plot_association_heatmaps
from ._benchmark import BenchmarkReport, summarize_benchmark
from ._benchmark_pdf import write_benchmark_report
from ._calibration_plots import plot_rank_histograms
from ._comparison import write_comparison_report
from ._cross_validation import write_cross_validation_report
from ._marginal_plots import plot_category_shares, plot_ecdf_comparison
from ._paired_plots import plot_paired_deltas
from ._predictive_appendix import collect_c2st_appendix
from ._score_plots import plot_score_overview
from ._structural_plots import (
    marginal_ks_frame,
    plot_cluster_scatters,
    plot_conditional_boxplots,
    plot_ks_bars,
    plot_marginal_densities,
    plot_metric_bars,
    plot_tail_scatters,
)
from ._style import paper_style, save_figure
from ._summary_plots import per_table_deltas, plot_paired_summary
from ._tail_plots import plot_joint_tails, plot_rare_levels
from ._weaknesses import WeaknessBenchmarkReport, summarize_weaknesses

__all__ = [
    "BenchmarkReport",
    "WeaknessBenchmarkReport",
    "collect_c2st_appendix",
    "marginal_ks_frame",
    "paper_style",
    "per_table_deltas",
    "plot_association_heatmaps",
    "plot_category_shares",
    "plot_cluster_scatters",
    "plot_conditional_boxplots",
    "plot_ecdf_comparison",
    "plot_joint_tails",
    "plot_ks_bars",
    "plot_marginal_densities",
    "plot_metric_bars",
    "plot_paired_deltas",
    "plot_paired_summary",
    "plot_rank_histograms",
    "plot_rare_levels",
    "plot_score_overview",
    "plot_tail_scatters",
    "save_figure",
    "summarize_benchmark",
    "summarize_weaknesses",
    "write_benchmark_report",
    "write_comparison_report",
    "write_cross_validation_report",
]
