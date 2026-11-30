"""PDF reports and structural diagnostic plot helpers.

Plot helpers are the same routines CV reports use for structural findings.
They do not change scores or generated samples.
"""

from ._comparison import write_comparison_report
from ._cross_validation import write_cross_validation_report
from ._predictive_appendix import collect_c2st_appendix
from ._structural_plots import (
    marginal_ks_frame,
    plot_cluster_scatters,
    plot_conditional_boxplots,
    plot_ks_bars,
    plot_marginal_densities,
    plot_metric_bars,
    plot_tail_scatters,
)

__all__ = [
    "collect_c2st_appendix",
    "marginal_ks_frame",
    "plot_cluster_scatters",
    "plot_conditional_boxplots",
    "plot_ks_bars",
    "plot_marginal_densities",
    "plot_metric_bars",
    "plot_tail_scatters",
    "write_comparison_report",
    "write_cross_validation_report",
]
