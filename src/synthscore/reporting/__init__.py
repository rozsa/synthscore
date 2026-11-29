"""PDF reports. Nothing here affects scores or generated samples."""

from ._comparison import write_comparison_report
from ._cross_validation import write_cross_validation_report

__all__ = ["write_comparison_report", "write_cross_validation_report"]
