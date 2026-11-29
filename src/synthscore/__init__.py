"""synthscore: sound, reusable evaluation of synthetic tabular data."""

from . import preprocessing, reporting
from ._compare import ComparisonReport, compare_runs
from ._diagnose import diagnose
from ._evaluate import CrossValidationReport, evaluate_samples
from ._samples import make_splits
from .metrics import (
    conditional,
    copies,
    joint,
    marginal,
    numeric_grid,
    numeric_profiles,
    numeric_shape,
    pair_calibration,
    pair_localization,
    per_input,
    point_mass,
)
from .metrics._base import MetricReport, ScoreSpec
from .schema import MISSING, TableSchema

__all__ = [
    "MISSING",
    "ComparisonReport",
    "CrossValidationReport",
    "MetricReport",
    "ScoreSpec",
    "TableSchema",
    "compare_runs",
    "conditional",
    "copies",
    "diagnose",
    "evaluate_samples",
    "joint",
    "make_splits",
    "marginal",
    "numeric_grid",
    "numeric_profiles",
    "numeric_shape",
    "pair_calibration",
    "pair_localization",
    "per_input",
    "point_mass",
    "preprocessing",
    "reporting",
]
__version__ = "0.1.0.dev0"
