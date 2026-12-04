"""synthscore: sound, reusable evaluation of synthetic tabular data."""

from . import preprocessing, reporting
from ._compare import ComparisonReport, compare_runs
from ._diagnose import diagnose
from ._evaluate import CrossValidationReport, evaluate_samples
from ._ranking import rank_weaknesses
from ._samples import make_splits
from .metrics import (
    conditional,
    copies,
    higher_order,
    joint,
    joint_tails,
    marginal,
    numeric_grid,
    numeric_profiles,
    numeric_shape,
    pair_calibration,
    pair_localization,
    per_input,
    point_mass,
    predictive,
    rare_slices,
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
    "higher_order",
    "joint",
    "joint_tails",
    "make_splits",
    "marginal",
    "numeric_grid",
    "numeric_profiles",
    "numeric_shape",
    "pair_calibration",
    "pair_localization",
    "per_input",
    "point_mass",
    "predictive",
    "preprocessing",
    "rank_weaknesses",
    "rare_slices",
    "reporting",
]
__version__ = "0.1.0.dev0"
