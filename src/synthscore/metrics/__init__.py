"""Metric modules expose ``evaluate(real, synth, schema) -> MetricReport``."""

from . import (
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

__all__ = [
    "conditional",
    "copies",
    "higher_order",
    "joint",
    "joint_tails",
    "marginal",
    "numeric_grid",
    "numeric_profiles",
    "numeric_shape",
    "pair_calibration",
    "pair_localization",
    "per_input",
    "point_mass",
    "predictive",
    "rare_slices",
]
