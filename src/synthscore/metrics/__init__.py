"""Metric modules expose ``evaluate(real, synth, schema) -> MetricReport``."""

from . import conditional, copies, joint, marginal, numeric_grid, numeric_shape, per_input, point_mass

__all__ = [
    "conditional", "copies", "joint", "marginal", "numeric_grid", "numeric_shape", "per_input", "point_mass",
]
