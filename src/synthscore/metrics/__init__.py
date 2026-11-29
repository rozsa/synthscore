"""Metric modules expose ``evaluate(real, synth, schema) -> MetricReport``."""

from . import conditional, joint, marginal, numeric_grid, numeric_shape, per_input, point_mass

__all__ = [
    "conditional", "joint", "marginal", "numeric_grid", "numeric_shape", "per_input", "point_mass",
]
