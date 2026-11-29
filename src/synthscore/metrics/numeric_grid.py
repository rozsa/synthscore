"""Measure departures from declared or inferred numeric recording grids."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._stats import nanmean
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "Grid", "evaluate", "infer", "snap"]

DEFAULT_STEPS = (1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.025, 0.02, 0.01)

SCORES = {
    "numeric_grid.off_grid_rate": ScoreSpec(
        "numeric_grid.off_grid_rate", 0.0, "lower", (0.0, 1.0),
        "mean fraction of observed synthetic values outside grid tolerance",
    ),
    "numeric_grid.mean_distance_steps": ScoreSpec(
        "numeric_grid.mean_distance_steps", 0.0, "lower", (0.0, np.inf),
        "mean distance of observed synthetic values to the nearest grid point, in grid steps",
    ),
}


@dataclass(frozen=True)
class Grid:
    """Allowed points at origin + k * step, optionally restricted to bounds.

    Bounds must be on the grid. Tolerance is absolute in the column's units.
    The default is the smaller of 1e-6 and 1e-4 times the step.
    """

    step: float
    origin: float = 0.0
    tolerance: float | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError("grid step must be positive and finite")
        if not np.isfinite(self.origin):
            raise ValueError("grid origin must be finite")
        if self.tolerance is not None and not 0 <= self.tolerance < self.step / 2:
            raise ValueError("grid tolerance must be nonnegative and less than half a step")
        if self.bounds is not None:
            lower, upper = self.bounds
            if not np.isfinite([lower, upper]).all() or lower > upper:
                raise ValueError("grid bounds must be finite and ordered")
            limits = np.array([lower, upper])
            endpoints = _nearest(limits, self.step, self.origin)
            if (np.abs(limits - endpoints) > self.atol).any():
                raise ValueError("grid bounds must lie on the grid")
            object.__setattr__(self, "bounds", (float(endpoints[0]), float(endpoints[1])))

    @property
    def atol(self) -> float:
        """Tolerance in the column's units."""
        return min(1e-6, self.step * 1e-4) if self.tolerance is None else self.tolerance


def _nearest(values: np.ndarray, step: float, origin: float) -> np.ndarray:
    # NumPy rounds exact half steps to an even grid index.
    with np.errstate(over="ignore", invalid="ignore"):
        nearest = origin + np.rint((values - origin) / step) * step
    if not np.isfinite(nearest[np.isfinite(values)]).all():
        raise ValueError("values cannot be represented on this grid at float64 precision")
    return nearest


def _snap_values(values: np.ndarray, grid: Grid) -> np.ndarray:
    nearest = _nearest(values, grid.step, grid.origin)
    return np.clip(nearest, *grid.bounds) if grid.bounds is not None else nearest


def infer(
    reference: pd.DataFrame,
    schema: TableSchema,
    *,
    steps: Sequence[float] = DEFAULT_STEPS,
) -> dict[str, Grid]:
    """Find the coarsest candidate grid containing all observed reference values.

    Inference uses zero-origin grids. Whole-number candidates require two
    distinct observations. Fractional candidates require five. An observed
    support of exactly {0, 1} is treated as a bounded binary grid. Columns
    with no qualifying grid are omitted. Use declared rules when available.
    """
    candidates = sorted((Grid(step) for step in steps), key=lambda grid: grid.step, reverse=True)
    reference = schema.prepare(reference, name="reference")
    rules = {}
    for column in schema.numerical:
        values = np.unique(reference[column].dropna().to_numpy())
        if values.size < 2:
            continue
        if np.array_equal(values, [0, 1]):
            rules[column] = Grid(1.0, bounds=(0.0, 1.0))
            continue
        for grid in candidates:
            if grid.step % 1 and values.size < 5:
                continue
            if (np.abs(values - _snap_values(values, grid)) <= grid.atol).all():
                rules[column] = grid
                break
    return rules


def snap(data: pd.DataFrame, grids: Mapping[str, Grid]) -> pd.DataFrame:
    """Return a copy with grid columns rounded to their nearest allowed values."""
    result = data.copy()
    if not grids:
        return result
    numeric = TableSchema(numerical=list(grids)).prepare(data)
    labels = {str(label): label for label in data.columns}
    for column, grid in grids.items():
        result[labels[column]] = _snap_values(numeric[column].to_numpy(), grid)
    return result


def _measure(values: pd.Series, grid: Grid) -> tuple[int, float, float]:
    observed = values.dropna().to_numpy()
    if not observed.size:
        return 0, np.nan, np.nan
    distances = np.abs(observed - _snap_values(observed, grid))
    return observed.size, float((distances > grid.atol).mean()), float(distances.mean())


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    grids: Mapping[str, Grid] | None = None,
    reference: pd.DataFrame | None = None,
) -> MetricReport:
    """Measure grid violations in the tables as supplied.

    Pass declared grids or infer them from the real reference. If a reference
    is omitted, inference uses the real comparison table. Pass the same grids
    to separate calls to compare raw and snapped outputs. Fractions and
    distances use observed values and are undefined for an all-null column.
    """
    if grids is None:
        grids = infer(real if reference is None else reference, schema)
    unknown = grids.keys() - set(schema.numerical)
    if unknown:
        raise ValueError(f"grid columns must be numerical columns in the schema: {sorted(unknown)}")
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")
    rows = []
    for column, grid in grids.items():
        n_real, real_rate, real_distance = _measure(real[column], grid)
        n_synth, synth_rate, synth_distance = _measure(synth[column], grid)
        rows.append(dict(
            column=column, step=grid.step, origin=grid.origin, tolerance=grid.atol, bounds=grid.bounds,
            n_valid_real=n_real, n_valid_synth=n_synth,
            real_off_grid_rate=real_rate, synth_off_grid_rate=synth_rate,
            real_mean_distance=real_distance, synth_mean_distance=synth_distance,
            synth_mean_distance_steps=synth_distance / grid.step,
        ))
    details = pd.DataFrame(rows, columns=[
        "column", "step", "origin", "tolerance", "bounds", "n_valid_real", "n_valid_synth",
        "real_off_grid_rate", "synth_off_grid_rate", "real_mean_distance", "synth_mean_distance",
        "synth_mean_distance_steps",
    ])
    scores = {
        "numeric_grid.off_grid_rate": nanmean(details["synth_off_grid_rate"]),
        "numeric_grid.mean_distance_steps": nanmean(details["synth_mean_distance_steps"]),
    }
    return MetricReport(scores=scores, details={"grids": details})
