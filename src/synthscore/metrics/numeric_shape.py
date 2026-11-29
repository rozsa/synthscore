"""Locate numeric quantile shifts, tail imbalances, and changes in asymmetry."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .._stats import nanmean, sample_quantiles, tail_fraction
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

DEFAULT_QUANTILES = (0.01, 0.05, 0.50, 0.95, 0.99)
ASYMMETRY_QUANTILES = (0.05, 0.50, 0.95)
SCORES: dict[str, ScoreSpec] = {
    f"numeric_shape.{side}_tail_gap": ScoreSpec(
        f"numeric_shape.{side}_tail_gap", 0.0, "lower", (0.0, 1.0),
        f"mean absolute {side}-tail mass gap at real-reference cutoffs",
    )
    for side in ("lower", "upper")
}
SCORES["numeric_shape.asymmetry_gap"] = ScoreSpec(
    "numeric_shape.asymmetry_gap", 0.0, "lower", (0.0, 2.0),
    "mean absolute change in asymmetry between p05, p50, and p95",
)


def _asymmetry(quantiles: np.ndarray) -> float:
    lower, median, upper = quantiles
    if not upper > lower:
        return np.nan
    left, right = median - lower, upper - median
    return float((right - left) / (right + left))


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> MetricReport:
    """Compare numeric quantiles, tail frequencies, and asymmetry.

    Details contain signed synthetic-minus-real gaps. The ``quantiles`` table
    reports gaps in each column's original units. For each level below or
    above 0.5, the ``tails`` table reports the fraction strictly below or above
    the corresponding cutoff in ``reference``. Pass the same real training
    table as ``reference`` across generators and use held-out rows as ``real``.
    When no reference is given, cutoffs come from ``real``.

    The ``asymmetry`` table compares the difference between the upper and lower
    distances from the median, divided by the width from p05 to p95. Positive values
    indicate a wider upper side. It always uses p05, p50, and p95, independently
    of ``quantiles``. Equal p05 and p95 values make asymmetry undefined.

    Values equal to the cutoff are excluded from tail counts. In discrete
    columns this can make the observed real tail fraction differ from the
    nominal quantile level. Scores average absolute gaps across cutoffs on
    each side within a column, then weight columns equally. Comparisons with
    no usable observations are undefined and omitted from the averages.
    """
    levels = np.asarray(quantiles, dtype=float)
    if levels.ndim != 1 or not levels.size or not np.all((levels > 0) & (levels < 1)):
        raise ValueError("quantiles must be a nonempty sequence of probabilities in (0, 1)")
    if np.unique(levels).size != levels.size:
        raise ValueError("quantiles must be distinct")
    levels = np.sort(levels)
    all_levels = np.union1d(levels, ASYMMETRY_QUANTILES)
    profile_indices = np.searchsorted(all_levels, levels)
    asymmetry_indices = np.searchsorted(all_levels, ASYMMETRY_QUANTILES)
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")
    ref = real if reference is None else schema.prepare(reference, name="reference")

    quantile_rows = []
    tail_rows = []
    asymmetry_rows = []
    for column in schema.numerical:
        r = real[column].dropna().to_numpy()
        s = synth[column].dropna().to_numpy()
        r_all = sample_quantiles(r, all_levels)
        s_all = sample_quantiles(s, all_levels)
        r_quantiles, s_quantiles = r_all[profile_indices], s_all[profile_indices]
        cutoffs = r_quantiles if ref is real else sample_quantiles(ref[column].dropna().to_numpy(), levels)
        counts = dict(n_valid_real=r.size, n_valid_synth=s.size)
        r_asymmetry = _asymmetry(r_all[asymmetry_indices])
        s_asymmetry = _asymmetry(s_all[asymmetry_indices])
        asymmetry_rows.append(dict(
            column=column, real=r_asymmetry, synth=s_asymmetry, gap=s_asymmetry - r_asymmetry, **counts,
        ))
        for level, rv, sv, cutoff in zip(levels, r_quantiles, s_quantiles, cutoffs, strict=True):
            quantile_rows.append(dict(
                column=column, quantile=level, real=rv, synth=sv, gap=sv - rv, **counts,
            ))
            if level == 0.5:
                continue
            lower = level < 0.5
            side = "lower" if lower else "upper"
            real_mass = tail_fraction(r, cutoff, lower=lower)
            synth_mass = tail_fraction(s, cutoff, lower=lower)
            tail_rows.append(dict(
                column=column, side=side, quantile=level, cutoff=cutoff,
                real_mass=real_mass, synth_mass=synth_mass, gap=synth_mass - real_mass, **counts,
            ))

    quantile_details = pd.DataFrame(quantile_rows, columns=[
        "column", "quantile", "real", "synth", "gap", "n_valid_real", "n_valid_synth",
    ])
    tails = pd.DataFrame(tail_rows, columns=[
        "column", "side", "quantile", "cutoff", "real_mass", "synth_mass", "gap",
        "n_valid_real", "n_valid_synth",
    ])
    asymmetry = pd.DataFrame(asymmetry_rows, columns=[
        "column", "real", "synth", "gap", "n_valid_real", "n_valid_synth",
    ])
    gaps = tails["gap"].astype(float).abs()
    # Tied reference quantiles describe the same tail event.
    distinct = ~tails.duplicated(["column", "side", "cutoff"])
    by_column = gaps[distinct].groupby([tails["side"], tails["column"]]).mean()
    scores = {
        f"numeric_shape.{side}_tail_gap": nanmean(by_column.get(side, []))
        for side in ("lower", "upper")
    }
    scores["numeric_shape.asymmetry_gap"] = nanmean(asymmetry["gap"].abs())
    details = {"quantiles": quantile_details, "tails": tails, "asymmetry": asymmetry}
    return MetricReport(scores=scores, details=details)
