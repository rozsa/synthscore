"""Exact empirical CDF and regional Wasserstein diagnostics; no new scores."""

from __future__ import annotations

from itertools import pairwise
from numbers import Integral

import numpy as np
import pandas as pd

from ..schema import TableSchema
from ._base import MetricReport

DEFAULT_REGIONS = (0.0, 0.05, 0.25, 0.75, 0.95, 1.0)
DEFAULT_QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def evaluate(real, synth, schema, *, columns=None, regions=DEFAULT_REGIONS, quantiles=DEFAULT_QUANTILES):
    """Observed-value profiles. Rank-region integral uses empirical step inverses.

    Quantile curves use linear interpolation for display only. Regional W1 and
    CDF integrals do not use these interpolated values. Missingness is separate.
    """
    bounds = np.asarray(regions, dtype=float)
    levels = np.asarray(quantiles, dtype=float)
    if (
        bounds.ndim != 1
        or len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != 1
        or not np.all(np.diff(bounds) > 0)
    ):
        raise ValueError("regions must strictly increase from 0 to 1")
    if (
        levels.ndim != 1
        or not levels.size
        or not np.all((levels > 0) & (levels < 1))
        or len(np.unique(levels)) != len(levels)
    ):
        raise ValueError("quantiles must be distinct probabilities in (0,1)")
    columns = schema.numerical if columns is None else tuple(columns)
    if len(set(columns)) != len(columns) or not set(columns) <= set(schema.numerical):
        raise ValueError("columns must be distinct numerical schema columns")
    r, s = schema.prepare(real, name="real"), schema.prepare(synth, name="synth")
    summary, cdf, qs, regional = [], [], [], []
    for c in columns:
        x, y = np.sort(r[c].dropna().to_numpy()), np.sort(s[c].dropna().to_numpy())
        n, m = len(x), len(y)
        sd = float(x.std(ddof=1)) if n > 1 else np.nan
        meta = dict(
            column=c,
            n_valid_real=n,
            n_valid_synth=m,
            status="valid" if n and m else "insufficient_data",
            scale_status="valid" if np.isfinite(sd) and sd > 0 else "undefined_scale",
            sd_real=sd,
        )
        if not n or not m:
            summary.append(
                dict(
                    **meta,
                    ks=np.nan,
                    raw_w1=np.nan,
                    normalized_w1=np.nan,
                    max_ks_at=np.nan,
                    max_ks_signed=np.nan,
                )
            )
            for a, b in pairwise(bounds):
                regional.append(
                    dict(
                        **meta,
                        lower=a,
                        upper=b,
                        contribution=np.nan,
                        normalized_contribution=np.nan,
                        share=np.nan,
                        signed_integral=np.nan,
                    )
                )
            continue
        t = np.union1d(x, y)
        fx, fy = np.searchsorted(x, t, side="right") / n, np.searchsorted(y, t, side="right") / m
        gap = fy - fx
        idx = int(np.argmax(np.abs(gap)))
        w = float(np.dot(np.abs(gap[:-1]), np.diff(t)))
        norm = np.isfinite(sd) and sd > 0
        summary.append(
            dict(
                **meta,
                ks=float(abs(gap[idx])),
                raw_w1=w,
                normalized_w1=w / sd if norm else np.nan,
                max_ks_at=float(t[idx]),
                max_ks_signed=float(gap[idx]),
            )
        )
        for v, a, b, g in zip(t, fx, fy, gap, strict=True):
            cdf.append(dict(**meta, value=v, real_cdf=a, synth_cdf=b, signed_gap=g))
        for u, a, b in zip(levels, np.quantile(x, levels), np.quantile(y, levels), strict=True):
            qs.append(dict(**meta, quantile=u, real=a, synth=b, signed_gap=b - a))
        # Breakpoints include every change of either empirical inverse and region.
        u = np.unique(np.concatenate([bounds, np.arange(n + 1) / n, np.arange(m + 1) / m]))
        left = u[:-1]
        ix = np.searchsorted(np.arange(n + 1) / n, left, side="right") - 1
        iy = np.searchsorted(np.arange(m + 1) / m, left, side="right") - 1
        dx = y[iy] - x[ix]
        ids = np.searchsorted(bounds, left, side="right") - 1
        area = np.bincount(ids, weights=np.abs(dx) * np.diff(u), minlength=len(bounds) - 1)
        signed = np.bincount(ids, weights=dx * np.diff(u), minlength=len(bounds) - 1)
        for i, (a, b) in enumerate(pairwise(bounds)):
            v = float(area[i])
            regional.append(
                dict(
                    **meta,
                    lower=a,
                    upper=b,
                    contribution=v,
                    normalized_contribution=v / sd if norm else np.nan,
                    share=v / w if w > 0 else np.nan,
                    signed_integral=float(signed[i]),
                )
            )
    return MetricReport(
        scores={},
        details={
            "numeric_profile_summary": pd.DataFrame(summary),
            "cdf_profile": pd.DataFrame(cdf),
            "quantile_profile": pd.DataFrame(qs),
            "wasserstein_regions": pd.DataFrame(regional),
        },
    )


_CLUMP_COLUMNS = [
    "column", "categorical", "category", "lower", "upper", "q_lower", "q_upper",
    "reference_width", "relative_width", "n_valid_reference", "n_distinct_reference_window",
    "n_valid_real", "n_valid_synth",
    "reference_mass", "real_mass", "synth_mass", "real_center", "synth_center",
    "real_width", "synth_width", "status",
]


def _clump_window(
    values: np.ndarray, mass: float, conditional: bool, min_window_count: int,
) -> tuple[float, float, float, float] | None:
    """Return exact reference bounds and the corresponding quantile levels."""
    if conditional:
        q_lower, q_upper = (1 - mass) / 2, (1 + mass) / 2
        lower, upper = np.quantile(values, [q_lower, q_upper])
        return lower, upper, q_lower, q_upper
    last = len(values) - 1
    span = max(1, round(mass * last))
    if span + 1 < min_window_count:
        return None
    widths = values[span:] - values[:-span]
    distinct = np.r_[0, np.cumsum(np.diff(values) > 0)]
    continuous = distinct[span:] - distinct[:-span] >= max(span / 2, min_window_count - 1)
    if not continuous.any():
        return None
    start = int(np.argmin(np.where(continuous, widths, np.inf)))
    end = start + span
    return values[start], values[end], start / last, end / last


def _clump_measure(values: np.ndarray, lower: float, upper: float, levels, min_count: int):
    if len(values) < min_count:
        return np.nan, np.nan, np.nan
    q_lower, center, q_upper = np.quantile(values, levels)
    mass = ((values >= lower) & (values <= upper)).mean()
    return float(mass), float(center), float(q_upper - q_lower)


def _clump_slices(reference: pd.DataFrame, real: pd.DataFrame, synth: pd.DataFrame, columns, min_count: int):
    yield None, None, reference, real, synth
    for column in columns:
        real_groups = real.groupby(column, sort=False).indices
        synth_groups = synth.groupby(column, sort=False).indices
        for category, group in reference.groupby(column, sort=False):
            if len(group) >= min_count:
                yield column, category, group, real.iloc[real_groups.get(category, [])], synth.iloc[
                    synth_groups.get(category, [])
                ]


def clumps(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    min_count: int = 20,
    min_window_count: int = 10,
    column_mass: float = 0.10,
    group_mass: float = 0.50,
    max_relative_width: float = 0.20,
) -> MetricReport:
    """Screen for narrow continuous regions fitted on independent reference rows.

    Each numeric column contributes its narrowest roughly `column_mass` window.
    For each observed categorical slice, inspect its central `group_mass` window.
    Compare the window width to the column's reference 5th-to-95th percentile span
    multiplied by the window's share of that 90% mass. The width cutoff is a
    descriptive density screen. Windows require at least half distinct positions
    to screen out intervals dominated by ties. A reference window must also
    contain at least ``min_window_count`` distinct values.

    Compare mass inside the fixed value window. Also compare center and width
    over the corresponding fixed quantile interval, using the full column or
    the same categorical slice in each table. Quantile geometry can reflect
    changing clump membership if mass shifts. Low-support rows stay visible
    with undefined evaluation measurements. Findings are exploratory.
    """
    if isinstance(min_count, bool) or not isinstance(min_count, Integral) or min_count < 2:
        raise ValueError("min_count must be an integer of at least two")
    if (
        isinstance(min_window_count, bool)
        or not isinstance(min_window_count, Integral)
        or min_window_count < 2
    ):
        raise ValueError("min_window_count must be an integer of at least two")
    if not 0 < column_mass < 1 or not 0 < group_mass < 1 or not 0 < max_relative_width < 1:
        raise ValueError("masses and max_relative_width must be in (0, 1)")
    ref, target, generated = (
        schema.prepare(frame, name=name)
        for frame, name in ((reference, "reference"), (real, "real"), (synth, "synth"))
    )
    records = []
    spans = ref[list(schema.numerical)].quantile([0.05, 0.95]).diff().iloc[-1]
    slices = _clump_slices(ref, target, generated, schema.categorical, min_count)
    for categorical, category, fit, observed, predicted in slices:
        conditional = categorical is not None
        mass = group_mass if conditional else column_mass
        for column, span in spans.items():
            values = np.sort(fit[column].dropna().to_numpy())
            if len(values) < min_count or not np.isfinite(span) or span <= 0:
                continue
            window = _clump_window(values, mass, conditional, min_window_count)
            if window is None:
                continue
            lower, upper, q_low, q_high = window
            left = np.searchsorted(values, lower, side="left")
            right = np.searchsorted(values, upper, side="right")
            interior = values[left:right]
            distinct = np.unique(interior).size
            if distinct < max(min_window_count, len(interior) / 2):
                continue
            width = upper - lower
            relative = width / (span * (q_high - q_low) / 0.9)
            if not 0 < relative <= max_relative_width:
                continue
            x = observed[column].dropna().to_numpy()
            y = predicted[column].dropna().to_numpy()
            levels = [q_low, (q_low + q_high) / 2, q_high]
            real_mass, real_center, real_width = _clump_measure(x, lower, upper, levels, min_count)
            synth_mass, synth_center, synth_width = _clump_measure(y, lower, upper, levels, min_count)
            records.append(dict(
                column=column, categorical=categorical, category=category, lower=lower, upper=upper,
                q_lower=q_low, q_upper=q_high, reference_width=width, relative_width=relative,
                n_valid_reference=len(values), n_distinct_reference_window=distinct,
                n_valid_real=len(x), n_valid_synth=len(y),
                reference_mass=len(interior) / len(values), real_mass=real_mass, synth_mass=synth_mass,
                real_center=real_center, synth_center=synth_center,
                real_width=real_width, synth_width=synth_width,
                status="valid" if min(len(x), len(y)) >= min_count else "insufficient_support",
            ))
    table = pd.DataFrame(records, columns=_CLUMP_COLUMNS)
    return MetricReport(scores={}, details={"continuous_clumps": table})
