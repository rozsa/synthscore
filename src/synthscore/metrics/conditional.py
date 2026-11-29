"""Compare numeric distributions within categories."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from .._stats import ks_distance, sample_quantiles, tail_fraction
from ..schema import MISSING, TableSchema
from ._base import MetricReport, _ks_selection, _KSCutoff

__all__ = ["evaluate"]

_TAIL_LEVELS = (0.05, 0.95)
_CENTRAL_LEVELS = (0.25, 0.50, 0.75)
_COLUMNS = [
    "categorical", "numerical", "category",
    "n_real", "n_synth", "n_reference",
    "n_valid_real", "n_valid_synth", "n_valid_reference",
    "real_group_missing", "synth_group_missing",
    "ks", "ks_cutoff", "profile_status",
    "real_median", "synth_median", "median_gap",
    "real_iqr", "synth_iqr", "iqr_gap",
    "lower_cutoff", "real_lower_mass", "synth_lower_mass", "lower_tail_gap",
    "upper_cutoff", "real_upper_mass", "synth_upper_mass", "upper_tail_gap",
]
_NO_ROWS = np.array([], dtype=np.intp)


def _observed(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    group = values[rows]
    return group[np.isfinite(group)]


def _profile(
    real: np.ndarray, synth: np.ndarray, reference: np.ndarray | None, min_count: int,
    *, skip_matching: bool,
    ks_cutoff: _KSCutoff | None,
) -> dict[str, float | str]:
    r = real if real.size >= min_count else real[:0]
    s = synth if synth.size >= min_count else synth[:0]
    ks = ks_distance(r, s)
    status, baseline = _ks_selection(
        ks, real if reference is None else reference, r.size, s.size,
        skip_matching=skip_matching, cutoff=ks_cutoff,
    )
    profile: dict[str, float | str] = dict(ks=ks, ks_cutoff=baseline, profile_status=status)
    if status.startswith("skipped_"):
        return profile
    r_q1, r_median, r_q3 = sample_quantiles(r, _CENTRAL_LEVELS)
    s_q1, s_median, s_q3 = sample_quantiles(s, _CENTRAL_LEVELS)
    r_iqr, s_iqr = r_q3 - r_q1, s_q3 - s_q1
    profile.update(
        real_median=r_median, synth_median=s_median, median_gap=s_median - r_median,
        real_iqr=r_iqr, synth_iqr=s_iqr, iqr_gap=s_iqr - r_iqr,
    )
    ref = r if reference is None else reference
    cutoffs = sample_quantiles(ref if ref.size >= min_count else ref[:0], _TAIL_LEVELS)
    for side, cutoff in zip(("lower", "upper"), cutoffs, strict=True):
        real_mass = tail_fraction(r, cutoff, lower=side == "lower")
        synth_mass = tail_fraction(s, cutoff, lower=side == "lower")
        profile.update({
            f"{side}_cutoff": cutoff,
            f"real_{side}_mass": real_mass,
            f"synth_{side}_mass": synth_mass,
            f"{side}_tail_gap": synth_mass - real_mass,
        })
    return profile


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    min_count: int = 20,
    skip_matching: bool = False,
    coverage: bool = False,
) -> MetricReport:
    """Return a row per observed category for each categorical/numeric pair.

    The ``groups`` detail table includes categories from any of the three
    tables. Missing category labels are excluded. Group counts include rows
    with missing numeric values, and usable counts include observed values
    only. KS measures the largest difference between the group's empirical
    CDFs. Signed gaps are synthetic minus real. Median and IQR are in
    the original units. Tail fractions count values strictly below or above
    the group's reference p05 and p95, respectively.

    Use a real training table as ``reference`` to fix cutoffs across generators
    and score against a real holdout. By default cutoffs come from ``real``.
    A table needs at least ``min_count`` observed numeric values in the group
    to contribute statistics. The counts and absent-group flags stay visible
    when comparisons are undefined. Set ``skip_matching`` to keep only counts
    and KS for groups with exactly matching observed distributions. The
    ``profile_status`` column records skipped or insufficient comparisons.
    With ``coverage=True``, ``"conditional_coverage"`` shows applicability and
    availability by group and metric. The report has no aggregate scores.
    """
    return _evaluate(
        real, synth, schema, reference=reference, min_count=min_count,
        skip_matching=skip_matching, ks_cutoff=None, coverage=coverage,
    )


def _evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None,
    min_count: int,
    skip_matching: bool,
    ks_cutoff: _KSCutoff | None,
    coverage: bool = False,
) -> MetricReport:
    if isinstance(min_count, bool) or not isinstance(min_count, Integral) or min_count < 2:
        raise ValueError("min_count must be an integer of at least 2")
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")
    ref = real if reference is None else schema.prepare(reference, name="reference")
    numeric = {
        column: (real[column].to_numpy(), synth[column].to_numpy(), ref[column].to_numpy())
        for column in schema.numerical
    }

    rows = []
    for categorical in schema.categorical:
        r_groups = real.groupby(categorical, sort=False).indices
        s_groups = synth.groupby(categorical, sort=False).indices
        ref_groups = r_groups if ref is real else ref.groupby(categorical, sort=False).indices
        for category in sorted((r_groups.keys() | s_groups.keys() | ref_groups.keys()) - {MISSING}):
            r_indices = r_groups.get(category, _NO_ROWS)
            s_indices = s_groups.get(category, _NO_ROWS)
            ref_indices = ref_groups.get(category, _NO_ROWS)
            for column, (r_values, s_values, ref_values) in numeric.items():
                r = _observed(r_values, r_indices)
                s = _observed(s_values, s_indices)
                group_ref = None if ref is real else _observed(ref_values, ref_indices)
                rows.append(dict(
                    categorical=categorical, numerical=column, category=category,
                    n_real=r_indices.size, n_synth=s_indices.size, n_reference=ref_indices.size,
                    n_valid_real=r.size, n_valid_synth=s.size,
                    n_valid_reference=r.size if group_ref is None else group_ref.size,
                    real_group_missing=r_indices.size == 0, synth_group_missing=s_indices.size == 0,
                    **_profile(r, s, group_ref, min_count, skip_matching=skip_matching, ks_cutoff=ks_cutoff),
                ))
    details = {"groups": pd.DataFrame(rows, columns=_COLUMNS)}
    if coverage:
        details["conditional_coverage"] = _coverage(rows, min_count)
    return MetricReport(scores={}, details=details)


def _coverage(rows, minimum):
    result = []
    for row in rows:
        for key in ("ks", "median_gap", "iqr_gap", "lower_tail_gap", "upper_tail_gap"):
            applicable = row["n_valid_real"] >= minimum and (
                not key.endswith("tail_gap") or row["n_valid_reference"] >= minimum
            )
            value = row.get(key, np.nan)
            if not applicable:
                status = "inapplicable_real_or_reference"
            elif row["n_valid_synth"] < minimum:
                status = "insufficient_synthetic"
            elif key != "ks" and row["profile_status"].startswith("skipped_"):
                status = "skipped"
            elif not np.isfinite(value):
                status = "undefined"
            else:
                status = "valid"
            result.append(dict(
                metric=f"conditional.{key}", column=row["numerical"], categorical=row["categorical"],
                category=row["category"], applicable=applicable, status=status,
                value=value if status == "valid" else np.nan,
                n_valid_real=row["n_valid_real"], n_valid_synth=row["n_valid_synth"],
                n_valid_reference=row["n_valid_reference"],
            ))
    return pd.DataFrame(result, columns=[
        "metric", "column", "categorical", "category", "applicable", "status", "value",
        "n_valid_real", "n_valid_synth", "n_valid_reference",
    ])
