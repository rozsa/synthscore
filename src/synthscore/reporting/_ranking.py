"""Ranking of charts and the notes for the detail tables that need special wording."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._specs import Line, label


def separation(means: np.ndarray, spreads: np.ndarray) -> float:
    """How far apart the series are, in units of their typical spread.

    This ranks plots. It is not a significance test, and a small absolute gap
    ranks high when the spread is smaller still. Without any spread estimate,
    the gap is measured relative to the largest value instead.
    """
    means = np.asarray(means, dtype=float)
    if not np.isfinite(means).all():
        # A series that is missing or infinite beside a different one ranks first.
        all_missing = np.isnan(means).all()
        all_equal = bool((means == means[0]).all())
        return 0.0 if all_missing or all_equal else np.inf
    gap, magnitude = np.ptp(means), np.abs(means).max()
    negligible = 1e-9 * magnitude
    if gap <= negligible:
        return 0.0
    spreads = np.asarray(spreads, dtype=float)
    spreads = spreads[np.isfinite(spreads)]
    typical = np.sqrt(np.mean(spreads**2)) if spreads.size else magnitude
    return float(gap / typical) if typical > negligible else np.inf


@dataclass(frozen=True, eq=False)
class Chart:
    """One plot. ``data`` holds the values that the report knows how to draw."""

    title: str
    note: str
    data: pd.DataFrame
    line: Line | None = None
    scale: str = "zero"
    paired: bool = False  # paired slope vs ``baseline`` when set
    baseline: str | None = None  # left side of a paired slope plot
    min_span: float = 0.0  # see set_y_scale
    highest: float = np.inf
    include: tuple[float, ...] = ()  # extra values the y-axis must cover
    wins: Mapping[str, int] = field(default_factory=dict)  # shown under series names


def rank_charts(
    charts: list[Chart],
    statistics: Callable[[Chart], tuple[np.ndarray, np.ndarray]],
) -> list[Chart]:
    """Order plots by how far apart their series are, largest first.

    ``statistics`` returns each series' mean and spread.
    """

    def gap(chart: Chart) -> float:
        means, spreads = statistics(chart)
        return separation(means, spreads) if len(means) > 1 else 0.0

    return sorted(charts, key=lambda chart: -gap(chart))


def all_ideal(values: pd.Series, ideal: float) -> bool:
    return bool(values.eq(ideal).fillna(False).all())


# Detail tables with dedicated rendering or an overview score.
# Full detail remains in MetricReport.details.
SPECIAL_DETAIL_TABLES = {
    "continuous_clumps",
    "missingness",
    "per_input_calibration",
    "per_input_categorical",
    "per_input_joint",
    "pair_tvd_calibration",
    "pair_tvd_calibration_summary",
    "localized_pairs",
    "joint_cells",
    "numeric_profile_summary",
    "cdf_profile",
    "quantile_profile",
    "wasserstein_regions",
    "marginal_coverage",
    "conditional_coverage",
    "joint_coverage",
    "rare_coverage",
    "rare_levels",
    "rare_slices",
    "rare_context",
    "rare_calibration",
    "higher_order_coverage",
    "higher_order_stratum_coverage",
    "higher_order_triples",
    "higher_order_conditionals",
    "higher_order_cells",
    "higher_order_strata",
    "higher_order_target_gaps",
    "higher_order_calibration",
    "joint_tail_coverage",
    "joint_tail_pairs",
    "joint_tail_context",
    "metric_coverage",
    "matched_metric_coverage",
}


def _coverage_notes(table: pd.DataFrame, notes: list[str], *, matched: bool) -> None:
    if table.empty:
        return
    keys = ["_generator", "baseline", "metric"] if matched else ["_generator", "metric"]
    count = "n_matched" if matched else "n_valid"
    mass_col = "matched_mass_fraction" if matched and "matched_mass_fraction" in table.columns else None
    agg = {count: "sum", "n_applicable": "sum"}
    if mass_col is not None:
        agg[mass_col] = "mean"
    totals = table.groupby(keys, sort=False).agg(agg).reset_index()
    exceptions = totals[totals[count] < totals["n_applicable"]]
    heading = "Matched coverage" if matched else "Metric coverage"
    measure = "matched" if matched else "valid"
    if exceptions.empty:
        if totals["n_applicable"].sum():
            notes.append(f"{heading}: complete for all applicable checks.")
        return
    notes.append(f"{heading} shows {measure} / applicable checks across the displayed runs.")
    if mass_col is not None and exceptions[mass_col].notna().any():
        notes.append(
            "Matched mass fractions use preferred real mass pooled across conditioning "
            "directions (absolute mass sum may exceed 1; interpret fractions only)."
        )
    for row in exceptions.to_dict("records"):
        model = row["_generator"]
        if matched:
            model = f"{model} vs {row['baseline']}"
        line = f"{model} · {row['metric']} · {row[count]}/{row['n_applicable']}"
        if mass_col is not None and pd.notna(row.get(mass_col)):
            line += f" · mass {float(row[mass_col]):.2f}"
        notes.append(line)


def special_detail_notes(name, table, notes):
    """Render explicit per-run context; do not average incompatible partitions."""
    if name in {
        "missingness", "marginal_coverage", "conditional_coverage", "joint_coverage",
        "rare_coverage", "higher_order_coverage", "higher_order_stratum_coverage",
        "rare_levels", "rare_slices", "rare_context",
        "higher_order_triples", "higher_order_conditionals",
        "higher_order_cells", "higher_order_strata", "higher_order_target_gaps",
        "joint_tail_coverage", "joint_tail_pairs", "joint_tail_context",
    }:
        return
    if name in {"rare_calibration", "higher_order_calibration"}:
        notes.append(
            f"{label(name)}: descriptive matched-size null summaries; "
            "not a formal hypothesis test."
        )
        return
    if name in {"metric_coverage", "matched_metric_coverage"}:
        _coverage_notes(table, notes, matched=name == "matched_metric_coverage")
        return
    if name in {"per_input_calibration", "per_input_categorical", "per_input_joint", "continuous_clumps"}:
        notes.append(f"{label(name)}: full results and input counts are available in MetricReport.details.")
        return
    if name in {"joint_cells", "cdf_profile", "quantile_profile", "wasserstein_regions"}:
        notes.append(
            f"{label(name)}: full drill-down available in MetricReport.details; "
            "not plotted in this PDF (run-specific grids or partitions)."
        )
        return
    if name.startswith("pair_tvd_calibration"):
        notes.append(
            "Pair TVD calibration: descriptive real-reference bootstrap bounds, "
            "not confidence intervals or hypothesis tests. Sparse references can underestimate noise."
        )
    fields = {
        "pair_tvd_calibration": (
            "a",
            "b",
            "raw_tvd",
            "null_mean",
            "null_median",
            "null_lower",
            "null_upper",
            "signed_excess",
            "sparse_reference_warning",
            "status",
            "n_real",
            "n_synth",
            "n_reference",
            "bins",
            "n_resamples",
            "random_state",
            "quantile",
            "method",
            "fit_mode",
            "partition",
        ),
        "pair_tvd_calibration_summary": (
            "group",
            "n_pairs",
            "raw_tvd",
            "null_mean",
            "null_median",
            "null_lower",
            "null_upper",
            "signed_excess",
            "n_sparse_reference_warnings",
            "status",
            "n_real",
            "n_synth",
            "n_reference",
            "n_resamples",
            "random_state",
            "quantile",
            "method",
            "fit_mode",
            "partition",
        ),
        "localized_pairs": (
            "a",
            "b",
            "raw_tvd",
            "partition",
            "n_real",
            "n_synth",
            "n_reference",
            "status",
            "permutation_p",
            "n_permutations",
            "random_state",
            "permutation_assumption",
        ),
        "numeric_profile_summary": (
            "column",
            "raw_w1",
            "normalized_w1",
            "ks",
            "max_ks_at",
            "max_ks_signed",
            "n_valid_real",
            "n_valid_synth",
            "status",
            "scale_status",
        ),
    }[name]
    if name == "localized_pairs" and "permutation_p" in table:
        notes.append(
            "Permutation p-values: unadjusted; valid only for exchangeable evaluation rows "
            "conditional on the fixed reference. They are not measures of discrepancy magnitude."
        )
    for row in table.to_dict("records"):
        parts = []
        for key in ("_generator", "_seed", "repeat", "fold", *fields):
            if key in row:
                v = row[key]
                parts.append(f"{key}={v:.5g}" if isinstance(v, float) else f"{key}={v}")
        notes.append(f"{label(name)}: " + "; ".join(parts))
