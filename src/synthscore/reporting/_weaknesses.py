"""Descriptive recurrence summaries for findings across datasets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .._ranking import _candidates
from ..metrics._base import MetricReport

__all__ = ["WeaknessBenchmarkReport", "summarize_weaknesses"]

_FINDING_COLUMNS = [
    "dataset",
    "family",
    "severity",
    "columns",
    "region",
    "signed_gap",
    "min_target_support",
    "min_generated_support",
    "n_findings",
    "n_nonzero_findings",
]


@dataclass
class WeaknessBenchmarkReport:
    """Per-dataset strongest findings and their descriptive recurrence summary."""

    summary: pd.DataFrame
    dataset_findings: pd.DataFrame


def summarize_weaknesses(
    reports: Mapping[str, MetricReport],
    *,
    min_severity: Mapping[str, float] | None = None,
    tie_tolerance: float = 0.0,
) -> WeaknessBenchmarkReport:
    """Summarize which diagnostic families recur across independent datasets.

    ``reports`` maps each dataset to one :func:`synthscore.diagnose` report.
    For each dataset and diagnostic family, the strongest localized finding
    contributes one vote. Families use their own severity scales; do not compare
    severity values across different families. A family is applicable to a
    dataset when its report contains at least one finite localized candidate.
    Reports without applicable candidates do not enter that family's
    recurrence denominator. Mean and median severity average the per-dataset
    maxima, so a dataset with many findings still contributes one value. Since
    selecting a maximum is sensitive to how many findings were screened, review
    ``n_findings`` and support, and use the same diagnostics across datasets.

    ``min_severity`` optionally supplies a separate predeclared threshold for
    each diagnostic family. Threshold counts are secondary summaries and are
    omitted for families without a threshold. The default nonzero-gap rate is
    descriptive only; it is not evidence of recurrence or significance.
    Give each dataset a unique label and reduce seeds or repeated samples
    within a dataset before calling this function.
    """
    if not isinstance(reports, Mapping) or not reports:
        raise ValueError("reports must be a nonempty mapping of dataset labels to MetricReport objects")
    if any(not isinstance(name, str) or not name for name in reports):
        raise ValueError("dataset labels must be nonempty strings")
    if any(not isinstance(report, MetricReport) for report in reports.values()):
        raise TypeError("each report must be a MetricReport")
    if isinstance(tie_tolerance, bool) or not isinstance(tie_tolerance, Real):
        raise TypeError("tie_tolerance must be a finite nonnegative number")
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be finite and nonnegative")
    if min_severity is not None:
        if not isinstance(min_severity, Mapping):
            raise TypeError("min_severity must map diagnostic families to thresholds")
        for family, threshold in min_severity.items():
            if not isinstance(family, str) or not family:
                raise ValueError("min_severity keys must be nonempty diagnostic-family names")
            if isinstance(threshold, bool) or not isinstance(threshold, Real):
                raise TypeError("min_severity values must be finite nonnegative numbers")
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("min_severity values must be finite nonnegative numbers")

    findings = []
    for dataset, report in reports.items():
        rows = pd.DataFrame(list(_candidates(report)))
        if rows.empty:
            continue
        rows["severity"] = pd.to_numeric(rows["severity"], errors="coerce")
        rows = rows.loc[np.isfinite(rows.severity)].copy()
        for family, group in rows.groupby("family", sort=False, dropna=False):
            strongest = group.sort_values("severity", ascending=False, kind="stable").iloc[0]
            findings.append(
                {
                    "dataset": dataset,
                    "family": family,
                    "severity": float(strongest.severity),
                    "columns": strongest.columns,
                    "region": strongest.region,
                    "signed_gap": strongest.get("signed_gap", np.nan),
                    "min_target_support": strongest.min_target_support,
                    "min_generated_support": strongest.min_generated_support,
                    "n_findings": len(group),
                    "n_nonzero_findings": int(group.severity.gt(tie_tolerance).sum()),
                }
            )

    dataset_findings = pd.DataFrame(findings, columns=_FINDING_COLUMNS)
    if dataset_findings.empty:
        return WeaknessBenchmarkReport(pd.DataFrame(), dataset_findings)

    families = set(dataset_findings.family)
    unknown = set(min_severity or ()) - families
    if unknown:
        raise ValueError(f"min_severity contains unknown diagnostic families: {sorted(unknown)}")

    summary = (
        dataset_findings.groupby("family", sort=False, dropna=False)
        .agg(
            n_datasets_total=("dataset", lambda _: len(reports)),
            n_datasets_applicable=("dataset", "size"),
            mean_dataset_max_severity=("severity", "mean"),
            median_dataset_max_severity=("severity", "median"),
            max_dataset_severity=("severity", "max"),
            n_localized_findings=("n_findings", "sum"),
            n_nonzero_localized_findings=("n_nonzero_findings", "sum"),
        )
        .reset_index()
    )
    nonzero = dataset_findings.groupby("family").severity.apply(
        lambda values: int(values.gt(tie_tolerance).sum()),
    )
    summary["n_datasets_nonzero"] = summary.family.map(nonzero)
    summary["nonzero_gap_rate"] = summary.n_datasets_nonzero / summary.n_datasets_applicable
    summary["min_severity"] = summary.family.map(min_severity or {})
    exceedances = dataset_findings.assign(
        min_severity=dataset_findings.family.map(min_severity or {}),
    )
    has_threshold = exceedances.min_severity.notna()
    exceedances["exceeds_threshold"] = exceedances.severity.gt(exceedances.min_severity)
    threshold_counts = exceedances.loc[has_threshold].groupby("family").exceeds_threshold.sum()
    summary["n_datasets_exceeding_threshold"] = summary.family.map(threshold_counts)
    summary["threshold_exceedance_rate"] = (
        summary.n_datasets_exceeding_threshold / summary.n_datasets_applicable
    )
    summary = summary.sort_values(
        ["family"],
        ascending=True,
        kind="stable",
    ).reset_index(drop=True)
    dataset_findings = dataset_findings.sort_values(
        ["family", "severity", "dataset"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    return WeaknessBenchmarkReport(summary, dataset_findings)
