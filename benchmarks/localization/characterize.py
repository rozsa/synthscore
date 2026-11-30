"""Descriptive characterization → shared Finding objects.

Cutoffs are descriptive screens for this localization benchmark only. They are
not significance tests and are not production diagnose defaults.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from synthscore.reporting._findings import (
    KIND_CLUSTER_GEOMETRY,
    KIND_CONDITIONAL_VARIANCE,
    KIND_TAIL_ATTRIBUTION,
    Finding,
)

from .fixtures import (
    category_stats,
    cluster_stats,
    tail_stats,
)

# Descriptive screens tuned to the structural pilot effect sizes at n≈2000.
_CENTRAL_PEARSON_GAP = 0.10
_BRIDGE_GAP = 0.02
_CORE_GAP = 0.05
_WITHIN_LOG = 0.50
_BETWEEN_LOG = 0.50
_MEAN_PROFILE = 0.20


def _finite(value: float) -> float:
    return float(value) if np.isfinite(value) else 0.0


def characterize_tails(
    real,
    synth,
    fitted: dict,
    *,
    generator: str = "synth",
) -> list[Finding]:
    real_stats = tail_stats(real, fitted)
    synth_stats = tail_stats(synth, fitted)
    central_gap = abs(synth_stats["central_pearson"] - real_stats["central_pearson"])
    tail_gap = abs(synth_stats["tail_contrib"] - real_stats["tail_contrib"])
    pearson_gap = abs(synth_stats["pearson"] - real_stats["pearson"])
    if central_gap < _CENTRAL_PEARSON_GAP:
        return []
    severity = max(central_gap, tail_gap)
    return [
        Finding(
            kind=KIND_TAIL_ATTRIBUTION,
            generator=generator,
            columns=("x", "y"),
            severity=severity,
            region="central",
            evidence={
                "central_pearson_real": real_stats["central_pearson"],
                "central_pearson_synth": synth_stats["central_pearson"],
                "central_pearson_gap": central_gap,
                "tail_contrib_real": real_stats["tail_contrib"],
                "tail_contrib_synth": synth_stats["tail_contrib"],
                "tail_contrib_gap": tail_gap,
                "pearson_gap": pearson_gap,
            },
            support={
                "tail_mass_real": real_stats["tail_mass"],
                "tail_mass_synth": synth_stats["tail_mass"],
            },
            summary=(
                "Central-region Pearson remains weak while overall / tail "
                "contribution can change; attribute association shifts by region."
            ),
        )
    ]


def characterize_clusters(
    real,
    synth,
    fitted: dict,
    *,
    generator: str = "synth",
) -> list[Finding]:
    real_stats = cluster_stats(real, fitted)
    synth_stats = cluster_stats(synth, fitted)
    bridge_gap = abs(synth_stats["bridge_mass"] - real_stats["bridge_mass"])
    core_gap = abs(synth_stats["small_core_mass"] - real_stats["small_core_mass"])
    pearson_gap = abs(synth_stats["pearson"] - real_stats["pearson"])
    # Require bridge excess/deficit: weights-only shifts change core occupancy
    # without a corridor bridge and are a listed negative control.
    if bridge_gap < _BRIDGE_GAP:
        return []
    severity = max(bridge_gap, core_gap)
    return [
        Finding(
            kind=KIND_CLUSTER_GEOMETRY,
            generator=generator,
            columns=("x", "y"),
            severity=severity,
            region="bridge_vs_minority_core",
            evidence={
                "bridge_mass_real": real_stats["bridge_mass"],
                "bridge_mass_synth": synth_stats["bridge_mass"],
                "bridge_mass_gap": bridge_gap,
                "small_core_mass_real": real_stats["small_core_mass"],
                "small_core_mass_synth": synth_stats["small_core_mass"],
                "small_core_mass_gap": core_gap,
                "pearson_gap": pearson_gap,
            },
            support={
                "outside_mass_real": real_stats["outside_mass"],
                "outside_mass_synth": synth_stats["outside_mass"],
            },
            summary=(
                "Bridge-region mass and/or minority core occupancy disagree with "
                "the reference envelopes even when Pearson can match."
            ),
        )
    ]


def characterize_categories(
    real,
    synth,
    fitted: dict,
    *,
    generator: str = "synth",
) -> list[Finding]:
    real_stats = category_stats(real, fitted)
    synth_stats = category_stats(synth, fitted)
    within_ratio = synth_stats["within"] / real_stats["within"]
    between_ratio = synth_stats["between"] / max(real_stats["between"], 1e-12)
    within_log = abs(np.log(max(within_ratio, 1e-12)))
    between_log = abs(np.log(max(between_ratio, 1e-12)))
    weights = fitted["weights"].to_numpy()
    mean_mae = float(
        np.sum(weights * np.abs(real_stats["conditional_means"] - synth_stats["conditional_means"]))
    )
    if within_log < _WITHIN_LOG and between_log < _BETWEEN_LOG and mean_mae < _MEAN_PROFILE:
        return []
    severity = max(within_log, between_log, mean_mae)
    support_real = float(np.sum(np.isfinite(real_stats["counts"]) & (real_stats["counts"] > 0)))
    support_synth = float(np.sum(np.isfinite(synth_stats["counts"]) & (synth_stats["counts"] > 0)))
    return [
        Finding(
            kind=KIND_CONDITIONAL_VARIANCE,
            generator=generator,
            columns=("y", "c1", "c2", "c3"),
            severity=severity,
            region="strata_c1_c2_c3",
            evidence={
                "within_real": real_stats["within"],
                "within_synth": synth_stats["within"],
                "between_real": real_stats["between"],
                "between_synth": synth_stats["between"],
                "within_log_error": _finite(within_log),
                "between_log_error": _finite(between_log),
                "mean_profile_mae": mean_mae,
            },
            support={
                "n_strata_real": support_real,
                "n_strata_synth": support_synth,
                "n_strata_reference": float(len(weights)),
            },
            summary=(
                "Common-weight within/between conditional variance and/or "
                "stratum means disagree while categorical support can be intact."
            ),
        )
    ]


_CASE_CHARACTERIZE = {
    "tails": characterize_tails,
    "clusters": characterize_clusters,
    "categories": characterize_categories,
}


def characterize_pair(
    case: str,
    real,
    synth,
    fitted: dict,
    *,
    generator: str = "synth",
) -> list[Finding]:
    """Return zero or more structured findings for one real/synth pair."""
    return _CASE_CHARACTERIZE[case](real, synth, fitted, generator=generator)


def rank_findings(findings: Sequence[Finding], *, limit: int = 3) -> list[Finding]:
    """Severity-descending ranking; ties broken by kind then generator."""
    ordered = sorted(
        findings,
        key=lambda item: (-item.severity, item.kind, item.generator, item.region or ""),
    )
    return list(ordered[:limit])
