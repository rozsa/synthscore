"""Discover → characterize → fold-screen for structural findings.

Descriptive only: no new aggregate scores and no significance claims. Fold
screens require the same kind/generator/columns on a fraction of overlapping CV
folds; that is a persistence filter, not formal confirmation. Cluster geometry
uses a supplied two-component GMM plus corridor rule (same estimand as the
structural-report pilot), not automatic multimodal discovery. Tail attribution
uses a fixed absolute-max quantile threshold; conditional screens use a small
set of declared numeric outcomes and leading categoricals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.mixture import GaussianMixture

from .._compare import ComparisonReport
from ..schema import TableSchema
from ._findings import (
    KIND_CLUSTER_GEOMETRY,
    KIND_CONDITIONAL_VARIANCE,
    KIND_TAIL_ATTRIBUTION,
    Finding,
)

_CENTRAL_PEARSON_GAP = 0.10
_BRIDGE_GAP = 0.02
_WITHIN_LOG = 0.50
_BETWEEN_LOG = 0.50
_MEAN_PROFILE = 0.20
_MOST_FINDINGS = 6
_MOST_NUM_PAIRS = 3
_MOST_CAT_CONDITIONERS = 3
_MIN_ROWS = 80
_MIN_STRATUM = 5


def _finite(value: float) -> float:
    return float(value) if np.isfinite(value) else 0.0


def _numeric_pairs(schema: TableSchema, target: pd.DataFrame) -> list[tuple[str, str]]:
    nums = [column for column in schema.numerical if column in target.columns]
    if len(nums) < 2:
        return []
    scored: list[tuple[float, str, str]] = []
    for left, right in combinations(nums, 2):
        values = target[[left, right]].dropna()
        if len(values) < _MIN_ROWS:
            continue
        association = spearmanr(values[left], values[right]).statistic
        strength = abs(float(association)) if np.isfinite(association) else 0.0
        scored.append((strength, left, right))
    scored.sort(reverse=True)
    return [(left, right) for _, left, right in scored[:_MOST_NUM_PAIRS]]


def _conditional_specs(schema: TableSchema, target: pd.DataFrame) -> list[tuple[str, tuple[str, ...]]]:
    nums = [column for column in schema.numerical if column in target.columns]
    cats = [column for column in schema.categorical if column in target.columns]
    if not nums or not cats:
        return []
    conditioners = tuple(cats[:_MOST_CAT_CONDITIONERS])
    # Prefer a declared target column when present.
    preferred = schema.target if schema.target in nums else nums[0]
    ordered = [preferred, *[column for column in nums if column != preferred]]
    return [(column, conditioners) for column in ordered[:2]]


def fit_tail_region(reference: pd.DataFrame, left: str, right: str) -> dict | None:
    frame = reference[[left, right]].dropna()
    if len(frame) < _MIN_ROWS:
        return None
    values = frame.to_numpy(dtype=float)
    return {
        "threshold": float(np.quantile(np.abs(values).max(axis=1), 0.975)),
        "mu": values.mean(axis=0),
        "sd": values.std(axis=0, ddof=0),
    }


def fit_cluster_region(reference: pd.DataFrame, left: str, right: str) -> dict | None:
    frame = reference[[left, right]].dropna()
    if len(frame) < _MIN_ROWS:
        return None
    model = GaussianMixture(2, random_state=0, n_init=2).fit(frame.to_numpy(dtype=float))
    order = np.argsort(model.weights_)[::-1]
    return {"mu": model.means_[order], "cov": model.covariances_[order]}


def fit_conditional_weights(
    reference: pd.DataFrame,
    outcome: str,
    conditioners: Sequence[str],
) -> dict | None:
    columns = [outcome, *conditioners]
    frame = reference[list(columns)].dropna()
    if len(frame) < _MIN_ROWS:
        return None
    weights = frame.groupby(list(conditioners), observed=False).size() / len(frame)
    if weights.empty:
        return None
    return {"weights": weights, "outcome": outcome, "conditioners": tuple(conditioners)}


def _tail_stats(frame: pd.DataFrame, left: str, right: str, fitted: dict) -> dict[str, float] | None:
    values = frame[[left, right]].dropna().to_numpy(dtype=float)
    if len(values) < _MIN_ROWS or np.any(fitted["sd"] <= 0):
        return None
    extreme = np.abs(values).max(axis=1) > fitted["threshold"]
    if extreme.all() or (~extreme).sum() < 20:
        return None
    scale = values.std(axis=0, ddof=0)
    if np.any(scale <= 0):
        return None
    cross = ((values - values.mean(0)) / scale).prod(1)
    return {
        "pearson": float(cross.mean()),
        "central_pearson": float(np.corrcoef(values[~extreme].T)[0, 1]),
        "central_contrib": float((cross * ~extreme).mean()),
        "tail_contrib": float((cross * extreme).mean()),
        "tail_mass": float(extreme.mean()),
    }


def _cluster_stats(frame: pd.DataFrame, left: str, right: str, fitted: dict) -> dict[str, float] | None:
    values = frame[[left, right]].dropna().to_numpy(dtype=float)
    if len(values) < _MIN_ROWS:
        return None
    delta = values[:, None, :] - fitted["mu"]
    try:
        precision = np.linalg.inv(fitted["cov"])
    except np.linalg.LinAlgError:
        return None
    mahalanobis = np.einsum("nki,kij,nkj->nk", delta, precision, delta)
    inside = mahalanobis <= chi2.ppf(0.99, 2)
    axis = fitted["mu"][1] - fitted["mu"][0]
    denom = float(axis @ axis)
    if denom <= 0:
        return None
    projection = (values - fitted["mu"][0]) @ axis / denom
    perpendicular = np.linalg.norm(values - fitted["mu"][0] - projection[:, None] * axis, axis=1)
    normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    width = 2 * np.sqrt(float(normal @ fitted["cov"][0] @ normal))
    bridge = (projection > 0.15) & (projection < 0.85) & (perpendicular < width) & ~inside.any(1)
    return {
        "pearson": float(np.corrcoef(values.T)[0, 1]),
        "bridge_mass": float(bridge.mean()),
        "outside_mass": float((~inside.any(1)).mean()),
        "small_core_mass": float(inside[:, 1].mean()),
    }


def _category_stats(frame: pd.DataFrame, fitted: dict) -> dict | None:
    outcome = fitted["outcome"]
    conditioners = list(fitted["conditioners"])
    columns = [outcome, *conditioners]
    data = frame[columns].dropna()
    if len(data) < _MIN_ROWS:
        return None
    stats = (
        data.groupby(conditioners, observed=False)[outcome]
        .agg(["mean", "var", "size"])
        .reindex(fitted["weights"].index)
    )
    weights = fitted["weights"].to_numpy(dtype=float)
    means = stats["mean"].to_numpy(dtype=float)
    variances = stats["var"].to_numpy(dtype=float)
    counts = stats["size"].to_numpy(dtype=float)
    if not np.isfinite(means).any() or not np.isfinite(variances).any():
        return None
    # Common-weight plug-in; missing strata contribute 0 weight mass already.
    valid = np.isfinite(means) & np.isfinite(variances) & (counts >= _MIN_STRATUM)
    if not valid.any():
        return None
    use_w = np.where(valid, weights, 0.0)
    if use_w.sum() <= 0:
        return None
    use_w = use_w / use_w.sum()
    center = float(use_w @ np.nan_to_num(means, nan=0.0))
    return {
        "within": float(use_w @ np.nan_to_num(variances, nan=0.0)),
        "between": float(use_w @ ((np.nan_to_num(means, nan=center) - center) ** 2)),
        "conditional_means": means,
        "counts": counts,
        "valid_mass": float(weights[valid].sum()) if hasattr(weights, "__getitem__") else float(valid.mean()),
    }


def characterize_tail(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    left: str,
    right: str,
    fitted: dict,
    *,
    generator: str,
) -> Finding | None:
    real_stats = _tail_stats(real, left, right, fitted)
    synth_stats = _tail_stats(synth, left, right, fitted)
    if real_stats is None or synth_stats is None:
        return None
    central_gap = abs(synth_stats["central_pearson"] - real_stats["central_pearson"])
    if central_gap < _CENTRAL_PEARSON_GAP:
        return None
    tail_gap = abs(synth_stats["tail_contrib"] - real_stats["tail_contrib"])
    pearson_gap = abs(synth_stats["pearson"] - real_stats["pearson"])
    return Finding(
        kind=KIND_TAIL_ATTRIBUTION,
        generator=generator,
        columns=(left, right),
        severity=max(central_gap, tail_gap),
        region="central",
        evidence={
            "central_pearson_gap": central_gap,
            "tail_contrib_gap": tail_gap,
            "pearson_gap": pearson_gap,
            "central_pearson_real": real_stats["central_pearson"],
            "central_pearson_synth": synth_stats["central_pearson"],
        },
        support={
            "tail_mass_real": real_stats["tail_mass"],
            "tail_mass_synth": synth_stats["tail_mass"],
        },
        summary=(
            f"Central-region association for {left}/{right} stays weak while "
            "overall or tail contribution can change."
        ),
    )


def characterize_cluster(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    left: str,
    right: str,
    fitted: dict,
    *,
    generator: str,
) -> Finding | None:
    real_stats = _cluster_stats(real, left, right, fitted)
    synth_stats = _cluster_stats(synth, left, right, fitted)
    if real_stats is None or synth_stats is None:
        return None
    bridge_gap = abs(synth_stats["bridge_mass"] - real_stats["bridge_mass"])
    if bridge_gap < _BRIDGE_GAP:
        return None
    core_gap = abs(synth_stats["small_core_mass"] - real_stats["small_core_mass"])
    pearson_gap = abs(synth_stats["pearson"] - real_stats["pearson"])
    return Finding(
        kind=KIND_CLUSTER_GEOMETRY,
        generator=generator,
        columns=(left, right),
        severity=max(bridge_gap, core_gap),
        region="bridge_vs_minority_core",
        evidence={
            "bridge_mass_gap": bridge_gap,
            "small_core_mass_gap": core_gap,
            "pearson_gap": pearson_gap,
            "bridge_mass_real": real_stats["bridge_mass"],
            "bridge_mass_synth": synth_stats["bridge_mass"],
        },
        support={
            "outside_mass_real": real_stats["outside_mass"],
            "outside_mass_synth": synth_stats["outside_mass"],
        },
        summary=(
            f"Bridge-region mass for {left}/{right} disagrees with reference "
            "envelopes (2-component GMM corridor); Pearson may still match."
        ),
    )


def characterize_conditional(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    fitted: dict,
    *,
    generator: str,
) -> Finding | None:
    real_stats = _category_stats(real, fitted)
    synth_stats = _category_stats(synth, fitted)
    if real_stats is None or synth_stats is None:
        return None
    if real_stats["within"] <= 0:
        return None
    within_ratio = synth_stats["within"] / real_stats["within"]
    between_ratio = synth_stats["between"] / max(real_stats["between"], 1e-12)
    within_log = abs(np.log(max(within_ratio, 1e-12)))
    between_log = abs(np.log(max(between_ratio, 1e-12)))
    weights = fitted["weights"].to_numpy(dtype=float)
    mean_mae = float(
        np.nansum(
            weights
            * np.abs(
                np.nan_to_num(real_stats["conditional_means"], nan=0.0)
                - np.nan_to_num(synth_stats["conditional_means"], nan=0.0)
            )
        )
    )
    if within_log < _WITHIN_LOG and between_log < _BETWEEN_LOG and mean_mae < _MEAN_PROFILE:
        return None
    outcome = fitted["outcome"]
    conditioners = fitted["conditioners"]
    return Finding(
        kind=KIND_CONDITIONAL_VARIANCE,
        generator=generator,
        columns=(outcome, *conditioners),
        severity=max(within_log, between_log, mean_mae),
        region="strata_" + "_".join(conditioners),
        evidence={
            "within_log_error": _finite(within_log),
            "between_log_error": _finite(between_log),
            "mean_profile_mae": mean_mae,
            "within_real": real_stats["within"],
            "within_synth": synth_stats["within"],
        },
        support={
            "valid_mass_real": real_stats["valid_mass"],
            "valid_mass_synth": synth_stats["valid_mass"],
            "n_strata_reference": float(len(weights)),
        },
        summary=(
            f"Conditional mean/variance of {outcome} given {', '.join(conditioners)} "
            "disagrees under common reference weights."
        ),
    )


def _finding_key(item: Finding) -> tuple:
    return (item.kind, item.generator, item.columns)


def characterize_tables(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    generator: str,
    reference: pd.DataFrame | None = None,
) -> list[Finding]:
    """Discover candidates on one real/synth pair and characterize each."""
    ref = reference if reference is not None else real
    findings: list[Finding] = []
    for left, right in _numeric_pairs(schema, ref):
        fitted = fit_tail_region(ref, left, right)
        if fitted is not None:
            item = characterize_tail(real, synth, left, right, fitted, generator=generator)
            if item is not None:
                findings.append(item)
        fitted = fit_cluster_region(ref, left, right)
        if fitted is not None:
            item = characterize_cluster(real, synth, left, right, fitted, generator=generator)
            if item is not None:
                findings.append(item)
    for outcome, conditioners in _conditional_specs(schema, ref):
        fitted = fit_conditional_weights(ref, outcome, conditioners)
        if fitted is None:
            continue
        item = characterize_conditional(real, synth, fitted, generator=generator)
        if item is not None:
            findings.append(item)
    findings.sort(key=lambda item: (-item.severity, item.kind, item.generator, item.region or ""))
    return findings


def confirm_findings_by_fold(
    candidates: Sequence[Finding],
    per_fold_keys: Sequence[set[tuple]],
    *,
    min_fraction: float = 0.5,
) -> list[Finding]:
    """Keep findings whose kind/generator/columns pass a fold-fraction screen.

    Overlapping CV folds make this a descriptive persistence filter, not an
    independent confirmation or significance test. Severity remains within-kind.
    """
    if not candidates:
        return []
    n_folds = len(per_fold_keys)
    if n_folds <= 1:
        return list(candidates)[:_MOST_FINDINGS]
    need = max(1, int(np.ceil(min_fraction * n_folds)))
    kept = []
    for item in candidates:
        key = _finding_key(item)
        hits = sum(1 for keys in per_fold_keys if key in keys)
        if hits >= need:
            support = dict(item.support)
            support["n_folds_passing"] = float(hits)
            support["n_folds"] = float(n_folds)
            # Backward-compatible alias; prefer n_folds_passing in new code.
            support["n_folds_confirmed"] = float(hits)
            kept.append(
                Finding(
                    kind=item.kind,
                    generator=item.generator,
                    columns=item.columns,
                    severity=item.severity,
                    region=item.region,
                    evidence=dict(item.evidence),
                    support=support,
                    summary=item.summary,
                )
            )
    kept.sort(key=lambda item: (-item.severity, item.kind, item.generator, item.region or ""))
    return kept[:_MOST_FINDINGS]


def collect_structural_findings(
    folds: Mapping[tuple[int, int], ComparisonReport],
    models: Sequence[str],
    *,
    min_fraction: float = 0.5,
) -> list[Finding]:
    """Pooled discover/characterize, then fold-screen on per-fold characterizations."""
    reports = list(folds.values())
    if not reports or any(report.target_data is None or report.schema is None for report in reports):
        return []
    schema = reports[0].schema
    assert schema is not None
    target = pd.concat([report.target_data for report in reports], ignore_index=True)
    # Fit reference structure on the pooled target (holdouts). Descriptive only.
    candidates: list[Finding] = []
    for generator in models:
        if any(generator not in report.samples for report in reports):
            continue
        synth = pd.concat([report.samples[generator] for report in reports], ignore_index=True)
        candidates.extend(
            characterize_tables(target, synth, schema, generator=generator, reference=target)
        )
    # Deduplicate by key keeping max severity before confirm.
    best: dict[tuple, Finding] = {}
    for item in candidates:
        key = _finding_key(item)
        if key not in best or item.severity > best[key].severity:
            best[key] = item
    candidates = sorted(
        best.values(),
        key=lambda item: (-item.severity, item.kind, item.generator, item.region or ""),
    )
    per_fold_keys: list[set[tuple]] = []
    for report in reports:
        assert report.target_data is not None and report.schema is not None
        keys: set[tuple] = set()
        for generator in models:
            if generator not in report.samples:
                continue
            for item in characterize_tables(
                report.target_data,
                report.samples[generator],
                report.schema,
                generator=generator,
                reference=report.target_data,
            ):
                keys.add(_finding_key(item))
        per_fold_keys.append(keys)
    return confirm_findings_by_fold(candidates, per_fold_keys, min_fraction=min_fraction)
