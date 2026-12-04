"""Descriptive comparisons across datasets with matched coverage."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._results import SCORES

__all__ = ["BenchmarkReport", "summarize_benchmark"]


@dataclass
class BenchmarkReport:
    """Continuous effects first, optional threshold sensitivity second."""

    summary: pd.DataFrame
    dataset_effects: pd.DataFrame
    by_family: pd.DataFrame
    sensitivity: pd.DataFrame


    def consistent_effects(
        self, *, min_pairs: int = 12, min_fraction: float = 2 / 3,
    ) -> pd.DataFrame:
        """Select descriptive findings with consistent direction across paired datasets.

        Ties count in the denominator. The mean and median must agree with the
        majority direction. The cutoffs select report highlights and do not
        estimate statistical significance or practical importance.
        """
        if min_pairs < 1 or not 0.5 < min_fraction <= 1:
            raise ValueError("require min_pairs >= 1 and 0.5 < min_fraction <= 1")
        rows = self.summary
        enough = rows.n_paired.ge(min_pairs) & rows.get("direction_declared", False)
        improved = (
            rows.improved.ge(min_fraction * rows.n_paired)
            & rows.mean_error_delta.lt(0) & rows.median_error_delta.lt(0)
        )
        worsened = (
            rows.worsened.ge(min_fraction * rows.n_paired)
            & rows.mean_error_delta.gt(0) & rows.median_error_delta.gt(0)
        )
        selected = rows.loc[enough & (improved | worsened)].copy()
        selected["direction"] = np.where(improved.loc[selected.index], "Lower error", "Higher error")
        selected["n_agree"] = selected[["improved", "worsened"]].max(axis=1)
        selected["agreement"] = selected.n_agree / selected.n_paired
        return selected.sort_values(["agreement", "n_paired"], ascending=False, kind="stable")


def _validate(frame: pd.DataFrame, key: str, value: str) -> pd.DataFrame:
    keys = ["dataset", "generator", key]
    missing = set([*keys, value]) - set(frame.columns)
    if missing:
        raise ValueError(f"missing benchmark columns: {sorted(missing)}")
    if frame[keys].isna().any(axis=None) or frame.duplicated(keys).any():
        raise ValueError(f"provide one row per dataset, generator and {key}, with no missing keys")
    return frame[[*keys, value]].copy()


def _paired(
    frame: pd.DataFrame, reference: pd.DataFrame, generators: list,
    baseline: str, key: str, value: str,
) -> pd.DataFrame:
    """Align every generator and metric to the same dataset universe."""
    base = frame.loc[frame.generator.eq(baseline)].drop(columns="generator")
    grid = reference.merge(frame[[key]].drop_duplicates(), how="cross")
    grid = grid.merge(pd.DataFrame({"generator": generators}), how="cross")
    grid = grid.merge(frame, on=["dataset", "generator", key], how="left", validate="one_to_one")
    return grid.merge(
        base.rename(columns={value: "baseline_value"}), on=["dataset", key],
        how="left", validate="many_to_one",
    ).assign(baseline=baseline)


def _summarize_effects(effects: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return effects.groupby(keys, sort=False, dropna=False, observed=True).agg(
        n_datasets=("dataset", "size"),
        n_paired=("error_delta", "count"),
        mean_baseline=("paired_baseline", "mean"),
        mean_candidate=("paired_candidate", "mean"),
        mean_error_delta=("error_delta", "mean"),
        median_error_delta=("error_delta", "median"),
        improved=("improved", "sum"),
        worsened=("worsened", "sum"),
        tied=("tied", "sum"),
    ).reset_index()


def _apply_matched_support(effects: pd.DataFrame, support: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "generator", "metric"]
    fields = ["matched_value", "matched_baseline", "n_matched", "n_applicable"]
    _validate(support, "metric", "matched_value")
    if set(fields) - set(support):
        raise ValueError("matched_support requires matched values and support counts")
    support = support[[*keys, *fields]].copy()
    if not pd.MultiIndex.from_frame(support[keys]).isin(pd.MultiIndex.from_frame(effects[keys])).all():
        raise ValueError("matched_support keys must be present in the benchmark comparison")
    counts = support[["n_matched", "n_applicable"]].apply(pd.to_numeric)
    if (
        not np.isfinite(counts.to_numpy()).all()
        or counts.lt(0).any(axis=None)
        or counts.n_matched.gt(counts.n_applicable).any()
    ):
        raise ValueError("matched_support requires 0 <= n_matched <= n_applicable")
    support[counts.columns] = counts
    effects = effects.merge(support, on=keys, how="left", validate="one_to_one")
    modes = pd.MultiIndex.from_frame(support[keys[1:]].drop_duplicates())
    effects["uses_matched_support"] = pd.MultiIndex.from_frame(effects[keys[1:]]).isin(modes)
    for original, matched in (("value", "matched_value"), ("baseline_value", "matched_baseline")):
        values = pd.to_numeric(effects[matched])
        valid = values.where(np.isfinite(values) & effects.n_matched.gt(0))
        effects[original] = effects[original].where(~effects.uses_matched_support, valid)
    return effects


def summarize_benchmark(
    scores: pd.DataFrame,
    *,
    baseline: str,
    higher_is_better: Collection[str] = (),
    lower_is_better: Collection[str] = (),
    screens: pd.DataFrame | None = None,
    matched_support: pd.DataFrame | None = None,
    tie_tolerance: float = 0.0,
) -> BenchmarkReport:
    """Summarize paired dataset-level scores and optional threshold sensitivity.

    Scores have columns `dataset`, `generator`, `metric`, and `value`, with
    one row per combination. Reduce folds, seeds and local findings within
    each dataset before calling. Include datasets without scores using missing
    values so coverage reflects the full benchmark. An optional `family`
    column assigns each dataset to one family.

    Every paired dataset has equal weight. Missing and nonfinite scores are
    unscorable. Both arm means and the error delta use the matched subset.
    Built-in metrics use their registered direction. The direction arguments
    explicitly declare or override a metric's direction. Undeclared custom
    metrics retain the legacy lower-is-better convention in detail tables and
    are excluded from directional highlights. Win/loss counts use the supplied
    absolute tie tolerance in each metric's units.

    Use `matched_support` to replace scalar comparisons with within-table
    matched-support values across one or more metrics. Supply dataset, generator,
    metric, matched_value, matched_baseline, n_matched and n_applicable, with
    one row per dataset, candidate and metric after reducing seeds and folds.
    For any candidate/metric with matched-support input, omitted datasets remain
    unscored. Support counts are retained separately from dataset counts.

    Screens may contain `dataset`, `generator`, `rule`, and `flag`. Each
    rule represents one cutoff configuration and True marks a failure.
    Use missing flags for ineligible datasets. The report counts matched
    failures and transitions per rule. It keeps the screening counts separate
    from continuous effects. Both summaries are descriptive.
    """
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be finite and nonnegative")
    frame = _validate(scores, "metric", "value")
    generators = frame.loc[frame.generator.ne(baseline), "generator"].drop_duplicates().tolist()
    if not frame.generator.eq(baseline).any() or not generators:
        raise ValueError("provide the baseline and at least one other generator")
    higher = set(higher_is_better)
    lower = set(lower_is_better)
    metrics = set(frame.metric)
    if higher - metrics:
        raise ValueError("higher_is_better contains unknown metrics")
    if lower - metrics:
        raise ValueError("lower_is_better contains unknown metrics")
    if higher & lower:
        raise ValueError("a metric cannot be both higher_is_better and lower_is_better")
    declared = (metrics & SCORES.keys()) | higher | lower
    higher |= {metric for metric in metrics & SCORES.keys() if SCORES[metric].better == "higher"} - lower
    reference = scores[["dataset", "family"] if "family" in scores else ["dataset"]].drop_duplicates()
    if reference.dataset.duplicated().any():
        raise ValueError("each dataset must have a single family")
    numeric = pd.to_numeric(frame.value).astype(float)
    frame["value"] = numeric.where(np.isfinite(numeric))
    effects = _paired(frame, reference, generators, baseline, "metric", "value")
    if matched_support is not None:
        effects = _apply_matched_support(effects, matched_support)
    paired = effects.value.notna() & effects.baseline_value.notna()
    effects["paired_candidate"] = effects.value.where(paired)
    effects["paired_baseline"] = effects.baseline_value.where(paired)
    direction = np.where(effects.metric.isin(higher), -1, 1)
    effects["error_delta"] = (effects.paired_candidate - effects.paired_baseline) * direction
    effects["improved"] = effects.error_delta.lt(-tie_tolerance)
    effects["worsened"] = effects.error_delta.gt(tie_tolerance)
    effects["tied"] = effects.error_delta.abs().le(tie_tolerance)
    keys = ["baseline", "generator", "metric"]
    summary = _summarize_effects(effects, keys)
    summary["direction_declared"] = summary.metric.isin(declared)
    families = _summarize_effects(effects, ["family", *keys]) if "family" in effects else pd.DataFrame()

    sensitivity = pd.DataFrame()
    if screens is not None:
        flags = _validate(screens, "rule", "flag")
        if not flags.dataset.isin(reference.dataset).all() or not flags.generator.isin(frame.generator).all():
            raise ValueError("screens must use dataset and generator labels present in scores")
        if any(not isinstance(flag, (bool, np.bool_)) for flag in flags.flag.dropna()):
            raise ValueError("screen flags must be boolean or missing")
        flags["flag"] = flags.flag.astype("boolean")
        thresholds = _paired(flags, reference, generators, baseline, "rule", "flag")
        thresholds["paired"] = thresholds.flag.notna() & thresholds.baseline_value.notna()
        before = thresholds.baseline_value.fillna(False) & thresholds.paired
        after = thresholds.flag.fillna(False) & thresholds.paired
        sensitivity = thresholds.assign(
            baseline_failures=before,
            candidate_failures=after,
            cleared=before & ~after,
            appeared=~before & after,
            persisted=before & after,
        ).groupby(["baseline", "generator", "rule"], sort=False, observed=True).agg(
            n_datasets=("dataset", "size"),
            n_paired=("paired", "sum"),
            baseline_failures=("baseline_failures", "sum"),
            candidate_failures=("candidate_failures", "sum"),
            cleared=("cleared", "sum"),
            appeared=("appeared", "sum"),
            persisted=("persisted", "sum"),
        ).reset_index()
    return BenchmarkReport(summary, effects, families, sensitivity)
