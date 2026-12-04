"""Compare repeated generator runs against a shared real holdout."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ._coverage import matched_coverage
from ._diagnose import _CutoffCache, diagnose
from ._results import TARGETS, paired_differences, summarize_runs
from .metrics._base import MetricReport
from .schema import TableSchema


@dataclass
class ComparisonReport:
    """Per-run diagnostics and summaries across seeds."""

    reports: dict[str, dict[int, MetricReport]]
    per_seed: pd.DataFrame
    summary: pd.DataFrame
    paired: pd.DataFrame | None = None
    target: str = "holdout"
    #: The schema columns of the target, and of each generator with its runs pooled.
    target_data: pd.DataFrame | None = field(default=None, repr=False)
    #: Prepared per-seed tables ``{generator: {seed: frame}}``; pooled ``samples`` is derived.
    seed_samples: dict[str, dict[int, pd.DataFrame]] = field(default_factory=dict, repr=False)
    schema: TableSchema | None = field(default=None, repr=False)
    coverage: pd.DataFrame | None = None
    coverage_paired: pd.DataFrame | None = None
    #: Cached pooled generator tables; prefer ``seed_samples`` as the source of truth.
    _samples: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False, compare=False)

    input_indexed: frozenset[str] = frozenset()

    @property
    def target_label(self) -> str:
        return TARGETS[self.target]

    @property
    def samples(self) -> dict[str, pd.DataFrame]:
        """Pooled generator tables, built once from ``seed_samples`` when needed."""
        if self._samples:
            return self._samples
        if not self.seed_samples:
            return self._samples
        self._samples = {
            generator: pd.concat(
                [by_seed[seed] for seed in sorted(by_seed)],
                ignore_index=True,
            )
            for generator, by_seed in self.seed_samples.items()
        }
        return self._samples


def compare_runs(
    real: pd.DataFrame,
    runs: Mapping[str, Mapping[int, pd.DataFrame]],
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    baseline: str | None = None,
    target: str = "holdout",
    **diagnose_options: Any,
) -> ComparisonReport:
    """Score generated tables by model and seed against one fixed target table.

    The table ``real`` is a holdout by default. If it is a sample from a known
    true process, pass ``target="true_process"`` so reports name it correctly.

    Each run gets equal weight. Missing scores are excluded from summaries.
    Infinite scores remain in the mean and worst score. Standard deviation
    uses the sample formula and is undefined with fewer than two scores or
    any infinite score. Ties for worst use the lowest seed.

    Set ``baseline`` for differences on shared seeds. Pair seeds only when
    they represent matched experimental conditions. Positive ``error_delta``
    means the run scored worse than the baseline. Extra keyword arguments
    are passed to :func:`diagnose`.

    By default each run uses KS screening. Columns that fail the screen on
    any run are re-scored with shared numeric follow-up (shape and spikes)
    for every run, so detail tables stay aligned across models. Pass
    ``full=True`` to skip screening and compute all numeric detail.
    """
    return score_runs(
        real, runs, schema, reference=reference, baseline=baseline, target=target, **diagnose_options,
    )


def _triggered_follow_up_columns(report: MetricReport) -> list[str]:
    checks = report.details.get("checks")
    if checks is None or checks.empty or "status" not in checks.columns:
        return []
    return checks.loc[checks["status"] == "evaluated", "column"].tolist()


def _needs_shared_follow_up(report: MetricReport, shared: Sequence[str]) -> bool:
    if not shared:
        return False
    checks = report.details.get("checks")
    if checks is None or checks.empty or "status" not in checks.columns:
        return True
    status = checks.set_index("column")["status"]
    for column in shared:
        if column not in status.index:
            return True
        if status.loc[column] not in {"evaluated", "evaluated_shared"}:
            return True
    return False


def score_runs(
    real: pd.DataFrame,
    runs: Mapping[str, Mapping[int, pd.DataFrame]],
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None,
    baseline: str | None,
    target: str,
    extra_report: Callable[[str, int], MetricReport] | None = None,
    **diagnose_options: Any,
) -> ComparisonReport:
    """:func:`compare_runs`, plus optional metrics for each ``(generator, seed)``."""
    if not runs or any(not samples for samples in runs.values()):
        raise ValueError("provide at least one generator and one run per generator")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}")
    if baseline is not None and baseline not in runs:
        raise ValueError(f"unknown baseline generator {baseline!r}")

    options = dict(diagnose_options)
    caller_follow_up = list(options.pop("follow_up_columns", ()) or ())
    full = bool(options.get("full", False))
    reports: dict[str, dict[int, MetricReport]] = {}
    cutoff_cache: _CutoffCache = {}
    for generator, samples in runs.items():
        reports[generator] = {}
        for seed, sample in sorted(samples.items()):
            report = diagnose(
                real, sample, schema, reference=reference, _cutoff_cache=cutoff_cache,
                follow_up_columns=caller_follow_up or None, **options,
            )
            reports[generator][seed] = report

    if not full:
        shared: list[str] = []
        seen: set[str] = set()
        for by_seed in reports.values():
            for report in by_seed.values():
                for column in _triggered_follow_up_columns(report):
                    if column not in seen:
                        seen.add(column)
                        shared.append(column)
        for column in caller_follow_up:
            if column not in seen:
                seen.add(column)
                shared.append(column)
        if shared:
            for generator, samples in runs.items():
                for seed, sample in sorted(samples.items()):
                    if not _needs_shared_follow_up(reports[generator][seed], shared):
                        continue
                    report = diagnose(
                        real, sample, schema, reference=reference,
                        _cutoff_cache=cutoff_cache, follow_up_columns=shared, **options,
                    )
                    reports[generator][seed] = report

    if extra_report is not None:
        for generator, by_seed in reports.items():
            for seed, report in by_seed.items():
                extra = extra_report(generator, seed)
                report.scores.update(extra.scores)
                report.details.update(extra.details)

    rows = [
        {"generator": generator, "seed": seed, "metric": metric, "value": value}
        for generator, by_seed in reports.items()
        for seed, report in by_seed.items()
        for metric, value in report.scores.items()
    ]
    per_seed = pd.DataFrame(rows)
    paired = None if baseline is None else paired_differences(per_seed, baseline)
    seed_samples = {
        generator: {
            seed: schema.prepare(sample).set_axis(sample.index)
            for seed, sample in sorted(samples.items())
        }
        for generator, samples in runs.items()
    }
    coverage = None
    coverage_paired = None
    if options.get("coverage"):
        coverage = pd.concat([
            report.details["metric_coverage"].assign(generator=generator, seed=seed)
            for generator, by_seed in reports.items()
            for seed, report in by_seed.items()
        ], ignore_index=True)
        if baseline is not None:
            coverage_paired = matched_coverage(reports, baseline)
    return ComparisonReport(
        reports,
        per_seed,
        summarize_runs(per_seed),
        paired,
        target,
        schema.prepare(real).set_axis(real.index),
        seed_samples=seed_samples,
        schema=schema,
        coverage=coverage,
        coverage_paired=coverage_paired,
    )
