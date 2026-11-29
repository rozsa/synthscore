"""Compare repeated generator runs against a shared real holdout."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    samples: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    coverage: pd.DataFrame | None = None
    coverage_paired: pd.DataFrame | None = None

    @property
    def target_label(self) -> str:
        return TARGETS[self.target]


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
    are passed to :func:`diagnose`. All diagnostic detail is computed by
    default; pass ``full=False`` to opt into KS screening.
    """
    return score_runs(
        real, runs, schema, reference=reference, baseline=baseline, target=target, **diagnose_options,
    )


def score_runs(
    real: pd.DataFrame,
    runs: Mapping[str, Mapping[int, pd.DataFrame]],
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None,
    baseline: str | None,
    target: str,
    extra_scores: Callable[[str, int], Mapping[str, float]] | None = None,
    **diagnose_options: Any,
) -> ComparisonReport:
    """:func:`compare_runs`, plus optional scores for each ``(generator, seed)``."""
    if not runs or any(not samples for samples in runs.values()):
        raise ValueError("provide at least one generator and one run per generator")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {sorted(TARGETS)}")
    if baseline is not None and baseline not in runs:
        raise ValueError(f"unknown baseline generator {baseline!r}")

    diagnose_options = {"full": True, **diagnose_options}
    reports = {}
    rows = []
    cutoff_cache: _CutoffCache = {}
    for generator, samples in runs.items():
        reports[generator] = {}
        for seed, sample in sorted(samples.items()):
            report = diagnose(
                real, sample, schema, reference=reference, _cutoff_cache=cutoff_cache, **diagnose_options,
            )
            if extra_scores is not None:
                report.scores.update(extra_scores(generator, seed))
            reports[generator][seed] = report
            rows.extend(
                {"generator": generator, "seed": seed, "metric": metric, "value": value}
                for metric, value in report.scores.items()
            )
    per_seed = pd.DataFrame(rows)
    paired = None if baseline is None else paired_differences(per_seed, baseline)
    pooled = {
        generator: pd.concat(
            [schema.prepare(samples[seed]) for seed in sorted(samples)], ignore_index=True)
        for generator, samples in runs.items()
    }
    coverage = None
    coverage_paired = None
    if diagnose_options.get("coverage"):
        coverage = pd.concat([
            report.details["metric_coverage"].assign(generator=generator, seed=seed)
            for generator, runs in reports.items()
            for seed, report in runs.items()
        ], ignore_index=True)
        if baseline is not None:
            coverage_paired = matched_coverage(reports, baseline)
    return ComparisonReport(
        reports, per_seed, summarize_runs(per_seed), paired, target, schema.prepare(real), pooled,
        coverage=coverage, coverage_paired=coverage_paired,
    )
