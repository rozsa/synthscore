"""Score saved samples across repeated data splits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ._compare import ComparisonReport, score_runs
from ._coverage import matched_coverage
from ._results import TARGETS, paired_differences, summarize_folds
from ._samples import SplitKey, read_samples, read_splits, read_target
from .metrics import per_input as per_input_metrics
from .schema import TableSchema

__all__ = ["CrossValidationReport", "evaluate_samples"]


@dataclass
class CrossValidationReport:
    """Fold-level comparisons and their summaries.

    ``folds`` maps ``(repeat, fold)`` to the comparison for that split.
    ``per_fold`` averages generator seeds within each fold. ``summary`` averages
    folds within a repeat, then repeats. ``repeat_std`` shows how much the result
    moves with the split assignment and generation randomness. It is not the
    uncertainty of the wider population, because folds reuse the same rows.

    ``split_method`` is ``"shuffled"``, ``"stratified"`` or ``"custom"``. For
    stratified splits, ``strata`` counts each stratum in every training and
    holdout part. It is empty otherwise.
    """

    folds: dict[tuple[int, int], ComparisonReport]
    per_fold: pd.DataFrame
    summary: pd.DataFrame
    sizes: pd.DataFrame
    target: str
    split_method: str
    strata: pd.DataFrame

    @property
    def target_label(self) -> str:
        return TARGETS[self.target]

    def paired(self, baseline: str) -> pd.DataFrame:
        """Differences from ``baseline`` on matching folds.

        Positive ``error_delta`` means worse than the baseline. Folds overlap, so
        do not treat these rows as independent samples in a significance test.
        """
        if baseline not in set(self.per_fold["generator"]):
            raise ValueError(f"unknown baseline generator {baseline!r}")
        return paired_differences(self.per_fold, baseline, keys=("repeat", "fold"))


    def paired_coverage(self, baseline: str) -> pd.DataFrame:
        """Coverage and differences on matched seeds and support within each fold."""
        if baseline not in set(self.per_fold["generator"]):
            raise ValueError(f"unknown baseline generator {baseline!r}")
        if any(fold.coverage is None for fold in self.folds.values()):
            raise ValueError("evaluate with coverage=True to compare matched coverage")
        return pd.concat([
            matched_coverage(fold.reports, baseline).assign(repeat=repeat, fold=number)
            for (repeat, number), fold in self.folds.items()
        ], ignore_index=True)


def _score_split(
    train: pd.DataFrame, holdout: pd.DataFrame, real: pd.DataFrame,
    runs: Mapping[str, Mapping[int, pd.DataFrame]], schema: TableSchema, *,
    target_kind: str, per_input: bool, diagnose_options: Mapping[str, Any],
) -> tuple[ComparisonReport, dict[str, int]]:
    """Score one split's samples against ``real``: its holdout or a true sample."""

    def per_input_scores(generator: str, run: int) -> Mapping[str, float]:
        # These need the original index, which names each row's input.
        sample = runs[generator][run]
        return per_input_metrics.evaluate(real, sample, schema, reference=train).scores

    # The pooled metrics read rows by position, whatever the index holds.
    positional = {
        name: {run: sample.reset_index(drop=True) for run, sample in samples.items()}
        for name, samples in runs.items()
    }
    report = score_runs(
        real.reset_index(drop=True), positional, schema, reference=train, baseline=None,
        target=target_kind, extra_scores=per_input_scores if per_input else None,
        _holdout=holdout.reset_index(drop=True), **diagnose_options,
    )
    generated = len(next(iter(next(iter(runs.values())).values())))
    sizes = dict(n_train=len(train), n_holdout=len(holdout), n_target=len(real), n_generated=generated)
    return report, sizes


def _assemble(
    results: Mapping[SplitKey, tuple[ComparisonReport, dict[str, int]]],
    target_kind: str, method: str, strata: pd.DataFrame,
) -> CrossValidationReport:
    frames, sizes = [], []
    for (repeat, fold), (report, counts) in results.items():
        frames.append(report.per_seed.assign(repeat=repeat, fold=fold))
        sizes.append(dict(repeat=repeat, fold=fold, **counts))
    keys = ["generator", "metric", "repeat", "fold"]
    per_fold = (
        pd.concat(frames, ignore_index=True)
        .groupby(keys, sort=False)["value"].agg(lambda v: v.to_numpy().mean())
        .reset_index()
    )
    return CrossValidationReport(
        {split: report for split, (report, _) in results.items()},
        per_fold, summarize_folds(per_fold, ["generator", "metric"]), pd.DataFrame(sizes),
        target_kind, method, strata,
    )


def evaluate_samples(
    data: pd.DataFrame,
    samples: Mapping[str, pd.DataFrame],
    schema: TableSchema,
    *,
    splits: pd.DataFrame,
    target: pd.DataFrame | None = None,
    per_input: bool = False,
    **diagnose_options: Any,
) -> CrossValidationReport:
    """Score saved samples across splits. No generator or model is needed.

    ``data`` is the original table, in the row order used to make ``splits``.
    ``splits`` comes from :func:`~synthscore.make_splits`. ``samples`` maps each
    generator's name to one table with columns ``repeat``, ``fold``, ``seed``
    and the generated columns in ``schema``. Add ``row``, the position in
    ``data`` of the held-out input behind each generated row, if the samples
    depend on the inputs. It is required for ``per_input``.

    To make the samples, fit each generator on a split's training rows only,
    including its preprocessing, and give it no held-out values of the
    generated columns. The library cannot check this.

    Without ``target``, each split is scored against its held-out rows. For a
    known true process, pass a table with ``repeat``, ``fold`` and the generated
    columns, sampled independently of every generator. If the target is sampled
    for particular inputs, add ``row`` as in ``samples``, and sample every
    held-out input equally often. Without ``row``, the library cannot check this.
    Leave it out for whole generated tables. To keep a
    true-process baseline, also add its samples to ``samples`` with the usual
    output size.

    Every table must cover every split. All generators need the same seeds and,
    within a split, the same number of rows. Rows named by ``row`` must have
    been held out, and every held-out row needs the same number of them. These
    checks cannot tell which data or model produced a table.

    Training rows are the reference for tail cutoffs and point masses. Copy
    checks compare with the held-out rows, also when ``target`` is given. Other
    keyword arguments are passed to ``diagnose`` via :func:`compare_runs`.
    Within each split, KS-triggered numeric follow-up is shared across
    generators; pass ``full=True`` to skip screening.

    The usual scores pool all held-out inputs. Set ``per_input`` to also score
    each input's predicted distribution with :mod:`synthscore.metrics.per_input`.
    That needs at least two generated rows per input and a unique ``data`` index.
    """
    if diagnose_options.get("pair_permutations") and (per_input or any("row" in t for t in samples.values())):
        raise ValueError("row permutation is not supported for input-indexed or conditional samples")
    if "reference" in diagnose_options:
        raise ValueError("the training rows of each split are always the reference")
    if per_input and not data.index.is_unique:
        raise ValueError("per_input needs a unique data index to name each input")
    options = dict(diagnose_options)
    positions, method, strata = read_splits(splits, len(data))
    runs = read_samples(samples, positions, schema, data.index, need_row=per_input)
    truth = None if target is None else read_target(target, positions, schema, data.index, per_input)
    target_kind = "holdout" if target is None else "true_process"
    results = {}
    for split, (train_rows, holdout_rows) in positions.items():
        holdout = data.iloc[holdout_rows]
        results[split] = _score_split(
            data.iloc[train_rows], holdout, holdout if truth is None else truth[split], runs[split],
            schema, target_kind=target_kind, per_input=per_input, diagnose_options=options,
        )
    return _assemble(results, target_kind, method, strata)
