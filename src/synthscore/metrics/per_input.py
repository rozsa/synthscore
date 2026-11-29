"""Score the predicted distribution of each individual input.

The other metrics pool all rows, so a generator can match the overall
distribution while being wrong for every input. These scores need several
generated draws per input. Both tables are matched to inputs through their
index: each row's label names the input it was drawn for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec
from ._point_mass_transform import _frequent_atoms

__all__ = ["SCORES", "evaluate"]

SCORES: dict[str, ScoreSpec] = {
    spec.name: spec
    for spec in (
        ScoreSpec("per_input.crps", 0.0, "lower", (0.0, np.inf),
                  "mean over numerical columns and inputs of the CRPS / sd(training)"),
        ScoreSpec("per_input.atom_error", 0.0, "lower", (0.0, 1.0),
                  "mean |synth - target| rate of each training point mass, input by input"),
    )
}


def _crps(draws: np.ndarray, outcomes: np.ndarray) -> float:
    """CRPS of the draws, averaged over observed outcomes for one input.

    The spread term uses distinct pairs only, so the expected score does not
    depend on the number of draws.
    """
    ordered = np.sort(draws)
    size = ordered.size
    weights = 2 * np.arange(size) - size + 1
    half_spread = weights @ ordered / (size * (size - 1))
    return float(np.abs(outcomes[:, None] - ordered).mean() - half_spread)


def _prepare(table: pd.DataFrame, schema: TableSchema, name: str) -> pd.DataFrame:
    """Validate a table, keeping the index that names each row's input."""
    return schema.prepare(table, name=name).set_axis(table.index, axis=0)


def _by_input(values: pd.Series) -> dict:
    """The observed values for each input."""
    result = {}
    for key, group in values.groupby(level=0, sort=False):
        array = group.to_numpy()
        result[key] = array[np.isfinite(array)]
    return result


def _column_scores(
    training: np.ndarray, outcomes: dict, draws: dict, min_mass: float,
) -> tuple[float | None, float | None]:
    """CRPS and point-mass error for one column.

    None means the score does not apply to this column. That depends only on the
    training and target values, so every generator is averaged over the same
    columns. NaN means it applies, but this generator cannot be scored.
    """
    scored = [key for key, values in outcomes.items() if values.size]
    if not scored:
        return None, None
    values, frequency = np.unique(training, return_counts=True)
    atoms = values[_frequent_atoms(frequency, min_mass)] if values.size else values
    scale = training.std() if training.size else 0.0
    has_crps = scale > 0
    # One outcome per input says too little about that input's rate.
    has_atoms = atoms.size > 0 and all(outcomes[key].size >= 2 for key in scored)

    if any(draws[key].size < 2 for key in scored):
        return np.nan if has_crps else None, np.nan if has_atoms else None
    crps = np.mean([_crps(draws[key], outcomes[key]) for key in scored]) / scale if has_crps else None
    error = None
    if has_atoms:
        error = float(np.mean([
            abs((draws[key] == atom).mean() - (outcomes[key] == atom).mean())
            for key in scored for atom in atoms
        ]))
    return crps, error


def _average(values: list[float | None]) -> float:
    """Average over the columns a score applies to. One failure leaves it undefined."""
    applicable = [value for value in values if value is not None]
    return float(np.mean(applicable)) if applicable else float("nan")


def evaluate(
    target: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    min_mass: float = 0.05,
) -> MetricReport:
    """Compare generated draws with target outcomes, input by input.

    ``target`` and ``synth`` are indexed by input label. Every input needs the
    same number of generated rows, at least two. ``target`` may hold one observed
    outcome per input, as a holdout does, or many draws from a true process.

    ``per_input.crps`` is a proper score of each input's predicted distribution:
    lower is better, and its ideal of zero is only reachable for outcomes that
    are certain. It is scaled by the standard deviation of ``reference``, so the
    scale does not change with the target. Columns that are constant in
    ``reference`` are left out.

    ``per_input.atom_error`` covers point masses that make up at least
    ``min_mass`` of ``reference``, in columns where every input has at least two
    target outcomes. Rates are estimated from the rows supplied, so even a
    correct generator scores above zero.

    Which columns each score covers depends only on ``reference`` and
    ``target``. Missing values are ignored, but if a covered column has any
    scored input with fewer than two observed draws, the whole score is
    undefined for this generator. A score that covers no column is undefined.
    """
    counts = synth.index.value_counts()
    if set(counts.index) != set(target.index):
        raise ValueError("target and synth must be indexed by the same input labels")
    if counts.nunique() != 1 or counts.iloc[0] < 2:
        raise ValueError("every input needs the same number of generated rows, at least two")
    target = _prepare(target, schema, "real")
    synth = _prepare(synth, schema, "synth")
    reference = schema.prepare(reference, name="reference")

    results = [
        _column_scores(
            reference[column].dropna().to_numpy(),
            _by_input(target[column]), _by_input(synth[column]), min_mass,
        )
        for column in schema.numerical
    ]
    scores = {
        "per_input.crps": _average([crps for crps, _ in results]),
        "per_input.atom_error": _average([error for _, error in results]),
    }
    return MetricReport(scores=scores, details={})
