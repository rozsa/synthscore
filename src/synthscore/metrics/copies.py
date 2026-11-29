"""Check whether generated rows copy, or nearly copy, training rows.

Some generated rows match training rows by chance, especially with few distinct
values. So every rate is compared with the same rate for held-out real rows,
which the generator never saw.

The distance between two rows is the mean over columns of a per-column distance:
for a numerical column, the absolute difference divided by the training range;
for a categorical column, 0 for the same category and 1 otherwise. A value
missing from both rows counts as the same, and from only one as 1.

A *near copy* is a row at least as close to a training row as the closest 5% of
held-out rows are. These checks find rows that were repeated or barely changed.
They do not find copies altered further than that, and a low score does not
show that data is private.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

SCORES: dict[str, ScoreSpec] = {
    f"copies.{name}": ScoreSpec(f"copies.{name}", 0.0, "lower", (0.0, 1.0), description)
    for name, description in (
        ("exact_excess", "share of rows identical to a training row, above the held-out share"),
        ("near_excess", "share of near copies of training rows, above the held-out share"),
    )
}

_NEAR_QUANTILE = 0.05
_CELLS = 1_000_000  # row pairs compared at once, which bounds memory


def _nearest(rows: np.ndarray, others: np.ndarray, numerical: np.ndarray) -> np.ndarray:
    """Distance from each row to its closest row in ``others``.

    Numerical columns are already divided by their scale, and categorical ones
    hold integer codes. ``numerical`` marks which is which.
    """
    batch = max(1, _CELLS // len(others))
    result = np.empty(len(rows))
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        total = np.zeros((len(chunk), len(others)))
        for column, is_numerical in enumerate(numerical):
            left, right = chunk[:, column, None], others[None, :, column]
            if is_numerical:
                missing_left, missing_right = np.isnan(left), np.isnan(right)
                difference = np.abs(left - right)
                difference[missing_left | missing_right] = 1.0
                difference[missing_left & missing_right] = 0.0
                total += difference
            else:
                total += left != right
        result[start:start + batch] = total.min(axis=1)
    # Rounding keeps equal distances equal after floating-point addition.
    return np.round(result / len(numerical), 12)


def _encode(
    tables: list[pd.DataFrame], schema: TableSchema,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Turn prepared tables into arrays, scaled by the first table, the training rows."""
    encoded = [np.empty((len(table), len(schema.columns))) for table in tables]
    numerical = np.array([name in schema.numerical for name in schema.columns])
    for column, name in enumerate(schema.columns):
        if numerical[column]:
            observed = tables[0][name].dropna().to_numpy()
            spread = np.ptp(observed) if observed.size else 0.0
            values = [table[name].to_numpy() / (spread if spread > 0 else 1.0) for table in tables]
        else:
            codes = pd.factorize(pd.concat([table[name] for table in tables], ignore_index=True))[0]
            values = np.split(codes, np.cumsum([len(table) for table in tables])[:-1])
        for array, value in zip(encoded, values, strict=True):
            array[:, column] = value
    return encoded, numerical


def _exact_matches(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Equality on prepared cells, before scaling or rounding distances."""
    def key(row):
        return tuple(None if pd.isna(value) else value for value in row)

    training = {key(row) for row in train.itertuples(index=False, name=None)}
    return np.fromiter(
        (key(row) in training for row in rows.itertuples(index=False, name=None)),
        dtype=bool, count=len(rows),
    )


def _at_most(table: pd.DataFrame, max_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(table) <= max_rows:
        return table
    return table.iloc[np.sort(rng.choice(len(table), max_rows, replace=False))]


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    max_rows: int = 2000,
    random_state: int = 0,
) -> MetricReport:
    """Compare how often synthetic and held-out rows copy training rows.

    ``reference`` holds the generator's training rows. ``real`` holds rows from
    the same source that the generator never saw. Only the columns in ``schema``
    are compared.

    ``copies.exact_excess`` and ``copies.near_excess`` are the synthetic rate
    minus the held-out rate, or 0 if the synthetic rate is lower. A generator
    that does not copy can score slightly above 0 by chance. A score is
    undefined with fewer than two columns, where a match says little about
    copying a row, or when every held-out row already counts as a copy.

    ``details["copies"]`` gives both rates and the distance cutoff for near
    copies. Its ``distance_ratio`` is the median distance from synthetic rows to
    training, divided by the same median for held-out rows. Expect about 1 for
    rows that are not copied. A lower ratio points to copying.

    To bound the running time, at most ``max_rows`` randomly chosen synthetic
    rows and held-out rows are scored. Every training row is searched. Time
    grows with the number of rows scored times the number of training rows.
    """
    if isinstance(max_rows, bool) or not isinstance(max_rows, Integral) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    train_table, holdout_table, synth_table = (
        schema.prepare(table, name=name)
        for table, name in ((reference, "reference"), (real, "real"), (synth, "synth"))
    )
    if len(schema.columns) < 2:
        return MetricReport(scores=dict.fromkeys(SCORES, np.nan), details={"copies": pd.DataFrame()})
    rng = np.random.default_rng(random_state)
    tables = [
        train_table, _at_most(holdout_table, max_rows, rng), _at_most(synth_table, max_rows, rng),
    ]

    (train, holdout, generated), numerical = _encode(tables, schema)
    holdout_distance = _nearest(holdout, train, numerical)
    synth_distance = _nearest(generated, train, numerical)
    cutoff = float(np.quantile(holdout_distance, _NEAR_QUANTILE, method="lower"))

    row: dict[str, float | str] = {"compared": "whole rows"}
    scores = {}
    rates = {
        "exact": (_exact_matches(tables[0], tables[2]), _exact_matches(tables[0], tables[1])),
        "near": (synth_distance <= cutoff, holdout_distance <= cutoff),
    }
    for kind, (found_rows, expected_rows) in rates.items():
        # The held-out rate is measured the same way, so ties affect both alike.
        found, expected = float(found_rows.mean()), float(expected_rows.mean())
        row[f"synth_{kind}_share"], row[f"holdout_{kind}_share"] = found, expected
        scores[f"copies.{kind}_excess"] = max(0.0, found - expected) if expected < 1 else np.nan
    typical = float(np.median(holdout_distance))
    row.update(
        near_cutoff=cutoff,
        distance_ratio=float(np.median(synth_distance)) / typical if typical > 0 else np.nan,
        n_synth_scored=len(generated),
        n_holdout_scored=len(holdout),
    )
    return MetricReport(scores=scores, details={"copies": pd.DataFrame([row])})
