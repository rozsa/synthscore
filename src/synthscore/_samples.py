"""The tables that describe splits and saved samples, and their checks.

All three are ordinary tables, so they can be saved in any format and written
by any generator. ``row`` is always a position in the original data, from 0.

* splits: ``repeat, fold, row, part, method`` and optionally ``stratum``, where
  ``part`` is ``"train"`` or ``"holdout"``. Create it with :func:`make_splits`.
* samples, one table per generator: ``repeat, fold, seed``, the generated
  columns, and optionally ``row``, the held-out input of each generated row.
* target, for a known true process: ``repeat, fold, row`` and the generated
  columns.

The checks cover structure only. They cannot tell which data or model produced
a file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from .schema import TableSchema

__all__ = ["make_splits"]

Split = tuple[np.ndarray, np.ndarray]
SplitKey = tuple[int, int]
_PARTS = ("train", "holdout")
_METHODS = ("shuffled", "stratified", "custom")
_RESERVED = ("repeat", "fold", "seed", "row")


def _check_split(train: np.ndarray, holdout: np.ndarray, n_rows: int) -> None:
    for rows in (train, holdout):
        positions = np.asarray(rows)
        if not positions.size:
            raise ValueError("every split needs training and holdout rows")
        # Boolean masks and negative positions could hide repeated or shared rows.
        if positions.ndim != 1 or positions.dtype.kind not in "iu":
            raise ValueError("splits must hold one-dimensional integer row positions")
        if positions.min() < 0 or positions.max() >= n_rows:
            raise ValueError(f"split positions must be between 0 and {n_rows - 1}")
        if np.unique(positions).size != positions.size:
            raise ValueError("a row position is repeated within a split")
    if np.intersect1d(train, holdout).size:
        raise ValueError("training and holdout rows must not overlap")


def _shuffled_splits(
    n_rows: int, folds: int, repeats: int, labels: np.ndarray | None, random_state: int,
) -> list[list[Split]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if labels is not None and len(labels) != n_rows:
        raise ValueError("stratify needs one label per row")
    splitter = KFold if labels is None else StratifiedKFold
    result = []
    for repeat in range(repeats):
        shuffled = splitter(folds, shuffle=True, random_state=random_state + repeat)
        result.append(list(shuffled.split(np.zeros(n_rows), labels)))
    return result


def make_splits(
    n_rows: int,
    *,
    folds: int | None = None,
    repeats: int | None = None,
    stratify: Any = None,
    splits: Sequence[Sequence[Split]] | None = None,
    random_state: int = 0,
) -> pd.DataFrame:
    """Return the splits table that every generator and the evaluation share.

    By default there are 5 shuffled folds in 3 repeats, stratified only if you
    give ``stratify`` labels. For a fixed holdout, or for grouped or
    time-ordered data, pass ``splits``: a list of groups, each a list of
    ``(train_positions, holdout_positions)`` pairs. ``splits`` replaces
    ``folds``, ``repeats`` and ``stratify``, so passing any of them too is an
    error. The caller is responsible for keeping related rows and time order
    intact. Save the table once and use it for every generator.
    """
    labels = None if stratify is None else np.asarray(stratify)
    if splits is None:
        splits = _shuffled_splits(
            n_rows, 5 if folds is None else folds, 3 if repeats is None else repeats,
            labels, random_state,
        )
        method = "shuffled" if labels is None else "stratified"
    else:
        options = {"folds": folds, "repeats": repeats, "stratify": stratify}
        ignored = [name for name, value in options.items() if value is not None]
        if ignored:
            raise ValueError(f"splits already defines the protocol, so do not pass {', '.join(ignored)}")
        method = "custom"
    if not splits or any(not group for group in splits):
        raise ValueError("splits must contain at least one split per repeat")
    parts = []
    for repeat, group in enumerate(splits):
        for fold, (train, holdout) in enumerate(group):
            _check_split(train, holdout, n_rows)
            for part, rows in zip(_PARTS, (train, holdout), strict=True):
                table = pd.DataFrame({"repeat": repeat, "fold": fold, "row": np.asarray(rows)})
                table["part"], table["method"] = part, method
                if labels is not None:
                    table["stratum"] = labels[rows]
                parts.append(table)
    return pd.concat(parts, ignore_index=True)


def _require_columns(table: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if missing := [column for column in columns if column not in table]:
        raise ValueError(f"{name} is missing columns {missing}")


def _require_integers(table: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    for column in columns:
        if table[column].dtype.kind not in "iu" or table[column].isna().any():
            raise ValueError(f"{name} column {column!r} must hold integers with no missing values")


def read_splits(table: pd.DataFrame, n_rows: int) -> tuple[dict[SplitKey, Split], str, pd.DataFrame]:
    """Return checked row positions by split, the method, and any stratum counts."""
    _require_columns(table, ["repeat", "fold", "row", "part", "method"], "splits")
    _require_integers(table, ["repeat", "fold", "row"], "splits")
    if table.empty or not table["part"].isin(_PARTS).all():
        raise ValueError("splits need rows whose part is 'train' or 'holdout'")
    methods = table["method"].unique()
    if len(methods) != 1 or methods[0] not in _METHODS:
        raise ValueError(f"splits need one method out of {list(_METHODS)}")
    positions = {}
    for (repeat, fold), rows in table.groupby(["repeat", "fold"], sort=False):
        train, holdout = (rows.loc[rows["part"] == part, "row"].to_numpy() for part in _PARTS)
        _check_split(train, holdout, n_rows)
        positions[int(repeat), int(fold)] = (train, holdout)

    counts = pd.DataFrame(columns=["repeat", "fold", "stratum", "n_train", "n_holdout"])
    if "stratum" in table:
        # List strata in the order of their first row in the data.
        levels = table.sort_values("row", kind="stable")["stratum"].drop_duplicates().tolist()
        records = []
        for (repeat, fold), rows in table.groupby(["repeat", "fold"], sort=False):
            found = rows.groupby(["part", "stratum"], dropna=False).size()
            records.extend(
                dict(repeat=repeat, fold=fold, stratum=level,
                     n_train=int(found.get(("train", level), 0)),
                     n_holdout=int(found.get(("holdout", level), 0)))
                for level in levels
            )
        counts = pd.DataFrame(records)
    return positions, str(methods[0]), counts


def _by_split(
    table: pd.DataFrame, name: str, keys: list[str], positions: Mapping[SplitKey, Split],
    columns: list[str], index: pd.Index, need_row: bool,
) -> dict[tuple, pd.DataFrame]:
    """Check one samples or target table, and cut it into one table per key."""
    required = [*keys, *(["row"] if need_row else []), *columns]
    _require_columns(table, required, name)
    has_row = "row" in table
    _require_integers(table, [*keys, *(["row"] if has_row else [])], name)
    found = set(zip(table["repeat"], table["fold"], strict=True))
    if missing := sorted(set(positions) - found):
        raise ValueError(f"{name} has no rows for (repeat, fold) {missing[:3]}")
    if unknown := sorted(found - set(positions)):
        raise ValueError(f"{name} has unknown (repeat, fold) {unknown[:3]}")

    result = {}
    for key, rows in table.groupby(keys, sort=False):
        split = (int(key[0]), int(key[1]))
        sample = rows[columns]
        if has_row:
            counts = rows["row"].value_counts()
            holdout = positions[split][1]
            if not counts.index.isin(holdout).all():
                raise ValueError(f"{name} has rows that were not held out in (repeat, fold) {split}")
            # A target may weight inputs only equally, and so must a generator.
            if len(counts) != len(holdout) or counts.nunique() != 1:
                raise ValueError(
                    f"{name} needs the same number of rows for every held-out input in {split}")
            sample = sample.set_axis(index[rows["row"].to_numpy()], axis=0)
        else:
            sample = sample.reset_index(drop=True)
        result[tuple(int(value) for value in key)] = sample
    return result


def read_samples(
    samples: Mapping[str, pd.DataFrame], positions: Mapping[SplitKey, Split], schema: TableSchema,
    index: pd.Index, need_row: bool,
) -> dict[SplitKey, dict[str, dict[int, pd.DataFrame]]]:
    """Check every generator's table and group it by split, generator and seed.

    All generators must cover every split with the same seeds, and every sample
    of a split must have the same number of rows.
    """
    if not samples:
        raise ValueError("provide samples for at least one generator")
    if clash := sorted(set(schema.columns) & set(_RESERVED)):
        raise ValueError(f"generated columns cannot be named {clash} in a samples table")
    columns = list(schema.columns)
    result = {split: {} for split in positions}
    for name, table in samples.items():
        cut = _by_split(
            table, f"samples for {name!r}", ["repeat", "fold", "seed"], positions, columns, index, need_row,
        )
        for (repeat, fold, seed), sample in cut.items():
            result[repeat, fold].setdefault(name, {})[seed] = sample
    seeds = {tuple(sorted(runs)) for by_name in result.values() for runs in by_name.values()}
    if len(seeds) != 1:
        raise ValueError(f"every generator needs the same seeds in every split, got {sorted(seeds)}")
    for split, by_name in result.items():
        counts = {len(sample) for runs in by_name.values() for sample in runs.values()}
        if len(counts) != 1:
            raise ValueError(f"samples in (repeat, fold) {split} need equal row counts, got {sorted(counts)}")
    return result


def read_target(
    target: pd.DataFrame, positions: Mapping[SplitKey, Split], schema: TableSchema, index: pd.Index,
    need_row: bool,
) -> dict[SplitKey, pd.DataFrame]:
    """Check a true-process table and group it by split."""
    cut = _by_split(
        target, "target", ["repeat", "fold"], positions, list(schema.columns), index, need_row,
    )
    return {split: cut[split] for split in positions}
