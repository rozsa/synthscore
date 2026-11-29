"""Build and apply explicit indicators for numeric point masses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd

from ..schema import TableSchema


@dataclass(frozen=True)
class Indicator:
    """Name and coding of the binary flag for one numeric value.

    Set ``at_value=0`` for a presence flag where 1 means non-atom. Declare
    ``boundary`` as a floor or cap to enable optional clipping at the atom.
    """

    column: str
    atom: float = 0.0
    at_value: Literal[0, 1] = 1
    boundary: Literal["floor", "cap"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("indicator column must be a nonempty string")
        if not np.isfinite(self.atom):
            raise ValueError("atom must be finite")
        if self.at_value not in (0, 1):
            raise ValueError("at_value must be 0 or 1")
        if self.boundary not in (None, "floor", "cap"):
            raise ValueError("boundary must be 'floor', 'cap', or None")


@dataclass(frozen=True)
class AtomIndicator:
    """Categorical flag for several named point masses in one numeric column."""

    column: str
    atoms: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("indicator column must be a nonempty string")
        atoms = dict(self.atoms)
        if not atoms or any(
            not isinstance(state, str) or not state or state == "ordinary" for state in atoms
        ):
            raise ValueError("atom state names must be nonempty strings other than 'ordinary'")
        if any(not isinstance(atom, Real) or not np.isfinite(atom) for atom in atoms.values()):
            raise ValueError("atoms must be finite numbers")
        if len(set(atoms.values())) != len(atoms):
            raise ValueError("atom values must be distinct")
        object.__setattr__(self, "atoms", atoms)


def _frequent_atoms(counts: np.ndarray, min_mass: float) -> np.ndarray:
    return (counts >= 2) & (counts / counts.sum() >= min_mass)


def _infer_atom_indicators(
    data: pd.DataFrame, columns: list[str], min_mass: float,
) -> dict[str, AtomIndicator]:
    if not 0 < min_mass <= 1:
        raise ValueError("min_mass must be in (0, 1]")
    if not columns:
        return {}
    numeric = TableSchema(numerical=columns).prepare(data)
    rules = {}
    for column in columns:
        values, counts = np.unique(numeric[column].dropna().to_numpy(), return_counts=True)
        if values.size < 2:
            continue
        atoms = values[_frequent_atoms(counts, min_mass)]
        if atoms.size:
            rules[column] = AtomIndicator(
                f"{column}_state", {str(float(atom)): float(atom) for atom in atoms},
            )
    return rules


def _indicator_columns(rules: Mapping[str, Indicator | AtomIndicator]) -> list[str]:
    names = [rule.column for rule in rules.values()]
    if len(names) != len(set(names)) or rules.keys() & set(names):
        raise ValueError("indicator columns must be distinct and separate from the numeric columns")
    return names


def _check_new_indicators(data: pd.DataFrame, rules: Mapping[str, Indicator | AtomIndicator]) -> None:
    existing = set(_indicator_columns(rules)).intersection(map(str, data.columns))
    if existing:
        raise ValueError(f"indicator columns already exist: {sorted(existing)}")


def add_indicators(data: pd.DataFrame, rules: Mapping[str, Indicator]) -> pd.DataFrame:
    """Copy training data and append flags for exact atom matches.

    Map numeric column names to their indicator rules. A null numeric value
    produces a null indicator. Existing indicator columns raise an error.
    """
    result = data.copy()
    if not rules:
        return result
    _check_new_indicators(data, rules)
    numeric = TableSchema(numerical=list(rules)).prepare(data)
    for column, rule in rules.items():
        values = numeric[column].to_numpy()
        flag = np.where(values == rule.atom, rule.at_value, 1 - rule.at_value)
        result[rule.column] = pd.array(np.where(np.isnan(values), np.nan, flag), dtype="Int8")
    return result


def add_atom_indicators(data: pd.DataFrame, rules: Mapping[str, AtomIndicator]) -> pd.DataFrame:
    """Copy a table and label exact atoms, ordinary values, and null flags."""
    result = data.copy()
    if not rules:
        return result
    _check_new_indicators(data, rules)
    numeric = TableSchema(numerical=list(rules)).prepare(data)
    for column, rule in rules.items():
        values = numeric[column].to_numpy()
        states = np.full(values.size, "ordinary", dtype=object)
        for state, atom in rule.atoms.items():
            states[values == atom] = state
        states[np.isnan(values)] = None
        result[rule.column] = pd.Categorical(states, categories=["ordinary", *rule.atoms])
    return result


def snap_atoms(data: pd.DataFrame, rules: Mapping[str, AtomIndicator]) -> pd.DataFrame:
    """Copy a table and set each named atom indicated by a generated flag."""
    result = data.copy()
    if not rules:
        return result
    names = _indicator_columns(rules)
    prepared = TableSchema(numerical=list(rules)).prepare(data)
    labels = {str(label): label for label in data.columns}
    missing = [name for name in names if name not in labels]
    if missing:
        raise ValueError(f"table is missing indicator columns {missing}")
    for column, rule in rules.items():
        states = data[labels[rule.column]]
        if not (states.isna() | states.isin(["ordinary", *rule.atoms])).all():
            raise ValueError(f"indicator column {rule.column!r} contains an unknown atom state")
        values = prepared[column].to_numpy(copy=True)
        for state, atom in rule.atoms.items():
            values[states.eq(state).fillna(False).to_numpy(dtype=bool)] = atom
        result[labels[column]] = values
    return result


def snap(
    data: pd.DataFrame, rules: Mapping[str, Indicator], *, clip: bool = False,
) -> pd.DataFrame:
    """Copy a generated table and replace flagged values with their atoms.

    Flags must be binary or null. A known atom flag sets the numeric value
    even when that value is null. A null flag leaves the value alone. With
    ``clip=True``, known non-atom rows are clipped at a declared floor or cap.
    Indicator columns remain in the result for inspection.
    """
    result = data.copy()
    if not rules:
        return result
    names = _indicator_columns(rules)
    prepared = TableSchema(numerical=[*rules, *names]).prepare(data)
    labels = {str(label): label for label in data.columns}
    for column, rule in rules.items():
        flags = prepared[rule.column].to_numpy()
        if not (np.isnan(flags) | np.isin(flags, [0, 1])).all():
            raise ValueError(f"indicator column {rule.column!r} must contain only 0, 1, or null")
        at_atom = flags == rule.at_value
        values = np.where(at_atom, rule.atom, prepared[column].to_numpy())
        if clip and rule.boundary is not None:
            non_atom = flags == 1 - rule.at_value
            beyond = values < rule.atom if rule.boundary == "floor" else values > rule.atom
            values[non_atom & beyond] = rule.atom
        result[labels[column]] = values
    return result
