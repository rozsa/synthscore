"""Table schema: which columns are numerical, which are categorical, and the target.

All metrics take a :class:`TableSchema` and apply :meth:`TableSchema.prepare`
to every table first. That way a real and a synthetic table are always compared
after the same normalisation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = ["MISSING", "TableSchema", "canonical_category"]

#: Category label given to missing categorical values. Missingness is treated
#: as its own level, so a generator that drops or invents missing values is
#: penalised by the categorical metrics.
MISSING = "<NA>"

Task = Literal["classification", "regression"]


class _CanonicalLabel(str):
    """Preserve escaped and missing labels when preparing a table again."""


_MISSING_LABEL = _CanonicalLabel(MISSING)


def canonical_category(value: Any) -> str:
    """Map a categorical cell to a canonical string label.

    Generators often emit integer categories as floats (``3`` -> ``3.0``) or
    as strings. Without normalisation these would count as distinct categories
    and inflate every categorical discrepancy. The rules:

    * missing (None, NaN, NaT, pd.NA) -> :data:`MISSING`
    * bools -> ``"True"`` / ``"False"``
    * integers and integral floats -> decimal integer string (``3.0`` -> ``"3"``)
    * other floats -> ``repr(float)``
    * anything else -> ``str(value)``. The reserved missing label and labels
      starting with a backslash are escaped with a leading backslash.
    """
    if isinstance(value, _CanonicalLabel):
        return value
    if value is None or value is pd.NA or value is pd.NaT:
        return _MISSING_LABEL
    if isinstance(value, (np.datetime64, np.timedelta64)) and np.isnat(value):
        return _MISSING_LABEL
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f):
            return _MISSING_LABEL
        if math.isfinite(f) and f.is_integer():
            return str(int(f))
        return repr(f)
    label = str(value)
    return _CanonicalLabel("\\" + label) if label == MISSING or label.startswith("\\") else label


@dataclass(frozen=True, init=False)
class TableSchema:
    """Column roles of a tabular dataset.

    Parameters
    ----------
    numerical, categorical:
        Column names by role. Every column evaluated must be in exactly one
        list. Columns of an input table not listed here are ignored.
    target:
        Optional prediction target. It must also appear in ``numerical``
        (regression) or ``categorical`` (classification), and the task is
        derived from that.
    """

    numerical: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    target: str | None = None
    _columns: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        numerical: Sequence[str] = (),
        categorical: Sequence[str] = (),
        target: str | None = None,
    ) -> None:
        for name, cols in (("numerical", numerical), ("categorical", categorical)):
            if isinstance(cols, str):
                raise TypeError(f"{name} must be a sequence of column names, not a string")
        num, cat = tuple(numerical), tuple(categorical)
        dup = {c for c in num + cat if (num + cat).count(c) > 1}
        if dup:
            raise ValueError(f"columns listed more than once: {sorted(dup)}")
        if not num and not cat:
            raise ValueError("schema has no columns")
        if target is not None and target not in num + cat:
            raise ValueError(f"target {target!r} must be listed in numerical or categorical")
        object.__setattr__(self, "numerical", num)
        object.__setattr__(self, "categorical", cat)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "_columns", num + cat)

    @property
    def columns(self) -> tuple[str, ...]:
        """All columns: numerical first, then categorical."""
        return self._columns

    @property
    def task(self) -> Task | None:
        if self.target is None:
            return None
        return "classification" if self.target in self.categorical else "regression"

    @classmethod
    def infer(cls, df: pd.DataFrame, target: str | None = None) -> TableSchema:
        """Infer column roles from dtypes.

        Numeric dtypes (except bool) become numerical. Everything else
        (object, string, category, bool) becomes categorical. This is only a
        heuristic: integer-coded categoricals come out as numerical. Pass
        explicit lists for any dataset you report results on.
        """
        num, cat = [], []
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
                cat.append(str(col))
            else:
                num.append(str(col))
        return cls(num, cat, target)

    def prepare(self, df: pd.DataFrame, *, name: str = "table") -> pd.DataFrame:
        """Validate ``df`` and return a normalised copy in schema column order.

        Real-valued numerical columns become float64 (missing -> NaN).
        Infinite, complex and datetime-like values are rejected.
        Categorical columns become canonical strings (see
        :func:`canonical_category`). The table must have at least one row
        and exactly one instance of each required column.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame, got {type(df).__name__}")
        if len(df) == 0:
            raise ValueError(f"{name} must contain at least one row")
        df = df.rename(columns=str)
        duplicate = set(df.columns[df.columns.duplicated()]).intersection(self.columns)
        if duplicate:
            raise ValueError(f"{name} has duplicate columns {sorted(duplicate)}")
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing columns {missing}")
        out = {}
        for c in self.numerical:
            column = df[c]
            try:
                if column.dtype.kind in {"M", "m"}:
                    raise TypeError("datetime-like values are not real numbers")
                numeric = pd.to_numeric(column, errors="raise")
                if pd.api.types.is_complex_dtype(numeric):
                    raise TypeError("complex values are not real numbers")
                values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{name}: numerical column {c!r} has non-numeric values") from exc
            if np.isinf(values).any():
                raise ValueError(f"{name}: numerical column {c!r} contains ±inf")
            out[c] = values
        for c in self.categorical:
            out[c] = np.array([canonical_category(v) for v in df[c].tolist()], dtype=object)
        return pd.DataFrame(out, columns=list(self.columns))
