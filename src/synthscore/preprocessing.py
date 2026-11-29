"""Fit numeric transforms before training and invert them after sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import inv_boxcox1p, ndtri
from scipy.stats import yeojohnson, yeojohnson_llf
from sklearn.preprocessing import StandardScaler

from .metrics._point_mass_transform import (
    AtomIndicator,
    _infer_atom_indicators,
    add_atom_indicators,
    snap_atoms,
)
from .metrics.numeric_grid import Grid
from .metrics.numeric_grid import infer as infer_grids
from .metrics.numeric_grid import snap as snap_to_grid
from .metrics.point_mass import Indicator, add_indicators
from .metrics.point_mass import snap as snap_indicators
from .schema import TableSchema

__all__ = [
    "AtomIndicator",
    "AtomIndicatorStep",
    "CategoricalEncodingStep",
    "ClipBoundsStep",
    "Grid",
    "Indicator",
    "IndicatorStep",
    "NumericPreprocessor",
    "NumericStep",
    "TablePreprocessor",
    "add_indicators",
    "clip_bounds",
    "fit_numeric",
    "fit_pipeline",
    "fit_table_pipeline",
    "infer_grids",
    "snap_indicators",
    "snap_to_grid",
]

_NORMAL_IQR = float(ndtri(0.75) - ndtri(0.25))
_NumericMethod = Literal["off", "standard", "robust", "quantile", "quantile_rtdl", "power"]


class _ColumnTransform(Protocol):
    def transform(self, values: np.ndarray) -> np.ndarray: ...
    def inverse_transform(self, values: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class NumericStep:
    """Configuration for a step in a fitted numeric pipeline."""

    method: _NumericMethod
    output_distribution: Literal["normal", "uniform"] = "normal"
    random_state: int = 0
    noise: float = 1e-3

    def __post_init__(self) -> None:
        if self.method not in ("off", "standard", "robust", "quantile", "quantile_rtdl", "power"):
            raise ValueError(f"unknown numeric preprocessing method {self.method!r}")
        if self.output_distribution not in ("normal", "uniform"):
            raise ValueError("output_distribution must be 'normal' or 'uniform'")
        if self.method != "quantile" and self.output_distribution != "normal":
            raise ValueError("output_distribution applies only to quantile preprocessing")
        if not isinstance(self.random_state, Integral) or self.random_state < 0:
            raise ValueError("random_state must be a nonnegative integer")
        if not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be nonnegative and finite")


@dataclass(frozen=True)
class IndicatorStep:
    """Add point-mass flags for training and use generated flags to snap values."""

    rules: Mapping[str, Indicator]
    clip: bool = False

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        return add_indicators(data, self.rules)

    def _decode(self, data: pd.DataFrame) -> pd.DataFrame:
        decoded = snap_indicators(data, self.rules, clip=self.clip)
        return decoded.drop(columns=[rule.column for rule in self.rules.values()])


@dataclass(frozen=True)
class AtomIndicatorStep:
    """Add a categorical flag for exact point masses in numeric columns.

    With no explicit rules, discover all repeated values with at least
    ``min_mass`` of observed training values in each nonconstant numeric column.
    """

    rules: Mapping[str, AtomIndicator] | None = None
    min_mass: float = 0.05

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        return add_atom_indicators(data, self.rules or {})

    def _decode(self, data: pd.DataFrame) -> pd.DataFrame:
        rules = self.rules or {}
        decoded = snap_atoms(data, rules)
        return decoded.drop(columns=[rule.column for rule in rules.values()])


@dataclass(frozen=True)
class CategoricalEncodingStep:
    """Encode selected columns using a fitted categorical vocabulary.

    Set ``max_unique`` to also select numeric columns with at least one and
    at most that many distinct observed training values.
    """

    columns: Sequence[str] = ()
    encoding: Literal["ordinal", "onehot"] = "ordinal"
    max_unique: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.columns, str):
            raise TypeError("vocabulary columns must be a sequence of names")
        columns = tuple(self.columns)
        if len(set(columns)) != len(columns):
            raise ValueError("expected distinct categorical encoding columns")
        if self.encoding not in ("ordinal", "onehot"):
            raise ValueError("encoding must be 'ordinal' or 'onehot'")
        if self.max_unique is not None and (
            isinstance(self.max_unique, bool)
            or not isinstance(self.max_unique, Integral)
            or self.max_unique < 1
        ):
            raise ValueError("max_unique must be a positive integer")
        if not columns and self.max_unique is None:
            raise ValueError("specify columns or set max_unique")
        object.__setattr__(self, "columns", columns)


    def _select_columns(self, data: pd.DataFrame, numeric: list[str]) -> tuple[str, ...]:
        columns = tuple(self.columns)
        if self.max_unique is None:
            return columns
        return columns + tuple(
            name for name in numeric
            if name not in columns and 0 < data[name].nunique() <= self.max_unique
        )


@dataclass(frozen=True)
class _CategoricalColumn:
    name: str
    levels: pd.Index
    dtype: np.dtype | pd.api.extensions.ExtensionDtype
    null: object = np.nan  # how an object column wrote its missing values

    @classmethod
    def fit(cls, values: pd.Series) -> _CategoricalColumn:
        levels = pd.Index(
            values.dropna().unique(),
            dtype=object if values.dtype == object else None,
            tupleize_cols=False,
        )
        nulls = values[values.isna()]
        null = nulls.iloc[0] if values.dtype == object and len(nulls) else np.nan
        return cls(values.name, levels, values.dtype, null)

    @property
    def onehot_names(self) -> list[str]:
        return [*(f"{self.name}__{code}" for code in range(len(self.levels))), f"{self.name}__missing"]

    def restore(self, codes: np.ndarray, index: pd.Index) -> pd.Series:
        dtype = self.dtype
        if (codes == -1).any() and isinstance(dtype, np.dtype):
            if dtype.kind in "iu":
                prefix = "UInt" if dtype.kind == "u" else "Int"
                dtype = f"{prefix}{dtype.itemsize * 8}"
            elif dtype.kind == "b":
                dtype = "boolean"
        # Convert the levels before adding missing values. Converting afterwards can
        # go through floating point, which changes large integers.
        levels = pd.Series(self.levels, dtype=self.levels.dtype).astype(dtype).array
        decoded = pd.Series(levels.take(codes, allow_fill=True), index=index).astype(dtype)
        if isinstance(dtype, np.dtype) and dtype.kind == "O":
            decoded[codes == -1] = self.null
        return decoded


def _category_codes(values: pd.Series, levels: pd.Index, error: str) -> np.ndarray:
    observed = values.notna().to_numpy()
    codes = np.full(len(values), -1, dtype=np.intp)
    codes[observed] = levels.get_indexer(values[observed])
    if ((codes == -1) & observed).any():
        raise ValueError(f"column {values.name!r} {error}")
    return codes


def _onehot_codes(data: pd.DataFrame, names: list[str], column: str) -> np.ndarray:
    if missing := [name for name in names if name not in data]:
        raise ValueError(f"table is missing one-hot columns {missing}")
    bits = data[names]
    active = bits.eq(1).fillna(False).to_numpy(dtype=bool)
    if not bits.isin([0, 1]).to_numpy().all() or not (active.sum(axis=1) == 1).all():
        raise ValueError(f"column {column!r} requires exactly one active binary flag per row")
    codes = active.argmax(axis=1)
    codes[codes == len(names) - 1] = -1
    return codes


@dataclass(frozen=True)
class _FittedCategoricalEncoding:
    columns: tuple[_CategoricalColumn, ...]
    encoding: Literal["ordinal", "onehot"]

    @classmethod
    def fit(
        cls, data: pd.DataFrame, columns: tuple[str, ...], encoding: Literal["ordinal", "onehot"],
    ) -> _FittedCategoricalEncoding:
        return cls(tuple(_CategoricalColumn.fit(data[column]) for column in columns), encoding)

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        for column in self.columns:
            codes = _category_codes(
                data[column.name], column.levels, "contains values outside its fitted vocabulary",
            )
            size = len(column.levels)
            if self.encoding == "ordinal":
                data[column.name] = pd.Categorical.from_codes(codes, categories=pd.RangeIndex(size))
                continue
            names = column.onehot_names
            if collisions := data.columns.intersection(names).tolist():
                raise ValueError(f"one-hot columns already exist: {collisions}")
            bits = codes[:, None] == np.r_[np.arange(size), -1]
            flags = pd.DataFrame(bits.astype(np.uint8), index=data.index, columns=names)
            position = data.columns.get_loc(column.name)
            data = pd.concat([data.iloc[:, :position], flags, data.iloc[:, position + 1:]], axis=1)
        return data

    def _decode(self, data: pd.DataFrame) -> pd.DataFrame:
        for column in self.columns:
            if self.encoding == "ordinal":
                codes = _category_codes(
                    data[column.name], pd.RangeIndex(len(column.levels)), "contains invalid vocabulary codes",
                )
                data[column.name] = column.restore(codes, data.index)
                continue
            names = column.onehot_names
            codes = _onehot_codes(data, names, column.name)
            if column.name in data:
                raise ValueError(f"table already contains decoded column {column.name!r}")
            position = min(data.columns.get_loc(name) for name in names)
            data = data.drop(columns=names)
            data.insert(position, column.name, column.restore(codes, data.index))
        return data


_IndicatorStage = IndicatorStep | AtomIndicatorStep
_FittedNumericStep = tuple[_ColumnTransform | None, ...]


@dataclass(frozen=True)
class _Affine:
    center: float
    scale: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.center


@dataclass(frozen=True)
class _Quantile:
    values: np.ndarray
    scores: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.interp(values, self.values, self.scores)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.interp(values, self.scores, self.values)


@dataclass(frozen=True)
class _Power:
    exponent: float
    scaler: _Affine

    def transform(self, values: np.ndarray) -> np.ndarray:
        return self.scaler.transform(yeojohnson(values, self.exponent))

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        transformed = self.scaler.inverse_transform(values)
        positive = transformed >= 0
        restored = np.empty_like(transformed)
        restored[positive] = inv_boxcox1p(transformed[positive], self.exponent)
        restored[~positive] = -inv_boxcox1p(-transformed[~positive], 2 - self.exponent)
        return restored


def _matrix(values: ArrayLike | pd.DataFrame) -> np.ndarray:
    with np.errstate(over="ignore"):
        if isinstance(values, pd.DataFrame):
            if any(dtype.kind not in "biuf" for dtype in values.dtypes):
                raise ValueError("expected real numeric values")
            matrix = values.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            matrix = np.asarray(values)
            if matrix.dtype.kind not in "biuf":
                raise ValueError("expected real numeric values")
            matrix = matrix.astype(np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("expected a two-dimensional matrix with at least one numeric column")
    if np.isinf(matrix).any():
        raise ValueError("numeric preprocessing does not accept infinite values")
    return matrix


def _apply(
    values: np.ndarray, columns: _FittedNumericStep, *, inverse: bool,
) -> np.ndarray:
    result = values.copy()
    for index, transform in enumerate(columns):
        if transform is None:
            continue
        observed = ~np.isnan(values[:, index])
        if not observed.any():
            continue
        operation = transform.inverse_transform if inverse else transform.transform
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            converted = operation(values[observed, index])
        if not np.isfinite(converted).all():
            raise ValueError(f"numeric transform exceeded float64 range in column {index}")
        result[observed, index] = converted
    return result


@dataclass(frozen=True, eq=False)
class NumericPreprocessor:
    """Fitted transforms and the transformed training rows."""

    training_values: np.ndarray
    _stages: tuple[_FittedNumericStep, ...] = field(repr=False)
    _labels: pd.Index | None = field(repr=False)

    def _input(self, values: ArrayLike | pd.DataFrame) -> np.ndarray:
        if isinstance(values, pd.DataFrame) and self._labels is not None:
            if not values.columns.equals(self._labels):
                raise ValueError("numeric columns must match the training columns in order")
        matrix = _matrix(values)
        n_columns = len(self._stages[0])
        if matrix.shape[1] != n_columns:
            raise ValueError(f"expected {n_columns} numeric columns")
        return matrix

    def transform(self, values: ArrayLike | pd.DataFrame) -> np.ndarray:
        """Transform new rows in the original column order."""
        result = self._input(values)
        for stage in self._stages:
            result = _apply(result, stage, inverse=False)
        return result

    def inverse_transform(self, values: ArrayLike | pd.DataFrame) -> np.ndarray:
        """Decode generated values into the original units."""
        result = self._input(values)
        for stage in reversed(self._stages):
            result = _apply(result, stage, inverse=True)
        return result


def _fit_affine(values: np.ndarray, *, robust: bool = False) -> _Affine:
    if values.min() == values.max():
        return _Affine(float(values[0]), 1.0)
    # Estimate in rescaled units to avoid squaring large or very small values.
    magnitude = float(np.abs(values).max())
    scaled = values / magnitude
    if robust:
        q1, center, q3 = np.quantile(scaled, (0.25, 0.5, 0.75))
        spread = (q3 - q1) / _NORMAL_IQR if q3 > q1 else scaled.std()
    else:
        fitted = StandardScaler().fit(scaled.reshape(-1, 1))
        # Use the fitted variance so small, nonzero spreads keep their scale.
        center, spread = fitted.mean_[0], np.sqrt(fitted.var_[0])
    scale = float(spread) * magnitude
    if not np.isfinite(scale):
        raise ValueError("numeric scale exceeds float64 range")
    return _Affine(float(center * magnitude), scale if scale > 0 else 1.0)


def _fit_power(values: np.ndarray) -> _ColumnTransform:
    if values.min() == values.max():
        return _fit_affine(values)

    def loss(exponent: float) -> float:
        objective = float(-yeojohnson_llf(exponent, values))
        return objective if np.isfinite(objective) else np.inf

    # In this interval each branch has an unbounded range and can decode any
    # finite generated value, subject to float64 range.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fit = minimize_scalar(loss, bounds=(0.0, 2.0), method="bounded")
        exponent = min((0.0, float(fit.x), 2.0), key=loss)
        if not fit.success or not np.isfinite(loss(exponent)):
            raise ValueError("could not fit a Yeo-Johnson exponent")
        transformed = yeojohnson(values, exponent)
    return _Power(exponent, _fit_affine(transformed))


def _fit_rtdl_quantile(values: np.ndarray, rng: np.random.Generator, noise: float) -> _Quantile:
    lower, upper = values.min(), values.max()
    if lower == upper:
        return _Quantile(np.array([lower]), np.array([0.0]))

    n_knots = min(values.size, max(10, min(values.size // 30, 1000)))
    levels = np.linspace(0.0, 1.0, n_knots)
    with np.errstate(over="ignore"):
        jittered = values + rng.normal(scale=noise * _fit_affine(values).scale, size=values.size)
    knots = np.quantile(np.clip(jittered, lower, upper), levels)
    knots[[0, -1]] = [lower, upper]
    distinct, groups, counts = np.unique(knots, return_inverse=True, return_counts=True)
    # Average plotting positions at duplicate knots before mapping to normal scores.
    ranks = (np.bincount(groups, weights=np.arange(n_knots) + 0.5) / counts) / n_knots
    scores = ndtri(ranks)
    scaler = _fit_affine(np.interp(values, distinct, scores))
    return _Quantile(distinct, scaler.transform(scores))


def _fit_column(
    values: np.ndarray, step: NumericStep, rng: np.random.Generator,
) -> _ColumnTransform | None:
    method = step.method
    if not values.size or method == "off":
        return None
    if method == "quantile":
        unique, counts = np.unique(values, return_counts=True)
        midranks = (np.cumsum(counts) - 0.5 * counts) / values.size
        scores = ndtri(midranks) if step.output_distribution == "normal" else midranks
        return _Quantile(unique, scores)
    if method == "quantile_rtdl":
        return _fit_rtdl_quantile(values, rng, step.noise)
    if method == "power":
        return _fit_power(values)
    return _fit_affine(values, robust=method == "robust")


def _numeric_step(step: _NumericMethod | NumericStep) -> NumericStep:
    if isinstance(step, str):
        return NumericStep(step)
    if not isinstance(step, NumericStep):
        raise TypeError("numeric pipeline steps must be method names or NumericStep objects")
    return step


def _fit_numeric_step(values: np.ndarray, step: NumericStep) -> _FittedNumericStep:
    rng = np.random.default_rng(step.random_state)
    return tuple(_fit_column(column[~np.isnan(column)], step, rng) for column in values.T)


def fit_numeric(
    training: ArrayLike | pd.DataFrame,
    method: _NumericMethod = "standard",
    *,
    output_distribution: Literal["normal", "uniform"] = "normal",
    random_state: int = 0,
    noise: float = 1e-3,
) -> NumericPreprocessor:
    """Fit one transform per column using the observed training values.

    Standard scaling uses mean and population standard deviation. Robust
    scaling uses the median and normal-adjusted IQR, falling back to
    standard deviation when the IQR is zero. Constant columns use scale 1
    for either affine transform.
    Power scaling fits a Yeo-Johnson exponent between 0 and 2, then scales the
    result to mean zero and unit variance.

    Quantile scaling assigns empirical midranks to distinct training values.
    The knots are those ranks or their normal inverse CDF values. The forward
    and inverse functions interpolate between the same knots and saturate at
    the endpoints. NaNs are preserved and all-null training columns pass through.

    The RTDL-style option fits a coarser grid from values perturbed by Gaussian
    noise with standard deviation ``noise`` times the training standard
    deviation. It fixes the grid endpoints to the observed range and
    standardizes the normal scores of the original training values. Transform
    and inverse transform use the fitted grid without adding further noise.
    """
    step = NumericStep(
        method, output_distribution=output_distribution, random_state=random_state, noise=noise,
    )
    return fit_pipeline(training, [step])


def fit_pipeline(
    training: ArrayLike | pd.DataFrame,
    steps: Sequence[_NumericMethod | NumericStep],
) -> NumericPreprocessor:
    """Fit each step on the training output of the previous step.

    Method names use the defaults from ``fit_numeric``. Use ``NumericStep`` for
    custom options. The fitted pipeline applies the steps in order and
    decodes them in reverse. Quantile steps retain their endpoint behavior.
    """
    if isinstance(steps, str) or len(steps) == 0:
        raise ValueError("expected a nonempty sequence of numeric steps")
    values = _matrix(training)
    if not values.shape[0]:
        raise ValueError("expected at least one training row")
    labels = training.columns.copy() if isinstance(training, pd.DataFrame) else None
    if labels is not None and not labels.is_unique:
        raise ValueError("training column names must be unique")
    stages = []
    for step in steps:
        columns = _fit_numeric_step(values, _numeric_step(step))
        values = _apply(values, columns, inverse=False)
        stages.append(columns)
    return NumericPreprocessor(values, tuple(stages), labels)


@dataclass(frozen=True)
class _FittedTableNumeric:
    columns: list[str]
    step: _FittedNumericStep

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.columns] = _apply(_matrix(data[self.columns]), self.step, inverse=False)
        return data

    def _decode(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.columns] = _apply(_matrix(data[self.columns]), self.step, inverse=True)
        return data


@dataclass(frozen=True)
class ClipBoundsStep:
    """Clip decoded numeric values to the observed training range.

    Put this step before numeric transforms to learn and apply bounds in the
    original units. Forward transformations leave the values as supplied.
    """


@dataclass(frozen=True)
class _FittedClip:
    bounds: Mapping[str, tuple[float, float]]

    @classmethod
    def fit(cls, data: pd.DataFrame, columns: list[str]) -> _FittedClip:
        bounds = {}
        for name in columns:
            values = data[name]
            if values.dtype.kind not in "biuf" or values.isin([-np.inf, np.inf]).any():
                raise ValueError(f"clipping requires finite numeric training values in column {name!r}")
            if values.notna().any():
                bounds[name] = (values.min(), values.max())
        return cls(bounds)

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        return data

    def _decode(self, data: pd.DataFrame) -> pd.DataFrame:
        for name, (lower, upper) in self.bounds.items():
            data[name] = data[name].clip(lower, upper)
        return data


_TableStage = _FittedTableNumeric | _IndicatorStage | _FittedCategoricalEncoding | _FittedClip


def _table_copy(table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if not isinstance(table, pd.DataFrame):
        raise TypeError("a table pipeline requires a pandas DataFrame")
    if not table.columns.is_unique:
        raise ValueError("table pipeline column names must be unique")
    missing = [column for column in columns if column not in table]
    if missing:
        raise ValueError(f"table is missing columns {missing}")
    return table.copy()


@dataclass(frozen=True, eq=False)
class TablePreprocessor:
    """Fitted steps for a table with numeric and auxiliary features."""

    training_values: pd.DataFrame
    _schema: TableSchema = field(repr=False)
    _stages: tuple[_TableStage, ...] = field(repr=False)
    _decode_columns: tuple[str, ...] = field(repr=False)

    def transform(self, values: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted steps and create any indicator columns."""
        result = _table_copy(values, self._schema.columns)
        for step in self._stages:
            result = step._encode(result)
        return result

    def inverse_transform(self, values: pd.DataFrame) -> pd.DataFrame:
        """Decode the table in reverse step order and remove consumed flags."""
        result = _table_copy(values, self._decode_columns)
        for step in reversed(self._stages):
            result = step._decode(result)
        return result


def _fit_indicator_stage(
    step: _IndicatorStage, data: pd.DataFrame, numeric: list[str],
) -> _IndicatorStage:
    rules = step.rules
    if isinstance(step, AtomIndicatorStep) and rules is None:
        return AtomIndicatorStep(_infer_atom_indicators(data, numeric, step.min_mass))
    unknown = (rules or {}).keys() - set(numeric)
    if unknown:
        raise ValueError(f"indicator rules require numeric schema columns: {sorted(unknown)}")
    if isinstance(step, IndicatorStep):
        return IndicatorStep(dict(step.rules), clip=step.clip)
    return AtomIndicatorStep({
        name: AtomIndicator(rule.column, rule.atoms) for name, rule in (step.rules or {}).items()
    })


def fit_table_pipeline(
    training: pd.DataFrame,
    schema: TableSchema,
    steps: Sequence[
        _NumericMethod | NumericStep | _IndicatorStage | CategoricalEncodingStep | ClipBoundsStep
    ],
) -> TablePreprocessor:
    """Fit a table pipeline in order, using only the supplied training rows.

    Numeric stages skip columns already encoded by a vocabulary stage. Indicator stages add
    binary or categorical flags and consume them during decoding. Put an
    indicator or clipping step before numeric transforms to use original units.
    """
    if isinstance(steps, str) or len(steps) == 0:
        raise ValueError("expected a nonempty sequence of table steps")
    result = _table_copy(training, schema.columns)
    if not len(result):
        raise ValueError("expected at least one training row")
    numeric = list(schema.numerical)
    stages: list[_TableStage] = []
    encoded: set[str] = set()
    onehot_inputs: set[str] = set()
    for step in steps:
        fitted: _TableStage
        if isinstance(step, CategoricalEncodingStep):
            columns = step._select_columns(result, numeric)
            unknown = set(columns) - set(schema.columns)
            if unknown:
                raise ValueError(f"vocabulary requires schema columns: {sorted(unknown)}")
            if encoded.intersection(columns):
                raise ValueError("a column may only be vocabulary-encoded once")
            fitted = _FittedCategoricalEncoding.fit(result, columns, step.encoding)
            encoded.update(columns)
            if step.encoding == "onehot":
                onehot_inputs.update(columns)
            numeric = [column for column in numeric if column not in encoded]
        elif isinstance(step, (IndicatorStep, AtomIndicatorStep)):
            fitted = _fit_indicator_stage(step, result, numeric)
        elif isinstance(step, ClipBoundsStep):
            fitted = _FittedClip.fit(result, numeric)
        else:
            config = _numeric_step(step)
            if not numeric and schema.numerical:
                continue
            fitted = _FittedTableNumeric(numeric, _fit_numeric_step(_matrix(result[numeric]), config))
        result = fitted._encode(result)
        stages.append(fitted)
    decode_columns = tuple(column for column in schema.columns if column not in onehot_inputs)
    return TablePreprocessor(result, schema, tuple(stages), decode_columns)


def clip_bounds(
    values: ArrayLike | pd.DataFrame,
    bounds: Mapping[int, tuple[float | None, float | None]],
) -> np.ndarray:
    """Clip a copy in original units using column indices and declared bounds.

    Each rule is a ``(lower, upper)`` pair. Use ``None`` for an open side.
    Apply this after decoding. NaNs stay missing.
    """
    result = _matrix(values).copy()
    for column, (lower, upper) in bounds.items():
        if isinstance(column, bool) or not isinstance(column, Integral) or not 0 <= column < result.shape[1]:
            raise ValueError(f"invalid numeric column index {column!r}")
        if any(bound is not None and not np.isfinite(bound) for bound in (lower, upper)):
            raise ValueError("bounds must be finite or None")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("lower bound must not exceed upper bound")
        if lower is not None or upper is not None:
            result[:, column] = np.clip(result[:, column], lower, upper)
    return result
