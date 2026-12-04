"""Dependence and categorical-support audits for C2ST evaluation splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from ..schema import MISSING, TableSchema


def row_fingerprints(
    df: pd.DataFrame,
    schema: TableSchema,
    *,
    decimals: int | None,
) -> pd.Series:
    parts = []
    for col in schema.columns:
        if col in schema.numerical and decimals is not None:
            vals = np.round(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float), decimals)
            parts.append(np.where(np.isnan(vals), "__NA__", vals.astype(str)))
        else:
            parts.append(df[col].astype("string").fillna("__NA__").to_numpy())
    return pd.Series(["|".join(row) for row in zip(*parts, strict=False)], index=df.index)


def dup_rate(keys: pd.Series) -> float:
    n = len(keys)
    if n == 0:
        return 0.0
    return float(1.0 - keys.nunique(dropna=False) / n)


def train_test_overlap_rate(train_keys: pd.Series, test_keys: pd.Series) -> float:
    if len(test_keys) == 0:
        return 0.0
    train_set = set(train_keys.to_numpy())
    return float(np.mean([k in train_set for k in test_keys.to_numpy()]))


def numeric_near_neighbor_rate(
    df: pd.DataFrame,
    schema: TableSchema,
    *,
    eps: float = 1e-4,
    max_rows: int = 400,
    seed: int = 0,
) -> float:
    """Fraction of rows whose nearest other row is within ``eps`` in scaled numeric space.

    ``eps`` is intentionally tight so ordinary continuous samples do not trip the
    guard; it targets near-copy contamination (tiny perturbations of the same row).
    """
    cols = [c for c in schema.numerical if c in df.columns]
    if len(df) < 2 or not cols:
        return 0.0
    frame = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    # Copy: pandas may return a read-only view depending on version / backend.
    values = np.array(frame.to_numpy(dtype=float), dtype=float, copy=True)
    for j in range(values.shape[1]):
        col = values[:, j]
        fill = np.nanmedian(col) if np.isfinite(col).any() else 0.0
        col = np.where(np.isfinite(col), col, fill)
        scale = np.nanstd(col)
        values[:, j] = (col - np.nanmean(col)) / scale if scale > 1e-12 else col * 0.0
    rng = np.random.default_rng(seed)
    if len(values) > max_rows:
        values = values[rng.choice(len(values), max_rows, replace=False)]
    neighbors = NearestNeighbors(n_neighbors=2, algorithm="auto")
    neighbors.fit(values)
    distances, _ = neighbors.kneighbors(values)
    return float(np.mean(distances[:, 1] < eps))


def audit_c2st_support(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    schema: TableSchema,
    *,
    n_train: int,
    near_dup_decimals: int = 3,
    min_category_count: int = 5,
    near_neighbor_eps: float = 1e-4,
    seed: int = 0,
) -> dict:
    """Audit a fixed C2ST split (first ``n_train`` rows train; remainder test)."""
    nt = n_train
    warnings: list[str] = []
    exact_r = row_fingerprints(real, schema, decimals=None)
    exact_s = row_fingerprints(synthetic, schema, decimals=None)
    near_r = row_fingerprints(real, schema, decimals=near_dup_decimals)
    near_s = row_fingerprints(synthetic, schema, decimals=near_dup_decimals)
    within_exact = max(dup_rate(exact_r), dup_rate(exact_s))
    within_near = max(dup_rate(near_r), dup_rate(near_s))
    tt_exact = max(
        train_test_overlap_rate(exact_r.iloc[:nt], exact_r.iloc[nt:]),
        train_test_overlap_rate(exact_s.iloc[:nt], exact_s.iloc[nt:]),
    )
    tt_near = max(
        train_test_overlap_rate(near_r.iloc[:nt], near_r.iloc[nt:]),
        train_test_overlap_rate(near_s.iloc[:nt], near_s.iloc[nt:]),
    )
    cross_exact = float(exact_s.isin(exact_r).mean()) if len(exact_s) else 0.0
    nn_rate = max(
        numeric_near_neighbor_rate(real, schema, eps=near_neighbor_eps, seed=seed),
        numeric_near_neighbor_rate(synthetic, schema, eps=near_neighbor_eps, seed=seed + 1),
    )

    if within_exact > 0.05:
        warnings.append(f"within_source_exact_dup_rate={within_exact:.3f}>0.05")
    if within_near > 0.05:
        warnings.append(f"within_source_near_dup_rate={within_near:.3f}>0.05")
    if tt_exact > 0.02:
        warnings.append(f"train_test_exact_overlap_rate={tt_exact:.3f}>0.02")
    # Near train/test overlap alone can be coarse-rounding collisions unless the
    # source already looks near-duplicated.
    if tt_near > 0.02 and within_near > 0.05:
        warnings.append(f"train_test_near_overlap_rate={tt_near:.3f}>0.02")
    if nn_rate > 0.05:
        warnings.append(f"numeric_near_neighbor_rate={nn_rate:.3f}>0.05")
    if cross_exact > 0.05:
        warnings.append(f"cross_table_exact_overlap_rate={cross_exact:.3f}>0.05")

    rare_levels = []
    one_sided = []
    for col in schema.categorical:
        rc = real[col].astype("string").fillna(MISSING).value_counts(dropna=False)
        sc = synthetic[col].astype("string").fillna(MISSING).value_counts(dropna=False)
        for level in sorted(set(rc.index) | set(sc.index)):
            nr = int(rc.get(level, 0))
            ns = int(sc.get(level, 0))
            if 0 < min(nr, ns) < min_category_count or (
                nr + ns > 0 and min(nr, ns) == 0 and max(nr, ns) < min_category_count
            ):
                rare_levels.append(
                    {"column": col, "level": str(level), "real_count": nr, "synthetic_count": ns}
                )
            if (nr == 0) ^ (ns == 0):
                one_sided.append(
                    {"column": col, "level": str(level), "real_count": nr, "synthetic_count": ns}
                )
    if rare_levels:
        warnings.append(f"rare_categorical_levels={len(rare_levels)}")
    if one_sided:
        warnings.append(f"one_sided_categorical_levels={len(one_sided)}")

    refuse_permutations = any(
        w.startswith(prefix)
        for w in warnings
        for prefix in (
            "within_source_exact_dup_rate",
            "within_source_near_dup_rate",
            "train_test_exact_overlap_rate",
            "train_test_near_overlap_rate",
            "numeric_near_neighbor_rate",
            "cross_table_exact_overlap_rate",
        )
    )
    return {
        "within_source_exact_dup_rate": within_exact,
        "within_source_near_dup_rate": within_near,
        "train_test_exact_overlap_rate": tt_exact,
        "train_test_near_overlap_rate": tt_near,
        "numeric_near_neighbor_rate": nn_rate,
        "cross_table_exact_overlap_rate": cross_exact,
        "rare_categorical_levels": rare_levels,
        "one_sided_categorical_levels": one_sided,
        "warnings": warnings,
        "refuse_permutations": refuse_permutations,
        "near_dup_decimals": near_dup_decimals,
        "near_neighbor_eps": near_neighbor_eps,
        "min_category_count": min_category_count,
    }
