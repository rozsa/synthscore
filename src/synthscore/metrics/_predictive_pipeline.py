"""Shared preprocessing pipelines for predictive diagnostics."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..schema import TableSchema


def draw_rows(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    return df.iloc[rng.choice(len(df), n, replace=False)].reset_index(drop=True)


def build_pipeline(
    schema: TableSchema,
    features: Sequence[str],
    learner: str,
    *,
    classification: bool = True,
    seed: int = 0,
) -> Pipeline:
    numeric = [c for c in features if c in schema.numerical]
    categorical = [c for c in features if c in schema.categorical]
    parts: list = []
    if numeric:
        # Keep empty numeric columns and expose missingness even when absent in train.
        parts += [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("missing", MissingIndicator(features="all"), numeric),
        ]
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    if learner == "linear":
        model = (
            LogisticRegression(max_iter=1000, random_state=seed)
            if classification
            else Ridge()
        )
    elif learner == "tree" and classification:
        model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=seed)
    elif learner == "forest":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        model = cls(n_estimators=60, min_samples_leaf=3, random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"unsupported learner: {learner}")
    return Pipeline([("preprocess", ColumnTransformer(parts)), ("model", model)])
