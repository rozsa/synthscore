"""Decode fitted ColumnTransformer tree splits into original-column wording."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class FeatureDecode:
    kind: str  # "num" | "missing" | "cat"
    column: str
    category: str | None = None
    mean: float | None = None
    scale: float | None = None


def feature_decoders(prep: ColumnTransformer) -> list[FeatureDecode]:
    """One decoder per transformed feature, in ``get_feature_names_out`` order."""
    out: list[FeatureDecode] = []
    for name, transformer, columns in prep.transformers_:
        if name == "remainder" or transformer == "drop" or columns is None:
            continue
        cols = list(columns)
        if name == "num":
            scaler = transformer.named_steps["scale"]
            for j, col in enumerate(cols):
                out.append(
                    FeatureDecode(
                        "num",
                        col,
                        mean=float(scaler.mean_[j]),
                        scale=float(scaler.scale_[j]),
                    )
                )
        elif name == "missing":
            # MissingIndicator(features='all') emits one column per input feature.
            for col in cols:
                out.append(FeatureDecode("missing", col))
        elif name == "cat":
            for col_i, col in enumerate(cols):
                for category in transformer.categories_[col_i]:
                    out.append(FeatureDecode("cat", col, category=str(category)))
        else:
            raise ValueError(f"unknown transformer {name!r}")
    names = list(prep.get_feature_names_out())
    if len(out) != len(names):
        raise ValueError(
            f"decoder count {len(out)} != transformed features {len(names)}"
        )
    return out


def decode_clause(spec: FeatureDecode, op: str, threshold: float) -> str:
    if spec.kind == "num":
        assert spec.mean is not None and spec.scale is not None
        raw = float(threshold) * spec.scale + spec.mean
        return f"{spec.column} {op} {raw:.6g}"
    if spec.kind == "missing":
        if op == "<=" and 0 <= threshold < 1:
            return f"{spec.column} is observed"
        if op == ">" and 0 <= threshold < 1:
            return f"{spec.column} is missing"
        return f"{spec.column} missingness {op} {threshold:.6g}"
    if spec.kind == "cat":
        present = (op == ">" and threshold < 1) or (op == "<=" and threshold >= 1)
        level = spec.category if spec.category is not None else "?"
        return f"{spec.column} == {level}" if present else f"{spec.column} != {level}"
    raise ValueError(f"unknown decode kind {spec.kind!r}")


def tree_rules(
    prep: ColumnTransformer,
    tree: DecisionTreeClassifier,
    features: Sequence[str],
) -> dict[int, dict]:
    """Leaf-id -> transformed/raw rules and original columns mentioned."""
    decoders = feature_decoders(prep)
    feature_set = set(features)
    rules: dict[int, dict] = {}

    def walk(node: int, path_t: list[str], path_r: list[str], cols: list[str]) -> None:
        if tree.tree_.children_left[node] == -1:
            rule_t = " AND ".join(path_t) or "all rows"
            rule_r = " AND ".join(path_r) or "all rows"
            # Preserve first-seen order of original columns on the path.
            seen: list[str] = []
            for col in cols:
                if col in feature_set and col not in seen:
                    seen.append(col)
            rules[node] = {
                "rule_transformed": rule_t,
                "rule_raw": rule_r,
                "raw_columns": seen,
            }
            return
        feature_i = int(tree.tree_.feature[node])
        thr = float(tree.tree_.threshold[node])
        spec = decoders[feature_i]
        name = prep.get_feature_names_out()[feature_i]
        left_t, right_t = f"{name} <= {thr:.6g}", f"{name} > {thr:.6g}"
        left_r = decode_clause(spec, "<=", thr)
        right_r = decode_clause(spec, ">", thr)
        walk(
            tree.tree_.children_left[node],
            path_t + [left_t],
            path_r + [left_r],
            cols + [spec.column],
        )
        walk(
            tree.tree_.children_right[node],
            path_t + [right_t],
            path_r + [right_r],
            cols + [spec.column],
        )

    walk(0, [], [], [])
    return rules
