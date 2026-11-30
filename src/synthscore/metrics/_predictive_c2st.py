"""Classifier two-sample test (C2ST) with dependence guards."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from ..schema import TableSchema
from ._predictive_audit import audit_c2st_support
from ._predictive_decode import tree_rules
from ._predictive_pipeline import build_pipeline, draw_rows

OnDependence = Literal["raise", "auc_only"]


class C2STDependenceError(ValueError):
    """Permutation inference refused because of detected row dependence."""

    def __init__(self, message: str, *, support_audit: dict):
        super().__init__(message)
        self.support_audit = support_audit


@dataclass
class C2STReport:
    scores: pd.DataFrame
    importance: pd.DataFrame
    regions: pd.DataFrame
    metadata: dict


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def c2st(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    schema: TableSchema,
    *,
    learners: Sequence[str] = ("linear", "tree", "forest"),
    seed: int = 0,
    n_train: int | None = None,
    n_test: int | None = None,
    n_permutations: int = 0,
    exchangeable: bool = False,
    importance_repeats: int = 3,
    min_region_rows: int = 10,
    ablation_groups: Mapping[str, Sequence[str]] | None = None,
    allow_dependent_rows: bool = False,
    on_dependence: OnDependence = "raise",
    near_dup_decimals: int = 3,
    min_category_count: int = 5,
    near_neighbor_eps: float = 1e-4,
) -> C2STReport:
    """Balanced source classifier with independent train/test partitions per source.

    Label permutations hold training and fitted scores fixed. Valid only under
    global equality with independent exchangeable held-out rows. Importance,
    grouped ablations, and tree leaf gaps are exploratory.

    When ``n_permutations>0`` and dependence is detected, behaviour is controlled
    by ``on_dependence``: ``raise`` (default) or ``auc_only`` (omit p-values).
    ``allow_dependent_rows=True`` forces p-values through as a research override.
    """
    if on_dependence not in ("raise", "auc_only"):
        raise ValueError("on_dependence must be 'raise' or 'auc_only'")
    if not learners or len(set(learners)) != len(learners):
        raise ValueError("learners must be nonempty and distinct")
    if n_permutations < 0 or importance_repeats < 0 or min_region_rows < 1:
        raise ValueError("invalid resampling or support setting")
    if n_permutations and not exchangeable:
        raise ValueError("permutation requires explicit exchangeable=True")
    if near_dup_decimals < 0 or min_category_count < 1 or near_neighbor_eps <= 0:
        raise ValueError("invalid support audit settings")

    groups = {str(name): list(cols) for name, cols in (ablation_groups or {}).items()}
    for name, cols in groups.items():
        if not cols or len(set(cols)) != len(cols) or any(c not in schema.columns for c in cols):
            raise ValueError(f"invalid ablation group {name!r}")

    real_prep = schema.prepare(real, name="real")
    synth_prep = schema.prepare(synthetic, name="synthetic")
    rng = np.random.default_rng(seed)
    available = min(len(real_prep), len(synth_prep))
    n_tr = available // 2 if n_train is None else n_train
    n_te = available - n_tr if n_test is None else n_test
    if min(n_tr, n_te) < 10 or n_tr + n_te > available:
        raise ValueError("require >=10 train and test rows per source, without replacement")

    real_block = draw_rows(real_prep, n_tr + n_te, rng)
    synth_block = draw_rows(synth_prep, n_tr + n_te, rng)
    support = audit_c2st_support(
        real_block,
        synth_block,
        schema,
        n_train=n_tr,
        near_dup_decimals=near_dup_decimals,
        min_category_count=min_category_count,
        near_neighbor_eps=near_neighbor_eps,
        seed=seed,
    )

    run_permutations = n_permutations > 0
    p_values_status = "not_requested"
    if run_permutations and support["refuse_permutations"] and not allow_dependent_rows:
        if on_dependence == "raise":
            raise C2STDependenceError(
                "permutation p-values refused: row dependence / train-test contamination "
                f"detected ({', '.join(support['warnings'])}). "
                "Pass allow_dependent_rows=True only for research overrides, "
                "on_dependence='auc_only' to keep AUC without p-values, "
                "or remove duplicate/near-duplicate rows.",
                support_audit=support,
            )
        run_permutations = False
        p_values_status = "refused_dependence_guard"
    elif run_permutations and support["refuse_permutations"] and allow_dependent_rows:
        p_values_status = "override_allow_dependent_rows"
    elif run_permutations:
        p_values_status = "ok"

    train = pd.concat([real_block.iloc[:n_tr], synth_block.iloc[:n_tr]], ignore_index=True)
    test = pd.concat([real_block.iloc[n_tr:], synth_block.iloc[n_tr:]], ignore_index=True)
    y_train = np.repeat([0, 1], n_tr)
    y_test = np.repeat([0, 1], n_te)
    features = list(schema.columns)

    score_rows: list[dict] = []
    importance_rows: list[dict] = []
    region_rows: list[dict] = []
    rank_rows: list[np.ndarray] = []

    for learner in learners:
        pipe = build_pipeline(schema, features, learner, seed=seed)
        pipe.fit(train, y_train)
        pred = pipe.predict_proba(test)[:, 1]
        auc = float(roc_auc_score(y_test, pred))
        score_rows.append(
            {
                "learner": learner,
                "auc": auc,
                "auc_excess": auc - 0.5,
                "accuracy": float(np.mean((pred >= 0.5) == y_test)),
                "n_train_per_source": n_tr,
                "n_test_per_source": n_te,
            }
        )
        rank_rows.append(rankdata(pred))

        for col in features:
            drops = []
            for _ in range(importance_repeats):
                changed = test.copy()
                changed[col] = test[col].to_numpy()[rng.permutation(len(test))]
                drops.append(auc - roc_auc_score(y_test, pipe.predict_proba(changed)[:, 1]))
            if drops:
                importance_rows.append(
                    {
                        "learner": learner,
                        "feature": col,
                        "group": col,
                        "auc_drop": float(np.mean(drops)),
                        "status": "exploratory",
                    }
                )

        for group_name, cols in groups.items():
            drops = []
            for _ in range(max(importance_repeats, 1)):
                changed = test.copy()
                perm = rng.permutation(len(test))
                for col in cols:
                    changed[col] = test[col].to_numpy()[perm]
                drops.append(auc - roc_auc_score(y_test, pipe.predict_proba(changed)[:, 1]))
            importance_rows.append(
                {
                    "learner": learner,
                    "feature": group_name,
                    "group": group_name,
                    "auc_drop": float(np.mean(drops)),
                    "status": "exploratory_group",
                }
            )

        if learner == "tree":
            prep = pipe["preprocess"]
            tree = pipe["model"]
            leaf = tree.apply(prep.transform(test))
            for node, rule in tree_rules(prep, tree, features).items():
                n_real = int(np.sum(leaf[:n_te] == node))
                n_synth = int(np.sum(leaf[n_te:] == node))
                region_rows.append(
                    {
                        "leaf": node,
                        "rule_transformed": rule["rule_transformed"],
                        "rule_raw": rule["rule_raw"],
                        "raw_columns": ",".join(rule["raw_columns"]),
                        "real_count": n_real,
                        "synthetic_count": n_synth,
                        "real_mass": n_real / n_te,
                        "synthetic_mass": n_synth / n_te,
                        "mass_gap": (n_synth - n_real) / n_te,
                        "status": (
                            "exploratory" if n_real + n_synth >= min_region_rows else "low_support"
                        ),
                    }
                )

    table = pd.DataFrame(score_rows)
    if run_permutations:
        ranks = np.asarray(rank_rows)
        observed = table.auc.to_numpy()
        hits = np.zeros(len(ranks), dtype=int)
        for _ in range(n_permutations):
            idx = rng.choice(2 * n_te, n_te, replace=False)
            null = (ranks[:, idx].sum(axis=1) - n_te * (n_te + 1) / 2) / n_te**2
            hits += null >= observed - 1e-12
        table["p_value"] = (hits + 1) / (n_permutations + 1)
        table["p_holm"] = _holm(table.p_value.to_numpy())

    return C2STReport(
        table,
        pd.DataFrame(importance_rows),
        pd.DataFrame(region_rows),
        {
            "seed": seed,
            "available_real": len(real),
            "available_synthetic": len(synthetic),
            "n_permutations": n_permutations if run_permutations else 0,
            "n_permutations_requested": n_permutations,
            "exchangeable_asserted": exchangeable,
            "allow_dependent_rows": allow_dependent_rows,
            "on_dependence": on_dependence,
            "p_values_status": p_values_status,
            "support_audit": support,
            "warnings": list(support["warnings"]),
            "region_rules": "rule_raw uses fitted scaler/one-hot maps; exploratory",
            "ablation_groups": sorted(groups),
            "inference_scope": "global equality null only; no local confirmation",
            "report_contract": (
                "AUC is a discovery pointer, not a quality grade; do not average with "
                "TVD/KS. Pair rare/one-sided categorical warnings with marginal.cat_* "
                "structural scores. Importance/regions remain exploratory."
            ),
        },
    )
