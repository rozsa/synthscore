"""Classifier two-sample test (C2ST) with dependence guards."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from .._results import summarize_folds
from .._samples import read_splits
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
    per_fold: pd.DataFrame | None = None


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
    splits: pd.DataFrame | None = None,
    paired: bool = False,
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
    """Balanced source classifier with a held-out test partition.

    Pass a ``make_splits`` table to evaluate on explicit folds. Positions refer
    to the first min(len(real), len(synthetic)) rows of each source, after
    aligning synthetic to real by index in paired mode. Each fold fits its own
    model and preprocessing. Scores average folds within each repeat and then
    average repeats. Fold scores, importance, and regions carry repeat and
    fold identifiers. CV provides descriptive results only and replaces
    ``n_train`` and ``n_test``.

    With ``paired=True``, each table must have one row per input and the same
    unique index labels. A common split keeps each matched pair together.
    Score each reconstruction run separately when there are multiple draws
    per input. Paired mode provides descriptive AUC and importance only.

    Label permutations hold training and fitted scores fixed. Valid only under
    global equality with independent exchangeable held-out rows. Importance,
    grouped ablations, and tree leaf gaps are exploratory.

    When ``n_permutations>0`` and dependence is detected, behaviour is controlled
    by ``on_dependence``: ``raise`` (default) or ``auc_only`` (omit p-values).
    High exact cross-source overlap also triggers this conservative guard.
    ``allow_dependent_rows=True`` forces p-values through as a research override.
    """
    if on_dependence not in ("raise", "auc_only"):
        raise ValueError("on_dependence must be 'raise' or 'auc_only'")
    if not learners or len(set(learners)) != len(learners):
        raise ValueError("learners must be nonempty and distinct")
    if n_permutations < 0 or importance_repeats < 0 or min_region_rows < 1:
        raise ValueError("invalid resampling or support setting")
    if paired and n_permutations:
        raise ValueError("paired C2ST does not support pooled label permutations")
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
    if paired:
        if (
            not real.index.is_unique
            or not synthetic.index.is_unique
            or len(real) != len(synthetic)
            or not real.index.isin(synthetic.index).all()
        ):
            raise ValueError("paired C2ST requires the same unique input labels in both tables")
        synth_prep = synth_prep.iloc[synthetic.index.get_indexer(real.index)]

    def score(real_block: pd.DataFrame, synth_block: pd.DataFrame, n_tr: int) -> C2STReport:
        return _score_partition(
            real_block, synth_block, schema, n_tr=n_tr, rng=rng, seed=seed,
            learners=learners, paired=paired, groups=groups, n_permutations=n_permutations,
            exchangeable=exchangeable, importance_repeats=importance_repeats,
            min_region_rows=min_region_rows, allow_dependent_rows=allow_dependent_rows,
            on_dependence=on_dependence, near_dup_decimals=near_dup_decimals,
            min_category_count=min_category_count, near_neighbor_eps=near_neighbor_eps,
            available_real=len(real), available_synthetic=len(synthetic),
        )

    if splits is not None:
        if n_train is not None or n_test is not None or n_permutations:
            raise ValueError("C2ST splits replaces n_train and n_test and does not support permutations")
        positions, method, _ = read_splits(splits, available)
        if not positions or any(min(len(train), len(test)) < 10 for train, test in positions.values()):
            raise ValueError("each C2ST fold requires >=10 train and test rows per source")
        reports = {}
        for key, (train, test) in positions.items():
            rows = np.concatenate((train, test))
            reports[key] = score(
                real_prep.iloc[rows].reset_index(drop=True),
                synth_prep.iloc[rows].reset_index(drop=True),
                len(train),
            )
        return _summarize_cv(reports, method, seed, paired)

    n_tr = available // 2 if n_train is None else n_train
    n_te = available - n_tr if n_test is None else n_test
    if min(n_tr, n_te) < 10 or n_tr + n_te > available:
        raise ValueError("require >=10 train and test rows per source, without replacement")
    if paired:
        rows = rng.choice(available, n_tr + n_te, replace=False)
        return score(real_prep.iloc[rows].reset_index(drop=True),
                     synth_prep.iloc[rows].reset_index(drop=True), n_tr)
    return score(draw_rows(real_prep, n_tr + n_te, rng),
                 draw_rows(synth_prep, n_tr + n_te, rng), n_tr)


def _summarize_cv(
    reports: Mapping[tuple[int, int], C2STReport], method: str, seed: int, paired: bool,
) -> C2STReport:
    def collect(field: str) -> pd.DataFrame:
        return pd.concat([
            getattr(report, field).assign(repeat=repeat, fold=fold)
            for (repeat, fold), report in reports.items()
        ], ignore_index=True)

    per_fold = collect("scores")
    summary = pd.DataFrame({"learner": per_fold["learner"].drop_duplicates()}).set_index("learner")
    for metric in ("auc", "auc_excess", "accuracy"):
        values = per_fold.rename(columns={metric: "value"})
        stats = summarize_folds(values, ["learner"]).set_index("learner")
        summary[metric] = stats["mean"]
        summary[f"{metric}_repeat_std"] = stats["repeat_std"]
    summary["n_folds"] = len(reports)
    warnings: list[str] = []
    seen: set[str] = set()
    for report in reports.values():
        for warning in report.metadata.get("warnings", []):
            if warning not in seen:
                seen.add(warning)
                warnings.append(warning)
    return C2STReport(
        summary.reset_index(), collect("importance"), collect("regions"),
        {
            "split_method": method,
            "seed": seed,
            "paired": paired,
            "p_values_status": "not_requested",
            "warnings": warnings,
            "fold_metadata": {key: report.metadata for key, report in reports.items()},
        },
        per_fold=per_fold,
    )


def _score_partition(
    real_block: pd.DataFrame, synth_block: pd.DataFrame, schema: TableSchema, *,
    n_tr: int, rng: np.random.Generator, seed: int, learners: Sequence[str],
    paired: bool, groups: Mapping[str, Sequence[str]], n_permutations: int,
    exchangeable: bool, importance_repeats: int, min_region_rows: int,
    allow_dependent_rows: bool, on_dependence: OnDependence, near_dup_decimals: int,
    min_category_count: int, near_neighbor_eps: float, available_real: int,
    available_synthetic: int,
) -> C2STReport:
    n_te = len(real_block) - n_tr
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
                "or use independent samples with no substantial row overlap.",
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
            "paired": paired,
            "available_real": available_real,
            "available_synthetic": available_synthetic,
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
