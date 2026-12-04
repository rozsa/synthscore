"""Matched-size TRTR/TSTR utility with optional dependency learnability profiles."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
)

from ..schema import MISSING, TableSchema
from ._predictive_pipeline import build_pipeline, draw_rows

_PROFILE_COLUMNS = [
    "target", "task", "learner", "status", "primary_metric",
    "real_eligible", "synthetic_eligible", "test_eligible",
    "real_total", "synthetic_total", "test_total", "n_train", "n_select",
    "n_features", "singles_considered", "cardinality", "entropy", "majority_rate",
    "target_std", "best_single_feature", "select_score", "profile_source",
    "trtr_unconditional", "trtr_single", "trtr_all", "trtr_gain", "trtr_strength",
    "tstr_unconditional", "tstr_single", "tstr_all", "tstr_gain", "tstr_strength",
    "delta_all", "delta_single", "delta_gain",
]

_CURVE_COLUMNS = [
    "target", "task", "learner", "source", "budget", "predictors", "n_predictors",
    "primary_metric", "primary", "status", "best_single_feature", "select_score",
    "n_select", "real_eligible", "synthetic_eligible", "test_eligible",
    "real_total", "synthetic_total", "test_total", "n_train",
]


@dataclass
class UtilityReport:
    scores: pd.DataFrame
    per_row: pd.DataFrame
    class_scores: pd.DataFrame
    metadata: dict
    profiles: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=_PROFILE_COLUMNS))
    curves: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=_CURVE_COLUMNS))


def _class_probabilities(model, features: pd.DataFrame, labels: list) -> np.ndarray:
    raw = model.predict_proba(features)
    model_classes = list(model.named_steps["model"].classes_)
    proba = np.zeros((len(features), len(labels)))
    for j, label in enumerate(labels):
        if label in model_classes:
            proba[:, j] = raw[:, model_classes.index(label)]
    return proba


def _probabilistic_scores(truth: np.ndarray, proba: np.ndarray, labels: list) -> tuple[float, float]:
    if len(labels) < 2 or proba.shape[1] != len(labels):
        return float("nan"), float("nan")
    ll = float(log_loss(truth, proba, labels=labels))
    if len(labels) == 2:
        y_bin = (truth == labels[-1]).astype(float)
        brier = float(brier_score_loss(y_bin, proba[:, -1]))
    else:
        one_hot = np.zeros_like(proba)
        for i, label in enumerate(truth):
            one_hot[i, labels.index(label)] = 1.0
        brier = float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))
    return ll, brier


def _target_entropy(values: pd.Series) -> float:
    if len(values) == 0:
        return np.nan
    counts = values.value_counts(dropna=False).to_numpy(dtype=float)
    probs = counts / counts.sum()
    return float(-(probs * np.log(probs + 1e-15)).sum())


def _reference_task_fields(series: pd.Series, *, classification: bool) -> dict:
    """Train-derived task descriptors (not a separate reference frame)."""
    if classification:
        if len(series) == 0:
            return {"cardinality": 0, "entropy": np.nan, "majority_rate": np.nan, "target_std": np.nan}
        return {
            "cardinality": int(series.nunique(dropna=False)),
            "entropy": _target_entropy(series),
            "majority_rate": float(series.value_counts(normalize=True).iloc[0]),
            "target_std": np.nan,
        }
    finite = series.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    return {
        "cardinality": np.nan,
        "entropy": np.nan,
        "majority_rate": np.nan,
        "target_std": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
    }


def _unconditional_predict(train_y: pd.Series, n_test: int, *, classification: bool):
    if classification:
        pred = np.repeat(train_y.value_counts().index[0], n_test)
    else:
        pred = np.repeat(float(train_y.mean()), n_test)
    return pred


def _metric_bundle(
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    classification: bool,
    proba: np.ndarray | None = None,
    labels: list | None = None,
) -> dict[str, float]:
    if classification:
        labels = list(labels or [])
        loss = (prediction != truth).astype(float)
        recalls = []
        for label in labels:
            mask = truth == label
            recalls.append(float(np.mean(prediction[mask] == truth[mask])) if mask.any() else np.nan)
        out = {
            "accuracy": 1.0 - float(loss.mean()),
            "balanced_accuracy": float(np.nanmean(recalls)) if recalls else np.nan,
        }
        if proba is not None and labels:
            logloss, brier = _probabilistic_scores(truth, proba, labels)
            out["log_loss"] = logloss
            out["brier"] = brier
        else:
            out["log_loss"] = out["brier"] = np.nan
        return out
    return {
        "mae": float(mean_absolute_error(truth, prediction)),
        "r2": float(r2_score(truth, prediction)) if np.ptp(truth) > 0 else np.nan,
    }


def _primary_value(metrics: dict[str, float], *, classification: bool) -> float:
    return float(metrics["accuracy"]) if classification else float(metrics["r2"])


def _evaluate_feature_set(
    schema: TableSchema,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    target: str,
    features: Sequence[str],
    learner: str,
    *,
    classification: bool,
    seed: int,
) -> tuple[dict[str, float], np.ndarray, str]:
    """Fit on train features and score on eval. Returns metrics, predictions, fit_status."""
    truth = eval_df[target].to_numpy()
    if not features:
        prediction = _unconditional_predict(train_df[target], len(eval_df), classification=classification)
        labels = None
        proba = None
        if classification:
            labels = sorted(set(truth))
            proba = np.zeros((len(eval_df), len(labels)))
            only = train_df[target].value_counts().index[0]
            if only in labels:
                proba[:, labels.index(only)] = 1.0
        return (
            _metric_bundle(truth, prediction, classification=classification, proba=proba, labels=labels),
            prediction,
            "unconditional",
        )

    if classification:
        train_classes = set(train_df[target])
        labels = sorted(set(truth))
        if len(train_classes) == 1:
            only = train_df[target].iloc[0]
            prediction = np.repeat(only, len(eval_df))
            proba = np.zeros((len(eval_df), len(labels)))
            if only in labels:
                proba[:, labels.index(only)] = 1.0
            return (
                _metric_bundle(truth, prediction, classification=classification, proba=proba, labels=labels),
                prediction,
                "constant_class",
            )
        model = build_pipeline(schema, features, learner, classification=True, seed=seed)
        model.fit(train_df[list(features)], train_df[target])
        prediction = model.predict(eval_df[list(features)])
        proba = _class_probabilities(model, eval_df[list(features)], labels)
        return (
            _metric_bundle(truth, prediction, classification=classification, proba=proba, labels=labels),
            prediction,
            "ok",
        )

    model = build_pipeline(schema, features, learner, classification=False, seed=seed)
    model.fit(train_df[list(features)], train_df[target])
    prediction = model.predict(eval_df[list(features)])
    return (
        _metric_bundle(truth, prediction, classification=False),
        prediction,
        "ok",
    )


def _select_best_single(
    schema: TableSchema,
    train_df: pd.DataFrame,
    select_df: pd.DataFrame,
    target: str,
    features: Sequence[str],
    learner: str,
    *,
    classification: bool,
    seed: int,
) -> tuple[str | None, float]:
    """Pick the best single predictor on a real-only selection holdout (higher is better).

    Ties break by feature name for stability under column reordering.
    """
    best_feature, best_score = None, -np.inf
    for feature in sorted(features):
        metrics, _, _ = _evaluate_feature_set(
            schema, train_df, select_df, target, [feature], learner,
            classification=classification, seed=seed,
        )
        score = _primary_value(metrics, classification=classification)
        if not np.isfinite(score):
            continue
        if score > best_score or (score == best_score and (best_feature is None or feature < best_feature)):
            best_feature, best_score = feature, score
    return best_feature, float(best_score) if best_feature is not None else np.nan


def _empty_profile(**fields) -> dict:
    row = {col: np.nan for col in _PROFILE_COLUMNS}
    row.update(fields)
    return row


def utility(
    real_train: pd.DataFrame,
    synthetic_train: pd.DataFrame,
    real_test: pd.DataFrame,
    schema: TableSchema,
    *,
    targets: Sequence[str] | None = None,
    all_columns: bool = False,
    learners: Sequence[str] = ("linear", "forest"),
    n_train: int | None = None,
    seed: int = 0,
    dependency_profile: bool = False,
    n_select: int | None = None,
    max_singles: int | None = None,
) -> UtilityReport:
    """Matched-size TRTR/TSTR; caller provides an independent untouched real test.

    Missing targets are excluded and counts reported. No statistical inference.

    When ``dependency_profile=True``, also build a train-derived task profile and
    single-vs-all predictor curves. Best single predictor is selected on a real-only
    holdout carved from ``real_train`` (never the evaluation test) to avoid selection
    leakage. Multivariate gain is ``S_all - S_best_single`` on the primary metric
    (accuracy or R²). Multi-predictor need is not claimed to be an interaction.

    With profiling enabled and no explicit ``n_train``, reserve the selection
    sample before choosing the largest matched fit size, when support allows.
    If select support is insufficient, legacy all-predictor ``scores`` still run;
    only ``profiles`` / ``curves`` are marked ``insufficient_select_support``.
    """
    if targets is not None and all_columns:
        raise ValueError("choose targets or all_columns")
    if all_columns:
        target_list = list(schema.columns)
    elif targets is not None:
        target_list = list(targets)
    else:
        target_list = [schema.target]
    if (
        not target_list
        or any(t not in schema.columns for t in target_list)
        or len(set(target_list)) != len(target_list)
    ):
        raise ValueError("provide valid distinct targets or schema.target")
    if not learners or len(set(learners)) != len(learners):
        raise ValueError("learners must be nonempty and distinct")
    if n_train is not None and n_train < 10:
        raise ValueError("n_train must be >=10")
    if not isinstance(dependency_profile, (bool, np.bool_)):
        raise ValueError("dependency_profile must be a boolean")
    if n_select is not None and n_select < 10:
        raise ValueError("n_select must be >=10")
    if n_select is not None and not dependency_profile:
        raise ValueError("n_select requires dependency_profile=True")
    if max_singles is not None and (isinstance(max_singles, bool) or max_singles < 1):
        raise ValueError("max_singles must be a positive integer")
    if max_singles is not None and not dependency_profile:
        raise ValueError("max_singles requires dependency_profile=True")

    real_p, synth_p, holdout = [schema.prepare(df) for df in (real_train, synthetic_train, real_test)]
    score_rows: list[dict] = []
    per_row_rows: list[dict] = []
    class_rows: list[dict] = []
    profile_rows: list[dict] = []
    curve_rows: list[dict] = []

    for target in target_list:
        classification = target in schema.categorical
        features = [c for c in schema.columns if c != target]
        primary = "accuracy" if classification else "r2"

        def observed(df: pd.DataFrame, target=target, classification=classification) -> pd.Series:
            return df[target].ne(MISSING) if classification else df[target].notna()

        real_obs = real_p.loc[observed(real_p)]
        synth_obs = synth_p.loc[observed(synth_p)]
        hold_obs = holdout.loc[observed(holdout)]
        available = min(len(real_obs), len(synth_obs))
        n = available if n_train is None else n_train
        select_n = 0
        if dependency_profile:
            select_n = int(n_select) if n_select is not None else max(20, min(100, len(real_obs) // 5))
            if n_train is None and len(real_obs) - select_n >= 10:
                n = min(n, len(real_obs) - select_n)
        base = {
            "target": target,
            "task": "classification" if classification else "regression",
            "real_eligible": len(real_obs),
            "synthetic_eligible": len(synth_obs),
            "test_eligible": len(hold_obs),
            "real_total": len(real_p),
            "synthetic_total": len(synth_p),
            "test_total": len(holdout),
            "n_train": n,
        }
        ref_fields = _reference_task_fields(real_obs[target], classification=classification)
        if not features or min(n, len(hold_obs)) < 10 or n > available:
            for learner in learners:
                score_rows.append({**base, "learner": learner, "status": "insufficient_support"})
                if dependency_profile:
                    profile_rows.append(_empty_profile(
                        **base, **ref_fields, learner=learner, n_features=len(features),
                        primary_metric=primary, status="insufficient_support",
                        best_single_feature=None, profile_source="real_train",
                        singles_considered=0,
                    ))
            continue

        rng = np.random.default_rng(seed)
        can_profile = dependency_profile and len(real_obs) >= n + select_n
        real_select = None
        real_pool = real_obs
        if can_profile:
            select_idx = rng.choice(len(real_obs), select_n, replace=False)
            select_mask = np.zeros(len(real_obs), dtype=bool)
            select_mask[select_idx] = True
            real_select = real_obs.iloc[select_idx].reset_index(drop=True)
            real_pool = real_obs.iloc[~select_mask].reset_index(drop=True)

        real_fit = draw_rows(real_pool, n, rng)
        synth_fit = draw_rows(synth_obs, n, rng)
        truth = hold_obs[target].to_numpy()
        singles_pool = sorted(features)
        if max_singles is not None and len(singles_pool) > max_singles:
            singles_pool = singles_pool[: int(max_singles)]

        for learner in learners:
            out = {**base, "learner": learner, "status": "ok"}
            source_models: dict[str, pd.DataFrame] = {"trtr": real_fit, "tstr": synth_fit}
            all_metrics: dict[str, dict[str, float]] = {}

            for source, train_df in source_models.items():
                metrics, prediction, fit_status = _evaluate_feature_set(
                    schema, train_df, hold_obs, target, features, learner,
                    classification=classification, seed=seed,
                )
                all_metrics[source] = metrics
                out[f"{source}_fit_status"] = fit_status
                if classification:
                    train_classes = set(train_df[target])
                    test_classes = set(truth)
                    labels = sorted(test_classes)
                    out[f"{source}_missing_test_classes"] = tuple(sorted(test_classes - train_classes))
                    for label in labels:
                        mask = truth == label
                        class_rows.append({
                            "target": target,
                            "learner": learner,
                            "source": source,
                            "class": label,
                            "test_count": int(mask.sum()),
                            "recall": (
                                float(np.mean(prediction[mask] == truth[mask])) if mask.any() else np.nan
                            ),
                            "train_present": label in train_classes,
                        })
                    for key, value in metrics.items():
                        out[f"{source}_{key}"] = value
                    loss = (prediction != truth).astype(float)
                else:
                    for key, value in metrics.items():
                        out[f"{source}_{key}"] = value
                    loss = np.abs(prediction - truth)
                per_row_rows.extend(
                    {
                        "target": target,
                        "learner": learner,
                        "source": source,
                        "test_row": int(i),
                        "truth": y,
                        "prediction": p,
                        "loss": float(row_loss),
                    }
                    for i, y, p, row_loss in zip(hold_obs.index, truth, prediction, loss, strict=True)
                )

            metrics_names = (
                ("accuracy", "balanced_accuracy", "log_loss", "brier")
                if classification
                else ("mae", "r2")
            )
            for metric in metrics_names:
                if f"trtr_{metric}" in out and f"tstr_{metric}" in out:
                    out[f"delta_{metric}"] = out[f"tstr_{metric}"] - out[f"trtr_{metric}"]
            score_rows.append(out)

            if not dependency_profile:
                continue

            if not can_profile:
                profile_rows.append(_empty_profile(
                    **base, **ref_fields, learner=learner, n_features=len(features),
                    primary_metric=primary, status="insufficient_select_support",
                    best_single_feature=None, n_select=select_n, profile_source="real_train",
                    singles_considered=0,
                ))
                continue

            best_feature, select_score = _select_best_single(
                schema, real_fit, real_select, target, singles_pool, learner,
                classification=classification, seed=seed,
            )
            budgets = [
                ("unconditional", ()),
                ("single", (best_feature,) if best_feature is not None else ()),
                ("all", tuple(features)),
            ]
            primary_by_source: dict[str, dict[str, float]] = {}
            for source, train_df in source_models.items():
                primary_by_source[source] = {}
                for budget, feat_set in budgets:
                    if budget == "single" and not feat_set:
                        curve_rows.append({
                            **base, "learner": learner, "source": source, "budget": budget,
                            "predictors": (), "n_predictors": 0, "primary_metric": primary,
                            "primary": np.nan, "status": "no_single_selected",
                            "select_score": select_score, "n_select": select_n,
                            "best_single_feature": best_feature,
                        })
                        primary_by_source[source][budget] = np.nan
                        continue
                    if budget == "all":
                        metrics = all_metrics[source]
                        fit_status = out[f"{source}_fit_status"]
                    else:
                        metrics, _, fit_status = _evaluate_feature_set(
                            schema, train_df, hold_obs, target, list(feat_set), learner,
                            classification=classification, seed=seed,
                        )
                    primary_score = _primary_value(metrics, classification=classification)
                    primary_by_source[source][budget] = primary_score
                    row = {
                        **base, "learner": learner, "source": source, "budget": budget,
                        "predictors": feat_set, "n_predictors": len(feat_set),
                        "primary_metric": primary, "primary": primary_score,
                        "status": fit_status, "select_score": select_score, "n_select": select_n,
                        "best_single_feature": best_feature,
                    }
                    for key, value in metrics.items():
                        row[key] = value
                    curve_rows.append(row)

            def _get(source: str, budget: str, scores=primary_by_source) -> float:
                return float(scores[source].get(budget, np.nan))

            budgets = ("unconditional", "single", "all")
            trtr_u, trtr_s, trtr_a = (_get("trtr", budget) for budget in budgets)
            tstr_u, tstr_s, tstr_a = (_get("tstr", budget) for budget in budgets)
            profile_rows.append(_empty_profile(
                **base, **ref_fields, learner=learner, n_features=len(features),
                primary_metric=primary,
                status="ok" if best_feature is not None else "no_single_selected",
                best_single_feature=best_feature, n_select=select_n, select_score=select_score,
                profile_source="real_train",
                singles_considered=len(singles_pool),
                trtr_unconditional=trtr_u, trtr_single=trtr_s, trtr_all=trtr_a,
                trtr_gain=trtr_a - trtr_s if np.isfinite(trtr_a) and np.isfinite(trtr_s) else np.nan,
                trtr_strength=trtr_a - trtr_u if np.isfinite(trtr_a) and np.isfinite(trtr_u) else np.nan,
                tstr_unconditional=tstr_u, tstr_single=tstr_s, tstr_all=tstr_a,
                tstr_gain=tstr_a - tstr_s if np.isfinite(tstr_a) and np.isfinite(tstr_s) else np.nan,
                tstr_strength=tstr_a - tstr_u if np.isfinite(tstr_a) and np.isfinite(tstr_u) else np.nan,
                delta_all=tstr_a - trtr_a if np.isfinite(tstr_a) and np.isfinite(trtr_a) else np.nan,
                delta_single=tstr_s - trtr_s if np.isfinite(tstr_s) and np.isfinite(trtr_s) else np.nan,
                delta_gain=(
                    (tstr_a - tstr_s) - (trtr_a - trtr_s)
                    if np.isfinite([tstr_a, tstr_s, trtr_a, trtr_s]).all()
                    else np.nan
                ),
            ))

    metadata = {
        "seed": seed,
        "inference": "descriptive only",
        "test_contract": "independent real test; caller must prevent leakage",
        "delta": (
            "TSTR minus TRTR; positive MAE/log_loss/Brier delta is worse; "
            "negative accuracy/R2 delta is worse"
        ),
        "dependency_profile": bool(dependency_profile),
        "profile_contract": (
            "task fields are train-derived from real_train (not a separate reference); "
            "best single predictor selected on real-only holdout from real_train; "
            "ties break by feature name; multivariate gain = S_all - S_best_single on accuracy/R2; "
            "delta_gain = (TSTR gain) - (TRTR gain), negative means synthetic loses multivariate structure; "
            "multi-predictor need is not an interaction claim; "
            "insufficient_select_support keeps legacy scores and only drops profiles/curves"
        ),
        "max_singles": max_singles,
    }
    profiles = pd.DataFrame(profile_rows if dependency_profile else [], columns=_PROFILE_COLUMNS)
    curves = pd.DataFrame(curve_rows) if curve_rows else pd.DataFrame(columns=_CURVE_COLUMNS)
    if not curves.empty:
        for col in _CURVE_COLUMNS:
            if col not in curves.columns:
                curves[col] = np.nan
        extra_columns = [c for c in curves.columns if c not in _CURVE_COLUMNS]
        curves = curves[[*_CURVE_COLUMNS, *extra_columns]]
    return UtilityReport(
        pd.DataFrame(score_rows),
        pd.DataFrame(per_row_rows),
        pd.DataFrame(class_rows),
        metadata,
        profiles=profiles,
        curves=curves,
    )


_DEPENDENCY_CLASSES = ("one_enough", "partial", "needs_several", "undefined")

# Illustrative only — calibrate per dataset; same numeric cut is not universal for R².
_ILLUSTRATIVE_THRESHOLDS = {
    "accuracy": (0.05, 0.15),
    "r2": (0.05, 0.15),
}


@dataclass
class DependencyProfileSummary:
    """Hybrid summary: task-defined strata, performance ranking within / per learner."""

    labeled: pd.DataFrame
    groups: pd.DataFrame
    worst: pd.DataFrame
    metadata: dict


def _dependency_class(gain: float, *, one_enough: float, needs_several: float) -> str:
    if not np.isfinite(gain):
        return "undefined"
    if gain <= one_enough:
        return "one_enough"
    if gain >= needs_several:
        return "needs_several"
    return "partial"


def _empty_summary_frames(stratum_name: str = "stratum") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labeled_cols = [
        *_PROFILE_COLUMNS, "dependency_class", stratum_name, "rank_in_group",
    ]
    # Deduplicate if stratum_name already in profile columns.
    labeled_cols = list(dict.fromkeys(labeled_cols))
    group_cols = ["learner", stratum_name, "dependency_class", "n_targets"]
    worst_cols = ["worst_rank", "learner", *_PROFILE_COLUMNS, "dependency_class", stratum_name]
    worst_cols = list(dict.fromkeys(worst_cols))
    return (
        pd.DataFrame(columns=labeled_cols),
        pd.DataFrame(columns=group_cols),
        pd.DataFrame(columns=worst_cols),
    )


def _resolve_gain_thresholds(
    ok: pd.DataFrame,
    one_enough: float | None,
    needs_several: float | None,
) -> tuple[float, float, str]:
    explicit = one_enough is not None or needs_several is not None
    if explicit and (one_enough is None or needs_several is None):
        raise ValueError("pass both one_enough and needs_several, or neither for illustrative defaults")
    if explicit:
        if one_enough > needs_several:
            raise ValueError("one_enough must be <= needs_several")
        return float(one_enough), float(needs_several), "caller"
    metrics = set(ok["primary_metric"].dropna().unique()) if "primary_metric" in ok.columns else set()
    if len(metrics) > 1:
        raise ValueError(
            "profiles mix primary_metric values; pass explicit one_enough and needs_several"
        )
    metric = next(iter(metrics), "accuracy")
    lo, hi = _ILLUSTRATIVE_THRESHOLDS.get(metric, (0.05, 0.15))
    return lo, hi, f"illustrative_default:{metric}"


def summarize_dependency_profiles(
    profiles: pd.DataFrame | UtilityReport,
    *,
    one_enough: float | None = None,
    needs_several: float | None = None,
    stratum_fn: Callable[[pd.DataFrame], pd.Series] | None = None,
    stratum_name: str = "stratum",
    rank_by: str = "delta_all",
    rank_ascending: bool = True,
    worst_k: int = 10,
    learner: str | None = None,
    complete_grid: bool = False,
) -> DependencyProfileSummary:
    """Aggregate dependency profiles without baking analyst-specific cardinality bins.

    Task axis
        ``dependency_class`` from train-side ``trtr_gain`` thresholds. Defaults are
        **illustrative** (0.05 / 0.15 on accuracy or R²) — pass explicit thresholds
        for real analyses. Optional ``stratum_fn`` must return a Series indexed like
        the profile rows (reindexed; missing labels error). Raw cardinality is never
        auto-binned.

    Performance axis
        ``rank_by`` with ``rank_ascending`` (default True: more negative ``delta_all``
        / ``delta_gain`` ⇒ worse for accuracy/R²). ``worst`` is top-``worst_k``
        **per learner** (never pooled across learners). Discovery list, not a taxonomy.

    Groups
        Observed ``learner x stratum x dependency_class`` cells by default. Set
        ``complete_grid=True`` to include zero-count combinations.
    """
    empty_labeled, empty_groups, empty_worst = _empty_summary_frames(stratum_name)
    base_meta = {
        "rank_by": rank_by,
        "rank_ascending": bool(rank_ascending),
        "worst_k": int(worst_k),
        "complete_grid": bool(complete_grid),
        "stratum_name": stratum_name,
        "stratum_fn": stratum_fn is not None,
        "contract": (
            "dependency_class from trtr_gain thresholds (task); "
            "threshold defaults are illustrative only — calibrate or pass explicitly; "
            "optional stratum_fn is caller-defined (e.g. cardinality bins); "
            "no default cardinality bins; "
            "groupby omits empty cells unless complete_grid=True; "
            "mean(cardinality) is descriptive only when stratum_fn already binned; "
            "worst is per-learner performance discovery, not a taxonomy; "
            "rank_ascending=True assumes lower rank_by is worse (accuracy/R2 deltas)"
        ),
    }
    if isinstance(profiles, UtilityReport):
        frame = profiles.profiles.copy()
    else:
        frame = profiles.copy()
    if frame is None or frame.empty:
        return DependencyProfileSummary(
            labeled=empty_labeled, groups=empty_groups, worst=empty_worst,
            metadata={**base_meta, "n_ok": 0, "n_dropped_status": 0, "thresholds_source": None},
        )
    if learner is not None:
        frame = frame.loc[frame["learner"] == learner].copy()
    ok = frame.loc[frame["status"].eq("ok")].copy() if "status" in frame.columns else frame.copy()
    if ok.empty:
        labeled = frame.copy()
        for col in ("dependency_class", stratum_name, "rank_in_group"):
            if col not in labeled.columns:
                labeled[col] = np.nan if col == "rank_in_group" else pd.NA
        return DependencyProfileSummary(
            labeled=labeled, groups=empty_groups, worst=empty_worst,
            metadata={
                **base_meta,
                "n_ok": 0,
                "n_dropped_status": len(frame),
                "thresholds_source": None,
            },
        )
    if rank_by not in ok.columns:
        raise ValueError(f"rank_by={rank_by!r} not in profiles")
    if worst_k < 1:
        raise ValueError("worst_k must be >= 1")

    lo, hi, thresh_source = _resolve_gain_thresholds(ok, one_enough, needs_several)
    ok["dependency_class"] = [
        _dependency_class(g, one_enough=lo, needs_several=hi)
        for g in ok["trtr_gain"].to_numpy(dtype=float)
    ]
    if stratum_fn is not None:
        assigned = stratum_fn(ok)
        if not isinstance(assigned, pd.Series):
            raise ValueError("stratum_fn must return a pandas Series")
        aligned = assigned.reindex(ok.index)
        if aligned.isna().any():
            raise ValueError("stratum_fn must label every profile row (index-aligned)")
        ok[stratum_name] = aligned
    else:
        ok[stratum_name] = "all"

    group_keys = ["learner", stratum_name, "dependency_class"]
    metric_cols = [
        c for c in (
            "trtr_all", "tstr_all", "delta_all", "trtr_gain", "tstr_gain", "delta_gain",
            "trtr_single", "tstr_single", "cardinality", "entropy", "majority_rate",
        )
        if c in ok.columns
    ]
    groups = (
        ok.groupby(group_keys, dropna=False, sort=False)
        .agg(n_targets=("target", "size"), **{c: (c, "mean") for c in metric_cols})
        .reset_index()
    )
    if complete_grid:
        learners = sorted(ok["learner"].unique())
        strata = sorted(ok[stratum_name].astype(str).unique())
        classes = list(_DEPENDENCY_CLASSES)
        full = pd.MultiIndex.from_product(
            [learners, strata, classes], names=group_keys,
        )
        groups = (
            groups.set_index(group_keys)
            .reindex(full)
            .assign(n_targets=lambda d: d["n_targets"].fillna(0).astype(int))
            .reset_index()
        )

    labeled = ok.sort_values(
        by=[*group_keys, rank_by, "target"],
        ascending=[True] * len(group_keys) + [bool(rank_ascending), True],
        kind="mergesort",
    ).reset_index(drop=True)
    labeled["rank_in_group"] = labeled.groupby(group_keys, dropna=False)[rank_by].rank(
        method="first", ascending=bool(rank_ascending),
    ).astype(int)

    # Worst discovery list: top-k within each learner (never pool learners).
    worst_parts = []
    for _, part in ok.groupby("learner", sort=False):
        chunk = part.sort_values(
            by=[rank_by, "target"],
            ascending=[bool(rank_ascending), True],
            kind="mergesort",
        ).head(int(worst_k)).copy()
        chunk.insert(0, "worst_rank", np.arange(1, len(chunk) + 1))
        worst_parts.append(chunk)
    worst = pd.concat(worst_parts, ignore_index=True) if worst_parts else empty_worst

    return DependencyProfileSummary(
        labeled=labeled,
        groups=groups,
        worst=worst,
        metadata={
            **base_meta,
            "one_enough": lo,
            "needs_several": hi,
            "thresholds_source": thresh_source,
            "n_ok": len(ok),
            "n_dropped_status": int(len(frame) - len(ok)),
            "n_learners_in_worst": int(ok["learner"].nunique()),
        },
    )
