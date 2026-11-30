"""The score registry and the summaries built from score tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import (
    copies,
    higher_order,
    joint,
    joint_tails,
    marginal,
    numeric_grid,
    per_input,
    rare_slices,
)

SCORES = (
    marginal.SCORES
    | joint.SCORES
    | numeric_grid.SCORES
    | per_input.SCORES
    | copies.SCORES
    | rare_slices.SCORES
    | higher_order.SCORES
    | joint_tails.SCORES
)
#: What generated tables can be compared against.
TARGETS = {"holdout": "Observed holdout", "true_process": "True process sample"}


def summarize_runs(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Summarize each generator's scores across seeds."""
    rows = []
    for (generator, metric), group in per_seed.groupby(["generator", "metric"], sort=False):
        observed = group.dropna(subset=["value"])
        values = observed["value"].to_numpy()
        count = len(values)
        higher_is_better = SCORES[metric].better == "higher"
        worst = None
        if count:
            index = np.argmin(values) if higher_is_better else np.argmax(values)
            worst = observed.iloc[index]
        finite = np.isfinite(values)
        rows.append({
            "generator": generator,
            "metric": metric,
            "mean": float(values.mean()) if count else np.nan,
            "median": float(np.median(values)) if count else np.nan,
            "std": float(values.std(ddof=1)) if count > 1 and finite.all() else np.nan,
            "worst": np.nan if worst is None else worst["value"],
            "worst_seed": pd.NA if worst is None else worst["seed"],
            "n_defined": count,
            "n_undefined": len(group) - count,
            "n_infinite": int((~finite).sum()),
        })
    summary = pd.DataFrame(rows)
    summary["worst_seed"] = pd.array(summary["worst_seed"], dtype="Int64")
    return summary


def summarize_folds(per_fold: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Average folds within each repeat, then average the repeats.

    A value undefined in any fold leaves the mean undefined, so that series are
    never averaged over different folds.
    """
    rows = []
    for key, group in per_fold.groupby(keys if len(keys) > 1 else keys[0], sort=False):
        values_of_keys = key if len(keys) > 1 else (key,)
        repeats = group.groupby("repeat")["value"].agg(lambda v: v.to_numpy().mean())
        values = repeats.to_numpy()
        spread = values.std(ddof=1) if values.size > 1 and np.isfinite(values).all() else np.nan
        rows.append({
            **dict(zip(keys, values_of_keys, strict=True)),
            "mean": values.mean(), "repeat_std": spread,
            "n_folds": len(group), "n_undefined": int(group["value"].isna().sum()),
        })
    return pd.DataFrame(rows, columns=[*keys, "mean", "repeat_std", "n_folds", "n_undefined"])


def paired_differences(
    values: pd.DataFrame, baseline: str, *, keys: tuple[str, ...] = ("seed",),
) -> pd.DataFrame:
    """Differences from the baseline on matching keys. Positive is worse."""
    keys = [*keys, "metric"]
    reference = values.loc[values["generator"] == baseline, [*keys, "value"]]
    other = values.loc[values["generator"] != baseline]
    paired = other.merge(
        reference.rename(columns={"value": "baseline_value"}), on=keys, validate="many_to_one",
    )
    direction = paired["metric"].map({
        name: 1 if spec.better == "lower" else -1 for name, spec in SCORES.items()
    })
    paired["error_delta"] = (paired["value"] - paired["baseline_value"]) * direction
    return paired
