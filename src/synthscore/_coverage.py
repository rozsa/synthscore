"""Coverage counts and matched differences for marginal and conditional details."""

import numpy as np
import pandas as pd

from .metrics.marginal import SCORES

TABLES = ("marginal_coverage", "conditional_coverage")


def summarize_coverage(details):
    rows = []
    for name in TABLES:
        frame = details[name]
        if frame.empty:
            continue
        for metric, group in frame.groupby("metric", sort=False):
            rows.append(dict(
                metric=metric, n_applicable=int(group.applicable.sum()),
                n_valid=int(group.status.eq("valid").sum()),
                n_skipped=int(group.status.eq("skipped").sum()),
                n_undefined=int(group.status.eq("undefined").sum()),
                n_insufficient_synthetic=int(group.status.eq("insufficient_synthetic").sum()),
            ))
    return pd.DataFrame(rows, columns=[
        "metric", "n_applicable", "n_valid", "n_skipped", "n_undefined", "n_insufficient_synthetic",
    ])


def matched_coverage(reports, baseline):
    rows = []
    for generator, runs in reports.items():
        if generator == baseline:
            continue
        for seed in sorted(runs.keys() & reports[baseline].keys()):
            for name in TABLES:
                candidate = runs[seed].details[name]
                control = reports[baseline][seed].details[name]
                if candidate.empty or control.empty:
                    continue
                keys = ["metric", "column"]
                if name == "conditional_coverage":
                    keys.extend(["categorical", "category"])
                # The outer join retains real-applicable rows even if a side cannot score them.
                left = candidate.loc[candidate.applicable, [*keys, "value"]]
                right = control.loc[control.applicable, [*keys, "value"]]
                joined = left.merge(
                    right, on=keys, how="outer", suffixes=("", "_baseline"), validate="one_to_one",
                )
                by_metric = joined.groupby("metric", sort=False)
                metrics = pd.unique(pd.concat([candidate.metric, control.metric], ignore_index=True))
                for metric in metrics:
                    group = by_metric.get_group(metric) if metric in by_metric.groups else joined.iloc[:0]
                    usable = group.dropna(subset=["value", "value_baseline"])
                    value, base = usable.value, usable.value_baseline
                    if name == "conditional_coverage":
                        value, base = value.abs(), base.abs()
                    direction = -1 if metric in SCORES and SCORES[metric].better == "higher" else 1
                    rows.append(dict(
                        generator=generator, baseline=baseline, seed=seed, metric=metric,
                        n_applicable=len(group), n_valid=int(group.value.notna().sum()),
                        n_baseline_valid=int(group.value_baseline.notna().sum()), n_matched=len(usable),
                        matched_value=value.mean() if len(usable) else np.nan,
                        matched_baseline=base.mean() if len(usable) else np.nan,
                        error_delta=direction * (value - base).mean() if len(usable) else np.nan,
                    ))
    return pd.DataFrame(rows, columns=[
        "generator", "baseline", "seed", "metric", "n_applicable", "n_valid", "n_baseline_valid",
        "n_matched", "matched_value", "matched_baseline", "error_delta",
    ])
