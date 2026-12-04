"""Descriptive prioritization of weaknesses from existing diagnostic tables."""

from __future__ import annotations

from collections.abc import Iterator
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd

from ._compare import ComparisonReport
from ._evaluate import CrossValidationReport
from .metrics._base import MetricReport

__all__ = ["rank_weaknesses"]

# Coverage metric names from joint.evaluate(..., coverage=True).
_ASSOCIATION_COVERAGE = {
    "num_num": "joint.num_num_spearman_mae",
    "cat_cat": "joint.cat_cat_cramers_v_mae",
    "num_cat": "joint.num_cat_eta_mae",
}

_KEYS = ["family", "columns", "region"]
_TOKEN_KEYS = ["family", "_columns_token", "_region_token"]
_OUTPUT = [
    "family",
    "rank",
    "columns",
    "region",
    "severity",
    "target_value",
    "generated_value",
    "signed_gap",
    "n_runs",
    "n_scored",
    "n_nonzero",
    "n_above",
    "n_below",
    "min_target_support",
    "min_generated_support",
    "baseline_severity",
    "excess_vs_baseline",
    "n_paired",
]


def _token(value) -> str:
    """Stable join key for mixed region/column cells (tuples, strings, floats, missing)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return repr(value)


def _with_tokens(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["_columns_token"] = [_token(value) for value in out["columns"]]
    out["_region_token"] = [_token(value) for value in out["region"]]
    return out


def _candidates(report: MetricReport) -> Iterator[dict]:
    for table, family, field in (
        ("numerical", "numerical_marginal_ks", "ks"),
        ("categorical", "categorical_marginal_tvd", "tvd"),
        ("groups", "conditional_ks", "ks"),
    ):
        for row in report.details.get(table, pd.DataFrame()).itertuples(index=False):
            conditional = table == "groups"
            yield dict(
                family=family,
                columns=(row.numerical, row.categorical) if conditional else (row.column,),
                region=row.category if conditional else None,
                severity=getattr(row, field),
                min_target_support=getattr(row, "n_valid_real", np.nan),
                min_generated_support=getattr(row, "n_valid_synth", np.nan),
            )

    for row in report.details.get("missingness", pd.DataFrame()).itertuples(index=False):
        gap = row.synth_rate - row.real_rate
        yield dict(
            family="missing_rate_gap",
            columns=(row.column,),
            region=None,
            severity=abs(gap),
            target_value=row.real_rate,
            generated_value=row.synth_rate,
            signed_gap=gap,
            min_target_support=row.n_real,
            min_generated_support=row.n_synth,
        )

    coverage = report.details.get("joint_coverage", pd.DataFrame())
    counts = {
        (row.a, row.b, row.metric): (row.n_valid_real, row.n_valid_synth)
        for row in coverage.itertuples(index=False)
    }
    for row in report.details.get("pairs", pd.DataFrame()).itertuples(index=False):
        for family, severity, metric in (
            ("pair_tvd", row.pair_tvd, "joint.pair_tvd"),
            (
                f"association_{row.measure}",
                row.defined_abs_diff,
                _ASSOCIATION_COVERAGE.get(getattr(row, "kind", None)),
            ),
        ):
            nr, ns = counts.get((row.a, row.b, metric), (np.nan, np.nan))
            tvd = family == "pair_tvd"
            yield dict(
                family=family,
                columns=(row.a, row.b),
                region=None,
                severity=severity,
                target_value=np.nan if tvd else row.real,
                generated_value=np.nan if tvd else row.synth,
                signed_gap=np.nan if tvd else row.synth - row.real,
                min_target_support=nr,
                min_generated_support=ns,
            )

    for row in report.details.get("spikes", pd.DataFrame()).itertuples(index=False):
        for family, target, generated in (
            ("point_mass", row.real_mass, row.synth_mass),
            ("point_mass_smear", row.real_smear, row.synth_smear),
        ):
            yield dict(
                family=family,
                columns=(row.column,),
                region=float(row.atom),
                target_value=target,
                generated_value=generated,
                signed_gap=generated - target,
                severity=abs(generated - target),
                min_target_support=row.n_valid_real,
                min_generated_support=row.n_valid_synth,
            )

    for row in report.details.get("continuous_clumps", pd.DataFrame()).itertuples(index=False):
        unconditional = row.categorical is None
        columns = (row.column,) if unconditional else (row.column, row.categorical)
        region = (row.lower, row.upper) if unconditional else row.category
        for field, scale in (
            ("mass", 1),
            ("center", row.reference_width),
            ("width", max(row.real_width, row.synth_width)),
        ):
            target, generated = getattr(row, f"real_{field}"), getattr(row, f"synth_{field}")
            gap = generated - target
            yield dict(
                family=f"continuous_clump_{field}",
                columns=columns,
                region=region,
                severity=abs(gap) / scale if scale > 0 else abs(gap),
                target_value=target,
                generated_value=generated,
                signed_gap=gap,
                min_target_support=row.n_valid_real,
                min_generated_support=row.n_valid_synth,
            )

    for row in report.details.get("per_input_calibration", pd.DataFrame()).itertuples(index=False):
        for field in ("tail_excess", "tail_imbalance"):
            gap = getattr(row, field)
            yield dict(
                family=field,
                columns=(row.column,),
                region=None,
                severity=abs(gap),
                target_value=0.0,
                generated_value=gap,
                signed_gap=gap,
                min_target_support=row.n_observed_inputs,
                min_generated_support=row.n_scored_inputs,
            )

    for row in report.details.get("rare_levels", pd.DataFrame()).itertuples(index=False):
        yield dict(
            family="rare_level_mass",
            columns=(row.column,),
            region=row.level,
            severity=row.abs_gap,
            target_value=row.p_real,
            generated_value=row.p_synth,
            signed_gap=row.signed_gap,
            min_target_support=row.count_real,
            min_generated_support=row.count_synth,
        )

    for row in report.details.get("rare_slices", pd.DataFrame()).itertuples(index=False):
        yield dict(
            family="rare_slice_tvd",
            columns=(row.rare_column, row.companion),
            region=row.level,
            severity=row.conditional_tvd,
            target_value=np.nan,
            generated_value=np.nan,
            signed_gap=np.nan,
            min_target_support=row.n_real_cell,
            min_generated_support=row.n_synth_cell,
        )

    for row in report.details.get("higher_order_triples", pd.DataFrame()).itertuples(index=False):
        yield dict(
            family="higher_order_triple_tvd",
            columns=(row.a, row.b, row.c),
            region=None,
            severity=row.triple_tvd,
            target_value=0.0,
            generated_value=row.triple_tvd,
            signed_gap=np.nan,
            min_target_support=row.n_real,
            min_generated_support=row.n_synth,
        )

    for row in report.details.get("higher_order_strata", pd.DataFrame()).itertuples(index=False):
        severity = row.conditional_tvd
        if row.status == "insufficient_synthetic":
            severity = row.missing_synth_penalty
        yield dict(
            family="higher_order_conditional_tvd",
            columns=(row.x, row.y, row.z),
            region=(row.x_value, row.y_value),
            severity=severity,
            target_value=0.0,
            generated_value=severity,
            signed_gap=np.nan,
            min_target_support=row.n_real_stratum,
            min_generated_support=row.n_synth_stratum,
        )

    for row in report.details.get("joint_tail_pairs", pd.DataFrame()).itertuples(index=False):
        yield dict(
            family="joint_tail_coexceedance",
            columns=(row.conditioning, row.target),
            region=(row.quantile, row.side, row.threshold_mode, row.direction),
            severity=row.abs_gap,
            target_value=row.lambda_real,
            generated_value=row.lambda_synth,
            signed_gap=row.signed_gap,
            min_target_support=row.n_cond_real,
            min_generated_support=row.n_cond_synth,
        )


def _runs(
    report: MetricReport | ComparisonReport | CrossValidationReport,
    generator: str | None,
) -> dict[tuple, MetricReport]:
    if isinstance(report, MetricReport):
        return {(): report}
    if isinstance(report, ComparisonReport):
        return {(seed,): detail for seed, detail in report.reports.get(generator, {}).items()}
    return {
        (repeat, fold, seed): detail
        for (repeat, fold), comparison in report.folds.items()
        for seed, detail in comparison.reports.get(generator, {}).items()
    }


def rank_weaknesses(
    report: MetricReport | ComparisonReport | CrossValidationReport,
    *,
    generator: str | None = None,
    baseline: str | None = None,
    top_k: int | None = 5,
    order_by: Literal["severity", "regression"] = "severity",
) -> pd.DataFrame:
    """Rank descriptive discrepancies from the target within each diagnostic family.

    Pass a report from :func:`diagnose`, :func:`compare_runs`, or
    :func:`evaluate_samples`. Choose a generator for a multi-generator report.
    Set `top_k=None` to return all findings. A family is ranked by mean
    severity over scorable runs, with equal weight per run. Zero and undefined
    findings are omitted. Undefined runs count toward `n_runs` but not
    `n_scored`. The nonzero and directional counts describe recurrence;
    they do not establish statistical significance. Support is the minimum
    reported count across scorable runs, in rows (or inputs for calibration).
    Request `coverage=True` during evaluation to include pair support counts.

    Opt-in rare-level / rare-slice, higher-order categorical, and joint-tail
    diagnostics are ranked when their localized detail tables are present.
    Joint-tail regions identify quantile, side, threshold mode, and direction.
    Higher-order conditional support counts are rows within the conditioning
    stratum; they are not comparable to whole-table row counts.

    Signed gaps are generated minus target where the metric has a direction.
    A baseline is compared only on common scorable seeds and, for cross
    validation, the same repeat and fold. Positive excess means greater
    severity than the baseline on that paired subset. Baseline comparisons
    do not affect the default severity rank. Use `order_by="regression"` to
    rank positive matched excess within each family. Pair seeds only for
    matched experimental conditions.
    """
    if order_by not in ("severity", "regression"):
        raise ValueError("order_by must be 'severity' or 'regression'")
    if order_by == "regression" and baseline is None:
        raise ValueError("regression ranking requires a baseline")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if isinstance(report, MetricReport):
        if baseline is not None:
            raise ValueError("a baseline requires a comparison or cross-validation report")
    else:
        comparisons = [report] if isinstance(report, ComparisonReport) else report.folds.values()
        names = {name for comparison in comparisons for name in comparison.reports}
        if generator is None and len(names) == 1:
            generator = next(iter(names))
        if generator not in names:
            raise ValueError("choose a generator present in the report")
        if baseline is not None and (baseline not in names or baseline == generator):
            raise ValueError("choose a different baseline present in the report")

    runs = _runs(report, generator)
    values = [
        "severity",
        "target_value",
        "generated_value",
        "signed_gap",
        "min_target_support",
        "min_generated_support",
    ]
    rows = pd.DataFrame(
        [dict(row, run=key) for key, detail in runs.items() for row in _candidates(detail)],
        columns=[*_KEYS, "run", *values],
    )
    rows = rows[np.isfinite(rows["severity"].astype(float))]
    if rows.empty:
        return pd.DataFrame(columns=_OUTPUT)

    # Tokenize before group/merge: pandas cannot sort object keys that mix str/float/tuples.
    rows = _with_tokens(rows)
    counts = rows.assign(
        nonzero=rows["severity"] > 0, above=rows["signed_gap"] > 0, below=rows["signed_gap"] < 0
    )
    ranked = (
        counts.groupby(_TOKEN_KEYS, sort=False, dropna=False)
        .agg(
            columns=("columns", "first"),
            region=("region", "first"),
            severity=("severity", "mean"),
            target_value=("target_value", "mean"),
            generated_value=("generated_value", "mean"),
            signed_gap=("signed_gap", "mean"),
            n_scored=("severity", "size"),
            n_nonzero=("nonzero", "sum"),
            n_above=("above", "sum"),
            n_below=("below", "sum"),
            min_target_support=("min_target_support", "min"),
            min_generated_support=("min_generated_support", "min"),
        )
        .reset_index()
    )
    ranked["n_runs"] = len(runs)
    if baseline is not None:
        baseline_rows = _with_tokens(
            pd.DataFrame(
                [
                    dict(row, run=key)
                    for key, detail in _runs(report, baseline).items()
                    for row in _candidates(detail)
                ],
                columns=[*_KEYS, "run", "severity"],
            ).rename(columns={"severity": "baseline_severity"})
        )
        join = [*_TOKEN_KEYS, "run"]
        paired = rows.merge(
            baseline_rows[[*join, "baseline_severity"]], on=join, validate="one_to_one",
        )
        paired = paired[np.isfinite(paired["baseline_severity"].astype(float))]
        paired["excess_vs_baseline"] = paired["severity"] - paired["baseline_severity"]
        summary = (
            paired.groupby(_TOKEN_KEYS, sort=False, dropna=False)
            .agg(
                baseline_severity=("baseline_severity", "mean"),
                excess_vs_baseline=("excess_vs_baseline", "mean"),
                n_paired=("baseline_severity", "size"),
            )
            .reset_index()
        )
        ranked = ranked.merge(summary, on=_TOKEN_KEYS, how="left", validate="one_to_one")
        ranked["n_paired"] = ranked["n_paired"].fillna(0).astype(int)
    else:
        ranked = ranked.assign(baseline_severity=np.nan, excess_vs_baseline=np.nan, n_paired=0)
    order_column = "excess_vs_baseline" if order_by == "regression" else "severity"
    ranked = ranked[ranked[order_column] > 0].sort_values(
        ["family", order_column],
        ascending=[True, False],
        kind="stable",
    )
    ranked["rank"] = ranked.groupby("family", sort=False).cumcount() + 1
    if top_k is not None:
        ranked = ranked[ranked["rank"] <= top_k]
    return ranked[_OUTPUT].reset_index(drop=True)
