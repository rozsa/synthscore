"""Coverage counts and matched differences for marginal, conditional and joint details."""

import numpy as np
import pandas as pd

from ._results import SCORES

# Per-report applicability summaries (aggregate higher-order conditionals stay here).
TABLES = (
    "marginal_coverage",
    "conditional_coverage",
    "joint_coverage",
    "rare_coverage",
    "higher_order_coverage",
    "joint_tail_coverage",
)

# Matched compare uses stratum-level HO conditionals under common real-mass weights.
MATCHED_TABLES = (*TABLES, "higher_order_stratum_coverage")

_MASS_COLUMNS = (
    "matched_mass_fraction",
    "candidate_valid_mass_fraction",
    "baseline_valid_mass_fraction",
)

# Measured TVD drops missing-synth strata; penalized keeps them at TVD=1.
_HO_MEASURED = "higher_order.conditional_tvd"
_HO_PENALIZED = "higher_order.penalized_conditional_tvd"


def _coverage_keys(name: str) -> list[str]:
    if name == "conditional_coverage":
        return ["metric", "column", "categorical", "category"]
    if name == "joint_coverage":
        return ["metric", "a", "b"]
    if name == "rare_coverage":
        return ["metric", "column", "level", "companion"]
    if name == "higher_order_coverage":
        return ["metric", "a", "b", "c"]
    if name == "higher_order_stratum_coverage":
        return ["metric", "x", "y", "z", "x_value", "y_value"]
    if name == "joint_tail_coverage":
        return ["metric", "a", "b", "quantile", "side", "threshold_mode", "direction"]
    return ["metric", "column"]


def summarize_coverage(details):
    rows = []
    for name in TABLES:
        frame = details.get(name)
        if frame is None or frame.empty:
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


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    finite = np.isfinite(values.to_numpy(dtype=float)) & np.isfinite(weights.to_numpy(dtype=float))
    if not finite.any():
        return np.nan
    w = weights.to_numpy(dtype=float)[finite]
    v = values.to_numpy(dtype=float)[finite]
    if w.sum() <= 0:
        return float(v.mean())
    return float(np.average(v, weights=w))


def _preferred_mass(group: pd.DataFrame) -> pd.Series:
    """Common real-mass weights: prefer baseline mass, else candidate."""
    return group["stratum_mass_baseline"].where(
        group["stratum_mass_baseline"].notna(), group["stratum_mass"],
    )


def _mass_fractions(
    group: pd.DataFrame,
    *,
    cand_ok: pd.Series,
    base_ok: pd.Series,
    matched_ok: pd.Series,
) -> dict[str, float]:
    """Normalized mass summaries; matched counts alone understate sparse vs dense strata.

    Denominator is the sum of preferred real masses on applicable joined strata
    (pooled across conditioning directions, so the absolute sum may exceed 1).
    Fractions stay in ``[0, 1]``. NaN when that denominator is zero or undefined.
    """
    empty = {name: np.nan for name in _MASS_COLUMNS}
    if "stratum_mass" not in group.columns and "stratum_mass_baseline" not in group.columns:
        return empty
    mass = _preferred_mass(group)
    finite = np.isfinite(mass.to_numpy(dtype=float))
    denom = float(mass.to_numpy(dtype=float)[finite].sum()) if finite.any() else 0.0
    if denom <= 0:
        return empty
    return dict(
        matched_mass_fraction=float(mass.loc[matched_ok.fillna(False)].sum()) / denom,
        candidate_valid_mass_fraction=float(mass.loc[cand_ok.fillna(False)].sum()) / denom,
        baseline_valid_mass_fraction=float(mass.loc[base_ok.fillna(False)].sum()) / denom,
    )


def _penalized_values(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Measured TVD when defined; otherwise missing-synth penalty (1 on real strata)."""
    cand = group["value"].where(
        group["value"].notna(), group["missing_synth_penalty"],
    )
    base = group["value_baseline"].where(
        group["value_baseline"].notna(), group["missing_synth_penalty_baseline"],
    )
    return cand, base


def _matched_effect(
    cand: pd.Series,
    base: pd.Series,
    group: pd.DataFrame,
    *,
    direction: int,
    mass_weighted: bool,
) -> tuple[float, float, float, int]:
    """Return matched_value, matched_baseline, error_delta, n_matched."""
    usable = cand.notna() & base.notna()
    n_matched = int(usable.sum())
    if not usable.any():
        return np.nan, np.nan, np.nan, 0
    c, b = cand.loc[usable], base.loc[usable]
    if mass_weighted:
        mass = _preferred_mass(group.loc[usable])
        return (
            _weighted_mean(c, mass),
            _weighted_mean(b, mass),
            direction * _weighted_mean(c - b, mass),
            n_matched,
        )
    return (
        float(c.mean()),
        float(b.mean()),
        direction * float((c - b).mean()),
        n_matched,
    )


def matched_coverage(reports, baseline):
    """Paired coverage and matched effects under shared applicable keys.

    For ``higher_order.conditional_tvd``, matching is stratum-level under common
    real-mass weights pooled across conditioning directions (``Z|X,Y`` for each
    ordered triple). That mass-weighted pool is a valid aggregate; it is not the
    same as averaging the three per-direction conditional TVDs equally, nor as
    equal-weighting feature combinations. Report ``matched_mass_fraction`` (and
    side-valid mass fractions) alongside ``n_matched``: equal matched counts can
    hide very different population mass (e.g. 1/2 strata at 95% vs 5% mass).
    Absolute preferred-mass sums may exceed 1 because conditionings are pooled;
    interpret the fraction columns, not the raw denominator.

    Measured conditional TVD omits missing-synth strata. A companion matched row
    ``higher_order.penalized_conditional_tvd`` uses measured TVD when defined and
    ``missing_synth_penalty`` (1) otherwise, so omitted support cannot look as
    good as the baseline on measured TVD alone.

    Pairwise matching is per candidate vs baseline. Different generators can
    retain different matched populations against the same baseline; do not treat
    those matched estimands as a single common ranking population without an
    explicit three-way (or multi-way) intersection.
    """
    rows = []
    for generator, runs in reports.items():
        if generator == baseline:
            continue
        for seed in sorted(runs.keys() & reports[baseline].keys()):
            for name in MATCHED_TABLES:
                candidate = runs[seed].details.get(name)
                control = reports[baseline][seed].details.get(name)
                if candidate is None or control is None or candidate.empty or control.empty:
                    continue
                # Triple-level aggregate conditional TVD is not stratum-matched.
                if name == "higher_order_coverage":
                    candidate = candidate.loc[candidate.metric != "higher_order.conditional_tvd"]
                    control = control.loc[control.metric != "higher_order.conditional_tvd"]
                    if candidate.empty or control.empty:
                        continue
                keys = _coverage_keys(name)
                weight_cols = (
                    ["stratum_mass", "missing_synth_penalty"]
                    if name == "higher_order_stratum_coverage"
                    else []
                )
                # The outer join retains real-applicable rows even if a side cannot score them.
                left = candidate.loc[candidate.applicable, [*keys, "value", *weight_cols]]
                right = control.loc[control.applicable, [*keys, "value", *weight_cols]]
                joined = left.merge(
                    right, on=keys, how="outer", suffixes=("", "_baseline"), validate="one_to_one",
                )
                by_metric = joined.groupby("metric", sort=False)
                metrics = pd.unique(pd.concat([candidate.metric, control.metric], ignore_index=True))
                for metric in metrics:
                    group = by_metric.get_group(metric) if metric in by_metric.groups else joined.iloc[:0]
                    if name == "conditional_coverage":
                        measured_c = group["value"].abs()
                        measured_b = group["value_baseline"].abs()
                    else:
                        measured_c = group["value"]
                        measured_b = group["value_baseline"]
                    direction = -1 if metric in SCORES and SCORES[metric].better == "higher" else 1

                    def _row(
                        metric_name, cand, base, *, mass_weighted, direction=direction,
                        group=group, generator=generator, seed=seed,
                    ):
                        matched_value, matched_baseline, error_delta, n_matched = _matched_effect(
                            cand, base, group, direction=direction, mass_weighted=mass_weighted,
                        )
                        if mass_weighted:
                            mass_fields = _mass_fractions(
                                group,
                                cand_ok=cand.notna(),
                                base_ok=base.notna(),
                                matched_ok=cand.notna() & base.notna(),
                            )
                        else:
                            mass_fields = {col: np.nan for col in _MASS_COLUMNS}
                        rows.append(dict(
                            generator=generator, baseline=baseline, seed=seed, metric=metric_name,
                            n_applicable=len(group),
                            n_valid=int(cand.notna().sum()),
                            n_baseline_valid=int(base.notna().sum()),
                            n_matched=n_matched,
                            matched_value=matched_value,
                            matched_baseline=matched_baseline,
                            error_delta=error_delta,
                            **mass_fields,
                        ))

                    if name == "higher_order_stratum_coverage":
                        _row(_HO_MEASURED, measured_c, measured_b, mass_weighted=True)
                        pen_c, pen_b = _penalized_values(group)
                        _row(_HO_PENALIZED, pen_c, pen_b, mass_weighted=True, direction=1)
                    else:
                        _row(metric, measured_c, measured_b, mass_weighted=False)
    return pd.DataFrame(rows, columns=[
        "generator", "baseline", "seed", "metric", "n_applicable", "n_valid", "n_baseline_valid",
        "n_matched", "matched_value", "matched_baseline", "error_delta", *_MASS_COLUMNS,
    ])
