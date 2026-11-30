"""Opt-in rare-level coverage and local rarity diagnostics.

Reference (or real, when reference is omitted) defines which categorical levels
are rare. Levels at or below ``max_mass`` on that definition table are eligible.
Missingness is handled by the marginal/missing metrics and is excluded here.

Per-level ``observation`` is a presence-absence label on evaluation counts:
``real_only``, ``unobserved``, ``synth_only``, ``both_observed``. Labels
describe sample support, not population failure. A perfect generator can still
omit a rare category by chance: ``P(N=0)=(1-p)^n``. ``rare.missed_rate`` /
``rare.level_coverage`` use only real-observed levels (descriptive coverage).
Both-absent share lives in ``rare_context`` (not a ranking score). ``low_power``
is a dual-sample support warning only. When the definition table is the real
evaluation sample, ``unobserved`` / ``synth_only`` cannot occur for selected
levels — prefer a separate discovery reference.

Full interpretation: ``docs/rare_event_observation.md``.

Scores summarise rare-level fidelity without changing legacy categorical means.
Detail tables retain per-level signed mass gaps so a missed rare cell can be
localised even when average ``marginal.cat_tvd`` stays small.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd

from .._stats import nanmean, total_variation
from ..schema import MISSING, TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

SCORES: dict[str, ScoreSpec] = {
    s.name: s
    for s in [
        ScoreSpec(
            "rare.missed_rate",
            0.0,
            "lower",
            (0.0, 1.0),
            "descriptive: fraction of real-observed rare levels absent from synth",
        ),
        ScoreSpec(
            "rare.mean_abs_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean |synth-real| mass over reference-rare levels",
        ),
        ScoreSpec(
            "rare.max_abs_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "max |synth-real| mass over reference-rare levels",
        ),
        ScoreSpec(
            "rare.level_coverage",
            1.0,
            "higher",
            (0.0, 1.0),
            "fraction of real-observed rare levels present in synth",
        ),
        ScoreSpec(
            "rare.slice_tvd",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean TVD of companion columns inside rare levels",
        ),
    ]
}


def _mass_table(values: np.ndarray) -> pd.Series:
    counts = pd.Series(values).value_counts(dropna=False)
    return counts / len(values) if len(values) else counts.astype(float)


def _rare_levels(definition: np.ndarray, max_mass: float) -> list[str]:
    mass = _mass_table(definition)
    rare = [
        str(level)
        for level, p in mass.items()
        if level != MISSING and float(p) <= max_mass and float(p) > 0.0
    ]
    return sorted(rare)


def _level_row(
    column: str,
    level: str,
    real: np.ndarray,
    synth: np.ndarray,
    definition: np.ndarray,
    *,
    max_mass: float,
    low_power_expected: float,
) -> dict[str, float | str | int | bool]:
    n_r, n_s, n_d = len(real), len(synth), len(definition)
    c_r = int((real == level).sum())
    c_s = int((synth == level).sum())
    c_d = int((definition == level).sum())
    p_r = c_r / n_r if n_r else np.nan
    p_s = c_s / n_s if n_s else np.nan
    p_d = c_d / n_d if n_d else np.nan
    gap = p_s - p_r if np.isfinite(p_r) and np.isfinite(p_s) else np.nan
    expected_real = n_r * p_d if n_r and np.isfinite(p_d) else np.nan
    expected_synth = n_s * p_d if n_s and np.isfinite(p_d) else np.nan
    low_power = bool(
        (np.isfinite(expected_real) and expected_real < low_power_expected)
        or (np.isfinite(expected_synth) and expected_synth < low_power_expected)
    )
    # Neutral presence-absence on evaluation counts (not inferential).
    if c_r > 0 and c_s == 0:
        observation = "real_only"
    elif c_r == 0 and c_s == 0:
        observation = "unobserved"
    elif c_r == 0 and c_s > 0:
        observation = "synth_only"
    else:
        observation = "both_observed"
    if n_r == 0 and n_s == 0:
        status = "undefined"
    elif not np.isfinite(gap):
        status = "undefined"
    else:
        status = "valid"
    return {
        "column": column,
        "level": level,
        "n_real": n_r,
        "n_synth": n_s,
        "n_definition": n_d,
        "count_real": c_r,
        "count_synth": c_s,
        "count_definition": c_d,
        "p_real": p_r,
        "p_synth": p_s,
        "p_definition": p_d,
        "max_mass": max_mass,
        "signed_gap": gap,
        "abs_gap": abs(gap) if np.isfinite(gap) else np.nan,
        "contribution": 0.5 * abs(gap) if np.isfinite(gap) else np.nan,
        "present_synth": c_s > 0,
        "present_real": c_r > 0,
        "observation": observation,
        "low_power": low_power,
        "expected_real_count": expected_real,
        "expected_synth_count": expected_synth,
        "status": status,
    }


def _slice_tvd(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    rare_column: str,
    level: str,
    companion: str,
) -> dict[str, float | str | int]:
    """Companion-column TVD among rows that fall in the rare level."""
    r_mask = real[rare_column].to_numpy() == level
    s_mask = synth[rare_column].to_numpy() == level
    n_r, n_s = int(r_mask.sum()), int(s_mask.sum())
    p_r = n_r / len(real) if len(real) else np.nan
    p_s = n_s / len(synth) if len(synth) else np.nan
    if n_r == 0 and n_s == 0:
        cond_tvd, status = np.nan, "undefined"
    elif n_r == 0:
        cond_tvd, status = np.nan, "inapplicable_real"
    elif n_s == 0:
        cond_tvd, status = 1.0, "insufficient_synthetic"
    else:
        fr = pd.Series(real.loc[r_mask, companion]).value_counts(normalize=True)
        fs = pd.Series(synth.loc[s_mask, companion]).value_counts(normalize=True)
        support = fr.index.union(fs.index)
        cond_tvd = total_variation(
            fr.reindex(support, fill_value=0.0), fs.reindex(support, fill_value=0.0),
        )
        status = "valid"
    return {
        "rare_column": rare_column,
        "level": level,
        "companion": companion,
        "n_real_cell": n_r,
        "n_synth_cell": n_s,
        "p_real_cell": p_r,
        "p_synth_cell": p_s,
        "cell_signed_gap": p_s - p_r if np.isfinite(p_r) and np.isfinite(p_s) else np.nan,
        "conditional_tvd": cond_tvd,
        "status": status,
    }


def _coverage(levels: pd.DataFrame, slices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Shared coverage vocabulary for rare-level gaps and companion slices."""
    rows = []
    for row in levels.itertuples() if not levels.empty else ():
        status = row.status
        rows.append(dict(
            metric="rare.abs_gap",
            column=row.column,
            level=row.level,
            companion="",
            observation=row.observation,
            applicable=True,
            status=status,
            value=float(row.abs_gap) if status == "valid" and np.isfinite(row.abs_gap) else np.nan,
            n_valid_real=int(row.count_real),
            n_valid_synth=int(row.count_synth),
            low_power=bool(row.low_power),
        ))
    if slices is not None and not slices.empty:
        for row in slices.itertuples():
            status = row.status
            if status == "insufficient_synthetic":
                cov_status = "insufficient_synthetic"
                value = np.nan
            elif status == "inapplicable_real":
                cov_status = "inapplicable_real"
                value = np.nan
            elif status == "valid":
                cov_status = "valid"
                value = float(row.conditional_tvd)
            else:
                cov_status = "undefined"
                value = np.nan
            rows.append(dict(
                metric="rare.slice_tvd",
                column=row.rare_column,
                level=row.level,
                companion=row.companion,
                observation="",
                applicable=cov_status != "inapplicable_real",
                status=cov_status,
                value=value,
                n_valid_real=int(row.n_real_cell),
                n_valid_synth=int(row.n_synth_cell),
                low_power=False,
            ))
    columns = [
        "metric", "column", "level", "companion", "observation", "applicable",
        "status", "value", "n_valid_real", "n_valid_synth", "low_power",
    ]
    return pd.DataFrame(rows, columns=columns)


def _observation_context(levels: pd.DataFrame) -> pd.DataFrame:
    """Observation rates kept out of SCORES (not generator quality ranks)."""
    if levels.empty:
        return pd.DataFrame([{
            "n_levels": 0, "n_real_only": 0, "n_unobserved": 0, "n_synth_only": 0,
            "n_both_observed": 0, "unobserved_rate": np.nan,
            "real_only_rate_among_real": np.nan, "n_low_power": 0,
        }])
    n = len(levels)
    obs = levels["observation"]
    real_obs = levels.loc[levels["present_real"]]
    return pd.DataFrame([{
        "n_levels": n,
        "n_real_only": int((obs == "real_only").sum()),
        "n_unobserved": int((obs == "unobserved").sum()),
        "n_synth_only": int((obs == "synth_only").sum()),
        "n_both_observed": int((obs == "both_observed").sum()),
        "unobserved_rate": float((obs == "unobserved").mean()),
        "real_only_rate_among_real": (
            float((real_obs["observation"] == "real_only").mean()) if len(real_obs) else np.nan
        ),
        "n_low_power": int(levels["low_power"].sum()),
    }])


def _null_scores(
    definition: pd.DataFrame,
    schema: TableSchema,
    *,
    n_real: int,
    n_synth: int,
    max_mass: float,
    low_power_expected: float,
    n_resamples: int,
    random_state: int,
    quantile: float,
) -> pd.DataFrame:
    """Matched-size real-reference draws for descriptive rare-score calibration."""
    if len(definition) == 0:
        raise ValueError("n_resamples requires a nonempty definition table")
    rng = np.random.default_rng(random_state)
    missed, gaps = [], []
    for _ in range(n_resamples):
        real_idx = rng.integers(0, len(definition), size=n_real)
        synth_idx = rng.integers(0, len(definition), size=n_synth)
        draw = evaluate(
            definition.iloc[real_idx].reset_index(drop=True),
            definition.iloc[synth_idx].reset_index(drop=True),
            schema,
            reference=definition,
            max_mass=max_mass,
            low_power_expected=low_power_expected,
            companions=False,
            coverage=False,
            n_resamples=0,
        )
        missed.append(draw.scores["rare.missed_rate"])
        gaps.append(draw.scores["rare.mean_abs_gap"])
    rows = []
    for metric, values in (
        ("rare.missed_rate", np.asarray(missed, dtype=float)),
        ("rare.mean_abs_gap", np.asarray(gaps, dtype=float)),
    ):
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            rows.append(dict(
                metric=metric, null_median=np.nan, null_upper=np.nan,
                n_valid_resamples=0, status="undefined",
            ))
            continue
        rows.append(dict(
            metric=metric,
            null_median=float(np.median(finite)),
            null_upper=float(np.quantile(finite, quantile)),
            n_valid_resamples=int(finite.size),
            status="valid",
        ))
    return pd.DataFrame(rows)


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    max_mass: float = 0.05,
    low_power_expected: float = 5.0,
    companions: bool = True,
    coverage: bool = False,
    n_resamples: int = 0,
    random_state: int = 0,
    baseline_quantile: float = 0.95,
) -> MetricReport:
    """Compare reference-rare categorical levels between real and synth.

    Parameters
    ----------
    max_mass:
        A definition-table level is rare when its mass is in ``(0, max_mass]``.
    low_power_expected:
        Levels whose expected count under the definition mass is below this
        threshold (on either evaluation sample) are flagged ``low_power``.
        The flag is a support warning, not a calibrated test.
    companions:
        When true, also report companion-column TVDs inside each rare level.
    coverage:
        When true, add ``rare_coverage`` with shared applicability / status fields.
    n_resamples:
        When at least 20, add descriptive matched-size null summaries for
        ``rare.missed_rate`` and ``rare.mean_abs_gap`` under draws from the
        definition table. Not a formal hypothesis test.
    """
    if isinstance(max_mass, bool) or not isinstance(max_mass, Real) or not 0 < float(max_mass) <= 1:
        raise ValueError("max_mass must be in (0, 1]")
    if (
        isinstance(low_power_expected, bool)
        or not isinstance(low_power_expected, Real)
        or float(low_power_expected) < 0
    ):
        raise ValueError("low_power_expected must be a nonnegative number")
    if not isinstance(companions, (bool, np.bool_)):
        raise ValueError("companions must be a boolean")
    if not isinstance(coverage, (bool, np.bool_)):
        raise ValueError("coverage must be a boolean")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 0:
        raise ValueError("n_resamples must be a nonnegative integer")
    if n_resamples and n_resamples < 20:
        raise ValueError("n_resamples must be 0 or at least 20")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    if not 0.5 < float(baseline_quantile) < 1:
        raise ValueError("baseline_quantile must be in (.5, 1)")
    if isinstance(max_mass, Integral):
        max_mass = float(max_mass)

    real_p, synth_p = (schema.prepare(t, name=n) for t, n in ((real, "real"), (synth, "synth")))
    definition = schema.prepare(real if reference is None else reference, name="definition")
    level_rows: list[dict[str, float | str | int | bool]] = []
    slice_rows: list[dict[str, float | str | int]] = []

    for column in schema.categorical:
        rare = _rare_levels(definition[column].to_numpy(), float(max_mass))
        r_vals = real_p[column].to_numpy()
        s_vals = synth_p[column].to_numpy()
        d_vals = definition[column].to_numpy()
        for level in rare:
            level_rows.append(
                _level_row(
                    column, level, r_vals, s_vals, d_vals,
                    max_mass=float(max_mass), low_power_expected=float(low_power_expected),
                )
            )
            if companions:
                for companion in schema.categorical:
                    if companion == column:
                        continue
                    slice_rows.append(_slice_tvd(real_p, synth_p, column, level, companion))

    levels = pd.DataFrame(level_rows)
    slices = pd.DataFrame(slice_rows)
    if levels.empty:
        scores = {
            "rare.missed_rate": np.nan,
            "rare.mean_abs_gap": np.nan,
            "rare.max_abs_gap": np.nan,
            "rare.level_coverage": np.nan,
            "rare.slice_tvd": np.nan,
        }
    else:
        abs_gap = levels["abs_gap"].to_numpy(dtype=float)
        observed_real = levels["present_real"].to_numpy(dtype=bool)
        # Missed/coverage only among levels seen in the real evaluation sample.
        real_observed = levels.loc[observed_real]
        scores = {
            "rare.missed_rate": (
                float((real_observed["observation"] == "real_only").mean())
                if len(real_observed) else np.nan
            ),
            "rare.mean_abs_gap": nanmean(abs_gap),
            "rare.max_abs_gap": float(np.nanmax(abs_gap)) if np.isfinite(abs_gap).any() else np.nan,
            "rare.level_coverage": (
                float(real_observed["present_synth"].mean()) if len(real_observed) else np.nan
            ),
            "rare.slice_tvd": (
                nanmean(slices["conditional_tvd"].to_numpy(dtype=float)) if not slices.empty else np.nan
            ),
        }
    details = {
        "rare_levels": levels,
        "rare_context": _observation_context(levels),
    }
    if companions:
        details["rare_slices"] = slices
    if coverage:
        details["rare_coverage"] = _coverage(levels, slices if companions else None)
    if n_resamples:
        null = _null_scores(
            definition, schema,
            n_real=len(real_p), n_synth=len(synth_p),
            max_mass=float(max_mass), low_power_expected=float(low_power_expected),
            n_resamples=int(n_resamples), random_state=int(random_state),
            quantile=float(baseline_quantile),
        )
        cal_rows = []
        for row in null.itertuples():
            observed = scores.get(row.metric, np.nan)
            elevated = (
                bool(np.isfinite(observed) and np.isfinite(row.null_upper) and observed > row.null_upper)
                if row.status == "valid" else None
            )
            cal_rows.append(dict(
                metric=row.metric,
                observed=observed,
                null_median=row.null_median,
                null_upper=row.null_upper,
                signed_excess=(
                    float(observed - row.null_median)
                    if np.isfinite(observed) and np.isfinite(row.null_median) else np.nan
                ),
                elevated=elevated,
                n_valid_resamples=row.n_valid_resamples,
                quantile=float(baseline_quantile),
                status=row.status,
                inference="descriptive matched-size null only",
            ))
        details["rare_calibration"] = pd.DataFrame(cal_rows)
    return MetricReport(scores=scores, details=details)
