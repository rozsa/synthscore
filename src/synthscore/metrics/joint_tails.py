"""Opt-in finite-threshold joint-tail dependence for numeric pairs.

Neither SDMetrics nor TabGenEval expose a dedicated tail-dependence estimand.
This module reports empirical co-exceedance

    lambda_U(q) = P(Y > t_Y | X > t_X)

(and the lower-tail analog), not asymptotic extremal dependence.

``mode="reference"`` fits thresholds on an independent reference (or real when
omitted) so absolute risk fidelity is comparable across generators.
``mode="rank"`` uses each evaluation side's own empirical quantiles to isolate
dependence after margins. Scores are **per mode** (only requested modes are
emitted); do not treat a pooled reference+rank aggregate as one estimand.
Within a mode, max/mean screen over eligible q/side/direction cells — localize
with detail rows.

Exceedances use **strict** inequalities (``>`` / ``<``). Constant or heavily
tied columns often yield ``insufficient`` conditioning — coverage, not automatic
failure (same lesson as rare events). Off by default in ``diagnose``.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .._stats import nanmean
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate", "paired_inference"]

_DETAIL_COLUMNS = [
    "a", "b", "conditioning", "target", "direction", "quantile", "side",
    "threshold_mode",
    "status_real", "status_synth",
    "n_cond_real", "n_cond_synth", "n_joint_real", "n_joint_synth",
    "lambda_real", "lambda_synth", "signed_gap", "abs_gap",
    "joint_p_real", "joint_p_synth",
    "marginal_y_p_real", "marginal_y_p_synth",
    "threshold_x_real", "threshold_y_real", "threshold_x_synth", "threshold_y_synth",
    "min_cond",
]

SCORES: dict[str, ScoreSpec] = {
    s.name: s
    for s in [
        ScoreSpec(
            "joint_tail.ref_max_abs_lambda_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "max |synth-real| co-exceedance under reference thresholds "
            "(screen over eligible q/side/direction cells)",
        ),
        ScoreSpec(
            "joint_tail.ref_mean_abs_lambda_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean |synth-real| co-exceedance under reference thresholds "
            "(screen over eligible q/side/direction cells)",
        ),
        ScoreSpec(
            "joint_tail.rank_max_abs_lambda_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "max |synth-real| co-exceedance under side-specific rank thresholds "
            "(screen over eligible q/side/direction cells)",
        ),
        ScoreSpec(
            "joint_tail.rank_mean_abs_lambda_gap",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean |synth-real| co-exceedance under side-specific rank thresholds "
            "(screen over eligible q/side/direction cells)",
        ),
    ]
}


def _empirical_quantile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return np.nan
    return float(np.quantile(values, q, method="linear"))


def _side_mask(values: np.ndarray, threshold: float, *, side: str) -> np.ndarray:
    if side == "upper":
        return values > threshold
    if side == "lower":
        return values < threshold
    raise ValueError(f"unknown side {side!r}")


def _tail_events(
    x: np.ndarray, y: np.ndarray, threshold_x: float, threshold_y: float, *, side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = _side_mask(y, threshold_y, side=side)
    conditioning = _side_mask(x, threshold_x, side=side)
    return conditioning, target, conditioning & target


def _lambda_row(
    x: np.ndarray,
    y: np.ndarray,
    t_x: float,
    t_y: float,
    *,
    side: str,
    min_cond: int,
) -> dict[str, float | int | str]:
    if not np.isfinite(t_x) or not np.isfinite(t_y):
        return dict(
            status="undefined", n_total=len(x), n_cond=0, n_joint=0,
            lambda_hat=np.nan, joint_p=np.nan, marginal_y_p=np.nan,
            threshold_x=t_x, threshold_y=t_y,
        )
    cond, target, joint = _tail_events(x, y, t_x, t_y, side=side)
    n_cond = int(cond.sum())
    n_joint = int(joint.sum())
    n_total = len(x)
    marginal_y = float(target.mean()) if n_total else np.nan
    if n_cond < min_cond:
        return dict(
            status="insufficient", n_total=n_total, n_cond=n_cond, n_joint=n_joint,
            lambda_hat=np.nan, joint_p=n_joint / n_total if n_total else np.nan,
            marginal_y_p=marginal_y, threshold_x=t_x, threshold_y=t_y,
        )
    return dict(
        status="valid", n_total=n_total, n_cond=n_cond, n_joint=n_joint,
        lambda_hat=n_joint / n_cond,
        joint_p=n_joint / n_total if n_total else np.nan,
        marginal_y_p=marginal_y, threshold_x=t_x, threshold_y=t_y,
    )


def _pair_finite(real: pd.DataFrame, synth: pd.DataFrame, a: str, b: str):
    r = real[[a, b]].to_numpy(dtype=float)
    s = synth[[a, b]].to_numpy(dtype=float)
    r = r[np.isfinite(r).all(axis=1)]
    s = s[np.isfinite(s).all(axis=1)]
    return r, s


def _mode_scores(rows: list[dict], mode: str) -> tuple[float, float]:
    gaps = np.array(
        [
            row["abs_gap"] for row in rows
            if row["threshold_mode"] == mode and np.isfinite(row["abs_gap"])
        ],
        dtype=float,
    )
    if not gaps.size:
        return np.nan, np.nan
    return float(np.max(gaps)), float(nanmean(gaps))


def _coverage(rows: list[dict]) -> pd.DataFrame:
    columns = [
        "metric", "a", "b", "quantile", "side", "threshold_mode", "direction",
        "applicable", "status", "value", "n_valid_real", "n_valid_synth",
    ]
    out = []
    for row in rows:
        sr, ss = row["status_real"], row["status_synth"]
        if sr == "valid" and ss == "valid":
            status, applicable, value = "valid", True, float(row["abs_gap"])
        elif sr == "valid" and ss == "insufficient":
            status, applicable, value = "insufficient_synthetic", True, np.nan
        elif sr == "insufficient":
            status, applicable, value = "inapplicable_real", False, np.nan
        else:
            status, applicable, value = "undefined", False, np.nan
        out.append(dict(
            metric="joint_tail.abs_gap",
            a=row["a"], b=row["b"], quantile=row["quantile"], side=row["side"],
            threshold_mode=row["threshold_mode"], direction=row["direction"],
            applicable=applicable, status=status, value=value,
            n_valid_real=int(row["n_cond_real"]),
            n_valid_synth=int(row["n_cond_synth"]),
        ))
    return pd.DataFrame(out, columns=columns)


def _context(rows: list[dict], modes: Sequence[str]) -> pd.DataFrame:
    """Eligibility counts (not ranking scores)."""
    out = []
    for mode in ("reference", "rank"):
        if mode not in modes:
            continue
        mode_rows = [row for row in rows if row["threshold_mode"] == mode]
        eligible = sum(1 for row in mode_rows if np.isfinite(row["abs_gap"]))
        out.append(dict(
            threshold_mode=mode,
            n_rows=len(mode_rows),
            n_eligible=eligible,
            n_insufficient_real=sum(1 for row in mode_rows if row["status_real"] == "insufficient"),
            n_insufficient_synth=sum(1 for row in mode_rows if row["status_synth"] == "insufficient"),
            n_undefined=sum(
                1 for row in mode_rows
                if row["status_real"] == "undefined" or row["status_synth"] == "undefined"
            ),
        ))
    return pd.DataFrame(out, columns=[
        "threshold_mode", "n_rows", "n_eligible", "n_insufficient_real",
        "n_insufficient_synth", "n_undefined",
    ])


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    columns: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.9, 0.95, 0.99),
    sides: Sequence[str] = ("upper", "lower"),
    modes: Sequence[str] = ("reference", "rank"),
    min_cond: int = 10,
    coverage: bool = False,
) -> MetricReport:
    """Finite-q co-exceedance gaps for numeric pairs.

    Per-mode max/mean scores screen over eligible quantile x side x direction
    cells; use ``joint_tail_pairs`` to localize. Only scores for requested
    ``modes`` are returned (registry still lists all four).

    Parameters
    ----------
    reference:
        Independent table for ``threshold_mode="reference"`` thresholds.
        Defaults to ``real`` (document leakage if that is also the evaluation
        real).
    columns:
        Numeric columns to form unordered pairs. Defaults to all schema
        numerical columns.
    quantiles:
        Unique levels in ``(0.5, 1)``. Upper uses ``q``; lower uses ``1-q``.
    sides:
        ``upper`` and/or ``lower`` (unique, nonempty).
    modes:
        ``reference`` and/or ``rank`` threshold modes (unique, nonempty).
    min_cond:
        Minimum conditioning count on a side for ``valid`` lambda.
    """
    if isinstance(min_cond, bool) or not isinstance(min_cond, Integral) or min_cond < 1:
        raise ValueError("min_cond must be a positive integer")
    if not quantiles:
        raise ValueError("quantiles must be nonempty")
    if len(set(float(q) for q in quantiles)) != len(quantiles):
        raise ValueError("quantiles must be unique")
    for q in quantiles:
        if not isinstance(q, Real) or isinstance(q, bool) or not 0.5 < float(q) < 1:
            raise ValueError("each quantile must be in (.5, 1)")
    if not sides:
        raise ValueError("sides must be nonempty")
    if len(set(sides)) != len(sides):
        raise ValueError("sides must be unique")
    for side in sides:
        if side not in {"upper", "lower"}:
            raise ValueError("sides must be upper and/or lower")
    if not modes:
        raise ValueError("modes must be nonempty")
    if len(set(modes)) != len(modes):
        raise ValueError("modes must be unique")
    for mode in modes:
        if mode not in {"reference", "rank"}:
            raise ValueError("modes must be reference and/or rank")
    if not isinstance(coverage, (bool, np.bool_)):
        raise ValueError("coverage must be a boolean")

    real_p, synth_p = (schema.prepare(t, name=n) for t, n in ((real, "real"), (synth, "synth")))
    ref_p = schema.prepare(real if reference is None else reference, name="reference")
    nums = list(schema.numerical)
    pool = nums if columns is None else list(columns)
    if not set(pool) <= set(nums):
        raise ValueError("columns contains unknown numerical columns")
    if len(set(pool)) != len(pool):
        raise ValueError("columns must be unique")
    pairs = [tuple(sorted(p)) for p in combinations(pool, 2)]

    detail_rows: list[dict] = []
    for a, b in pairs:
        r_ab, s_ab = _pair_finite(real_p, synth_p, a, b)
        ref_ab = ref_p[[a, b]].to_numpy(dtype=float)
        ref_ab = ref_ab[np.isfinite(ref_ab).all(axis=1)]
        for q in quantiles:
            q = float(q)
            for side in sides:
                q_use = q if side == "upper" else 1.0 - q
                for mode in modes:
                    for direction, (x_name, y_name), (ix, iy) in (
                        ("y_given_x", (a, b), (0, 1)),
                        ("x_given_y", (b, a), (1, 0)),
                    ):
                        if mode == "reference":
                            if ref_ab.size == 0:
                                t_x = t_y = np.nan
                            else:
                                t_x = _empirical_quantile(ref_ab[:, ix], q_use)
                                t_y = _empirical_quantile(ref_ab[:, iy], q_use)
                            real_stats = _lambda_row(
                                r_ab[:, ix], r_ab[:, iy], t_x, t_y, side=side, min_cond=min_cond,
                            )
                            synth_stats = _lambda_row(
                                s_ab[:, ix], s_ab[:, iy], t_x, t_y, side=side, min_cond=min_cond,
                            )
                        else:
                            t_x_r = _empirical_quantile(r_ab[:, ix], q_use)
                            t_y_r = _empirical_quantile(r_ab[:, iy], q_use)
                            t_x_s = _empirical_quantile(s_ab[:, ix], q_use)
                            t_y_s = _empirical_quantile(s_ab[:, iy], q_use)
                            real_stats = _lambda_row(
                                r_ab[:, ix], r_ab[:, iy], t_x_r, t_y_r, side=side, min_cond=min_cond,
                            )
                            synth_stats = _lambda_row(
                                s_ab[:, ix], s_ab[:, iy], t_x_s, t_y_s, side=side, min_cond=min_cond,
                            )
                        lam_r = real_stats["lambda_hat"]
                        lam_s = synth_stats["lambda_hat"]
                        signed = (
                            float(lam_s - lam_r)
                            if np.isfinite(lam_r) and np.isfinite(lam_s)
                            else np.nan
                        )
                        detail_rows.append(dict(
                            a=a, b=b, conditioning=x_name, target=y_name,
                            direction=direction, quantile=q, side=side, threshold_mode=mode,
                            status_real=real_stats["status"], status_synth=synth_stats["status"],
                            n_cond_real=real_stats["n_cond"], n_cond_synth=synth_stats["n_cond"],
                            n_joint_real=real_stats["n_joint"], n_joint_synth=synth_stats["n_joint"],
                            lambda_real=lam_r, lambda_synth=lam_s,
                            signed_gap=signed,
                            abs_gap=abs(signed) if np.isfinite(signed) else np.nan,
                            joint_p_real=real_stats["joint_p"], joint_p_synth=synth_stats["joint_p"],
                            marginal_y_p_real=real_stats["marginal_y_p"],
                            marginal_y_p_synth=synth_stats["marginal_y_p"],
                            threshold_x_real=real_stats["threshold_x"],
                            threshold_y_real=real_stats["threshold_y"],
                            threshold_x_synth=synth_stats["threshold_x"],
                            threshold_y_synth=synth_stats["threshold_y"],
                            min_cond=min_cond,
                        ))

    scores: dict[str, float] = {}
    if "reference" in modes:
        ref_max, ref_mean = _mode_scores(detail_rows, "reference")
        scores["joint_tail.ref_max_abs_lambda_gap"] = ref_max
        scores["joint_tail.ref_mean_abs_lambda_gap"] = ref_mean
    if "rank" in modes:
        rank_max, rank_mean = _mode_scores(detail_rows, "rank")
        scores["joint_tail.rank_max_abs_lambda_gap"] = rank_max
        scores["joint_tail.rank_mean_abs_lambda_gap"] = rank_mean
    details = {
        "joint_tail_pairs": pd.DataFrame(detail_rows, columns=_DETAIL_COLUMNS),
        "joint_tail_context": _context(detail_rows, modes),
    }
    if coverage:
        details["joint_tail_coverage"] = _coverage(detail_rows)
    return MetricReport(scores=scores, details=details)



def _conditional_influence(
    values: np.ndarray, threshold_x: float, threshold_y: float, side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute each arm's conditional rate and its row-level influence."""
    complete = np.isfinite(values).all(axis=-1)
    cond, _, joint = _tail_events(values[..., 0], values[..., 1], threshold_x, threshold_y, side=side)
    cond &= complete
    joint &= complete
    count = cond.sum(axis=1)
    safe_count = count.clip(min=1)
    rate = joint.sum(axis=1) / safe_count
    conditioning_share = safe_count / values.shape[1]
    influence = (joint - rate[:, None] * cond) / conditioning_share[:, None]
    return count, rate, influence


def paired_inference(
    real: pd.DataFrame,
    draws: Sequence[pd.DataFrame],
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    columns: Sequence[str] | None = None,
    quantiles: Sequence[float] = (0.9, 0.95, 0.99),
    sides: Sequence[str] = ("upper", "lower"),
    min_cond: int = 10,
    n_resamples: int = 4999,
    confidence: float = 0.95,
    random_state: int = 0,
) -> pd.DataFrame:
    """Estimate simultaneous uncertainty for paired fixed-reference tail gaps (experimental).

    Each frame in draws contains one reconstruction per real row, identified
    by a shared unique index. The estimand is the mean of the draw-specific
    conditional rates minus the real conditional rate. Results condition on
    fitted reference thresholds and the supplied runs. Rows must be independent
    sampling units. Include the entire prespecified family of reference-mode
    directions, sides and quantiles searched.

    The Gaussian multiplier bootstrap uses a common multiplier per matched row
    across all estimable slices. The maximum absolute studentized statistic
    gives approximate family-wise adjusted p-values and simultaneous intervals.
    Sparse conditioning and near-degenerate contrasts can make this approximation
    unreliable. Insufficient conditioning counts and zero standard errors are
    reported without inference. If the resample count cannot resolve the
    requested confidence, intervals cover the full range of possible gaps.
    Rank-mode thresholds are outside this procedure.
    """
    if reference is None:
        raise ValueError("paired inference requires an independent reference table")
    if not len(real) or not draws:
        raise ValueError("real and draws must be nonempty")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 20:
        raise ValueError("n_resamples must be an integer of at least 20")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if not real.index.is_unique or any(
        not frame.index.is_unique
        or len(frame) != len(real)
        or not real.index.isin(frame.index).all()
        for frame in draws
    ):
        raise ValueError("real and every draw must share the same unique row labels")

    slices = evaluate(
        real, real, schema, reference=reference, columns=columns, quantiles=quantiles,
        sides=sides, modes=("reference",), min_cond=min_cond,
    ).details["joint_tail_pairs"]
    prepared = [schema.prepare(real, name="real")]
    prepared.extend(schema.prepare(frame.reindex(real.index), name="draw") for frame in draws)
    values = np.stack([frame[list(schema.numerical)].to_numpy(dtype=float) for frame in prepared])
    position = {name: index for index, name in enumerate(schema.numerical)}

    output = slices[["conditioning", "target", "side", "quantile"]].copy()
    output["status"] = "undefined"
    for column in (
        "n_cond_real", "min_n_cond_draw", "rate_real", "rate_draw", "signed_gap",
        "standard_error", "p_value_adjusted", "ci_lower", "ci_upper",
    ):
        output[column] = np.nan
    standardized = []
    eligible = []
    for row in slices.itertuples():
        tx, ty = row.threshold_x_real, row.threshold_y_real
        if not np.isfinite([tx, ty]).all():
            continue
        indices = [position[row.conditioning], position[row.target]]
        counts, rates, influence = _conditional_influence(values[..., indices], tx, ty, row.side)
        output.loc[row.Index, ["n_cond_real", "min_n_cond_draw"]] = [counts[0], min(counts[1:])]
        if min(counts) < min_cond:
            output.loc[row.Index, "status"] = "insufficient"
            continue
        reconstructed = rates[1:].mean()
        gap = (rates[1:] - rates[0]).mean()
        contrast = (influence[1:] - influence[0]).mean(axis=0)
        centered = contrast - contrast.mean()
        norm = np.linalg.norm(centered)
        error = norm / len(real)
        output.loc[row.Index, ["rate_real", "rate_draw", "signed_gap", "standard_error"]] = [
            rates[0], reconstructed, gap, error,
        ]
        if norm <= np.finfo(float).eps:
            output.loc[row.Index, "status"] = "zero_variance"
            continue
        output.loc[row.Index, "status"] = "valid"
        standardized.append(centered / norm)
        eligible.append(row.Index)

    if eligible:
        influence_matrix = np.stack(standardized, axis=1)
        rng = np.random.default_rng(random_state)
        maxima = np.empty(n_resamples)
        for start in range(0, n_resamples, 256):
            stop = min(start + 256, n_resamples)
            multipliers = rng.standard_normal((stop - start, len(real)))
            maxima[start:stop] = np.abs(multipliers @ influence_matrix).max(axis=1)
        maxima.sort()
        # Invert the same finite-resample test used for the adjusted p-values.
        attainable_p = np.arange(1, n_resamples + 2) / (n_resamples + 1)
        n_rejectable = np.searchsorted(attainable_p, 1 - confidence, side="right")
        critical = maxima[-n_rejectable] if n_rejectable else np.inf
        gap = output.loc[eligible, "signed_gap"]
        error = output.loc[eligible, "standard_error"]
        exceedances = n_resamples - np.searchsorted(maxima, gap.abs() / error)
        output.loc[eligible, "p_value_adjusted"] = (1 + exceedances) / (1 + n_resamples)
        output.loc[eligible, "ci_lower"] = (gap - critical * error).clip(lower=-1)
        output.loc[eligible, "ci_upper"] = (gap + critical * error).clip(upper=1)
    return output
