"""Per-column (marginal) fidelity: location, dispersion, shape, support.

Each column is compared on its own, then the per-column values are averaged
within each modality. A statistic that is undefined *for the real column* (e.g.
W1/sd when it is constant) is skipped for every generator alike.

A collapsed (constant) column has dispersion gaps of 1. If fewer than two
synthetic values are available, a plausible observation shortfall leaves the
scores undefined. An unlikely shortfall gives bounded gaps their worst value
(1) and unbounded gaps (Wasserstein, mean shift) ``inf`` where the real data
supports those metrics.

Numerical statistics use finite values only. KS compares the observed values
whenever both columns have at least one and is undefined otherwise.
Categorical TVD likewise compares observed values and is undefined if either
side has none. Missingness is scored separately by ``marginal.missing_rate_gap``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from .._stats import (
    entropy,
    ks_distance,
    nanmean,
    plausible_observation_shortfall,
    symmetric_ratio_gap,
    total_variation,
)
from ..schema import MISSING, TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

#: Quantiles defining the "tail range" (q_lo, q_hi). For n < ~100 these are
#: close to the sample extremes, so the tail gap is noisy on small tables.
TAIL_QUANTILES = (0.01, 0.99)

SCORES: dict[str, ScoreSpec] = {
    s.name: s
    for s in [
        ScoreSpec("marginal.num_wasserstein", 0.0, "lower", (0.0, np.inf),
                  "mean over numerical columns of W1(real, synth) / sd(real)"),
        ScoreSpec("marginal.num_ks", 0.0, "lower", (0.0, 1.0),
                  "mean two-sample Kolmogorov-Smirnov statistic sup|F_real - F_synth|"),
        ScoreSpec("marginal.num_mean_shift", 0.0, "lower", (0.0, np.inf),
                  "mean |mean(synth) - mean(real)| / sd(real)"),
        ScoreSpec("marginal.num_std_gap", 0.0, "lower", (0.0, 1.0),
                  "mean 1 - min(sd_r, sd_s)/max(sd_r, sd_s)"),
        ScoreSpec("marginal.num_iqr_gap", 0.0, "lower", (0.0, 1.0),
                  "mean 1 - min/max of interquartile ranges"),
        ScoreSpec("marginal.num_tail_gap", 0.0, "lower", (0.0, 1.0),
                  "mean 1 - min/max of q01-q99 ranges"),
        ScoreSpec("marginal.cat_tvd", 0.0, "lower", (0.0, 1.0),
                  "mean total variation distance between observed category frequencies"),
        ScoreSpec("marginal.cat_entropy_gap", 0.0, "lower", (0.0, 1.0),
                  "mean 1 - min/max of Shannon entropies"),
        ScoreSpec("marginal.cat_coverage", 1.0, "higher", (0.0, 1.0),
                  "mean fraction of real categories that appear in synth"),
        ScoreSpec("marginal.cat_novel_mass", 0.0, "lower", (0.0, 1.0),
                  "mean synthetic probability mass on categories absent from real"),
        ScoreSpec("marginal.missing_rate_gap", 0.0, "lower", (0.0, 1.0),
                  "mean |missing rate(synth) - missing rate(real)| over all columns"),
    ]
}


def _sd(x: np.ndarray) -> float:
    return float(x.std(ddof=1)) if x.size >= 2 else float("nan")


def _numerical_row(col: str, r: np.ndarray, s: np.ndarray) -> dict[str, float | str | bool]:
    real_rows, synth_rows = r.size, s.size
    r, s = r[np.isfinite(r)], s[np.isfinite(s)]
    row: dict[str, float | str | bool] = dict(
        column=col, n_valid_real=r.size, n_valid_synth=s.size, synth_shortfall_skipped=False,
    )
    row["ks"] = ks_distance(r, s)
    if r.size < 2:
        return row
    if s.size < 2:
        if plausible_observation_shortfall(r.size, real_rows, s.size, synth_rows):
            row["synth_shortfall_skipped"] = True
            return row
        # Gaps that the real column leaves meaningful take their worst value.
        sd_r = _sd(r)
        unbounded = np.inf if sd_r > 0 else np.nan
        q = np.quantile(r, [0.25, 0.75, *TAIL_QUANTILES])
        row.update(
            wasserstein=unbounded, mean_shift=unbounded,
            std_gap=1.0 if sd_r > 0 else np.nan,
            iqr_gap=1.0 if q[1] > q[0] else np.nan,
            tail_gap=1.0 if q[3] > q[2] else np.nan,
        )
        return row
    sd_r, sd_s = _sd(r), _sd(s)
    q_r = np.quantile(r, [0.25, 0.75, *TAIL_QUANTILES])
    q_s = np.quantile(s, [0.25, 0.75, *TAIL_QUANTILES])
    scale_ok = sd_r > 0
    row.update(
        wasserstein=wasserstein_distance(r, s) / sd_r if scale_ok else np.nan,
        mean_shift=abs(s.mean() - r.mean()) / sd_r if scale_ok else np.nan,
        std_gap=symmetric_ratio_gap(sd_r, sd_s),
        iqr_gap=symmetric_ratio_gap(q_r[1] - q_r[0], q_s[1] - q_s[0]),
        tail_gap=symmetric_ratio_gap(q_r[3] - q_r[2], q_s[3] - q_s[2]),
        # Signed diagnostics: > 0 means synth is over-dispersed (may be ±inf).
        log_std_ratio=np.log(sd_s / sd_r) if sd_r > 0 and sd_s > 0 else np.nan,
        mean_real=float(r.mean()), mean_synth=float(s.mean()),
        sd_real=sd_r, sd_synth=sd_s,
    )
    return row


def _categorical_row(col: str, r: np.ndarray, s: np.ndarray) -> dict[str, float | str]:
    fr = pd.Series(r).value_counts(normalize=True)
    fs = pd.Series(s).value_counts(normalize=True)
    support = fr.index.union(fs.index)
    p = fr.reindex(support, fill_value=0.0).to_numpy()
    q = fs.reindex(support, fill_value=0.0).to_numpy()
    h_r, h_s = entropy(p), entropy(q)
    observed = support != MISSING
    observed_r, observed_s = p[observed], q[observed]
    mass_r, mass_s = observed_r.sum(), observed_s.sum()
    tvd = total_variation(observed_r / mass_r, observed_s / mass_s) if mass_r and mass_s else np.nan
    return {
        "column": col,
        "tvd": tvd,
        "entropy_gap": symmetric_ratio_gap(h_r, h_s),
        "coverage": float(fr.index.isin(fs.index).mean()) if len(fr) else np.nan,
        "novel_mass": float(fs[~fs.index.isin(fr.index)].sum()),
        "n_categories_real": len(fr),
        "n_categories_synth": len(fs),
        "entropy_real": h_r,
        "entropy_synth": h_s,
    }


def evaluate(
    real: pd.DataFrame, synth: pd.DataFrame, schema: TableSchema, *, coverage: bool = False,
) -> MetricReport:
    """Marginal fidelity of ``synth`` relative to ``real``.

    Returns a :class:`MetricReport` whose ``scores`` are described in
    :data:`SCORES` and whose ``details`` hold the per-column tables
    ``"numerical"``, ``"categorical"``, and ``"missingness"``. With ``coverage=True``, the
    ``"marginal_coverage"`` table records real-applicable metrics, synthetic
    availability and observed values separately from legacy penalties.
    """
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")

    num = pd.DataFrame(
        [_numerical_row(c, real[c].to_numpy(), synth[c].to_numpy()) for c in schema.numerical]
    )
    cat = pd.DataFrame(
        [_categorical_row(c, real[c].to_numpy(), synth[c].to_numpy()) for c in schema.categorical]
    )

    def col_mean(frame: pd.DataFrame, key: str) -> float:
        return nanmean(frame[key]) if key in frame else float("nan")

    missing_real = pd.concat(
        [real[list(schema.numerical)].isna(), real[list(schema.categorical)].eq(MISSING)], axis=1,
    )
    missing_synth = pd.concat(
        [synth[list(schema.numerical)].isna(), synth[list(schema.categorical)].eq(MISSING)], axis=1,
    )
    missingness = pd.DataFrame({
        "column": schema.columns,
        "real_rate": missing_real.mean().to_numpy(),
        "synth_rate": missing_synth.mean().to_numpy(),
        "n_real": len(real),
        "n_synth": len(synth),
    })
    miss = (missingness["synth_rate"] - missingness["real_rate"]).abs()

    scores = {
        "marginal.num_wasserstein": col_mean(num, "wasserstein"),
        "marginal.num_ks": col_mean(num, "ks"),
        "marginal.num_mean_shift": col_mean(num, "mean_shift"),
        "marginal.num_std_gap": col_mean(num, "std_gap"),
        "marginal.num_iqr_gap": col_mean(num, "iqr_gap"),
        "marginal.num_tail_gap": col_mean(num, "tail_gap"),
        "marginal.cat_tvd": col_mean(cat, "tvd"),
        "marginal.cat_entropy_gap": col_mean(cat, "entropy_gap"),
        "marginal.cat_coverage": col_mean(cat, "coverage"),
        "marginal.cat_novel_mass": col_mean(cat, "novel_mass"),
        "marginal.missing_rate_gap": nanmean(miss),
    }
    details = {"numerical": num, "categorical": cat, "missingness": missingness}
    if coverage:
        details["marginal_coverage"] = _coverage(real, synth, schema, num, cat, miss)
    return MetricReport(scores=scores, details=details)


def _coverage(real, synth, schema, num, cat, missing_gaps):
    rows = []
    numerical = {
        "wasserstein": 1, "ks": 1, "mean_shift": 1, "std_gap": 2, "iqr_gap": 2, "tail_gap": 2,
    }
    for row in num.to_dict("records"):
        column = row["column"]
        nr, ns = row["n_valid_real"], row["n_valid_synth"]
        observed_real = real[column].dropna().to_numpy()
        scale = _sd(observed_real)
        scale_ok = np.isfinite(scale) and scale > 0
        normalized = {"wasserstein", "mean_shift"}
        if ns == 1 and scale_ok:
            observed_synth = synth[column].dropna().iloc[0]
            row["wasserstein"] = np.abs(observed_real - observed_synth).mean() / scale
            row["mean_shift"] = abs(observed_real.mean() - observed_synth) / scale
        for key, minimum in numerical.items():
            applicable = nr >= minimum and (scale_ok or key not in normalized)
            rows.append(_coverage_row(
                f"marginal.num_{key}", column, applicable, ns >= minimum, row.get(key, np.nan), nr, ns,
            ))
    for row in cat.to_dict("records"):
        column = row["column"]
        for key in ("tvd", "entropy_gap", "coverage", "novel_mass"):
            # TVD conditions on observed labels. Other category metrics include the missing level.
            nr = int(real[column].ne(MISSING).sum()) if key == "tvd" else len(real)
            ns = int(synth[column].ne(MISSING).sum()) if key == "tvd" else len(synth)
            rows.append(_coverage_row(f"marginal.cat_{key}", column, nr > 0, ns > 0, row[key], nr, ns))
    for column, gap in zip(schema.columns, missing_gaps, strict=True):
        rows.append(_coverage_row(
            "marginal.missing_rate_gap", column, len(real) > 0, len(synth) > 0, gap, len(real), len(synth),
        ))
    return pd.DataFrame(rows)


def _coverage_row(metric, column, applicable, enough_synth, value, nr, ns):
    if not applicable:
        status = "inapplicable_real"
    elif not enough_synth:
        status = "insufficient_synthetic"
    elif not np.isfinite(value):
        status = "undefined"
    else:
        status = "valid"
    return dict(
        metric=metric, column=column, applicable=applicable, status=status,
        value=value if status == "valid" else np.nan, n_valid_real=nr, n_valid_synth=ns,
    )
