"""Exact empirical CDF and regional Wasserstein diagnostics; no new scores."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

from ._base import MetricReport

DEFAULT_REGIONS = (0.0, 0.05, 0.25, 0.75, 0.95, 1.0)
DEFAULT_QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def evaluate(real, synth, schema, *, columns=None, regions=DEFAULT_REGIONS, quantiles=DEFAULT_QUANTILES):
    """Observed-value profiles. Rank-region integral uses empirical step inverses.

    Quantile curves use linear interpolation for display only. Regional W1 and
    CDF integrals do not use these interpolated values. Missingness is separate.
    """
    bounds = np.asarray(regions, dtype=float)
    levels = np.asarray(quantiles, dtype=float)
    if (
        bounds.ndim != 1
        or len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != 1
        or not np.all(np.diff(bounds) > 0)
    ):
        raise ValueError("regions must strictly increase from 0 to 1")
    if (
        levels.ndim != 1
        or not levels.size
        or not np.all((levels > 0) & (levels < 1))
        or len(np.unique(levels)) != len(levels)
    ):
        raise ValueError("quantiles must be distinct probabilities in (0,1)")
    columns = schema.numerical if columns is None else tuple(columns)
    if len(set(columns)) != len(columns) or not set(columns) <= set(schema.numerical):
        raise ValueError("columns must be distinct numerical schema columns")
    r, s = schema.prepare(real, name="real"), schema.prepare(synth, name="synth")
    summary, cdf, qs, regional = [], [], [], []
    for c in columns:
        x, y = np.sort(r[c].dropna().to_numpy()), np.sort(s[c].dropna().to_numpy())
        n, m = len(x), len(y)
        sd = float(x.std(ddof=1)) if n > 1 else np.nan
        meta = dict(
            column=c,
            n_valid_real=n,
            n_valid_synth=m,
            status="valid" if n and m else "insufficient_data",
            scale_status="valid" if np.isfinite(sd) and sd > 0 else "undefined_scale",
            sd_real=sd,
        )
        if not n or not m:
            summary.append(
                dict(
                    **meta,
                    ks=np.nan,
                    raw_w1=np.nan,
                    normalized_w1=np.nan,
                    max_ks_at=np.nan,
                    max_ks_signed=np.nan,
                )
            )
            for a, b in pairwise(bounds):
                regional.append(
                    dict(
                        **meta,
                        lower=a,
                        upper=b,
                        contribution=np.nan,
                        normalized_contribution=np.nan,
                        share=np.nan,
                        signed_integral=np.nan,
                    )
                )
            continue
        t = np.union1d(x, y)
        fx, fy = np.searchsorted(x, t, side="right") / n, np.searchsorted(y, t, side="right") / m
        gap = fy - fx
        idx = int(np.argmax(np.abs(gap)))
        w = float(np.dot(np.abs(gap[:-1]), np.diff(t)))
        norm = np.isfinite(sd) and sd > 0
        summary.append(
            dict(
                **meta,
                ks=float(abs(gap[idx])),
                raw_w1=w,
                normalized_w1=w / sd if norm else np.nan,
                max_ks_at=float(t[idx]),
                max_ks_signed=float(gap[idx]),
            )
        )
        for v, a, b, g in zip(t, fx, fy, gap, strict=True):
            cdf.append(dict(**meta, value=v, real_cdf=a, synth_cdf=b, signed_gap=g))
        for u, a, b in zip(levels, np.quantile(x, levels), np.quantile(y, levels), strict=True):
            qs.append(dict(**meta, quantile=u, real=a, synth=b, signed_gap=b - a))
        # Breakpoints include every change of either empirical inverse and region.
        u = np.unique(np.concatenate([bounds, np.arange(n + 1) / n, np.arange(m + 1) / m]))
        left = u[:-1]
        ix = np.searchsorted(np.arange(n + 1) / n, left, side="right") - 1
        iy = np.searchsorted(np.arange(m + 1) / m, left, side="right") - 1
        dx = y[iy] - x[ix]
        ids = np.searchsorted(bounds, left, side="right") - 1
        area = np.bincount(ids, weights=np.abs(dx) * np.diff(u), minlength=len(bounds) - 1)
        signed = np.bincount(ids, weights=dx * np.diff(u), minlength=len(bounds) - 1)
        for i, (a, b) in enumerate(pairwise(bounds)):
            v = float(area[i])
            regional.append(
                dict(
                    **meta,
                    lower=a,
                    upper=b,
                    contribution=v,
                    normalized_contribution=v / sd if norm else np.nan,
                    share=v / w if w > 0 else np.nan,
                    signed_integral=float(signed[i]),
                )
            )
    return MetricReport(
        scores={},
        details={
            "numeric_profile_summary": pd.DataFrame(summary),
            "cdf_profile": pd.DataFrame(cdf),
            "quantile_profile": pd.DataFrame(qs),
            "wasserstein_regions": pd.DataFrame(regional),
        },
    )
