"""Descriptive fixed-reference calibration of pairwise TVD.

The empirical reference bootstrap is not an exact hypothesis test. It cannot
recover support absent from the reference. Assumes independent row sampling.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd

from ..schema import TableSchema
from . import _partition, joint
from ._base import MetricReport

__all__ = ["evaluate"]


def _record(observed, null, quantile):
    if not np.isfinite(observed):
        return dict(
            raw_tvd=np.nan,
            null_mean=np.nan,
            null_median=np.nan,
            null_lower=np.nan,
            null_upper=np.nan,
            signed_excess=np.nan,
            descriptive_tail_fraction=np.nan,
            elevated=None,
            n_valid_resamples=0,
            status="not_applicable",
        )
    median = float(np.median(null))
    upper = float(np.quantile(null, quantile))
    return dict(
        raw_tvd=float(observed),
        null_mean=float(null.mean()),
        null_median=median,
        null_lower=float(np.quantile(null, 1 - quantile)),
        null_upper=upper,
        signed_excess=float(observed - median),
        descriptive_tail_fraction=float(np.mean(null >= observed)),
        elevated=bool(observed > upper),
        n_valid_resamples=len(null),
        status="valid",
    )


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    bins: int = joint.DEFAULT_BINS,
    n_resamples: int = 199,
    random_state: int = 0,
    quantile: float = 0.95,
    strong_thresholds: Mapping[str, float] | None = None,
    partition: str = "reference_quantile_v1",
    min_mass: float = 0.05,
) -> MetricReport:
    """Fixed-bin raw TVD plus matched-size real-bootstrap null summaries.

    Strong pairs and numeric bins are selected on reference, not evaluation
    rows. Supply independent reference rows for interpretation. The raw values
    here are not the legacy real-fitted TVD. Null draws share row indices across
    all pairs, so aggregate null quantiles account for dependence. Negative
    signed excess is retained; it is not a population TVD estimator. No p-values
    are reported. Reference support limitations apply even for large B.
    """
    for name, value, minimum in (
        ("bins", bins, 2),
        ("n_resamples", n_resamples, 20),
        ("random_state", random_state, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not 0.5 < quantile < 1:
        raise ValueError("quantile must be in (.5, 1)")
    ref, r, s = (
        schema.prepare(t, name=name)
        for t, name in ((reference, "reference"), (real, "real"), (synth, "synth"))
    )
    fitted = _partition.fit(ref, schema, bins=bins, mode=partition, min_mass=min_mass)
    (cr, ca, cb), labels = fitted.encode((ref, r, s), schema)
    sizes = {c: len(v) for c, v in labels.items()}
    # Separate random streams allow independent, repeatable samples; reuse the
    # same row indices for every pair and across models with the same settings.
    seeds = np.random.SeedSequence(random_state).spawn(2)
    # Chunk over replicates to cap memory. Store only pair-by-replicate TVDs.
    pair_list = list(combinations(schema.columns, 2))
    selection = joint.evaluate(ref, ref, schema, bins=bins, strong_thresholds=strong_thresholds).details[
        "pairs"
    ]
    strong = {(row.a, row.b): bool(row.strong) for row in selection.itertuples()}
    n, m, k = len(r), len(s), len(ref)
    records, encoded_pairs = [], []
    for a, b in pair_list:
        # Compress observed joint cells; avoid allocating the Cartesian product.
        if sizes[a] * sizes[b] > np.iinfo(np.int64).max:
            raise ValueError("joint cell codes exceed int64 capacity")
        ref_cells = cr[a] * sizes[b] + cr[b]
        r_cells = ca[a] * sizes[b] + ca[b]
        s_cells = cb[a] * sizes[b] + cb[b]
        _, compressed = np.unique(ref_cells, return_inverse=True)
        counts = np.bincount(compressed)
        encoded_pairs.append((compressed, len(counts)))
        # Good-Turing singleton mass is a rough support-coverage diagnostic,
        # not a guarantee that the reference distribution is adequately estimated.
        singleton_mass = float(np.count_nonzero(counts == 1) / k)
        observed = joint._joint_tvd(ca[a], ca[b], cb[a], cb[b], sizes[b])
        novel_r = float(np.mean(~np.isin(r_cells, ref_cells)))
        novel_s = float(np.mean(~np.isin(s_cells, ref_cells)))
        kind = "num_num" if b in schema.numerical else "num_cat" if a in schema.numerical else "cat_cat"
        records.append(
            dict(
                a=a,
                b=b,
                kind=kind,
                strong=strong[(a, b)],
                raw_tvd=observed,
                reference_has_unseen_cells=bool(novel_r or novel_s),
                reference_singleton_mass=singleton_mass,
                sparse_reference_warning=bool(max(singleton_mass, novel_r, novel_s) > 0.05),
                n_reference_cells=len(np.unique(ref_cells)),
                n_real_cells=len(np.unique(r_cells)),
                n_synth_cells=len(np.unique(s_cells)),
                real_unseen_cell_share=novel_r,
                synth_unseen_cell_share=novel_s,
            )
        )
    null = np.empty((len(pair_list), n_resamples))
    rng_r, rng_s = (np.random.default_rng(seed) for seed in seeds)
    chunk = max(1, min(n_resamples, 2_000_000 // max(n + m, 1)))
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        ri = rng_r.integers(k, size=(end - start, n))
        si = rng_s.integers(k, size=(end - start, m))
        for i, (cell, ncells) in enumerate(encoded_pairs):
            for j, (left, right) in enumerate(zip(ri, si, strict=True)):
                p = np.bincount(cell[left], minlength=ncells) / n
                q = np.bincount(cell[right], minlength=ncells) / m
                null[i, start + j] = 0.5 * np.abs(p - q).sum()
    provenance = dict(
        n_real=n,
        n_synth=m,
        n_reference=k,
        bins=bins,
        n_resamples=n_resamples,
        random_state=random_state,
        quantile=quantile,
        method="real_bootstrap",
        fit_mode="fixed_reference",
        partition=partition,
        partition_fingerprint=fitted.fingerprint,
        interpretation="descriptive_not_a_test",
    )
    for i, row in enumerate(records):
        row.update(_record(row["raw_tvd"], null[i], quantile), **provenance)
    summary = []
    for group, indices in (
        ("all", list(range(len(records)))),
        ("strong", [i for i, row in enumerate(records) if row["strong"]]),
    ):
        observed = float(np.mean([records[i]["raw_tvd"] for i in indices])) if indices else np.nan
        distribution = null[indices].mean(axis=0) if indices else np.array([])
        summary.append(
            dict(
                group=group,
                n_pairs=len(indices),
                n_sparse_reference_warnings=sum(records[i]["sparse_reference_warning"] for i in indices),
                **_record(observed, distribution, quantile),
                **provenance,
            )
        )
    return MetricReport(
        scores={},
        details={
            "pair_tvd_calibration": pd.DataFrame(records),
            "pair_tvd_calibration_summary": pd.DataFrame(summary),
        },
    )
