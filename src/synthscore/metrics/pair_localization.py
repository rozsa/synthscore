"""Opt-in fixed-partition pair TVD, cell contributions and permutation tests."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd

from . import _partition
from ._base import MetricReport
from .joint import DEFAULT_BINS


def evaluate(real, synth, schema, *, reference, bins=DEFAULT_BINS,
             partition="atom_aware_v1", min_mass=.05, selected_pairs=None,
             n_permutations=0, exchangeable=False, random_state=0):
    """Describe selected pair cells on an independently fitted partition.

    Permutation p-values require exchangeable pooled evaluation rows conditional
    on the fixed reference. Explicit caller attestation is required; no check
    can establish that the training/reference and generated rows satisfy it.
    No multiplicity adjustment. Only selected pairs are materialized. All pairs
    are evaluated if selected_pairs is None. No legacy score is overwritten.
    """
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, Integral) or n_permutations < 0:
        raise ValueError("n_permutations must be a nonnegative integer")
    if n_permutations and exchangeable is not True:
        raise ValueError("permutation requires exchangeable=True and independently fixed reference")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    if reference is None:
        raise ValueError("reference is required")
    ref, r, s = (schema.prepare(t, name=name) for t, name in
                 ((reference, "reference"), (real, "real"), (synth, "synth")))
    fitted = _partition.fit(ref, schema, bins=bins, mode=partition, min_mass=min_mass)
    (cr, cs), labels = fitted.encode((r, s), schema)
    pairs = list(combinations(schema.columns, 2))
    if selected_pairs is not None:
        requested = {frozenset(pair) for pair in selected_pairs}
        if not requested <= {frozenset(pair) for pair in pairs}:
            raise ValueError("selected_pairs contains unknown or repeated columns")
        pairs = [pair for pair in pairs if frozenset(pair) in requested]
    n, m = len(r), len(s)
    rows, cells, encoded = [], [], []
    for a, b in pairs:
        kb = len(labels[b])
        if len(labels[a])*kb > np.iinfo(np.int64).max:
            raise ValueError("joint cell codes exceed int64 capacity")
        joint = np.concatenate([cr[a]*kb+cr[b], cs[a]*kb+cs[b]])
        ids, inv = np.unique(joint, return_inverse=True)
        left = np.bincount(inv[:n], minlength=len(ids))
        right = np.bincount(inv[n:], minlength=len(ids))
        p, q = left/n, right/m
        gap = q-p
        contribution = .5*np.abs(gap)
        meta = dict(a=a, b=b, partition=partition, partition_fingerprint=fitted.fingerprint,
                    n_real=n, n_synth=m, n_reference=len(ref), bins=bins, status="valid")
        rows.append(dict(**meta, raw_tvd=float(contribution.sum()), n_cells=len(ids)))
        for j, cell in enumerate(ids):
            cells.append(dict(**meta, cell_a=labels[a][cell//kb], cell_b=labels[b][cell%kb],
                              count_real=int(left[j]), count_synth=int(right[j]),
                              p=float(p[j]), q=float(q[j]), signed_gap=float(gap[j]),
                              contribution=float(contribution[j])))
        encoded.append((inv, left+right))
    if n_permutations and rows:
        rng = np.random.default_rng(random_state)
        observed = np.array([row["raw_tvd"] for row in rows])
        exceed = np.zeros(len(rows), dtype=int)
        for _ in range(n_permutations):
            idx = rng.choice(n+m, n, replace=False)
            for i, (inv, total) in enumerate(encoded):
                left = np.bincount(inv[idx], minlength=len(total))
                tv = .5*np.abs(left/n-(total-left)/m).sum()
                # Conservative treatment of numerical ties.
                exceed[i] += tv >= observed[i] or np.isclose(tv, observed[i], rtol=1e-12, atol=1e-15)
        for row, count in zip(rows, exceed, strict=True):
            row.update(permutation_p=(1+int(count))/(n_permutations+1),
                       n_permutations=n_permutations, random_state=random_state,
                       permutation_assumption="caller_attested_exchangeable_fixed_reference")
    return MetricReport(scores={}, details={"localized_pairs": pd.DataFrame(rows),
                                           "joint_cells": pd.DataFrame(cells)})
