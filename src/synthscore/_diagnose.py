"""Run broad screens and expand the detail where distributions differ."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from numbers import Integral

import numpy as np
import pandas as pd

from ._stats import bootstrap_ks_cutoff
from .metrics import conditional, copies, joint, marginal, numeric_grid, numeric_shape, point_mass
from .metrics._base import MetricReport, _ks_selection
from .schema import TableSchema

_CutoffCache = dict[bytes, dict[tuple[int, int, int, float, int], float]]


def _cached_cutoff(
    reference: np.ndarray, n_real: int, n_synth: int, *,
    cache: _CutoffCache, n_resamples: int, quantile: float, random_state: int,
) -> float:
    by_settings = cache.setdefault(reference.tobytes(), {})
    key = (n_real, n_synth, n_resamples, quantile, random_state)
    if key not in by_settings:
        by_settings[key] = bootstrap_ks_cutoff(
            reference, n_real, n_synth, n_resamples=n_resamples, quantile=quantile, random_state=random_state,
        )
    return by_settings[key]


def diagnose(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame | None = None,
    full: bool = False,
    min_group_count: int = 20,
    n_resamples: int = 199,
    baseline_quantile: float = 0.95,
    random_state: int = 0,
    grids: Mapping[str, numeric_grid.Grid] | None = None,
    _cutoff_cache: _CutoffCache | None = None,
    _holdout: pd.DataFrame | None = None,
) -> MetricReport:
    """Run marginal, pairwise, and conditional screens with optional detail.

    Numeric shape, point-mass, and conditional follow-up run when the
    observed KS exceeds its real-data baseline. The baseline draws two
    samples independently with replacement from the real reference, matching
    the observed real and synthetic counts. The cutoff is the
    ``baseline_quantile`` of ``n_resamples`` resulting KS distances.
    The real comparison table supplies the empirical distribution when
    ``reference`` is omitted. When calibration has fewer than 20 reference
    observations or either sample has fewer than two, only exact matches
    can skip follow-up.

    The ``checks`` table and group profiles show the cutoff and selection
    status. Conditional KS runs independently of marginal KS and pair TVD.
    The group table lists higher pair TVD first.

    Pass ``full=True`` to request all available profile statistics without
    computing screening cutoffs. Use real
    training rows as ``reference`` to fix tail cutoffs and spike locations.
    ``min_group_count`` controls the minimum number of observed numeric values
    required per table for a conditional comparison.

    The aggregate scores come from the full marginal and joint screens in
    either mode. Follow-up results are in the detail tables. The quantile,
    tail, asymmetry, and spike tables appear if numeric follow-up ran.
    Pass ``grids`` to check the supplied values against those rules in either
    mode. Grid checks do not modify the input tables.

    With a ``reference``, the checks in :mod:`synthscore.metrics.copies` also
    run. They assume that ``reference`` holds the generator's training rows and
    that the generator never saw ``real``.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 20:
        raise ValueError("n_resamples must be an integer of at least 20")
    if not 0 < baseline_quantile < 1:
        raise ValueError("baseline_quantile must be in (0, 1)")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    cutoff = None
    if not full:
        bootstrap = bootstrap_ks_cutoff if _cutoff_cache is None else partial(
            _cached_cutoff, cache=_cutoff_cache,
        )
        cutoff = partial(
            bootstrap, n_resamples=n_resamples, quantile=baseline_quantile, random_state=random_state,
        )
    marginals = marginal.evaluate(real, synth, schema)
    pairs = joint.evaluate(real, synth, schema)
    groups = conditional._evaluate(
        real, synth, schema, reference=reference, min_count=min_group_count,
        skip_matching=not full, ks_cutoff=cutoff,
    ).details["groups"]
    pair_details = pairs.details["pairs"]
    pair_tvd = pair_details.loc[pair_details["kind"] == "num_cat", ["a", "b", "pair_tvd"]]
    pair_tvd = pair_tvd.rename(columns={"a": "numerical", "b": "categorical"})
    groups = groups.merge(pair_tvd, on=["numerical", "categorical"], how="left", validate="many_to_one")
    groups = groups.sort_values("pair_tvd", ascending=False, kind="stable", ignore_index=True)

    checks = marginals.details["numerical"].reindex(
        columns=["column", "ks", "n_valid_real", "n_valid_synth"],
    )
    checks["missing_rate_gap"] = (
        checks["n_valid_real"] / len(real) - checks["n_valid_synth"] / len(synth)
    ).abs()
    calibration = None
    if not full and checks["ks"].gt(0).any():
        calibration = schema.prepare(real if reference is None else reference, name="reference")
    decisions = []
    for row in checks.itertuples():
        observed = None if calibration is None else calibration[row.column].dropna().to_numpy()
        decisions.append(_ks_selection(
            row.ks, observed, row.n_valid_real, row.n_valid_synth, skip_matching=not full, cutoff=cutoff,
        ))
    decision_columns = ["status", "ks_cutoff"]
    checks[decision_columns] = pd.DataFrame(decisions, index=checks.index, columns=decision_columns)
    selected = checks["column"] if full else checks.loc[checks["status"] == "evaluated", "column"]

    details = {**marginals.details, **pairs.details, "checks": checks, "groups": groups}
    scores = {**marginals.scores, **pairs.scores}
    if reference is not None:
        # Copies need real rows to compare with, even when ``real`` is another target.
        copy_report = copies.evaluate(
            real if _holdout is None else _holdout, synth, schema, reference=reference,
            random_state=random_state,
        )
        details.update(copy_report.details)
        scores.update(copy_report.scores)
    if grids is not None:
        grid_report = numeric_grid.evaluate(real, synth, schema, grids=grids)
        details.update(grid_report.details)
        scores.update(grid_report.scores)
    if not selected.empty:
        selected_schema = TableSchema(numerical=selected.tolist())
        details.update(numeric_shape.evaluate(real, synth, selected_schema, reference=reference).details)
        details.update(point_mass.evaluate(real, synth, selected_schema, reference=reference).details)
    return MetricReport(scores=scores, details=details)
