"""Run broad screens and expand the detail where distributions differ."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from numbers import Integral

import numpy as np
import pandas as pd

from ._coverage import summarize_coverage
from ._stats import bootstrap_ks_cutoff
from .metrics import (
    conditional,
    copies,
    joint,
    marginal,
    numeric_grid,
    numeric_profiles,
    numeric_shape,
    pair_calibration,
    pair_localization,
    point_mass,
)
from .metrics import (
    higher_order as higher_order_metric,
)
from .metrics import (
    joint_tails as joint_tails_metric,
)
from .metrics import (
    rare_slices as rare_slices_metric,
)
from .metrics._base import MetricReport, _ks_selection
from .schema import TableSchema

_CutoffCache = dict[bytes, dict[tuple[int, int, int, float, int], float]]
_SHARED_UPGRADE = frozenset({"skipped_within_baseline", "skipped_match"})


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
    coverage: bool = False,
    min_group_count: int = 20,
    n_resamples: int = 199,
    baseline_quantile: float = 0.95,
    random_state: int = 0,
    pair_tvd_resamples: int = 0,
    pair_partition: str = "reference_quantile_v1",
    localized_pairs: list[tuple[str, str]] | None = None,
    pair_permutations: int = 0,
    exchangeable: bool = False,
    profile_columns: list[str] | None = None,
    continuous_clumps: bool | Mapping[str, int | float] = False,
    follow_up_columns: Sequence[str] | None = None,
    association_policy: str = "legacy",
    independent_strong: bool = False,
    grids: Mapping[str, numeric_grid.Grid] | None = None,
    rare_slices: bool = False,
    rare_max_mass: float = 0.05,
    rare_n_resamples: int = 0,
    higher_order: bool = False,
    higher_order_columns: list[str] | None = None,
    higher_order_n_resamples: int = 0,
    joint_tails: bool = False,
    joint_tail_columns: list[str] | None = None,
    joint_tail_quantiles: tuple[float, ...] = (0.9, 0.95, 0.99),
    joint_tail_sides: tuple[str, ...] = ("upper", "lower"),
    joint_tail_modes: tuple[str, ...] = ("reference", "rank"),
    joint_tail_min_cond: int = 10,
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
    computing screening cutoffs. Pass ``follow_up_columns`` to force numeric
    shape and spike detail for named columns that KS screening would skip;
    those rows are marked ``evaluated_shared`` in ``checks``. Use real
    training rows as ``reference`` to fix tail cutoffs and spike locations.
    ``min_group_count`` controls the minimum number of observed numeric values
    required per table for a conditional comparison.

    The aggregate scores come from the full marginal and joint screens in
    either mode. Follow-up results are in the detail tables. The quantile,
    tail, asymmetry, and spike tables appear if numeric follow-up ran.
    Pass ``grids`` to check the supplied values against those rules in either
    mode. Grid checks do not modify the input tables.

    Set ``coverage=True`` to add marginal, conditional and joint applicability,
    valid counts, and observed values without changing legacy scores.

    Set ``pair_tvd_resamples`` to at least 20 to add descriptive fixed-reference
    pair TVD calibration tables. Set ``independent_strong=True`` to select
    strong pairs on reference, and ``association_policy="defined_only"`` to
    exclude undefined associations from means (read coverage alongside them).

    With a ``reference``, the checks in :mod:`synthscore.metrics.copies` also
    run. They assume that ``reference`` holds the generator's training rows and
    that the generator never saw ``real``.

    Set ``continuous_clumps=True`` to screen for narrow continuous reference regions.
    Pass a mapping of :func:`numeric_profiles.clumps` settings to tune the screen,
    for example ``{"column_mass": 0.02}``.

    Set ``rare_slices=True`` for opt-in rare-level diagnostics (definition mass
    at most ``rare_max_mass``); missed-rate excludes both-absent levels
    (``observation`` in ``{real_only, unobserved, synth_only, both_observed}``;
    rates in ``rare_context`` only). Set
    ``rare_n_resamples>=20`` for descriptive matched-size rare calibration.
    Set ``higher_order=True`` for opt-in categorical triple joint / conditional
    TVD, signed cells and stratum detail; optionally restrict with
    ``higher_order_columns``. Set ``higher_order_n_resamples>=20`` for
    descriptive triple/conditional null summaries. Set ``joint_tails=True`` for
    opt-in numeric co-exceedance gaps (per-mode reference and/or rank scores;
    only requested modes appear in ``scores``); optionally restrict with
    ``joint_tail_columns``, ``joint_tail_sides``, and ``joint_tail_modes``. With
    ``coverage=True``, rare / HO / joint-tail coverage fold into
    ``metric_coverage``. These opt-in paths do not change legacy scores.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 20:
        raise ValueError("n_resamples must be an integer of at least 20")
    if not 0 < baseline_quantile < 1:
        raise ValueError("baseline_quantile must be in (0, 1)")
    if (rare_n_resamples or higher_order_n_resamples) and not 0.5 < baseline_quantile < 1:
        raise ValueError(
            "baseline_quantile must be in (.5, 1) when rare or higher-order calibration is enabled"
        )
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    if not isinstance(continuous_clumps, (bool, np.bool_, Mapping)):
        raise TypeError("continuous_clumps must be a boolean or a mapping of clump settings")
    clump_options = dict(continuous_clumps) if isinstance(continuous_clumps, Mapping) else (
        {} if continuous_clumps else None
    )
    if clump_options is not None and reference is None:
        raise ValueError("continuous clump discovery requires reference rows")
    cutoff = None
    if not full:
        bootstrap = bootstrap_ks_cutoff if _cutoff_cache is None else partial(
            _cached_cutoff, cache=_cutoff_cache,
        )
        cutoff = partial(
            bootstrap, n_resamples=n_resamples, quantile=baseline_quantile, random_state=random_state,
        )
    marginals = marginal.evaluate(real, synth, schema, coverage=coverage)
    if (
        pair_tvd_resamples or independent_strong or localized_pairs is not None or pair_permutations
    ) and reference is None:
        raise ValueError("pair TVD calibration and independent strong selection require reference")
    pairs = joint.evaluate(
        real, synth, schema, association_policy=association_policy,
        strong_reference=reference if independent_strong else None, coverage=coverage,
    )
    conditional_report = conditional._evaluate(
        real, synth, schema, reference=reference, min_count=min_group_count,
        skip_matching=not full, ks_cutoff=cutoff, coverage=coverage,
    )
    groups = conditional_report.details["groups"]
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
    if full:
        selected = checks["column"]
    else:
        selected = checks.loc[checks["status"] == "evaluated", "column"]
        if follow_up_columns:
            unknown = [name for name in follow_up_columns if name not in schema.numerical]
            if unknown:
                raise ValueError(
                    f"follow_up_columns not in schema.numerical: {unknown}"
                )
            forced = set(follow_up_columns)
            upgrade = checks["column"].isin(forced) & checks["status"].isin(_SHARED_UPGRADE)
            checks.loc[upgrade, "status"] = "evaluated_shared"
            selected = checks.loc[
                checks["status"].isin(["evaluated", "evaluated_shared"]), "column"
            ]

    details = {**marginals.details, **pairs.details, "checks": checks, "groups": groups}
    if coverage:
        details["conditional_coverage"] = conditional_report.details["conditional_coverage"]
        details["metric_coverage"] = summarize_coverage(details)
    scores = {**marginals.scores, **pairs.scores}
    if pair_tvd_resamples:
        calibrated = pair_calibration.evaluate(
            real, synth, schema, reference=reference, n_resamples=pair_tvd_resamples,
            random_state=random_state, quantile=baseline_quantile, partition=pair_partition,
        )
        details.update(calibrated.details)
    if localized_pairs is not None or pair_permutations:
        details.update(pair_localization.evaluate(
            real, synth, schema, reference=reference, partition=pair_partition,
            selected_pairs=localized_pairs, n_permutations=pair_permutations,
            exchangeable=exchangeable, random_state=random_state,
        ).details)
    if profile_columns is not None:
        details.update(numeric_profiles.evaluate(real, synth, schema, columns=profile_columns).details)
    if clump_options is not None:
        clumps = numeric_profiles.clumps(real, synth, schema, reference=reference, **clump_options)
        details.update(clumps.details)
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
    if rare_slices:
        rare_report = rare_slices_metric.evaluate(
            real, synth, schema, reference=reference, max_mass=rare_max_mass,
            coverage=coverage, n_resamples=rare_n_resamples, random_state=random_state,
            baseline_quantile=baseline_quantile,
        )
        details.update(rare_report.details)
        scores.update(rare_report.scores)
    if higher_order:
        order_report = higher_order_metric.evaluate(
            real, synth, schema, columns=higher_order_columns, coverage=coverage,
            n_resamples=higher_order_n_resamples, random_state=random_state,
            baseline_quantile=baseline_quantile, reference=reference,
        )
        details.update(order_report.details)
        scores.update(order_report.scores)
    if joint_tails:
        tail_report = joint_tails_metric.evaluate(
            real, synth, schema, reference=reference, columns=joint_tail_columns,
            quantiles=joint_tail_quantiles, sides=joint_tail_sides,
            modes=joint_tail_modes, min_cond=joint_tail_min_cond,
            coverage=coverage,
        )
        details.update(tail_report.details)
        scores.update(tail_report.scores)
    if coverage and (rare_slices or higher_order or joint_tails):
        # Rebuild summary so opt-in coverage rows are included.
        details["metric_coverage"] = summarize_coverage(details)
    return MetricReport(scores=scores, details=details)
