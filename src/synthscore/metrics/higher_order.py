"""Opt-in higher-order categorical probes for interaction / XOR-class failures.

Pairwise association and pair TVD are unchanged by construction under a pure
parity flip of three fair binary variables. These probes compare the full
triple joint and the conditional law of one variable given the other two.

``pair_contrast`` is extra joint TVD beyond the worst pairwise projection. It
is a screening heuristic for discrepancies that become clearer in three-way
cells; it is not a pure higher-order interaction residual (marginal shifts
alone can inflate it). Detail tables expose signed triple cells and every
conditioning stratum, including skipped mass below ``min_stratum``.

Matched ``higher_order.conditional_tvd`` comparisons pool mass-weighted strata
across conditioning directions; that aggregate is not equivalent to averaging
each feature combination's conditional TVD equally. Pairwise matched support
also differs by candidate against a shared baseline — not a common ranking
population unless an explicit multi-way intersection is defined.

They are experimental and default off in ``diagnose``.
"""

from __future__ import annotations

from itertools import combinations
from numbers import Integral

import numpy as np
import pandas as pd

from .._stats import codes, nanmean, total_variation
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

SCORES: dict[str, ScoreSpec] = {
    s.name: s
    for s in [
        ScoreSpec(
            "higher_order.max_triple_tvd",
            0.0,
            "lower",
            (0.0, 1.0),
            "max full-joint TVD over eligible categorical triples",
        ),
        ScoreSpec(
            "higher_order.mean_triple_tvd",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean full-joint TVD over eligible categorical triples",
        ),
        ScoreSpec(
            "higher_order.max_conditional_tvd",
            0.0,
            "lower",
            (0.0, 1.0),
            "max mass-weighted conditional TVD Z|X,Y over eligible ordered triples",
        ),
        ScoreSpec(
            "higher_order.mean_conditional_tvd",
            0.0,
            "lower",
            (0.0, 1.0),
            "mean mass-weighted conditional TVD Z|X,Y over eligible ordered triples",
        ),
        ScoreSpec(
            "higher_order.max_pair_contrast",
            0.0,
            "lower",
            (0.0, 1.0),
            "max extra joint TVD beyond the worst pair projection (not pure interaction)",
        ),
    ]
}


def _encode_columns(real: pd.DataFrame, synth: pd.DataFrame, columns: tuple[str, ...]):
    """Shared integer codes for each column; returns (real_codes, synth_codes, sizes)."""
    real_codes, synth_codes, sizes = {}, {}, {}
    for column in columns:
        vocab = np.unique(np.concatenate([real[column].to_numpy(), synth[column].to_numpy()]))
        real_codes[column], _ = codes(real[column].to_numpy(), vocab)
        synth_codes[column], _ = codes(synth[column].to_numpy(), vocab)
        sizes[column] = len(vocab)
    return real_codes, synth_codes, sizes


def _cell_tvd(real_cells: np.ndarray, synth_cells: np.ndarray) -> float:
    """TVD between two empirical distributions on integer cell ids."""
    if real_cells.size == 0 or synth_cells.size == 0:
        return np.nan
    cell_codes, cells = codes(np.concatenate([real_cells, synth_cells]))
    p = np.bincount(cell_codes[: real_cells.size], minlength=len(cells)) / real_cells.size
    q = np.bincount(cell_codes[real_cells.size :], minlength=len(cells)) / synth_cells.size
    return total_variation(p, q)


def _pair_cell_ids(cr: dict, a: str, b: str, kb: int) -> np.ndarray:
    return cr[a] * kb + cr[b]


def _triple_cell_ids(cr: dict, a: str, b: str, c: str, kb: int, kc: int) -> np.ndarray:
    return cr[a] * (kb * kc) + cr[b] * kc + cr[c]


def _conditional_detail(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    given: tuple[str, str],
    target: str,
    *,
    min_stratum: int,
    return_strata: bool = True,
    return_target_gaps: bool = True,
) -> tuple[dict[str, float | int], list[dict], list[dict]]:
    """Conditional TVD with comparable vs missing-synth mass separated.

    Returns ``(summary, strata, target_gaps)``. ``comparable_tvd`` averages only
    strata with both sides present; ``penalized_conditional_tvd`` assigns TVD=1
    to eligible real strata missing from synth. ``conditional_tvd`` aliases the
    penalized value for screening continuity.

    ``return_strata`` / ``return_target_gaps`` are independent: coverage-aware
    screening can keep strata without building target-category gap rows.
    Score-only paths set both false.
    """
    g0, g1 = given
    n_real = len(real)
    empty = dict(
        conditional_tvd=np.nan, comparable_tvd=np.nan, penalized_conditional_tvd=np.nan,
        n_strata_comparable=0, n_strata_missing_synth=0, n_strata_skipped=0,
        n_strata_synth_only=0, comparable_mass=np.nan, missing_synth_mass=np.nan,
        skipped_mass=np.nan, used_mass=np.nan,
    )
    if n_real == 0:
        return empty, [], []

    real_tab = real.groupby([g0, g1, target], dropna=False, sort=False).size().unstack(fill_value=0)
    synth_tab = synth.groupby([g0, g1, target], dropna=False, sort=False).size().unstack(fill_value=0)
    levels = real_tab.columns.union(synth_tab.columns)
    real_tab = real_tab.reindex(columns=levels, fill_value=0)
    synth_tab = synth_tab.reindex(columns=levels, fill_value=0)
    support = real_tab.index.union(synth_tab.index)

    comparable_weighted = 0.0
    comparable_mass = 0.0
    missing_synth_mass = 0.0
    skipped_mass = 0.0
    n_comparable = 0
    n_missing = 0
    n_skipped = 0
    n_synth_only = 0
    strata: list[dict] = []
    gap_rows: list[dict] = []
    for stratum in support:
        real_row = (
            real_tab.loc[stratum]
            if stratum in real_tab.index
            else pd.Series(0, index=levels)
        )
        synth_row = (
            synth_tab.loc[stratum]
            if stratum in synth_tab.index
            else pd.Series(0, index=levels)
        )
        count = int(real_row.sum())
        synth_count = int(synth_row.sum())
        mass = count / n_real
        if count == 0 and synth_count > 0:
            n_synth_only += 1
            if return_strata or return_target_gaps:
                x_val, y_val = stratum if isinstance(stratum, tuple) else (stratum, None)
                base = dict(
                    x=g0, y=g1, z=target, x_value=x_val, y_value=y_val,
                    n_real_stratum=count, n_synth_stratum=synth_count, stratum_mass=mass,
                    min_stratum=min_stratum,
                )
                if return_strata:
                    strata.append(dict(
                        **base, conditional_tvd=np.nan, missing_synth_penalty=0.0,
                        status="synth_only", top_target=None, top_signed_gap=np.nan,
                    ))
                if return_target_gaps:
                    # P(Z|X,Y) is undefined on the real side when the stratum is absent.
                    for level in levels:
                        q = float(synth_row[level] / synth_count)
                        gap_rows.append(dict(
                            **base, target_value=str(level),
                            p_real=np.nan, p_synth=q, signed_gap=np.nan, status="synth_only",
                        ))
            continue
        if count < min_stratum:
            n_skipped += 1
            skipped_mass += mass
            if return_strata:
                x_val, y_val = stratum if isinstance(stratum, tuple) else (stratum, None)
                strata.append(dict(
                    x=g0, y=g1, z=target, x_value=x_val, y_value=y_val,
                    n_real_stratum=count, n_synth_stratum=synth_count, stratum_mass=mass,
                    min_stratum=min_stratum, conditional_tvd=np.nan, missing_synth_penalty=0.0,
                    status="skipped_support", top_target=None, top_signed_gap=np.nan,
                ))
            continue
        if synth_count == 0:
            # Penalty lives on the stratum; conditional synth probabilities are undefined.
            status = "insufficient_synthetic"
            missing_synth_mass += mass
            n_missing += 1
            measured_tvd = np.nan
            penalty = 1.0
        else:
            p = real_row.to_numpy(dtype=float) / count
            q = synth_row.to_numpy(dtype=float) / synth_count
            measured_tvd = total_variation(p, q)
            status = "valid"
            penalty = 0.0
            comparable_weighted += mass * measured_tvd
            comparable_mass += mass
            n_comparable += 1
        if not (return_strata or return_target_gaps):
            continue
        x_val, y_val = stratum if isinstance(stratum, tuple) else (stratum, None)
        base = dict(
            x=g0, y=g1, z=target, x_value=x_val, y_value=y_val,
            n_real_stratum=count, n_synth_stratum=synth_count, stratum_mass=mass,
            min_stratum=min_stratum,
        )
        # Coverage-only strata skip target-category work; tops stay empty.
        if return_target_gaps:
            if status == "valid":
                target_probs = [
                    (
                        str(level),
                        float(real_row[level] / count),
                        float(synth_row[level] / synth_count),
                    )
                    for level in levels
                ]
            else:
                target_probs = [
                    (str(level), float(real_row[level] / count), np.nan)
                    for level in levels
                ]
            gaps = {
                level: (q_p - p_p if np.isfinite(p_p) and np.isfinite(q_p) else np.nan)
                for level, p_p, q_p in target_probs
            }
            finite_gaps = {k: v for k, v in gaps.items() if np.isfinite(v)}
            top_level = (
                max(finite_gaps, key=lambda k: abs(finite_gaps[k])) if finite_gaps else None
            )
            top_gap = gaps.get(top_level, np.nan) if top_level is not None else np.nan
            for level, p_level, q_level in target_probs:
                gap_rows.append(dict(
                    **base, target_value=level,
                    p_real=p_level, p_synth=q_level,
                    signed_gap=gaps[level], status=status,
                ))
        else:
            top_level, top_gap = None, np.nan
        if return_strata:
            strata.append(dict(
                **base,
                conditional_tvd=measured_tvd,
                missing_synth_penalty=penalty,
                status=status,
                top_target=top_level,
                top_signed_gap=top_gap,
            ))
    eligible_mass = comparable_mass + missing_synth_mass
    penalized = (
        (comparable_weighted + missing_synth_mass) / eligible_mass
        if eligible_mass > 0 else np.nan
    )
    comparable = comparable_weighted / comparable_mass if comparable_mass > 0 else np.nan
    summary = dict(
        conditional_tvd=penalized,
        comparable_tvd=float(comparable) if np.isfinite(comparable) else np.nan,
        penalized_conditional_tvd=float(penalized) if np.isfinite(penalized) else np.nan,
        n_strata_comparable=n_comparable,
        n_strata_missing_synth=n_missing,
        n_strata_skipped=n_skipped,
        n_strata_synth_only=n_synth_only,
        comparable_mass=float(comparable_mass),
        missing_synth_mass=float(missing_synth_mass),
        skipped_mass=float(skipped_mass),
        # used_mass: eligible real mass entering the penalized average
        used_mass=float(eligible_mass),
    )
    return summary, strata, gap_rows


def _signed_triple_cells(
    real: pd.DataFrame, synth: pd.DataFrame, a: str, b: str, c: str,
) -> list[dict]:
    """Signed mass gaps on the three-way support (pair-localization style)."""
    real_counts = real.groupby([a, b, c], dropna=False, sort=False).size()
    synth_counts = synth.groupby([a, b, c], dropna=False, sort=False).size()
    support = real_counts.index.union(synth_counts.index)
    n_r, n_s = len(real), len(synth)
    rows = []
    for cell in support:
        cr = int(real_counts.get(cell, 0))
        cs = int(synth_counts.get(cell, 0))
        p = cr / n_r if n_r else np.nan
        q = cs / n_s if n_s else np.nan
        gap = q - p if np.isfinite(p) and np.isfinite(q) else np.nan
        av, bv, cv = cell
        rows.append(dict(
            a=a, b=b, c=c, a_value=av, b_value=bv, c_value=cv,
            count_real=cr, count_synth=cs, p=p, q=q,
            signed_gap=gap, contribution=0.5 * abs(gap) if np.isfinite(gap) else np.nan,
        ))
    return rows


def _nan_extremum(values: np.ndarray, *, how: str) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(finite.max() if how == "max" else finite.mean())


def _coverage(joints: pd.DataFrame, conds: pd.DataFrame) -> pd.DataFrame:
    """Shared coverage vocabulary for triple and aggregate conditional rows.

    Aggregate conditional ``value`` is the comparable (measured) TVD. Matched
    generator comparisons should prefer ``higher_order_stratum_coverage``, which
    aligns individual conditioning strata under common real-mass weights.
    """
    rows = []
    if not joints.empty:
        for row in joints.itertuples():
            status = {
                "valid": "valid",
                "undefined": "undefined",
                "skipped_support": "skipped",
            }.get(row.status, "undefined")
            rows.append(dict(
                metric="higher_order.triple_tvd",
                a=row.a, b=row.b, c=row.c,
                applicable=status != "skipped",
                status=status,
                value=float(row.triple_tvd) if status == "valid" else np.nan,
                n_valid_real=int(row.n_real),
                n_valid_synth=int(row.n_synth),
                comparable_mass=np.nan, missing_synth_mass=np.nan,
                skipped_mass=np.nan, used_mass=np.nan,
            ))
    if not conds.empty:
        for row in conds.itertuples():
            n_comp = int(row.n_strata_comparable)
            n_miss = int(row.n_strata_missing_synth)
            n_skip = int(row.n_strata_skipped)
            if n_comp == 0 and n_miss == 0:
                status = "skipped" if n_skip else "undefined"
                value = np.nan
            elif n_comp == 0 and n_miss > 0:
                status = "insufficient_synthetic"
                value = np.nan
            else:
                status = "valid"
                value = float(row.comparable_tvd) if np.isfinite(row.comparable_tvd) else np.nan
            rows.append(dict(
                metric="higher_order.conditional_tvd",
                a=row.x, b=row.y, c=row.z,
                applicable=n_comp + n_miss > 0,
                status=status,
                value=value,
                n_valid_real=n_comp + n_miss,
                n_valid_synth=n_comp,
                comparable_mass=float(row.comparable_mass),
                missing_synth_mass=float(row.missing_synth_mass),
                skipped_mass=float(row.skipped_mass),
                used_mass=float(row.used_mass),
            ))
    columns = [
        "metric", "a", "b", "c", "applicable", "status", "value",
        "n_valid_real", "n_valid_synth", "comparable_mass", "missing_synth_mass",
        "skipped_mass", "used_mass",
    ]
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def _stratum_coverage(strata: pd.DataFrame) -> pd.DataFrame:
    """Per-conditioning-stratum coverage for matched mass-weighted comparisons."""
    columns = [
        "metric", "x", "y", "z", "x_value", "y_value", "applicable", "status",
        "value", "stratum_mass", "missing_synth_penalty",
        "n_valid_real", "n_valid_synth",
    ]
    if strata is None or strata.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for row in strata.itertuples():
        status = row.status
        if status == "synth_only":
            applicable = False
            value = np.nan
        elif status == "skipped_support":
            applicable = False
            value = np.nan
            status = "skipped"
        elif status == "insufficient_synthetic":
            applicable = True
            value = np.nan  # measured conditional TVD undefined; penalty is separate
        elif status == "valid":
            applicable = True
            value = float(row.conditional_tvd) if np.isfinite(row.conditional_tvd) else np.nan
        else:
            applicable = False
            value = np.nan
            status = "undefined"
        rows.append(dict(
            metric="higher_order.conditional_tvd",
            x=row.x, y=row.y, z=row.z,
            x_value=row.x_value, y_value=row.y_value,
            applicable=applicable,
            status=status,
            value=value,
            stratum_mass=float(row.stratum_mass),
            missing_synth_penalty=float(getattr(row, "missing_synth_penalty", 0.0)),
            n_valid_real=int(row.n_real_stratum),
            n_valid_synth=int(row.n_synth_stratum),
        ))
    return pd.DataFrame(rows, columns=columns)


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    columns: list[str] | None = None,
    triples: list[tuple[str, str, str]] | None = None,
    max_support: int = 10_000,
    min_stratum: int = 5,
    conditionals: bool = True,
    coverage: bool = False,
    localize: bool = True,
    n_resamples: int = 0,
    random_state: int = 0,
    baseline_quantile: float = 0.95,
    reference: pd.DataFrame | None = None,
) -> MetricReport:
    """Full-joint and conditional TVD probes for categorical triples.

    Parameters
    ----------
    columns:
        Categorical columns to search for unordered triples. Defaults to all
        schema categoricals. Ignored when ``triples`` is provided.
    triples:
        Explicit unordered triples. Each is reported once for joint TVD; all
        three conditionings Z|X,Y are reported when ``conditionals`` is true.
    max_support:
        Skip a triple when the product of observed real cardinalities exceeds
        this bound (guards against exploding supports).
    min_stratum:
        Minimum real rows in a conditioning cell for conditional TVD.
    coverage:
        When true, add ``higher_order_coverage`` with shared applicability / status.
    localize:
        When true, materialize signed cells, strata and target-gap tables.
        With ``coverage=True`` and ``localize=False``, strata (for matched
        coverage) are still built; target-category gaps are not.
        Null calibration uses ``localize=False`` and ``coverage=False`` for a
        score-only path.
    n_resamples:
        When at least 20, add descriptive matched-size null summaries for
        max triple / conditional TVD under draws from ``reference`` (or real).
    """
    if isinstance(max_support, bool) or not isinstance(max_support, Integral) or max_support < 1:
        raise ValueError("max_support must be a positive integer")
    if isinstance(min_stratum, bool) or not isinstance(min_stratum, Integral) or min_stratum < 1:
        raise ValueError("min_stratum must be a positive integer")
    if not isinstance(conditionals, (bool, np.bool_)):
        raise ValueError("conditionals must be a boolean")
    if not isinstance(coverage, (bool, np.bool_)):
        raise ValueError("coverage must be a boolean")
    if not isinstance(localize, (bool, np.bool_)):
        raise ValueError("localize must be a boolean")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 0:
        raise ValueError("n_resamples must be a nonnegative integer")
    if n_resamples and n_resamples < 20:
        raise ValueError("n_resamples must be 0 or at least 20")
    if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
        raise ValueError("random_state must be a nonnegative integer")
    if not 0.5 < float(baseline_quantile) < 1:
        raise ValueError("baseline_quantile must be in (.5, 1)")
    if columns is not None and triples is not None:
        raise ValueError("pass columns or triples, not both")

    real_p, synth_p = (schema.prepare(t, name=n) for t, n in ((real, "real"), (synth, "synth")))
    cats = list(schema.categorical)
    if triples is not None:
        requested = []
        for triple in triples:
            if len(triple) != 3 or len(set(triple)) != 3:
                raise ValueError("each triple must contain three distinct columns")
            if not set(triple) <= set(cats):
                raise ValueError("triples contains unknown categorical columns")
            requested.append(tuple(sorted(triple)))
        unordered = list(dict.fromkeys(requested))
    else:
        pool = cats if columns is None else list(columns)
        if not set(pool) <= set(cats):
            raise ValueError("columns contains unknown categorical columns")
        if len(set(pool)) != len(pool):
            raise ValueError("columns must be unique")
        unordered = [tuple(sorted(t)) for t in combinations(pool, 3)]

    joint_rows: list[dict[str, float | str | int]] = []
    cond_rows: list[dict[str, float | str | int]] = []
    stratum_rows: list[dict] = []
    gap_rows: list[dict] = []
    cell_rows: list[dict] = []
    for a, b, c in unordered:
        support = int(np.prod([max(1, real_p[col].nunique(dropna=False)) for col in (a, b, c)]))
        base = dict(
            a=a, b=b, c=c, n_real=len(real_p), n_synth=len(synth_p),
            support_bound=support, max_support=max_support,
        )
        if support > max_support:
            joint_rows.append(dict(
                **base,
                triple_tvd=np.nan, pair_tvd_ab=np.nan, pair_tvd_ac=np.nan, pair_tvd_bc=np.nan,
                max_pair_tvd=np.nan, pair_contrast=np.nan, status="skipped_support",
            ))
            continue

        cr, cs, sizes = _encode_columns(real_p, synth_p, (a, b, c))
        kb, kc = sizes[b], sizes[c]
        triple = _cell_tvd(
            _triple_cell_ids(cr, a, b, c, kb, kc), _triple_cell_ids(cs, a, b, c, kb, kc),
        )
        pair_ab = _cell_tvd(_pair_cell_ids(cr, a, b, kb), _pair_cell_ids(cs, a, b, kb))
        pair_ac = _cell_tvd(_pair_cell_ids(cr, a, c, kc), _pair_cell_ids(cs, a, c, kc))
        pair_bc = _cell_tvd(_pair_cell_ids(cr, b, c, kc), _pair_cell_ids(cs, b, c, kc))
        pair_vals = np.array([pair_ab, pair_ac, pair_bc], dtype=float)
        max_pair = _nan_extremum(pair_vals, how="max")
        # Extra joint discrepancy beyond pairwise projections — not a pure
        # higher-order interaction residual (marginals alone can inflate this).
        contrast = (
            triple - max_pair if np.isfinite(triple) and np.isfinite(max_pair) else np.nan
        )
        joint_rows.append(dict(
            **base,
            triple_tvd=triple, pair_tvd_ab=pair_ab, pair_tvd_ac=pair_ac, pair_tvd_bc=pair_bc,
            max_pair_tvd=max_pair, pair_contrast=contrast,
            status="valid" if np.isfinite(triple) else "undefined",
        ))
        if localize:
            cell_rows.extend(_signed_triple_cells(real_p, synth_p, a, b, c))
        if conditionals:
            # Coverage needs strata for matched mass-weighted compare; gaps only
            # when localize=True (cheaper coverage-aware screening).
            return_strata = bool(localize or coverage)
            return_target_gaps = bool(localize)
            for x, y, z in ((a, b, c), (a, c, b), (b, c, a)):
                summary, strata, gaps = _conditional_detail(
                    real_p, synth_p, (x, y), z,
                    min_stratum=min_stratum,
                    return_strata=return_strata,
                    return_target_gaps=return_target_gaps,
                )
                # Screening scores keep the penalized aggregate (missing synth → 1).
                tvd = summary["penalized_conditional_tvd"]
                cond_rows.append(dict(
                    x=x, y=y, z=z,
                    conditional_tvd=tvd,
                    comparable_tvd=summary["comparable_tvd"],
                    penalized_conditional_tvd=summary["penalized_conditional_tvd"],
                    n_strata_comparable=summary["n_strata_comparable"],
                    n_strata_missing_synth=summary["n_strata_missing_synth"],
                    n_strata_skipped=summary["n_strata_skipped"],
                    n_strata_synth_only=summary["n_strata_synth_only"],
                    comparable_mass=summary["comparable_mass"],
                    missing_synth_mass=summary["missing_synth_mass"],
                    skipped_mass=summary["skipped_mass"],
                    used_mass=summary["used_mass"],
                    min_stratum=min_stratum,
                    status="valid" if np.isfinite(tvd) else "undefined",
                ))
                if return_strata:
                    stratum_rows.extend(strata)
                if return_target_gaps:
                    gap_rows.extend(gaps)

    joints = pd.DataFrame(joint_rows)
    conds = pd.DataFrame(cond_rows)
    tt = joints["triple_tvd"].to_numpy(dtype=float) if not joints.empty else np.array([])
    pc = joints["pair_contrast"].to_numpy(dtype=float) if not joints.empty else np.array([])
    ct = conds["conditional_tvd"].to_numpy(dtype=float) if not conds.empty else np.array([])
    scores = {
        "higher_order.max_triple_tvd": _nan_extremum(tt, how="max"),
        "higher_order.mean_triple_tvd": nanmean(tt) if tt.size else np.nan,
        "higher_order.max_conditional_tvd": _nan_extremum(ct, how="max"),
        "higher_order.mean_conditional_tvd": nanmean(ct) if ct.size else np.nan,
        "higher_order.max_pair_contrast": _nan_extremum(pc, how="max"),
    }
    details = {"higher_order_triples": joints}
    if localize:
        details["higher_order_cells"] = pd.DataFrame(cell_rows)
    strata_frame = pd.DataFrame(stratum_rows)
    if conditionals:
        details["higher_order_conditionals"] = conds
        # Localization keeps the full strata table; coverage-only compare uses
        # higher_order_stratum_coverage without duplicating strata in details.
        if localize:
            details["higher_order_strata"] = strata_frame
            details["higher_order_target_gaps"] = pd.DataFrame(gap_rows)
    if coverage:
        details["higher_order_coverage"] = _coverage(joints, conds)
        if conditionals:
            details["higher_order_stratum_coverage"] = _stratum_coverage(strata_frame)
    if n_resamples:
        pool = schema.prepare(real if reference is None else reference, name="reference")
        if len(pool) == 0:
            raise ValueError("n_resamples requires a nonempty reference (or real) pool")
        rng = np.random.default_rng(int(random_state))
        null_triple, null_cond = [], []
        for _ in range(int(n_resamples)):
            r_idx = rng.integers(0, len(pool), size=len(real_p))
            s_idx = rng.integers(0, len(pool), size=len(synth_p))
            # Scores only: skip cell/stratum/gap materialization on every draw.
            draw = evaluate(
                pool.iloc[r_idx].reset_index(drop=True),
                pool.iloc[s_idx].reset_index(drop=True),
                schema,
                columns=columns if triples is None else None,
                triples=triples,
                max_support=max_support,
                min_stratum=min_stratum,
                conditionals=conditionals,
                coverage=False,
                localize=False,
                n_resamples=0,
            )
            null_triple.append(draw.scores["higher_order.max_triple_tvd"])
            null_cond.append(draw.scores["higher_order.max_conditional_tvd"])
        cal_rows = []
        for metric, observed, values in (
            ("higher_order.max_triple_tvd", scores["higher_order.max_triple_tvd"], null_triple),
            ("higher_order.max_conditional_tvd", scores["higher_order.max_conditional_tvd"], null_cond),
        ):
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size == 0:
                cal_rows.append(dict(
                    metric=metric, observed=observed, null_median=np.nan, null_upper=np.nan,
                    signed_excess=np.nan, elevated=None, n_valid_resamples=0,
                    quantile=float(baseline_quantile), status="undefined",
                    inference="descriptive matched-size null only",
                ))
                continue
            median = float(np.median(finite))
            upper = float(np.quantile(finite, float(baseline_quantile)))
            cal_rows.append(dict(
                metric=metric,
                observed=observed,
                null_median=median,
                null_upper=upper,
                signed_excess=float(observed - median) if np.isfinite(observed) else np.nan,
                elevated=(
                    bool(np.isfinite(observed) and observed > upper) if np.isfinite(observed) else None
                ),
                n_valid_resamples=int(finite.size),
                quantile=float(baseline_quantile),
                status="valid",
                inference="descriptive matched-size null only",
            ))
        details["higher_order_calibration"] = pd.DataFrame(cal_rows)
    return MetricReport(scores=scores, details=details)
