"""Pairwise (second-order) dependence fidelity.

Each pair type gets a dependence measure that suits its scales:

=============  ====================================  ===========
pair           measure                               range
=============  ====================================  ===========
num - num      Spearman rank correlation             [-1, 1]
cat - cat      bias-corrected Cramér's V             [0, 1]
num - cat      bias-adjusted correlation ratio eta   [0, 1]
=============  ====================================  ===========

None of these depends on how categories are labelled or ordered. That rules
out rank or Pearson correlation on integer category codes, whose value changes
under an arbitrary relabelling and is therefore not a property of the data.

The three measures live on different scales, so they are reported separately
and never pooled.

All pairs vs strong pairs
-------------------------
Most column pairs in real tables are close to independent, so an average over
all pairs can stay small even when every real dependence is lost. Each score is
therefore also reported over *strong* pairs only (suffix ``_strong``): those
whose absolute **real** association exceeds a per-measure threshold. Selection
never looks at the synthetic table, so every generator compared against the same
real table has the same eligible pairs. Read both: only the all-pairs score
penalises dependence invented between unrelated columns. ``_strong`` scores are
NaN when no pair qualifies; ``details["strong_summary"]`` says how many did.

The default thresholds (0.3 for all three measures) are a convention of this
library, not a statistical test. Because the three measures are on different
scales, "0.3" does not mean equal strength across pair types. Selected pairs
also tend to have an inflated association in the table used to select them, so a
real-vs-holdout reference has a non-zero strong-pair error; report it.

If the real association of a pair is defined but the synthetic one cannot be
estimated (e.g. a numerical column that is entirely missing), the synthetic
association counts as 0 unless too few complete observations are available and
the shortfall is plausible given the real complete-row rate and synthetic row
count. These pairs are flagged ``synth_undefined``. Skipped association scores
are also flagged ``synth_shortfall_skipped``. Pair TVD still uses all rows.

These measures summarise dependence in one number and can miss structure. For
example, Spearman is ~0 for a symmetric U-shaped relation. ``joint.pair_tvd``
is a model-free complement: the total variation distance between the real and
synthetic *bivariate* distributions of every pair, with numerical columns
discretised at real-data quantiles. It also absorbs marginal error, so read it
alongside the marginal scores.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from types import MappingProxyType

import numpy as np
import pandas as pd

from .._stats import (
    codes,
    correlation_ratio,
    cramers_v,
    nanmean,
    plausible_observation_shortfall,
    spearman_matrix,
    total_variation,
)
from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec

__all__ = ["SCORES", "evaluate"]

DEFAULT_BINS = 10
#: A pair is "strong" if |real association| exceeds this value, by pair kind.
DEFAULT_STRONG_THRESHOLDS: Mapping[str, float] = MappingProxyType(
    {"num_num": 0.3, "cat_cat": 0.3, "num_cat": 0.3}
)

SCORES: dict[str, ScoreSpec] = {
    s.name: s
    for s in [
        ScoreSpec("joint.num_num_spearman_mae", 0.0, "lower", (0.0, 2.0),
                  "mean |rho_real - rho_synth| over numerical pairs (Spearman)"),
        ScoreSpec("joint.cat_cat_cramers_v_mae", 0.0, "lower", (0.0, 1.0),
                  "mean |V_real - V_synth| over categorical pairs (bias-corrected Cramér's V)"),
        ScoreSpec("joint.num_cat_eta_mae", 0.0, "lower", (0.0, 1.0),
                  "mean |eta_real - eta_synth| over mixed pairs (bias-adjusted correlation ratio)"),
        ScoreSpec("joint.pair_tvd", 0.0, "lower", (0.0, 1.0),
                  "mean total variation distance between bivariate distributions of all pairs"),
        ScoreSpec("joint.num_num_spearman_mae_strong", 0.0, "lower", (0.0, 2.0),
                  "num_num_spearman_mae over pairs with strong real dependence"),
        ScoreSpec("joint.cat_cat_cramers_v_mae_strong", 0.0, "lower", (0.0, 1.0),
                  "cat_cat_cramers_v_mae over pairs with strong real dependence"),
        ScoreSpec("joint.num_cat_eta_mae_strong", 0.0, "lower", (0.0, 1.0),
                  "num_cat_eta_mae over pairs with strong real dependence"),
        ScoreSpec("joint.pair_tvd_strong", 0.0, "lower", (0.0, 1.0),
                  "pair_tvd over all pair types with strong real dependence"),
    ]
}


def _cut(x: np.ndarray, inner_edges: np.ndarray, nan_code: int) -> np.ndarray:
    """Bin index of each value given sorted interior edges; NaN -> ``nan_code``."""
    return np.where(np.isnan(x), nan_code, np.searchsorted(inner_edges, x, side="right"))


def _discretise(real: pd.DataFrame, synth: pd.DataFrame, schema: TableSchema, bins: int):
    """Integer codes for every column, shared between real and synth.

    Numerical columns are cut at the real data's quantiles, so the bins are
    roughly equal-mass under the real distribution. Repeated edges caused by
    point masses are merged. Synthetic values outside the real range go into
    the extreme bins, and NaN gets its own code. Categorical columns are coded
    against the union of observed categories.
    """
    out_r, out_s, sizes = {}, {}, {}
    for c in schema.numerical:
        r, s = real[c].to_numpy(), synth[c].to_numpy()
        finite = r[np.isfinite(r)]
        inner = (
            np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1))[1:-1])
            if finite.size else np.array([])
        )
        nan_code = len(inner) + 1
        out_r[c], out_s[c] = _cut(r, inner, nan_code), _cut(s, inner, nan_code)
        sizes[c] = nan_code + 1
    for c in schema.categorical:
        vocab = np.unique(np.concatenate([real[c].to_numpy(), synth[c].to_numpy()]))
        out_r[c] = codes(real[c].to_numpy(), vocab)[0]
        out_s[c] = codes(synth[c].to_numpy(), vocab)[0]
        sizes[c] = len(vocab)
    return out_r, out_s, sizes


def _joint_tvd(ar: np.ndarray, br: np.ndarray, as_: np.ndarray, bs: np.ndarray, kb: int) -> float:
    cell_codes, cells = codes(np.concatenate([ar * kb + br, as_ * kb + bs]))
    p = np.bincount(cell_codes[:ar.size], minlength=len(cells)) / ar.size
    q = np.bincount(cell_codes[ar.size:], minlength=len(cells)) / as_.size
    return total_variation(p, q)


_ASSOCIATION_METRIC = {
    "num_num": "joint.num_num_spearman_mae",
    "cat_cat": "joint.cat_cat_cramers_v_mae",
    "num_cat": "joint.num_cat_eta_mae",
}
# Map pair association_status onto the shared coverage vocabulary.
_ASSOCIATION_COVERAGE_STATUS = {
    "undefined_real": "inapplicable_real",
    "plausible_shortfall": "insufficient_synthetic",
    "undefined_synth": "undefined",
    "valid": "valid",
}


def _pair_usable_counts(real: pd.DataFrame, synth: pd.DataFrame, a: str, b: str, kind: str,
                        numerical: list[str]) -> tuple[int, int]:
    if kind == "num_num":
        return (
            int(real[[a, b]].notna().all(axis=1).sum()),
            int(synth[[a, b]].notna().all(axis=1).sum()),
        )
    if kind == "num_cat":
        numerical_col = a if a in numerical else b
        return int(real[numerical_col].notna().sum()), int(synth[numerical_col].notna().sum())
    return len(real), len(synth)


def _coverage_status(applicable: bool, enough_synth: bool, value: float) -> str:
    if not applicable:
        return "inapplicable_real"
    if not enough_synth:
        return "insufficient_synthetic"
    if not np.isfinite(value):
        return "undefined"
    return "valid"


def _coverage(
    pairs: pd.DataFrame, real: pd.DataFrame, synth: pd.DataFrame, numerical: list[str],
) -> pd.DataFrame:
    """Per-pair applicability for association gaps and pair TVD.

    Coverage separates mathematical status from legacy association penalties:
    ``undefined_synth`` rows keep ``value`` as NaN here even when the legacy
    mean treats the association as 0.
    """
    rows = []
    for pair in pairs.itertuples():
        nr, ns = _pair_usable_counts(real, synth, pair.a, pair.b, pair.kind, numerical)
        association_status = _ASSOCIATION_COVERAGE_STATUS.get(pair.association_status, "undefined")
        applicable = association_status != "inapplicable_real"
        rows.append(dict(
            metric=_ASSOCIATION_METRIC[pair.kind], a=pair.a, b=pair.b, kind=pair.kind,
            strong=bool(pair.strong), applicable=applicable, status=association_status,
            value=float(pair.defined_abs_diff) if association_status == "valid" else np.nan,
            n_valid_real=nr, n_valid_synth=ns,
        ))
        tvd_status = _coverage_status(len(real) > 0, len(synth) > 0, pair.pair_tvd)
        rows.append(dict(
            metric="joint.pair_tvd", a=pair.a, b=pair.b, kind=pair.kind, strong=bool(pair.strong),
            applicable=tvd_status != "inapplicable_real", status=tvd_status,
            value=float(pair.pair_tvd) if tvd_status == "valid" else np.nan,
            n_valid_real=len(real), n_valid_synth=len(synth),
        ))
    return pd.DataFrame(rows, columns=[
        "metric", "a", "b", "kind", "strong", "applicable", "status", "value",
        "n_valid_real", "n_valid_synth",
    ])


def evaluate(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    bins: int = DEFAULT_BINS,
    strong_thresholds: Mapping[str, float] | None = None,
    strong_reference: pd.DataFrame | None = None,
    association_policy: str = "legacy",
    coverage: bool = False,
) -> MetricReport:
    """Pairwise dependence fidelity of ``synth`` relative to ``real``.

    ``strong_thresholds`` overrides entries of
    :data:`DEFAULT_STRONG_THRESHOLDS`, e.g. ``{"num_num": 0.5}``.

    Set ``strong_reference`` to independently select strong pairs from training
    data. ``association_policy="defined_only"`` excludes undefined associations
    from the mean; always read coverage and missingness alongside this mean.
    The default legacy policy is retained for backwards compatibility. Both
    error definitions and status are exposed in the pair details.

    ``details["pairs"]`` has one row per unordered column pair with the real
    and synthetic association, their absolute difference, the bivariate TVD, and
    the ``strong``, ``synth_undefined`` and ``synth_shortfall_skipped`` flags.
    ``details["strong_summary"]`` counts total, strong and skipped pairs per kind.
    With ``coverage=True``, ``details["joint_coverage"]`` records real-applicable
    association and pair-TVD rows without changing legacy scores.
    """
    if association_policy not in {"legacy", "defined_only"}:
        raise ValueError("association_policy must be legacy or defined_only")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    unknown = set(strong_thresholds or {}) - set(DEFAULT_STRONG_THRESHOLDS)
    if unknown:
        raise ValueError(f"unknown pair kinds in strong_thresholds: {sorted(unknown)}")
    thresholds = {**DEFAULT_STRONG_THRESHOLDS, **(strong_thresholds or {})}
    for kind, threshold in thresholds.items():
        if not 0 <= threshold <= 1:
            raise ValueError(f"strong threshold for {kind} must be between 0 and 1")
    real = schema.prepare(real, name="real")
    synth = schema.prepare(synth, name="synth")
    num, cat = list(schema.numerical), list(schema.categorical)

    rows: list[dict] = []
    if len(num) >= 2:
        rho_r = spearman_matrix(real[num].to_numpy())
        rho_s = spearman_matrix(synth[num].to_numpy())
        for i, j in combinations(range(len(num)), 2):
            rows.append(dict(a=num[i], b=num[j], kind="num_num", measure="spearman",
                             real=rho_r[i, j], synth=rho_s[i, j]))
    for a, b in combinations(cat, 2):
        rows.append(dict(a=a, b=b, kind="cat_cat", measure="cramers_v",
                         real=cramers_v(real[a], real[b]), synth=cramers_v(synth[a], synth[b])))
    for a in num:
        for b in cat:
            rows.append(dict(a=a, b=b, kind="num_cat", measure="eta",
                             real=correlation_ratio(real[b].to_numpy(), real[a].to_numpy()),
                             synth=correlation_ratio(synth[b].to_numpy(), synth[a].to_numpy())))

    pairs = pd.DataFrame(rows, columns=["a", "b", "kind", "measure", "real", "synth"])
    pairs = pairs.astype({"real": float, "synth": float})
    pairs["synth_undefined"] = pairs["real"].notna() & pairs["synth"].isna()
    pairs["synth_shortfall_skipped"] = False
    for pair in pairs.loc[pairs["synth_undefined"]].itertuples():
        numeric = [c for c in (pair.a, pair.b) if c in num]
        if numeric:
            n_synth = int(synth[numeric].notna().all(axis=1).sum())
            if n_synth < 2:
                n_real = int(real[numeric].notna().all(axis=1).sum())
                pairs.at[pair.Index, "synth_shortfall_skipped"] = plausible_observation_shortfall(
                    n_real, len(real), n_synth, len(synth),
                )
    penalized = pairs["synth_undefined"] & ~pairs["synth_shortfall_skipped"]
    synth_value = pairs["synth"].mask(penalized, 0.0)
    pairs["defined_abs_diff"] = (pairs["real"] - pairs["synth"]).abs()
    pairs["legacy_abs_diff"] = (pairs["real"] - synth_value).abs()
    pairs["association_status"] = np.select(
        [pairs["real"].isna(), pairs["synth_shortfall_skipped"], penalized],
        ["undefined_real", "plausible_shortfall", "undefined_synth"], default="valid",
    )
    pairs["abs_diff"] = pairs["legacy_abs_diff" if association_policy == "legacy" else "defined_abs_diff"]
    if strong_reference is None:
        pairs["selection_association"] = pairs["real"]
    else:
        selected = evaluate(strong_reference, strong_reference, schema, bins=bins,
                            strong_thresholds=thresholds).details["pairs"]
        by_pair = selected.set_index(["a", "b"])["real"]
        pairs["selection_association"] = [by_pair.loc[(a, b)] for a, b in zip(pairs.a, pairs.b, strict=True)]
    pairs["strong"] = pairs["selection_association"].abs() > pairs["kind"].map(thresholds).astype(float)

    tvd = []
    if not pairs.empty:
        codes_r, codes_s, sizes = _discretise(real, synth, schema, bins)
        tvd = [
            _joint_tvd(codes_r[a], codes_r[b], codes_s[a], codes_s[b], sizes[b])
            for a, b in zip(pairs["a"], pairs["b"], strict=True)
        ]
    pairs["pair_tvd"] = tvd

    scores = {}
    summary = []
    for suffix, subset in (("", pairs), ("_strong", pairs[pairs["strong"]])):
        for kind, label in (("num_num", "num_num_spearman_mae"),
                            ("cat_cat", "cat_cat_cramers_v_mae"),
                            ("num_cat", "num_cat_eta_mae")):
            scores[f"joint.{label}{suffix}"] = nanmean(subset.loc[subset["kind"] == kind, "abs_diff"])
        scores[f"joint.pair_tvd{suffix}"] = nanmean(subset["pair_tvd"])
    for kind in thresholds:
        of_kind = pairs[pairs["kind"] == kind]
        skipped = of_kind["synth_shortfall_skipped"]
        summary.append(
            dict(
                kind=kind,
                threshold=thresholds[kind],
                n_pairs=len(of_kind),
                n_strong=int(of_kind["strong"].sum()),
                n_skipped=int(skipped.sum()),
                n_strong_skipped=int((of_kind["strong"] & skipped).sum()),
                n_defined=int(of_kind["defined_abs_diff"].notna().sum()),
                n_undefined_synth=int(of_kind["synth_undefined"].sum()),
                n_strong_defined=int((of_kind["strong"] & of_kind["defined_abs_diff"].notna()).sum()),
                selection_source="real" if strong_reference is None else "reference",
                association_policy=association_policy,
            )
        )
    details = {"pairs": pairs, "strong_summary": pd.DataFrame(summary)}
    if coverage:
        details["joint_coverage"] = _coverage(pairs, real, synth, num)
    return MetricReport(scores=scores, details=details)
