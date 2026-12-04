"""Score the predicted distribution of each individual input.

The other metrics pool all rows, so a generator can match the overall
distribution while being wrong for every input. These scores need several
generated draws per input. Both tables are matched to inputs through their
index: each row's label names the input it was drawn for.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import t

from ..schema import TableSchema
from ._base import MetricReport, ScoreSpec
from ._point_mass_transform import _frequent_atoms

__all__ = ["SCORES", "compare", "evaluate"]

SCORES: dict[str, ScoreSpec] = {
    spec.name: spec
    for spec in (
        ScoreSpec("per_input.crps", 0.0, "lower", (0.0, np.inf),
                  "mean over numerical columns and inputs of the CRPS / sd(training)"),
        ScoreSpec("per_input.brier", 0.0, "lower", (-np.inf, np.inf),
                  "mean over categorical columns and inputs of the fair Brier score "
                  "/ (1 - sum of squared training class rates)"),
        ScoreSpec("per_input.atom_error", 0.0, "lower", (0.0, 1.0),
                  "mean |synth - target| rate of each training point mass, input by input"),
        ScoreSpec("per_input.energy", 0.0, "lower", (0.0, np.inf),
                  "mean fair energy score of jointly predicted numerical columns"),
        ScoreSpec("per_input.variogram", 0.0, "lower", (-np.inf, np.inf),
                  "mean bias-corrected variogram score of jointly predicted numerical columns"),
    )
}


def _crps(draws: np.ndarray, outcomes: np.ndarray) -> float:
    """CRPS of the draws, averaged over observed outcomes for one input.

    The spread term uses distinct pairs only, so the expected score does not
    depend on the number of draws.
    """
    ordered = np.sort(draws)
    size = ordered.size
    weights = 2 * np.arange(size) - size + 1
    half_spread = weights @ ordered / (size * (size - 1))
    return float(np.abs(outcomes[:, None] - ordered).mean() - half_spread)


_CATEGORICAL_FIELDS = ["column", "n_scored_inputs", "brier", "scale", "brier_scaled"]


def _brier(draws: np.ndarray, outcomes: np.ndarray) -> float:
    """Fair multiclass Brier score of the draws, averaged over observed outcomes for one input.

    With class probabilities ``p`` and an outcome ``y``, the Brier score
    ``sum_k (p_k - 1[y = k])^2`` equals ``2 P(X != y) - P(X != X')`` for independent
    draws ``X, X'`` from ``p``: twice the energy score under the 0-1 distance. The
    spread term uses distinct pairs only, as :func:`_crps` does. The plug-in
    score of the draws' class rates is biased upward by ``sum_k p_k (1 - p_k) / m``
    and this form removes that, so its expected value does not depend on the number
    of draws ``m``. Classes are never enumerated: a class that only the draws
    (or only the outcome) contain needs no special handling. Fewer than two draws
    leaves the score undefined, as for :func:`_crps`.
    """
    size = draws.size
    if size < 2:
        return float("nan")
    _, counts = np.unique(draws, return_counts=True)
    spread = (size * size - np.square(counts).sum()) / (size * (size - 1))
    return float(np.mean([2 * (1 - (draws == outcome).mean()) - spread for outcome in outcomes]))


def _brier_scale(training: pd.Series) -> float:
    """Brier score of forecasting the training class rates, ``1 - sum_k pi_k^2``.

    A generator that draws each input independently from the training rates scores
    exactly this in expectation, so a scaled score of 1 means no information
    beyond the marginal. It is zero when the training column has one level, and
    such columns are left out, as constant numeric columns are for CRPS.
    """
    rates = training.value_counts(normalize=True).to_numpy()
    return float(1.0 - np.square(rates).sum()) if rates.size else 0.0


def _labels_by_input(values: pd.Series) -> dict:
    """The observed category labels for each input (missing is a level of its own)."""
    return {key: group.to_numpy(dtype=object) for key, group in values.groupby(level=0, sort=False)}


def _categorical_profile(column: str, training: pd.Series, outcomes: dict, draws: dict) -> dict:
    """Fair Brier score of one categorical column, raw and scaled by the training rates."""
    scored = [key for key, values in outcomes.items() if values.size]
    scale = _brier_scale(training)
    if scored and any(draws[key].size < 2 for key in scored):
        raw = float("nan")
    else:
        raw = float(np.mean([_brier(draws[key], outcomes[key]) for key in scored])) if scored else np.nan
    return {
        "column": column,
        "n_scored_inputs": len(scored),
        "brier": raw,
        "scale": scale,
        "brier_scaled": raw / scale if scored and scale > 0 and np.isfinite(raw) else np.nan,
    }


def _prepare(table: pd.DataFrame, schema: TableSchema, name: str) -> pd.DataFrame:
    """Validate a table, keeping the index that names each row's input."""
    index = table.index.to_flat_index()
    return schema.prepare(table, name=name).set_axis(index, axis=0)


def _by_input(values: pd.Series) -> dict:
    """The observed values for each input."""
    result = {}
    for key, group in values.groupby(level=0, sort=False):
        array = group.to_numpy()
        result[key] = array[np.isfinite(array)]
    return result


def _column_scores(
    training: np.ndarray, outcomes: dict, draws: dict, min_mass: float,
) -> tuple[float | None, float | None]:
    """CRPS and point-mass error for one column.

    None means the score does not apply to this column. That depends only on the
    training and target values, so every generator is averaged over the same
    columns. NaN means it applies, but this generator cannot be scored.
    """
    scored = [key for key, values in outcomes.items() if values.size]
    if not scored:
        return None, None
    values, frequency = np.unique(training, return_counts=True)
    atoms = values[_frequent_atoms(frequency, min_mass)] if values.size else values
    scale = training.std() if training.size else 0.0
    has_crps = scale > 0
    # One outcome per input says too little about that input's rate.
    has_atoms = atoms.size > 0 and all(outcomes[key].size >= 2 for key in scored)

    if any(draws[key].size < 2 for key in scored):
        return np.nan if has_crps else None, np.nan if has_atoms else None
    crps = np.mean([_crps(draws[key], outcomes[key]) for key in scored]) / scale if has_crps else None
    error = None
    if has_atoms:
        error = float(np.mean([
            abs((draws[key] == atom).mean() - (outcomes[key] == atom).mean())
            for key in scored for atom in atoms
        ]))
    return crps, error


def _rank_tails(outcomes: dict, draws: dict) -> dict:
    """Compute lower and upper predictive rank mass by input."""
    tails = {}
    for key, observed in outcomes.items():
        ordered = np.sort(draws[key])
        if not observed.size or ordered.size < 2:
            continue
        # Integrate over tie-breaking and jitter within each discrete rank.
        # Exchangeable observations and draws give a uniform rank on [0, 1].
        lo = np.searchsorted(ordered, observed, side="left") / (ordered.size + 1)
        hi = (np.searchsorted(ordered, observed, side="right") + 1) / (ordered.size + 1)
        lower = ((0.2 - lo) / (hi - lo)).clip(0, 1)
        upper = ((hi - 0.8) / (hi - lo)).clip(0, 1)
        tails[key] = (lower.mean(), upper.mean())
    return tails


def _rank_profile(column: str, outcomes: dict, draws: dict) -> dict:
    tails = _rank_tails(outcomes, draws)
    lower_rate, upper_rate = np.mean(list(tails.values()), axis=0) if tails else (np.nan, np.nan)
    return {
        "column": column,
        "n_observed_inputs": sum(bool(values.size) for values in outcomes.values()),
        "n_scored_inputs": len(tails),
        "lower_rate": lower_rate,
        "upper_rate": upper_rate,
        "tail_excess": lower_rate + upper_rate - 0.4,
        "tail_imbalance": upper_rate - lower_rate,
    }


def _joint_scores(
    target: pd.DataFrame, synth: pd.DataFrame, reference: pd.DataFrame,
) -> pd.DataFrame:
    """Score jointly observed numerical columns, keeping input coverage."""
    scale = reference.std(ddof=0)
    scale = scale[np.isfinite(scale) & (scale > 0)]
    fields = ["n_outcomes", "n_draws", "energy", "variogram"]
    if len(scale) < 2:
        return pd.DataFrame(columns=fields).rename_axis("input")

    center = reference[scale.index].mean()
    target_z = (target[scale.index] - center) / scale
    synth_z = (synth[scale.index] - center) / scale
    draws_by_input = {
        key: group.dropna().to_numpy() for key, group in synth_z.groupby(level=0, sort=False)
    }
    left, right = np.triu_indices(len(scale), k=1)
    records = []
    keys = []
    for key, group in target_z.groupby(level=0, sort=False):
        outcomes = group.dropna().to_numpy()
        draws = draws_by_input[key]
        n = len(draws)
        energy = variogram = np.nan
        if len(outcomes) and n >= 2:
            energy = cdist(outcomes, draws).mean() - pdist(draws).sum() / (n * (n - 1))
            outcome_gaps = np.sqrt(np.abs(outcomes[:, left] - outcomes[:, right]))
            draw_gaps = np.sqrt(np.abs(draws[:, left] - draws[:, right]))
            squared_error = (outcome_gaps - draw_gaps.mean(axis=0)) ** 2
            variogram = (squared_error - draw_gaps.var(axis=0, ddof=1) / n).mean()
        keys.append(key)
        records.append((len(outcomes), n, energy, variogram))
    return pd.DataFrame(records, columns=fields, index=pd.Index(keys, name="input", tupleize_cols=False))


def _average(values: list[float | None]) -> float:
    """Average over the columns a score applies to. One failure leaves it undefined."""
    applicable = [value for value in values if value is not None]
    return float(np.mean(applicable)) if applicable else float("nan")


def _validate_draws(target: pd.DataFrame, synth: pd.DataFrame) -> None:
    counts = synth.index.value_counts()
    if set(counts.index) != set(target.index):
        raise ValueError("target and synth must be indexed by the same input labels")
    if counts.nunique() != 1 or counts.iloc[0] < 2:
        raise ValueError("every input needs the same number of generated rows, at least two")


def evaluate(
    target: pd.DataFrame,
    synth: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    min_mass: float = 0.05,
) -> MetricReport:
    """Compare generated draws with target outcomes, input by input.

    ``target`` and ``synth`` are indexed by input label. Every input needs the
    same number of generated rows, at least two. ``target`` may hold one observed
    outcome per input, as a holdout does, or many draws from a true process.

    ``per_input.crps`` is a proper score of each input's predicted distribution:
    lower is better, and its ideal of zero is only reachable for outcomes that
    are certain. It is scaled by the standard deviation of ``reference``, so the
    scale does not change with the target. Columns that are constant in
    ``reference`` are left out.

    ``per_input.brier`` is the same kind of score for categorical columns: the
    multiclass Brier score of each input's class frequencies among its draws,
    in its fair form (see :func:`_brier`), which does not depend on the number
    of draws, divided by the Brier score of the training class rates. A value of
    1 means the draws carry no more information about the outcome than the
    marginal class rates do. Missing is a level of its own, as everywhere in the
    library. Columns with one training level are left out. Per-column raw and
    scaled scores are in the ``per_input_categorical`` table. A correct
    stochastic generator scores above zero when outcomes are uncertain.

    ``per_input.atom_error`` covers point masses that make up at least
    ``min_mass`` of ``reference``, in columns where every input has at least two
    target outcomes. Rates are estimated from the rows supplied, so even a
    correct generator scores above zero.

    Which columns each score covers depends only on ``reference`` and
    ``target``. Missing values are ignored, but if a covered column has any
    scored input with fewer than two observed draws, the whole score is
    undefined for this generator. A score that covers no column is undefined.

    The joint energy and variogram scores use complete numerical vectors
    over at least two columns with positive training standard deviations.
    Each column is centered and scaled on the reference. Energy uses
    Euclidean distance and distinct draw pairs. The variogram averages
    squared errors of square-root absolute differences over column pairs,
    subtracting the sample variance of each predicted difference divided
    by the number of draws. With independent draws, this removes the
    finite-ensemble bias. The corrected variogram may be negative in a
    finite sample. Lower expected scores are better for both. A correct
    stochastic generator can score above zero on realized outcomes.

    The `per_input_joint` table lists scores and complete-vector counts per
    input. The aggregate weights inputs equally. If any input with a
    complete target outcome lacks two complete draws, both aggregates are
    undefined for that generator.

    The `per_input_calibration` table gives predictive rank mass in the
    bottom and top fifths, with an expected rate of 0.2 each under
    exchangeability. Positive tail excess can indicate insufficient spread.
    Negative excess can indicate excess spread. Positive tail imbalance means
    more observations fall above predictions than below. Location errors can
    also affect tail excess. These are descriptive estimates among inputs
    with observed outcomes and at least two usable draws. Pooled calibration
    can hide failures in individual inputs.
    """
    _validate_draws(target, synth)
    target = _prepare(target, schema, "real")
    synth = _prepare(synth, schema, "synth")
    reference = schema.prepare(reference, name="reference")

    results = []
    profiles = []
    for column in schema.numerical:
        outcomes = _by_input(target[column])
        draws = _by_input(synth[column])
        results.append(_column_scores(reference[column].dropna().to_numpy(), outcomes, draws, min_mass))
        profiles.append(_rank_profile(column, outcomes, draws))
    categorical = []
    for column in schema.categorical:
        profile = _categorical_profile(
            column, reference[column], _labels_by_input(target[column]), _labels_by_input(synth[column]),
        )
        categorical.append(profile)
    covered = [row for row in categorical if row["scale"] > 0 and row["n_scored_inputs"] > 0]
    scores = {
        "per_input.crps": _average([crps for crps, _ in results]),
        "per_input.brier": (
            float(np.mean([row["brier_scaled"] for row in covered])) if covered else float("nan")
        ),
        "per_input.atom_error": _average([error for _, error in results]),
    }
    joint = _joint_scores(target, synth, reference[list(schema.numerical)])
    applicable = joint.loc[joint["n_outcomes"] > 0]
    for metric in ("energy", "variogram"):
        scores[f"per_input.{metric}"] = float(applicable[metric].mean(skipna=False))
    return MetricReport(scores=scores, details={
        "per_input_calibration": pd.DataFrame(profiles),
        "per_input_categorical": pd.DataFrame(categorical, columns=_CATEGORICAL_FIELDS),
        "per_input_joint": joint,
    })



def _mean_interval(values: pd.Series, confidence: float) -> tuple[float, float]:
    """Student interval of the mean of per-input scores; undefined for fewer than two inputs."""
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    half_width = t.ppf((1 + confidence) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return values.mean() - half_width, values.mean() + half_width


def _comparison_rows(
    target: pd.DataFrame, draws: pd.DataFrame, reference: pd.DataFrame, categorical: Mapping[str, float],
) -> dict:
    rows = {}
    for column, scale in categorical.items():
        outcomes, predictions = _labels_by_input(target[column]), _labels_by_input(draws[column])
        rows[column, "brier"] = {
            key: (
                _brier(predictions[key], values) / scale
                if predictions[key].size >= 2 else np.nan
            )
            for key, values in outcomes.items() if values.size
        }
    for column in reference:
        outcomes = _by_input(target[column])
        predictions = _by_input(draws[column])
        tails = _rank_tails(outcomes, predictions)
        observed = {key for key, values in outcomes.items() if values.size}
        scale = reference[column].std(ddof=0)
        if np.isfinite(scale) and scale > 0:
            rows[column, "crps"] = {
                key: _crps(predictions[key], values) / scale if predictions[key].size >= 2 else np.nan
                for key, values in outcomes.items() if key in observed
            }
        rows[column, "tail_excess"] = {
            key: sum(tails[key]) - 0.4 if key in tails else np.nan for key in observed
        }
        rows[column, "tail_imbalance"] = {
            key: tails[key][1] - tails[key][0] if key in tails else np.nan for key in observed
        }
    joint = _joint_scores(target, draws, reference)
    joint = joint.loc[joint["n_outcomes"] > 0]
    for metric in ("energy", "variogram"):
        rows[None, metric] = joint[metric].to_dict()
    return {key: pd.Series(values, dtype=float) for key, values in rows.items()}


def compare(
    target: pd.DataFrame,
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    schema: TableSchema,
    *,
    reference: pd.DataFrame,
    slices: Mapping[str, Collection] | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compare predictive scores on the same target inputs.

    Draw frames follow :func:`evaluate` and may have different ensemble sizes.
    Optional named slices contain target input labels. Every mean uses the
    inputs scorable in both arms. Support columns show exclusions in each arm.
    Deltas are candidate minus baseline. Negative CRPS, scaled Brier, energy and
    variogram deltas favor the candidate. Tail deltas measure signed calibration shifts;
    each arm's aggregate tail excess and imbalance have a target of zero.

    Approximate pointwise Student intervals use per-input paired differences.
    They assume independent inputs and condition on the supplied ensembles and
    reference. They do not adjust across metrics or slices. Slices chosen on the
    evaluation data are exploratory. Slice labels must be distinct from "all".

    ``candidate_ci_lower`` and its three siblings give the same kind of interval
    for each model's own mean score over the matched inputs. Both models are
    scored on the same inputs, and inputs differ in difficulty for both, so the
    two scores usually move together across inputs. Then the paired interval
    is narrower than either own interval, and overlapping own intervals do not
    mean the models are indistinguishable. The paired ``ci_lower`` and
    ``ci_upper`` of the difference are the interval to read for that question.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    for draws in (candidate, baseline):
        _validate_draws(target, draws)
    input_labels = set(target.index)
    slices = {} if slices is None else slices
    if "all" in slices or any(not set(labels) <= input_labels for labels in slices.values()):
        raise ValueError("slices must use known input labels and reserve the name 'all'")

    observed = _prepare(target, schema, "real")
    prepared = schema.prepare(reference, name="reference")
    ref = prepared[list(schema.numerical)]
    scales = {column: _brier_scale(prepared[column]) for column in schema.categorical}
    scales = {column: scale for column, scale in scales.items() if scale > 0}
    candidate_rows = _comparison_rows(observed, _prepare(candidate, schema, "candidate"), ref, scales)
    baseline_rows = _comparison_rows(observed, _prepare(baseline, schema, "baseline"), ref, scales)
    records = []
    for name, labels in {"all": input_labels, **slices}.items():
        for column, metric in candidate_rows:
            label = (column, metric)
            left = candidate_rows[label]
            right = baseline_rows[label]
            use = left.index.isin(labels)
            left, right = left[use], right[use]
            differences = (left - right).dropna()
            n = len(differences)
            delta = differences.mean()
            half_width = (
                t.ppf((1 + confidence) / 2, n - 1) * differences.std(ddof=1) / np.sqrt(n)
                if n >= 2 else np.nan
            )
            matched = differences.index
            candidate_lower, candidate_upper = _mean_interval(left.loc[matched], confidence)
            baseline_lower, baseline_upper = _mean_interval(right.loc[matched], confidence)
            records.append(dict(
                slice=name, column=column, metric=metric, n_inputs=len(set(labels)),
                n_candidate=left.count(), n_baseline=right.count(), n_paired=n,
                candidate=left.loc[matched].mean(), baseline=right.loc[matched].mean(),
                delta=delta, ci_lower=delta - half_width, ci_upper=delta + half_width,
                candidate_ci_lower=candidate_lower, candidate_ci_upper=candidate_upper,
                baseline_ci_lower=baseline_lower, baseline_ci_upper=baseline_upper,
            ))
    return pd.DataFrame.from_records(records)
