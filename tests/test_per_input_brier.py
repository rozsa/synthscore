"""Checks for the per-input Brier score of categorical columns."""

import itertools

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.metrics import per_input
from synthscore.metrics.per_input import _brier, _brier_scale

SCHEMA = ss.TableSchema(categorical=["c"])
MIXED = ss.TableSchema(numerical=["y"], categorical=["c"])


def _frame(labels, keys, column="c"):
    return pd.DataFrame({column: labels}, index=keys)


def _plug_in_minus_bias(draws, outcome):
    """Independent form: squared error of the class rates, minus its estimated sampling variance."""
    draws = np.asarray(draws)
    m = draws.size
    classes = sorted(set(draws.tolist()) | {outcome})
    rate = np.array([(draws == k).mean() for k in classes])
    hit = np.array([k == outcome for k in classes], dtype=float)
    return float(((rate - hit) ** 2).sum() - (rate * (1 - rate)).sum() / (m - 1))


@pytest.mark.parametrize("draws, outcome", [
    (["a", "a", "b"], "a"),
    (["a", "a", "b"], "b"),
    (["a", "b", "c", "c", "c"], "d"),  # a class only the outcome has
    (["a", "a", "a", "a"], "b"),
    (["a", "b"], "a"),
])
def test_fair_brier_matches_its_definition(draws, outcome):
    assert _brier(np.array(draws, dtype=object), np.array([outcome], dtype=object)) == pytest.approx(
        _plug_in_minus_bias(draws, outcome)
    )


def test_fair_brier_hand_computed_value():
    # Draws a, a, b: class rates 2/3 and 1/3. Outcome a: plug-in (1/3)^2 + (1/3)^2 = 2/9.
    # Bias estimate: (2/3 * 1/3 + 1/3 * 2/3) / (3 - 1) = 2/9. The fair score is 0.
    draws = np.array(["a", "a", "b"], dtype=object)
    assert _brier(draws, np.array(["a"], dtype=object)) == pytest.approx(0.0)
    # Outcome b: plug-in (2/3)^2 + (2/3)^2 = 8/9, minus 2/9.
    assert _brier(draws, np.array(["b"], dtype=object)) == pytest.approx(6 / 9)


def test_fair_brier_needs_at_least_two_draws():
    assert np.isnan(_brier(np.array(["a"], dtype=object), np.array(["a"], dtype=object)))
    assert np.isnan(_brier(np.array([], dtype=object), np.array(["a"], dtype=object)))


def test_a_certain_correct_forecast_scores_zero_and_a_certain_wrong_one_two():
    same, other = np.array(["a"] * 6, dtype=object), np.array(["b"], dtype=object)
    assert _brier(same, np.array(["a"], dtype=object)) == 0.0
    assert _brier(same, other) == pytest.approx(2.0)


def test_the_score_averages_over_several_outcomes():
    draws = np.array(["a", "a", "b", "c"], dtype=object)
    singles = [_brier(draws, np.array([o], dtype=object)) for o in ("a", "b", "b")]
    assert _brier(draws, np.array(["a", "b", "b"], dtype=object)) == pytest.approx(np.mean(singles))


@pytest.mark.parametrize("m", [2, 3, 5])
def test_expected_score_is_exact_and_does_not_depend_on_the_number_of_draws(m):
    """Enumerate every possible set of m draws, so there is no sampling error.

    Truth p, outcome y ~ q. The expected Brier score of p against y is
    sum_y q_y sum_k (p_k - 1[y = k])^2 = 1 - 2 sum_k p_k q_k + sum_k p_k^2 for any m.
    """
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
    expected = 1 - 2 * (p * q).sum() + (p**2).sum()
    labels = np.array(["a", "b", "c"], dtype=object)
    total = 0.0
    for draws in itertools.product(range(3), repeat=m):
        weight = np.prod(p[list(draws)])
        total += weight * sum(
            q[y] * _brier(labels[list(draws)], np.array([labels[y]], dtype=object)) for y in range(3)
        )
    assert total == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("m", [2, 4])
def test_the_plug_in_score_is_biased_up_by_exactly_what_the_fair_score_removes(m):
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
    fair_expected = 1 - 2 * (p * q).sum() + (p**2).sum()
    plug_in = 0.0
    for draws in itertools.product(range(3), repeat=m):
        rate = np.bincount(draws, minlength=3) / m
        plug_in += np.prod(p[list(draws)]) * sum(q[y] * ((rate - np.eye(3)[y]) ** 2).sum() for y in range(3))
    assert plug_in - fair_expected == pytest.approx((p * (1 - p)).sum() / m, abs=1e-12)


def test_the_score_is_proper():
    # With outcomes from q, forecasting q has a lower expected score than forecasting anything else.
    rng = np.random.default_rng(1)
    q = np.array([0.6, 0.3, 0.1])
    outcomes = rng.choice(3, 6000, p=q).astype(object)
    best = np.mean([_brier(rng.choice(3, 20, p=q).astype(object), outcomes) for _ in range(300)])
    for other in ([0.3, 0.4, 0.3], [0.8, 0.1, 0.1], [1 / 3] * 3):
        worse = np.mean([_brier(rng.choice(3, 20, p=other).astype(object), outcomes) for _ in range(300)])
        assert worse > best


def test_scale_is_the_brier_score_of_the_training_class_rates():
    assert _brier_scale(pd.Series(["a"] * 6 + ["b"] * 3 + ["c"] * 1)) == pytest.approx(1 - 0.36 - 0.09 - 0.01)
    assert _brier_scale(pd.Series(["a"] * 5)) == 0.0
    assert _brier_scale(pd.Series([], dtype=object)) == 0.0


def test_scaled_score_is_one_for_a_generator_that_ignores_the_input():
    rng = np.random.default_rng(2)
    rates = np.array([0.5, 0.3, 0.2])
    names = np.array(["a", "b", "c"], dtype=object)
    reference = pd.DataFrame({"c": rng.choice(names, 5000, p=rates)})
    inputs = np.arange(300)
    target = _frame(rng.choice(names, 300, p=rates), inputs)
    draws = _frame(rng.choice(names, 300 * 40, p=rates), np.tile(inputs, 40))
    report = per_input.evaluate(target, draws, SCHEMA, reference=reference)
    assert report.scores["per_input.brier"] == pytest.approx(1.0, abs=0.06)


def test_scaled_score_separates_informed_from_uninformed_draws():
    rng = np.random.default_rng(3)
    names = np.array(["a", "b"], dtype=object)
    inputs = np.arange(200)
    truth = rng.choice(names, 200)
    reference = pd.DataFrame({"c": rng.choice(names, 4000)})
    target = _frame(truth, inputs)

    def draws(correct_share):
        flip = rng.random((30, 200)) > correct_share
        out = np.where(flip, np.where(truth == "a", "b", "a"), truth)
        return _frame(out.ravel(), np.tile(inputs, 30))

    scores = {s: per_input.evaluate(target, draws(s), SCHEMA, reference=reference).scores["per_input.brier"]
              for s in (1.0, 0.9, 0.5)}
    assert scores[1.0] == pytest.approx(0.0, abs=0.02)
    assert scores[1.0] < scores[0.9] < scores[0.5]
    assert scores[0.5] == pytest.approx(1.0, abs=0.1)


def test_row_order_labels_and_missing_values_follow_the_schema_conventions():
    reference = pd.DataFrame({"c": ["1", "2", "2", "<NA>", "1", "2"]})
    target = _frame([1, 2], ["u", "v"])
    # 1.0 is the label "1"; NaN is the missing level.
    synth = _frame([1.0, 1.0, 2.0, np.nan], ["u", "u", "v", "v"])
    scores = per_input.evaluate(target, synth, SCHEMA, reference=reference).scores
    # u: draws 1, 1 vs outcome 1 -> 0.
    # v: draws 2, <NA> vs outcome 2 -> 2 * 0.5 - 1 (the one pair differs) = 0.
    assert scores["per_input.brier"] == pytest.approx(0.0)
    shuffled = synth.iloc[[3, 0, 2, 1]]
    scores = per_input.evaluate(target, shuffled, SCHEMA, reference=reference).scores
    assert scores["per_input.brier"] == pytest.approx(0.0)
    wrong = _frame(["2", "2", "1", "1"], ["u", "u", "v", "v"])
    details = per_input.evaluate(target, wrong, SCHEMA, reference=reference).details
    raw = details["per_input_categorical"].iloc[0]
    assert raw["brier"] == pytest.approx(2.0)
    assert raw["n_scored_inputs"] == 2


def test_constant_training_columns_are_left_out_and_an_uncovered_score_is_undefined():
    target = pd.DataFrame({"y": [1.0, 2.0], "c": ["a", "a"]}, index=["u", "v"])
    synth = pd.DataFrame({"y": [1.0, 1.5, 2.0, 2.5], "c": ["a", "b", "a", "a"]}, index=["u", "u", "v", "v"])
    constant = pd.DataFrame({"y": [0.0, 1.0, 2.0], "c": ["a", "a", "a"]})
    report = per_input.evaluate(target, synth, MIXED, reference=constant)
    assert np.isnan(report.scores["per_input.brier"])
    assert np.isfinite(report.scores["per_input.crps"])
    row = report.details["per_input_categorical"].iloc[0]
    assert row["scale"] == 0.0 and np.isnan(row["brier_scaled"])
    varied = constant.assign(c=["a", "b", "a"])
    assert np.isfinite(per_input.evaluate(target, synth, MIXED, reference=varied).scores["per_input.brier"])


def test_tables_without_categorical_columns_are_unchanged():
    reference = pd.DataFrame({"y": [0.0, 2.0, 4.0, 6.0]})
    target = pd.DataFrame({"y": [1.0, 2.0]}, index=["a", "b"])
    synth = pd.DataFrame({"y": [0.0, 1.0, 4.0, 2.0]}, index=["a", "a", "b", "b"])
    report = per_input.evaluate(target, synth, ss.TableSchema(numerical=["y"]), reference=reference)
    assert np.isnan(report.scores["per_input.brier"])
    assert report.details["per_input_categorical"].empty
    assert list(report.details["per_input_categorical"].columns) == [
        "column", "n_scored_inputs", "brier", "scale", "brier_scaled"]


def test_score_is_registered_with_its_direction_and_reaches_the_summary_specs():
    spec = per_input.SCORES["per_input.brier"]
    assert spec.better == "lower" and spec.ideal == 0.0
    scored = per_input.evaluate(
        pd.DataFrame({"c": ["a", "b"]}, index=[0, 1]),
        pd.DataFrame({"c": ["a", "a", "b", "b"]}, index=[0, 0, 1, 1]), SCHEMA,
        reference=pd.DataFrame({"c": ["a", "b"]}),
    )
    assert set(scored.scores) <= set(per_input.SCORES)


def _arms(rng, n=150, m=30):
    names = np.array(["a", "b", "c"], dtype=object)
    inputs = np.arange(n)
    truth = rng.choice(names, n)
    reference = pd.DataFrame({"c": rng.choice(names, 3000), "y": rng.normal(size=3000)})
    target = pd.DataFrame({"c": truth, "y": rng.normal(size=n)}, index=inputs)

    def draws(correct):
        keep = rng.random((m, n)) < correct
        labels = np.where(keep, truth, rng.choice(names, (m, n)))
        return pd.DataFrame({"c": labels.ravel(), "y": rng.normal(size=m * n)}, index=np.tile(inputs, m))

    return target, reference, draws


def _brier_row(table):
    keep = (table["column"] == "c") & (table["metric"] == "brier") & (table["slice"] == "all")
    return table[keep].iloc[0]


def test_compare_reports_the_brier_delta_with_an_interval_and_the_better_arm_wins():
    rng = np.random.default_rng(4)
    target, reference, draws = _arms(rng)
    good, poor = draws(0.9), draws(0.4)
    table = per_input.compare(target, good, poor, MIXED, reference=reference)
    row = _brier_row(table)
    assert row["delta"] < 0 and row["ci_upper"] < 0
    assert row["n_paired"] == len(target)
    assert row["candidate"] < row["baseline"]
    details = per_input.evaluate(target, good, MIXED, reference=reference).details
    assert row["candidate"] == pytest.approx(details["per_input_categorical"]["brier_scaled"].iloc[0])
    swapped = per_input.compare(target, poor, good, MIXED, reference=reference)
    flipped = _brier_row(swapped)
    assert flipped["delta"] == pytest.approx(-row["delta"])


def test_compare_gives_no_brier_row_for_a_constant_training_column_and_accepts_unequal_draw_counts():
    rng = np.random.default_rng(5)
    target, reference, draws = _arms(rng)
    fewer = draws(0.8).iloc[: 2 * len(target)]
    table = per_input.compare(target, draws(0.8), fewer, MIXED, reference=reference)
    assert ((table["column"] == "c") & (table["metric"] == "brier")).any()
    constant = reference.assign(c="a")
    table = per_input.compare(target, draws(0.8), draws(0.5), MIXED, reference=constant)
    assert not ((table["column"] == "c") & (table["metric"] == "brier")).any()


def _people(n=400):
    person = np.arange(n) % 2
    colour = np.where(np.random.default_rng(0).random(n) < np.where(person == 0, 0.9, 0.1), "red", "blue")
    return pd.DataFrame({"person": person, "c": colour})


def _samples(data, splits, rates, draws=40, seed=0):
    """One sample table per input set, as a user's generation script would write it."""
    rng = np.random.default_rng(seed)
    frames = []
    for (repeat, fold), rows in splits.groupby(["repeat", "fold"], sort=False):
        held = rows.loc[rows["part"] == "holdout", "row"].to_numpy()
        person = data["person"].to_numpy()[held]
        red = rng.random((draws, len(held))) < np.asarray(rates)[person]
        frames.append(pd.DataFrame({
            "c": np.where(red, "red", "blue").ravel(), "repeat": repeat, "fold": fold, "seed": 0,
            "row": np.tile(held, draws),
        }))
    return pd.concat(frames, ignore_index=True)


def test_evaluate_samples_catches_a_model_with_correct_overall_class_rates():
    data = _people()
    splits = ss.make_splits(len(data), folds=4, repeats=1, stratify=data["person"])
    samples = {
        "right": _samples(data, splits, [0.9, 0.1]),
        "swapped": _samples(data, splits, [0.1, 0.9], seed=1),
    }
    report = ss.evaluate_samples(
        data[["c"]], samples, ss.TableSchema(categorical=["c"]), splits=splits, per_input=True,
    )
    mean = report.summary.set_index(["generator", "metric"])["mean"]
    assert mean["right", "per_input.brier"] < 0.6
    assert mean["swapped", "per_input.brier"] > 1.4  # worse than ignoring the input
    # Pooled class frequencies look the same for both.
    metrics = mean.index.get_level_values("metric").unique()
    pooled = [name for name in metrics if name.startswith("marginal.cat")]
    assert pooled
    for name in pooled:
        assert abs(mean["swapped", name] - mean["right", name]) < 0.1


def test_compare_gives_each_model_its_own_student_interval_over_the_matched_inputs():
    from scipy.stats import t

    # Two identical draws per input, so the CRPS of an input is |draw - outcome| / sd(reference), exactly.
    outcome = np.array([0.0, 1.0, 2.0, 4.0, 7.0])
    reference = pd.DataFrame({"y": [-1.0, 1.0]})  # sd 1 (ddof=0)
    candidate_draw = np.array([0.5, 1.0, 3.0, 4.0, 5.0])
    baseline_draw = np.array([1.0, 3.0, 2.0, 1.0, 6.0])
    index = np.arange(5)
    target = pd.DataFrame({"y": outcome}, index=index)
    arms = [
        pd.DataFrame({"y": np.repeat(draw, 2)}, index=np.repeat(index, 2))
        for draw in (candidate_draw, baseline_draw)
    ]
    schema = ss.TableSchema(numerical=["y"])
    table = per_input.compare(target, *arms, schema, reference=reference, confidence=0.9)
    row = table[(table["metric"] == "crps") & (table["slice"] == "all")].iloc[0]

    def interval(scores):
        half = t.ppf(0.95, len(scores) - 1) * scores.std(ddof=1) / np.sqrt(len(scores))
        return scores.mean() - half, scores.mean() + half

    mine, theirs = np.abs(candidate_draw - outcome), np.abs(baseline_draw - outcome)
    assert row["candidate"] == pytest.approx(mine.mean())
    assert (row["candidate_ci_lower"], row["candidate_ci_upper"]) == pytest.approx(interval(mine))
    assert (row["baseline_ci_lower"], row["baseline_ci_upper"]) == pytest.approx(interval(theirs))
    assert (row["ci_lower"], row["ci_upper"]) == pytest.approx(interval(mine - theirs))


def test_overlapping_own_intervals_do_not_make_a_consistent_difference_insignificant():
    # Inputs differ a lot in difficulty, but the baseline is worse by the same amount on every one of them.
    outcome = np.arange(8, dtype=float)
    easy_to_hard = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    index = np.arange(8)
    target = pd.DataFrame({"y": outcome}, index=index)

    def make(error):
        return pd.DataFrame({"y": np.repeat(outcome + error, 2)}, index=np.repeat(index, 2))

    table = per_input.compare(
        target, make(easy_to_hard), make(easy_to_hard + 0.3), ss.TableSchema(numerical=["y"]),
        reference=pd.DataFrame({"y": [-1.0, 1.0]}),
    )
    row = table[(table["metric"] == "crps") & (table["slice"] == "all")].iloc[0]
    assert row["candidate_ci_upper"] > row["baseline_ci_lower"]  # the models' own intervals overlap
    assert row["ci_upper"] < 0  # yet the paired difference clearly favours the candidate


def test_own_intervals_are_undefined_with_fewer_than_two_matched_inputs():
    target = pd.DataFrame({"y": [0.0, 1.0]}, index=["a", "b"])
    draws = pd.DataFrame({"y": [0.0, 0.0, 1.0, 1.0]}, index=list("aabb"))
    table = per_input.compare(
        target, draws, draws, ss.TableSchema(numerical=["y"]), reference=target, slices={"one": ["a"]},
    )
    one = table[(table["metric"] == "crps") & (table["slice"] == "one")].iloc[0]
    assert np.isnan([one["candidate_ci_lower"], one["baseline_ci_upper"]]).all()
