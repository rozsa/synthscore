import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.metrics import copies

SCHEMA = ss.TableSchema(numerical=["x", "y"], categorical=["c"])


def _rows(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x": rng.normal(size=n), "y": rng.gamma(2, 1, n), "c": rng.choice(list("abc"), n),
    })


TRAIN, HOLDOUT, FRESH = _rows(800, 0), _rows(400, 1), _rows(800, 2)


def _check(synth, **options):
    report = ss.copies.evaluate(HOLDOUT, synth, SCHEMA, reference=TRAIN, **options)
    return report.scores, report.details["copies"].iloc[0]


def test_fresh_rows_score_near_zero():
    scores, found = _check(FRESH)
    assert scores["copies.exact_excess"] == 0
    assert scores["copies.near_excess"] < .04
    assert found["distance_ratio"] == pytest.approx(1, abs=.2)


def test_exact_copies_are_counted_in_proportion():
    scores, found = _check(TRAIN)
    assert scores["copies.exact_excess"] == 1
    assert found["distance_ratio"] == 0
    half, _ = _check(pd.concat([TRAIN.iloc[:400], FRESH.iloc[:400]]))
    assert half["copies.exact_excess"] == pytest.approx(.5)
    assert half["copies.near_excess"] == pytest.approx(.47, abs=.05)


def test_slightly_changed_copies_are_near_but_not_exact():
    changed = TRAIN.assign(x=TRAIN["x"] + 1e-4)
    scores, _ = _check(changed)
    assert scores["copies.exact_excess"] == 0
    assert scores["copies.near_excess"] > .9


def test_matches_that_fresh_rows_also_have_are_not_counted():
    schema = ss.TableSchema(categorical=["a", "b"])

    def draw(n, seed):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({name: rng.integers(0, 40, n) for name in ("a", "b")})

    train = draw(1500, 0)
    report = copies.evaluate(draw(1500, 1), draw(1500, 2), schema, reference=train)
    found = report.details["copies"].iloc[0]
    assert found["synth_exact_share"] > .4  # many rows repeat by chance
    assert report.scores["copies.exact_excess"] < .04
    copied = copies.evaluate(draw(1500, 1), train, schema, reference=train)
    # Even a full copy can only exceed the held-out rate by what that rate leaves.
    found = copied.details["copies"].iloc[0]
    assert found["synth_exact_share"] == 1
    assert copied.scores["copies.exact_excess"] == pytest.approx(1 - found["holdout_exact_share"])
    assert copied.scores["copies.exact_excess"] > .3


def test_scores_are_undefined_when_a_match_would_mean_nothing():
    schema = ss.TableSchema(categorical=["a", "b"])
    every = pd.DataFrame({"a": [0, 0, 1, 1] * 10, "b": [0, 1] * 20})
    report = copies.evaluate(every, every, schema, reference=every)
    assert all(np.isnan(value) for value in report.scores.values())
    one = copies.evaluate(HOLDOUT, TRAIN, ss.TableSchema(numerical=["x"]), reference=TRAIN)
    assert set(one.scores) == set(copies.SCORES)
    assert all(np.isnan(value) for value in one.scores.values())
    assert one.details["copies"].empty


def test_a_missing_value_matches_only_a_missing_value():
    schema = ss.TableSchema(numerical=["x", "y"])
    train = pd.DataFrame({"x": [np.nan, 0.0, 10.0], "y": [1.0, 5.0, 9.0]})
    holdout = pd.DataFrame({"x": [3.0, 7.0], "y": [2.0, 8.0]})

    def exact(rows):
        report = copies.evaluate(holdout, pd.DataFrame(rows), schema, reference=train)
        return report.details["copies"].iloc[0]["synth_exact_share"]

    assert exact({"x": [np.nan], "y": [1.0]}) == 1
    # Filling the gap with zero or a training median must not create a match.
    assert exact({"x": [0.0], "y": [1.0]}) == 0
    assert exact({"x": [5.0], "y": [1.0]}) == 0
    assert exact({"x": [np.nan], "y": [5.0]}) == 0


def test_distances_match_a_row_by_row_calculation_in_any_batch_size(monkeypatch):
    train, rows = TRAIN.iloc[:50], FRESH.iloc[:20]
    spread = {name: np.ptp(train[name]) for name in ("x", "y")}

    def distance(row, other):
        numbers = sum(abs(row[name] - other[name]) / spread[name] for name in spread)
        return (numbers + (row["c"] != other["c"])) / 3

    expected = [
        min(distance(row, other) for _, other in train.iterrows()) for _, row in rows.iterrows()
    ]
    for cells in (1, 120, 1_000_000):
        monkeypatch.setattr(copies, "_CELLS", cells)
        prepared = [SCHEMA.prepare(train), SCHEMA.prepare(rows)]
        (a, b), numerical = copies._encode(prepared, SCHEMA)
        np.testing.assert_allclose(copies._nearest(b, a, numerical), expected, atol=1e-11)


def test_results_repeat_and_ignore_row_order_and_index():
    first = _check(TRAIN.iloc[:300])
    assert first[0] == _check(TRAIN.iloc[:300])[0]
    shuffled = TRAIN.iloc[:300].sample(frac=1, random_state=3).set_axis(range(900, 1200))
    assert _check(shuffled)[0] == first[0]


def test_max_rows_limits_the_rows_scored_but_not_the_training_rows_searched():
    scores, found = _check(TRAIN, max_rows=100)
    assert (found["n_synth_scored"], found["n_holdout_scored"]) == (100, 100)
    assert scores["copies.exact_excess"] == 1  # every sampled copy is still found
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="max_rows"):
            _check(TRAIN, max_rows=bad)


def test_diagnose_checks_copies_only_when_given_training_rows():
    assert not set(copies.SCORES) & set(ss.diagnose(HOLDOUT, TRAIN, SCHEMA).scores)
    report = ss.diagnose(HOLDOUT, TRAIN, SCHEMA, reference=TRAIN)
    assert report.scores["copies.exact_excess"] == 1


def _split_tables(copy_training_rows):
    data = _rows(300, 4)
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    tables = []
    for (repeat, fold), rows in splits.groupby(["repeat", "fold"]):
        train = data.iloc[rows.loc[rows["part"] == "train", "row"]]
        sample = train if copy_training_rows else _rows(len(train), 10 + fold)
        tables.append(sample.assign(repeat=repeat, fold=fold, seed=0))
    return data, splits, pd.concat(tables, ignore_index=True)


def test_saved_samples_are_checked_against_held_out_rows_even_with_a_target():
    data, splits, copied = _split_tables(True)
    _, _, fresh = _split_tables(False)
    # A target that is itself a copy of the data must not become the baseline.
    target = pd.concat([data.assign(repeat=0, fold=fold) for fold in (0, 1)], ignore_index=True)
    for truth in (None, target):
        report = ss.evaluate_samples(
            data, {"copier": copied, "fresh": fresh}, SCHEMA, splits=splits, target=truth,
        )
        score = report.summary.query("metric == 'copies.exact_excess'").set_index("generator")["mean"]
        assert score["copier"] == 1
        assert score["fresh"] == 0


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("columns", [["x"], ["x", "y"]])
def test_both_reports_include_copy_checks_or_say_why_not(columns, tmp_path):
    pytest.importorskip("matplotlib")
    data, splits, copied = _split_tables(True)
    _, _, fresh = _split_tables(False)
    across = ss.evaluate_samples(
        data, {"copier": copied, "fresh": fresh}, ss.TableSchema(numerical=columns), splits=splits,
    )
    for write, report in (
        (ss.reporting.write_cross_validation_report, across),
        (ss.reporting.write_comparison_report, across.folds[0, 0]),
    ):
        assert write(report, tmp_path / "report.pdf").stat().st_size


def test_exact_copy_does_not_use_rounded_or_scaled_distances():
    schema = ss.TableSchema(numerical=['x'], categorical=['c'])
    train = pd.DataFrame({'x': [0., 1.], 'c': ['a', 'b']})
    holdout = pd.DataFrame({'x': [.4, .7], 'c': ['a', 'b']})
    synth = train.assign(x=train.x + 1e-13)
    row = copies.evaluate(holdout, synth, schema, reference=train).details['copies'].iloc[0]
    assert row.synth_exact_share == 0
    assert row.synth_near_share == 1
