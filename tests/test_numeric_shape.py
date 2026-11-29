"""Checks for directional numeric shape diagnostics."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, numeric_shape

SCHEMA = TableSchema(numerical=["x"])


def test_detects_depleted_upper_tail_with_same_median_and_range():
    real = pd.DataFrame({"x": np.arange(-100, 101)})
    synth = real.assign(x=real["x"].mask(real["x"].between(80, 99), 75))
    report = numeric_shape.evaluate(real, synth, SCHEMA, quantiles=(0.1, 0.5, 0.9))
    quantiles = report.details["quantiles"].set_index("quantile")
    assert quantiles.loc[0.5, "gap"] == 0
    assert quantiles.loc[0.9, "gap"] == -5
    assert report.scores["numeric_shape.lower_tail_gap"] == 0
    assert report.scores["numeric_shape.upper_tail_gap"] == pytest.approx(19 / 201)
    upper = report.details["tails"].query("side == 'upper'").iloc[0]
    assert upper["gap"] < 0


def test_tied_reference_cutoffs_are_counted_once_and_nulls_excluded():
    reference = pd.DataFrame({"x": [0, 0, 4, 10, 20]})
    real = pd.DataFrame({"x": [-3, 4, 5, 9]})
    synth = pd.DataFrame({"x": [1, 1, 2, 9, np.nan]})
    report = numeric_shape.evaluate(real, synth, SCHEMA, reference=reference, quantiles=(0.1, 0.2, 0.4))
    tails = report.details["tails"]
    assert tails["cutoff"].tolist() == pytest.approx([0, 0, 2.4])
    assert tails["n_valid_synth"].tolist() == [4, 4, 4]
    assert tails["gap"].tolist() == pytest.approx([-0.25, -0.25, 0.5])
    assert report.scores["numeric_shape.lower_tail_gap"] == pytest.approx(0.375)
    assert np.isnan(report.scores["numeric_shape.upper_tail_gap"])


def test_undefined_comparisons_and_median_only():
    real = pd.DataFrame({"x": [0, 1, 2]})
    synth = real.assign(x=np.nan)
    report = numeric_shape.evaluate(real, synth, SCHEMA)
    assert report.details["quantiles"]["gap"].isna().all()
    assert all(np.isnan(score) for score in report.scores.values())
    report = numeric_shape.evaluate(real, real, SCHEMA, quantiles=(0.5,))
    assert report.details["tails"].empty
    assert np.isnan(report.scores["numeric_shape.lower_tail_gap"])
    assert np.isnan(report.scores["numeric_shape.upper_tail_gap"])
    assert report.scores["numeric_shape.asymmetry_gap"] == 0


def test_asymmetry_detects_a_reversal_and_ignores_location_and_scale():
    real = pd.DataFrame({"x": np.arange(101) ** 2})
    reflected = numeric_shape.evaluate(real, -real, SCHEMA)
    row = reflected.details["asymmetry"].iloc[0]
    assert row["real"] == pytest.approx(0.45)
    assert row["synth"] == pytest.approx(-0.45)
    assert row["gap"] == pytest.approx(-0.9)
    assert reflected.scores["numeric_shape.asymmetry_gap"] == pytest.approx(0.9)

    shifted = numeric_shape.evaluate(real, 3 * real + 10, SCHEMA)
    assert shifted.scores["numeric_shape.asymmetry_gap"] == pytest.approx(0)


def test_collapsed_quantile_width_has_no_asymmetry_value():
    real = pd.DataFrame({"x": [0, 1, 2, 4]})
    report = numeric_shape.evaluate(real, real.assign(x=2), SCHEMA)
    assert np.isnan(report.details["asymmetry"].loc[0, "synth"])
    assert np.isnan(report.scores["numeric_shape.asymmetry_gap"])
    assert report.scores["numeric_shape.upper_tail_gap"] > 0
