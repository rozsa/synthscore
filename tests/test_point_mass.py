"""Regression checks for numeric point-mass diagnostics."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, point_mass

SCHEMA = TableSchema(numerical=["x"])


@pytest.mark.parametrize(("direction", "side"), [(1, "floor"), (-1, "cap")])
def test_measures_lost_mass_smearing_and_leakage(direction, side):
    reference = pd.DataFrame({"x": [0, 0, 0, 4]}).mul(direction)
    real = pd.DataFrame({"x": [0, 0, 2, 4]}).mul(direction)
    synth = pd.DataFrame({"x": [0, 0.2, -0.2, 4, np.nan]}).mul(direction)
    report = point_mass.evaluate(real, synth, SCHEMA, reference=reference)
    row = report.details["spikes"].iloc[0]
    assert row["side"] == side
    assert row["reference_mass"] == 0.75
    assert row["n_valid_synth"] == 4
    assert row["mass_gap"] == -0.25
    assert row["retention"] == 0.5
    assert report.scores == {
        "point_mass.mass_gap": 0.25,
        "point_mass.excess_smear": 0.5,
        "point_mass.excess_leakage": 0.25,
    }


def test_reference_controls_tolerance_and_spike_selection():
    reference = pd.DataFrame({"x": [-4, 0, 0, 0, 4]})
    real = pd.DataFrame({"x": [0, 2, 2, 2]})
    synth = pd.DataFrame({"x": [0.1, 0.1, 2, 2]})
    report = point_mass.evaluate(real, synth, SCHEMA, reference=reference, tolerance=0.05)
    row = report.details["spikes"].iloc[0]
    assert row["atom"] == 0
    assert row["side"] == "interior"
    assert row["retention"] == 2
    assert np.isnan(report.scores["point_mass.excess_leakage"])


def test_constant_and_empty_observations():
    real = pd.DataFrame({"x": [0.1, 0.1, 0.1]})
    report = point_mass.evaluate(real, real.assign(x=8), SCHEMA)
    assert report.scores["point_mass.mass_gap"] == 1
    assert report.details["spikes"].loc[0, "band_width"] == 0
    assert np.isnan(report.scores["point_mass.excess_smear"])
    assert np.isnan(report.scores["point_mass.excess_leakage"])
    report = point_mass.evaluate(real, real.assign(x=np.nan), SCHEMA)
    assert report.details["spikes"].loc[0, "n_valid_synth"] == 0
    assert all(np.isnan(score) for score in report.scores.values())


def test_no_eligible_spike():
    real = pd.DataFrame({"x": [0, 1, 2]})
    report = point_mass.evaluate(real, real.assign(x=0), SCHEMA)
    assert report.details["spikes"].empty
    assert all(np.isnan(score) for score in report.scores.values())


@pytest.mark.parametrize("tolerance", [0.0, 0.1])
def test_multiple_spikes_assign_overlapping_values_once(tolerance):
    real = pd.DataFrame({"x": [0, 0, 1, 1, 20]})
    synth = pd.DataFrame({"x": [0, 0.5, 1, 20]})
    report = point_mass.evaluate(real, synth, SCHEMA, tolerance=tolerance)
    rows = report.details["spikes"].set_index("atom")
    assert rows.index.tolist() == [0.0, 1.0]
    assert rows["reference_mass"].tolist() == [0.4, 0.4]
    assert rows["side"].tolist() == ["floor", "interior"]
    assert rows["synth_mass"].tolist() == ([0.5, 0.25] if tolerance else [0.25, 0.25])
    assert rows["synth_smear"].tolist() == ([0.0, 0.0] if tolerance else [0.25, 0.0])


def test_columns_have_equal_weight_regardless_of_atom_count():
    real = pd.DataFrame({"x": [0, 0, 1, 1], "y": [5, 5, 5, 5]})
    synth = real.assign(x=0, y=6)
    report = point_mass.evaluate(real, synth, TableSchema(numerical=["x", "y"]))
    assert report.scores["point_mass.mass_gap"] == 0.75
    assert report.details["spikes"].query("column == 'x'")["side"].tolist() == ["floor", "cap"]


def test_builds_indicator_columns_with_both_conventions():
    data = pd.DataFrame({"zero": [0.0, 0.002, np.nan], "capped": [5.0, 4.0, np.nan]}, index=[7, 8, 9])
    rules = {
        "zero": point_mass.Indicator("is_zero"),
        "capped": point_mass.Indicator("present", atom=5, at_value=0, boundary="cap"),
    }
    augmented = point_mass.add_indicators(data, rules)
    pd.testing.assert_series_equal(augmented["is_zero"], pd.Series([1, 0, pd.NA], index=data.index,
                                                                   name="is_zero", dtype="Int8"))
    pd.testing.assert_series_equal(augmented["present"], pd.Series([0, 1, pd.NA], index=data.index,
                                                                   name="present", dtype="Int8"))
    pd.testing.assert_frame_equal(augmented[data.columns], data)
    with pytest.raises(ValueError, match="already exist"):
        point_mass.add_indicators(augmented, rules)


def test_snap_defaults_to_flags_and_clipping_is_optional():
    data = pd.DataFrame({
        "zero": [0.002, -0.02, -1, np.nan], "is_zero": [1, 0, np.nan, 1],
        "capped": [6, 7, 8, 4], "present": [0, 1, np.nan, 1],
    })
    rules = {
        "zero": point_mass.Indicator("is_zero", boundary="floor"),
        "capped": point_mass.Indicator("present", atom=5, at_value=0, boundary="cap"),
    }
    snapped = point_mass.snap(data, rules)
    clipped = point_mass.snap(data, rules, clip=True)
    assert snapped["zero"].tolist() == [0, -0.02, -1, 0]
    assert clipped["zero"].tolist() == [0, 0, -1, 0]
    assert snapped["capped"].tolist() == [5, 7, 8, 4]
    assert clipped["capped"].tolist() == [5, 5, 8, 4]
    pd.testing.assert_frame_equal(clipped[["is_zero", "present"]], data[["is_zero", "present"]])
    assert data.loc[0, "zero"] == 0.002
    assert pd.isna(data.loc[3, "zero"])


def test_indicator_transform_rejects_probabilities_and_conflicting_columns():
    data = pd.DataFrame({"x": [0, 2], "flag": [0.2, 0.8]})
    with pytest.raises(ValueError, match="only 0, 1, or null"):
        point_mass.snap(data, {"x": point_mass.Indicator("flag")})
    with pytest.raises(ValueError, match="distinct and separate"):
        point_mass.add_indicators(data, {"x": point_mass.Indicator("x")})
