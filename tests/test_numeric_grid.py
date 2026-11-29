"""Checks for inferred and declared recording grids."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, diagnose, numeric_grid


def test_infers_fractional_and_binary_grids_from_reference_only():
    reference = pd.DataFrame({
        "amount": [0, 0.25, 0.5, 0.75, 1],
        "flag": [0, 1, 0, 1, 0],
        "irregular": [0, 0.323, 0.697, 0.93, 1],
    })
    schema = TableSchema(numerical=list(reference.columns))
    grids = numeric_grid.infer(reference, schema)
    assert grids == {"amount": numeric_grid.Grid(0.25), "flag": numeric_grid.Grid(1, bounds=(0, 1))}
    synth = reference.assign(amount=0.37, flag=2)
    raw = numeric_grid.evaluate(reference, synth, schema, reference=reference)
    assert raw.scores["numeric_grid.off_grid_rate"] == 1
    snapped = numeric_grid.snap(synth, grids)
    assert snapped["amount"].tolist() == [0.25] * 5
    assert snapped["flag"].tolist() == [1] * 5
    assert snapped["irregular"].equals(synth["irregular"])
    assert synth["amount"].tolist() == [0.37] * 5
    snapped_report = numeric_grid.evaluate(reference, snapped, schema, grids=grids)
    assert snapped_report.scores["numeric_grid.off_grid_rate"] == 0


def test_declared_offset_grid_preserves_index_missing_values_and_other_columns():
    real = pd.DataFrame({"x": [0.01, 0.03], "group": ["a", "b"]})
    synth = pd.DataFrame({"x": [0.022, np.nan], "group": ["a", "b"]}, index=[10, 30])
    schema = TableSchema(numerical=["x"], categorical=["group"])
    grids = {"x": numeric_grid.Grid(step=0.02, origin=0.01)}
    raw = numeric_grid.evaluate(real, synth, schema, grids=grids)
    row = raw.details["grids"].iloc[0]
    assert row["n_valid_synth"] == 1
    assert row["synth_mean_distance"] == pytest.approx(0.008)
    assert raw.scores["numeric_grid.mean_distance_steps"] == pytest.approx(0.4)
    snapped = numeric_grid.snap(synth, grids)
    assert snapped.index.equals(synth.index)
    assert snapped["group"].equals(synth["group"])
    assert snapped["x"].tolist() == pytest.approx([0.03, np.nan], nan_ok=True)
    assert diagnose(real, snapped, schema, grids=grids).scores["numeric_grid.off_grid_rate"] == 0


def test_undefined_and_invalid_grid_cases():
    real = pd.DataFrame({"x": [1, 1]})
    schema = TableSchema(numerical=["x"])
    assert numeric_grid.infer(real, schema) == {}
    report = numeric_grid.evaluate(real, real.assign(x=np.nan), schema, grids={"x": numeric_grid.Grid(1)})
    assert report.details["grids"].loc[0, "n_valid_synth"] == 0
    assert np.isnan(report.scores["numeric_grid.off_grid_rate"])
    with pytest.raises(ValueError, match="positive and finite"):
        numeric_grid.Grid(0)
    with pytest.raises(ValueError, match="bounds must lie on the grid"):
        numeric_grid.Grid(1, bounds=(0, 1.5))
    with pytest.raises(ValueError, match="numerical columns in the schema"):
        numeric_grid.evaluate(real, real, schema, grids={"absent": numeric_grid.Grid(1)})
