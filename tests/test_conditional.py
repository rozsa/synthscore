"""Checks for group-wise numeric diagnostics."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, conditional, joint, marginal

SCHEMA = TableSchema(numerical=["income"], categorical=["employment"])


def test_profiles_find_swapped_spreads_with_unchanged_marginals_and_eta():
    narrow = [-1.0, 1.0] * 10
    wide = [-10.0, 10.0] * 10
    real = pd.DataFrame({"employment": ["salaried"] * 20 + ["contractor"] * 20, "income": narrow + wide})
    synth = real.assign(income=wide + narrow)
    assert marginal.evaluate(real, synth, SCHEMA).scores["marginal.num_ks"] == 0
    assert joint.evaluate(real, synth, SCHEMA).scores["joint.num_cat_eta_mae"] == 0
    groups = conditional.evaluate(real, synth, SCHEMA).details["groups"].set_index("category")
    assert groups["median_gap"].tolist() == [0, 0]
    assert groups.loc["salaried", "iqr_gap"] == 18
    assert groups.loc["contractor", "iqr_gap"] == -18
    assert groups.loc["salaried", "upper_tail_gap"] == 0.5


def test_uses_reference_cutoffs_and_marks_missing_and_sparse_groups():
    real = pd.DataFrame({"employment": ["a"] * 4 + ["b"] * 2, "income": [0, 1, 2, 3, 1, 2]})
    synth = pd.DataFrame({"employment": ["a"] * 4 + ["c"] * 2 + ["d"] * 2 + [None],
                          "income": [0, 1, 1, 1, 3, np.nan, 4, 4, 100]})
    reference = pd.DataFrame({"employment": ["a"] * 4, "income": [0, 0, 1, 1]})
    report = conditional.evaluate(real, synth, SCHEMA, reference=reference, min_count=2)
    groups = report.details["groups"].set_index("category")
    assert groups.index.tolist() == ["a", "b", "c", "d"]
    assert groups.loc["a", "upper_cutoff"] == 1
    assert groups.loc["a", "upper_tail_gap"] == -0.5
    assert groups.loc["b", "synth_group_missing"]
    assert np.isnan(groups.loc["b", "median_gap"])
    assert np.isnan(groups.loc["b", "ks"])
    assert groups.loc["c", "real_group_missing"]
    assert not groups.loc["c", "synth_group_missing"]
    assert groups.loc["c", "n_synth"] == 2
    assert groups.loc["c", "n_valid_synth"] == 1
    assert np.isnan(groups.loc["c", "synth_median"])
    assert groups.loc["d", "synth_median"] == 4
    assert np.isnan(groups.loc["d", "upper_cutoff"])
    assert report.scores == {}


def test_ks_detects_a_change_between_unchanged_group_summaries():
    values = [-10] * 4 + [-4] * 10 + [-2] * 4 + [0] * 8 + [2] * 4 + [4] * 10 + [10] * 4
    real = pd.DataFrame({"employment": "salaried", "income": values})
    synth = real.replace({"income": {-2: -3}})
    row = conditional.evaluate(real, synth, SCHEMA).details["groups"].iloc[0]
    assert row[["median_gap", "iqr_gap", "upper_tail_gap", "lower_tail_gap"]].tolist() == [0] * 4
    assert row["ks"] == pytest.approx(4 / len(values))


def test_requires_a_valid_minimum_and_keeps_empty_report_columns():
    data = pd.DataFrame({"income": [1, 2]})
    report = conditional.evaluate(data, data, TableSchema(numerical=["income"]))
    assert report.details["groups"].empty
    assert "median_gap" in report.details["groups"]
    with pytest.raises(ValueError, match="min_count"):
        conditional.evaluate(data, data, TableSchema(numerical=["income"]), min_count=1)
