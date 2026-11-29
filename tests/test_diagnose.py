"""Checks for staged diagnostic selection."""

import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, diagnose


def test_exact_match_skips_followup_and_full_mode_runs_it():
    real = pd.DataFrame({"x": [0, 0, 1, 2], "group": ["a"] * 4})
    schema = TableSchema(numerical=["x"], categorical=["group"])
    triage = diagnose(real, real, schema, min_group_count=2)
    full = diagnose(real, real, schema, min_group_count=2, full=True)
    assert triage.scores.keys() == full.scores.keys()
    assert triage.details["checks"].loc[0, "status"] == "skipped_match"
    assert triage.details["groups"].loc[0, "profile_status"] == "skipped_match"
    assert "quantiles" not in triage.details
    assert np.isnan(triage.details["groups"].loc[0, "median_gap"])
    assert full.details["groups"].loc[0, "median_gap"] == 0
    assert set(full.details["quantiles"]["column"]) == {"x"}
    assert set(full.details["spikes"]["column"]) == {"x"}


def test_numeric_followup_marks_insufficient_data_and_keeps_missing_rate():
    real = pd.DataFrame({"changed": [0, 0, 1, 2], "null": [0, 0, 1, 2]})
    synth = real.assign(changed=1, null=np.nan)
    schema = TableSchema(numerical=["changed", "null"])
    report = diagnose(real, synth, schema)
    checks = report.details["checks"].set_index("column")
    assert checks.loc["changed", "status"] == "evaluated"
    assert checks.loc["null", "status"] == "insufficient_data"
    assert checks.loc["null", "missing_rate_gap"] == 1
    assert set(report.details["quantiles"]["column"]) == {"changed"}
    assert report.details["groups"].empty
    full = diagnose(real, synth, schema, full=True)
    assert full.details["checks"].set_index("column").loc["null", "status"] == "insufficient_data"
    assert set(full.details["quantiles"]["column"]) == {"changed", "null"}


def test_group_ks_runs_even_when_marginal_ks_and_pair_tvd_match():
    real = pd.DataFrame({"x": np.r_[np.zeros(80), np.arange(1, 21)], "group": ["a", "b"] * 50})
    synth = real.replace({"x": {3: 6, 6: 3}})
    schema = TableSchema(numerical=["x"], categorical=["group"])
    report = diagnose(real, synth, schema)
    assert report.scores["marginal.num_ks"] == 0
    assert report.scores["joint.pair_tvd"] == 0
    groups = report.details["groups"]
    assert groups["ks"].tolist() == pytest.approx([0.02, 0.02])
    assert (groups["ks_cutoff"] > groups["ks"]).all()
    assert groups["profile_status"].tolist() == ["skipped_within_baseline", "skipped_within_baseline"]


def test_calibrated_triage_skips_small_gaps_and_expands_large_ones():
    real = pd.DataFrame({"small": np.arange(100), "large": np.arange(100), "group": "a"})
    synth = real.assign(small=real["small"] + 1, large=real["large"] + 100)
    schema = TableSchema(numerical=["small", "large"], categorical=["group"])
    report = diagnose(real, synth, schema, reference=real, random_state=7)
    checks = report.details["checks"].set_index("column")
    assert checks.loc["small", "ks"] == pytest.approx(0.01)
    assert checks.loc["small", "ks_cutoff"] > 0.01
    assert checks.loc["small", "status"] == "skipped_within_baseline"
    assert checks.loc["large", "ks"] > checks.loc["large", "ks_cutoff"]
    assert checks.loc["large", "status"] == "evaluated"
    assert set(report.details["quantiles"]["column"]) == {"large"}

    groups = report.details["groups"].set_index("numerical")
    assert groups.loc["small", "profile_status"] == "skipped_within_baseline"
    assert groups.loc["large", "median_gap"] == 100
    repeated = diagnose(real, synth, schema, reference=real, random_state=7)
    pd.testing.assert_frame_equal(report.details["checks"], repeated.details["checks"])


def test_small_real_reference_leaves_nonzero_ks_for_followup():
    real = pd.DataFrame({"x": np.arange(30), "group": "a"})
    synth = real.assign(x=real["x"] + 1)
    schema = TableSchema(numerical=["x"], categorical=["group"])
    report = diagnose(real, synth, schema, reference=real.head(10))
    checks, groups = report.details["checks"], report.details["groups"]
    assert np.isnan(checks.loc[0, "ks_cutoff"])
    assert np.isnan(groups.loc[0, "ks_cutoff"])
    assert checks.loc[0, "status"] == "evaluated"
    assert groups.loc[0, "profile_status"] == "evaluated"


def test_spike_followup_flags_missing_cap_when_zero_rate_matches():
    real = pd.DataFrame({"payout": np.repeat([0., 500., 1000.], [75, 48, 77])})
    synth = pd.DataFrame({"payout": np.repeat([0., 500., 999., 1000.], [75, 48, 38, 39])})
    schema = TableSchema(numerical=["payout"])
    report = diagnose(real, synth, schema, reference=real)

    assert report.details["checks"].loc[0, "status"] == "evaluated"
    spikes = report.details["spikes"].set_index("atom")
    assert spikes.loc[0, "mass_gap"] == 0
    assert spikes.loc[1000, "side"] == "cap"
    assert spikes.loc[1000, "mass_gap"] == pytest.approx(-0.19)
    assert spikes.loc[1000, "smear_gap"] == pytest.approx(0.19)
