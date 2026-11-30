import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, compare_runs, diagnose, evaluate_samples, make_splits, reporting
from synthscore.reporting._comparison import _sections


def test_missing_observations_keep_legacy_scores_and_coverage(tmp_path):
    pytest.importorskip("matplotlib")
    real = pd.DataFrame({"x": range(8), "y": range(8), "group": ["a"] * 4 + ["b"] * 4})
    missing = real.assign(x=np.nan)
    schema = TableSchema(numerical=["x", "y"], categorical=["group"])
    old = diagnose(real, missing, schema, full=True, min_group_count=2)
    new = diagnose(real, missing, schema, full=True, min_group_count=2, coverage=True)
    pd.testing.assert_series_equal(pd.Series(old.scores), pd.Series(new.scores))
    assert old.scores["marginal.num_wasserstein"] == np.inf
    one = diagnose(real, missing.assign(x=[3.0, *([np.nan] * 7)]), schema, full=True, coverage=True)
    one_row = one.details["marginal_coverage"].set_index(["metric", "column"])
    assert one_row.loc[("marginal.num_wasserstein", "x"), "value"] == pytest.approx(2 / real.x.std())
    assert one_row.loc[("marginal.num_std_gap", "x"), "status"] == "insufficient_synthetic"
    row = new.details["marginal_coverage"].set_index(["metric", "column"]).loc[
        ("marginal.num_wasserstein", "x")
    ]
    assert row.applicable and row.status == "insufficient_synthetic" and np.isnan(row.value)
    groups = new.details["conditional_coverage"].query("metric == 'conditional.ks' and column == 'x'")
    assert groups.applicable.all() and groups.status.eq("insufficient_synthetic").all()
    assert groups.value.isna().all()

    runs = {
        "base": {0: real}, "candidate": {0: real.assign(x=real.x + 2)},
        "missing": {0: missing[missing.group == "a"]},
    }
    report = compare_runs(real, runs, schema, baseline="base", coverage=True, min_group_count=2)
    matched = report.coverage_paired.set_index(["generator", "metric"])
    candidate = matched.loc[("candidate", "marginal.num_wasserstein")]
    assert candidate.n_matched == candidate.n_applicable == 2
    assert candidate.error_delta == pytest.approx(1 / real.x.std())
    other = matched.loc[("missing", "conditional.ks")]
    assert other.n_applicable == 4 and other.n_valid == other.n_matched == 1
    assert other.n_baseline_valid == 4
    notes = []
    charts = [chart for _, section in _sections(report, notes, skip_perfect=False) for chart in section]
    assert any(chart.title == "Association Gap (↓)" for chart in charts)
    assert any(chart.title.endswith("(↑)") for chart in charts)
    assert all("↓" not in chart.note and "↑" not in chart.note for chart in charts)
    assert all(chart.title not in {"Defined Abs Diff", "Legacy Abs Diff"} for chart in charts)
    assert "missing · marginal.num_wasserstein · 1/2" in notes
    assert "missing vs base · conditional.ks · 1/4" in notes
    assert reporting.write_comparison_report(report, tmp_path / "coverage.pdf").exists()


def test_conditional_coverage_uses_metric_specific_real_and_reference_support():
    real = pd.DataFrame({"x": [1, 2, 3, 4], "group": ["a", "a", "b", "b"]})
    ref = real.iloc[:2]
    synth = pd.concat([real, real.iloc[:2].assign(group="novel")], ignore_index=True)
    schema = TableSchema(numerical=["x"], categorical=["group"])
    report = diagnose(real, synth, schema, reference=ref, coverage=True, min_group_count=2)
    rows = report.details["conditional_coverage"].set_index(["metric", "category"])
    assert rows.loc[("conditional.ks", "b"), "status"] == "valid"
    assert rows.loc[("conditional.median_gap", "b"), "status"] == "skipped"
    assert not rows.loc[("conditional.lower_tail_gap", "b"), "applicable"]
    assert not rows.loc[("conditional.ks", "novel"), "applicable"]


def test_joint_coverage_separates_undefined_association_from_pair_tvd():
    real = pd.DataFrame({
        "x": np.arange(20, dtype=float),
        "y": np.arange(20, dtype=float),
        "c": ["a"] * 10 + ["b"] * 10,
    })
    missing = real.assign(x=np.nan)
    schema = TableSchema(numerical=["x", "y"], categorical=["c"])
    old = diagnose(real, missing, schema, full=True)
    new = diagnose(real, missing, schema, full=True, coverage=True)
    pd.testing.assert_series_equal(pd.Series(old.scores), pd.Series(new.scores))
    # Legacy mean replaces undefined synth association with 0, so the gap is |rho|.
    assert old.scores["joint.num_num_spearman_mae"] == pytest.approx(1.0)
    rows = new.details["joint_coverage"].set_index(["metric", "a", "b"])
    assert rows.loc[("joint.num_num_spearman_mae", "x", "y"), "status"] == "undefined"
    assert np.isnan(rows.loc[("joint.num_num_spearman_mae", "x", "y"), "value"])
    assert rows.loc[("joint.pair_tvd", "x", "y"), "status"] == "valid"
    assert rows.loc[("joint.pair_tvd", "x", "y"), "value"] == pytest.approx(
        new.details["pairs"].set_index(["a", "b"]).loc[("x", "y"), "pair_tvd"]
    )
    assert rows.loc[("joint.num_cat_eta_mae", "x", "c"), "status"] == "undefined"
    assert rows.loc[("joint.pair_tvd", "x", "c"), "status"] == "valid"
    summary = new.details["metric_coverage"].set_index("metric")
    assert summary.loc["joint.num_num_spearman_mae", "n_applicable"] == 1
    assert summary.loc["joint.num_num_spearman_mae", "n_undefined"] == 1
    assert summary.loc["joint.pair_tvd", "n_valid"] == 3


def test_matched_joint_coverage_keeps_common_eligible_pairs():
    real = pd.DataFrame({
        "x": np.arange(12, dtype=float),
        "y": np.arange(12, dtype=float) + 1,
        "c": ["a", "b"] * 6,
    })
    schema = TableSchema(numerical=["x", "y"], categorical=["c"])
    runs = {
        "base": {0: real},
        "shift": {0: real.assign(y=real.y + 2)},
        "missing_x": {0: real.assign(x=np.nan)},
    }
    report = compare_runs(real, runs, schema, baseline="base", coverage=True, full=True)
    paired = report.coverage_paired.set_index(["generator", "metric"])
    shift_tvd = paired.loc[("shift", "joint.pair_tvd")]
    missing_tvd = paired.loc[("missing_x", "joint.pair_tvd")]
    assert shift_tvd.n_applicable == shift_tvd.n_matched == 3
    # Missing x still has pair TVD on all three pairs; it does not shrink support.
    assert missing_tvd.n_applicable == missing_tvd.n_matched == 3
    missing_rho = paired.loc[("missing_x", "joint.num_num_spearman_mae")]
    assert missing_rho.n_applicable == 1 and missing_rho.n_matched == 0
    assert missing_rho.n_baseline_valid == 1



def test_cross_validation_coverage_includes_zero_denominator_and_matched_counts(tmp_path):
    pytest.importorskip("matplotlib")
    real = pd.DataFrame({"x": range(12), "fixed": 1.0})
    schema = TableSchema(numerical=["x", "fixed"])
    splits = make_splits(len(real), folds=2, repeats=1)
    samples = pd.concat([real.iloc[:6].assign(repeat=0, fold=i, seed=0) for i in range(2)])
    candidate = samples.assign(x=np.nan)
    report = evaluate_samples(real, {"base": samples, "candidate": candidate}, schema,
                              splits=splits, coverage=True)
    row = report.paired_coverage("base").query("metric == 'marginal.num_wasserstein'")
    assert len(row) == 2 and row.n_applicable.eq(1).all()
    assert row.n_matched.eq(0).all() and row.error_delta.isna().all()
    assert row.n_baseline_valid.eq(1).all()
    path = reporting.write_cross_validation_report(report, tmp_path / "coverage_cv.pdf", baseline="base")
    assert path.read_bytes().startswith(b"%PDF")

    constant = real[["fixed"]]
    runs = {"base": {0: constant}, "candidate": {0: constant}}
    paired = compare_runs(constant, runs, TableSchema(numerical=["fixed"]),
                          baseline="base", coverage=True).coverage_paired
    row = paired.set_index("metric").loc["marginal.num_wasserstein"]
    assert row.n_applicable == row.n_matched == 0 and np.isnan(row.error_delta)
