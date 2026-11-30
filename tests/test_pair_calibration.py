import numpy as np
import pandas as pd
import pytest

import synthscore as ss


def test_calibration_exact_contingencies_and_no_strong_pairs():
    schema = ss.TableSchema(categorical=["a", "b"])
    ref = pd.DataFrame({"a": ["x", "x", "y", "y"] * 30, "b": ["u", "v", "u", "v"] * 30})
    synth = pd.DataFrame({"a": ["novel"] * 20, "b": ["v"] * 20})
    report = ss.pair_calibration.evaluate(ref, synth, schema, reference=ref, n_resamples=30)
    row = report.details["pair_tvd_calibration"].iloc[0]
    assert row.raw_tvd == pytest.approx(1)
    assert row.synth_unseen_cell_share == 1
    assert row.n_real == 120 and row.n_synth == 20
    assert row.elevated
    assert row.n_valid_resamples == 30
    assert report.details["pair_tvd_calibration_summary"].iloc[1].status == "not_applicable"
    same = ss.pair_calibration.evaluate(ref, ref, schema, reference=ref, n_resamples=30)
    assert same.details["pair_tvd_calibration"].iloc[0].signed_excess < 0


def test_numeric_bins_frozen_missing_and_outside_range():
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    ref = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, np.nan] * 20, "c": ["a"] * 100})
    real = pd.DataFrame({"x": [-99.0, np.nan, 99.0], "c": ["a"] * 3})
    synth = pd.DataFrame({"x": [-5.0, np.nan, 7.0], "c": ["a"] * 3})
    row = (
        ss.pair_calibration.evaluate(real, synth, schema, reference=ref, bins=2, n_resamples=20)
        .details["pair_tvd_calibration"]
        .iloc[0]
    )
    assert row.raw_tvd == 0
    assert row.n_reference_cells == 3


def test_aggregate_null_shared_draws_and_reproducibility():
    rng = np.random.default_rng(9)
    ref = pd.DataFrame({"a": rng.integers(0, 5, 400)})
    ref["b"] = ref.a
    ref["c"] = ref.a
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    opts = dict(reference=ref, n_resamples=50, random_state=7)
    first = ss.pair_calibration.evaluate(ref.iloc[:70], ref.iloc[70:190], schema, **opts)
    second = ss.pair_calibration.evaluate(ref.iloc[:70], ref.iloc[70:190], schema, **opts)
    for k in first.details:
        pd.testing.assert_frame_equal(first.details[k], second.details[k])
    pairs = first.details["pair_tvd_calibration"]
    summary = first.details["pair_tvd_calibration_summary"]
    assert pairs.strong.all()
    assert summary.n_pairs.tolist() == [3, 3]
    assert summary.null_upper.iloc[0] == pytest.approx(pairs.null_upper.iloc[0])
    # Reconstruct shared row draws independently and verify replicate-wise aggregate.
    n, m = 70, 120
    r1, r2 = [np.random.default_rng(s) for s in np.random.SeedSequence(7).spawn(2)]
    ii, jj = r1.integers(len(ref), size=(50, n)), r2.integers(len(ref), size=(50, m))
    expected = [
        np.abs(
            np.bincount(ref.a.to_numpy()[i], minlength=5) / n
            - np.bincount(ref.a.to_numpy()[j], minlength=5) / m
        ).sum()
        / 2
        for i, j in zip(ii, jj, strict=True)
    ]
    assert summary.null_upper.iloc[0] == pytest.approx(np.quantile(expected, 0.95))


def test_opt_in_diagnose_and_undefined_associations():
    ref = pd.DataFrame({"x": np.arange(20.0), "y": np.arange(20.0)})
    real = pd.DataFrame({"x": np.arange(20.0), "y": np.tile([0.0, 1.0], 10)})
    synth = real.assign(y=np.nan)
    schema = ss.TableSchema(numerical=["x", "y"])
    legacy = ss.joint.evaluate(real, synth, schema)
    strict = ss.diagnose(
        real,
        synth,
        schema,
        reference=ref,
        full=True,
        association_policy="defined_only",
        independent_strong=True,
        pair_tvd_resamples=20,
    )
    row = strict.details["pairs"].iloc[0]
    assert row.strong and row.association_status == "undefined_synth"
    assert np.isnan(row.abs_diff)
    assert row.legacy_abs_diff == legacy.details["pairs"].iloc[0].abs_diff
    assert strict.details["strong_summary"].iloc[0].n_defined == 0
    assert np.isnan(strict.scores["joint.num_num_spearman_mae"])
    assert strict.scores["joint.pair_tvd"] == legacy.scores["joint.pair_tvd"]
    assert "pair_tvd_calibration" in strict.details
    with pytest.raises(ValueError):
        ss.diagnose(real, synth, schema, pair_tvd_resamples=20)


def test_one_column_and_parameter_validation():
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    schema = ss.TableSchema(numerical=["x"])
    report = ss.pair_calibration.evaluate(ref, ref, schema, reference=ref, n_resamples=20)
    assert report.details["pair_tvd_calibration"].empty
    assert list(report.details["pair_tvd_calibration_summary"].status) == ["not_applicable"] * 2
    with pytest.raises(ValueError):
        ss.pair_calibration.evaluate(ref, ref, schema, reference=ref, n_resamples=0)


def test_compare_runs_full_opt_in_when_ks_matches():
    ref = pd.DataFrame({"x": [0.0, 0.0, 1.0, 2.0] * 20})
    schema = ss.TableSchema(numerical=["x"])
    screened = ss.compare_runs(ref, {"copy": {0: ref}}, schema)
    assert "spikes" not in screened.reports["copy"][0].details
    report = ss.compare_runs(ref, {"copy": {0: ref}}, schema, full=True)
    assert "spikes" in report.reports["copy"][0].details


def test_reference_null_same_across_different_novel_synthetic_categories():
    schema = ss.TableSchema(categorical=["a", "b"])
    ref = pd.DataFrame({"a": ["x", "y"] * 50, "b": ["u", "v"] * 50})
    real = ref.iloc[:40]
    opts = dict(reference=ref, n_resamples=50, random_state=17)
    first = ss.pair_calibration.evaluate(real, real, schema, **opts).details["pair_tvd_calibration"]
    other = real.assign(a="novel")
    second = ss.pair_calibration.evaluate(real, other, schema, **opts).details["pair_tvd_calibration"]
    for col in ["null_mean", "null_median", "null_lower", "null_upper"]:
        np.testing.assert_allclose(first[col], second[col])
    assert second.raw_tvd.iloc[0] == 1


def test_sparse_reference_warns_even_when_no_new_cells_observed():
    schema = ss.TableSchema(categorical=["a", "b"])
    ref = pd.DataFrame({"a": list(range(20)), "b": list(range(20))})
    out = ss.pair_calibration.evaluate(ref, ref, schema, reference=ref, n_resamples=20)
    row = out.details["pair_tvd_calibration"].iloc[0]
    assert row.reference_singleton_mass == 1
    assert row.real_unseen_cell_share == 0
    assert row.sparse_reference_warning
    assert out.details["pair_tvd_calibration_summary"].iloc[0].n_sparse_reference_warnings == 1
