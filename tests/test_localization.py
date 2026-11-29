import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp, wasserstein_distance

import synthscore as ss
from synthscore.reporting._comparison import _sections
from synthscore.reporting._cross_validation import _gap_metrics


def test_constant_and_atom_smear_partition():
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    r = pd.DataFrame({"x": [1.0] * 10, "c": ["a"] * 10})
    s = r.assign(x=100.0)
    report = ss.diagnose(
        r,
        s,
        schema,
        reference=r,
        full=True,
        pair_tvd_resamples=20,
        pair_partition="atom_aware_v1",
        localized_pairs=[("x", "c")],
        profile_columns=["x"],
    )
    d = report.details
    assert d["pairs"].pair_tvd.iloc[0] == 0  # legacy unchanged
    assert d["localized_pairs"].raw_tvd.iloc[0] == 1
    assert d["pair_tvd_calibration"].raw_tvd.iloc[0] == 1
    assert (
        d["localized_pairs"].partition_fingerprint.iloc[0]
        == d["pair_tvd_calibration"].partition_fingerprint.iloc[0]
    )
    assert d["joint_cells"].contribution.sum() == 1
    assert d["numeric_profile_summary"].raw_w1.iloc[0] == 99
    assert np.isnan(d["numeric_profile_summary"].normalized_w1.iloc[0])
    assert d["wasserstein_regions"].contribution.sum() == pytest.approx(99)
    r["x"] = [0] * 4 + list(range(1, 7))
    s = r.assign(x=r.x.replace(0, 0.001))
    d = ss.pair_localization.evaluate(r, s, schema, reference=r).details
    cells = d["joint_cells"]
    assert cells.loc[cells.cell_a == "atom:0.0", "signed_gap"].sum() == pytest.approx(-0.4)
    assert d["localized_pairs"].raw_tvd.iloc[0] >= 0.4 - 1e-12


@pytest.mark.parametrize("partition", ["reference_quantile_v1", "atom_aware_v1"])
def test_cell_reconciliation_mixed_unequal_missing(partition):
    ref = pd.DataFrame({"x": [0, 0, 1, 2, np.nan], "z": [1, 2, 3, 4, 5], "c": ["a", "b", None, "a", "b"]})
    real = ref.iloc[:4]
    syn = pd.DataFrame({"x": [0, 1e-13, 7, np.nan], "z": [1, 2, 3, 4], "c": ["new", "b", None, "<NA>"]}).iloc[
        :3
    ]
    schema = ss.TableSchema(numerical=["x", "z"], categorical=["c"])
    d = ss.pair_localization.evaluate(real, syn, schema, reference=ref, partition=partition).details
    cal = ss.pair_calibration.evaluate(
        real, syn, schema, reference=ref, partition=partition, n_resamples=20
    ).details
    for row in d["localized_pairs"].itertuples():
        cells = d["joint_cells"].query("a == @row.a and b == @row.b")
        assert cells.p.sum() == pytest.approx(1)
        assert cells.q.sum() == pytest.approx(1)
        assert cells.signed_gap.sum() == pytest.approx(0, abs=1e-14)
        assert cells.contribution.sum() == pytest.approx(row.raw_tvd)
        assert cal["pair_tvd_calibration"].query("a == @row.a and b == @row.b").raw_tvd.iloc[
            0
        ] == pytest.approx(row.raw_tvd)
    assert "category:new" in set(d["joint_cells"].cell_b)


def test_profiles_exact_random_ties_and_missing():
    rng = np.random.default_rng(234)
    schema = ss.TableSchema(numerical=["x"])
    for _ in range(100):
        x = rng.integers(-10, 10, size=rng.integers(1, 60)).astype(float)
        y = rng.integers(-10, 10, size=rng.integers(1, 60)).astype(float)
        d = ss.numeric_profiles.evaluate(pd.DataFrame({"x": x}), pd.DataFrame({"x": y}), schema).details
        summary = d["numeric_profile_summary"].iloc[0]
        assert summary.raw_w1 == pytest.approx(wasserstein_distance(x, y), abs=1e-12)
        assert summary.ks == pytest.approx(ks_2samp(x, y, method="asymp").statistic, abs=1e-12)
        assert d["wasserstein_regions"].contribution.sum() == pytest.approx(summary.raw_w1, abs=1e-12)
        assert d["cdf_profile"].signed_gap.abs().max() == pytest.approx(summary.ks)
    d = ss.numeric_profiles.evaluate(
        pd.DataFrame({"x": [0.0, 2.0]}), pd.DataFrame({"x": [1.0, 1.0]}), schema
    ).details
    assert d["wasserstein_regions"].contribution.sum() == pytest.approx(1)
    d = ss.numeric_profiles.evaluate(
        pd.DataFrame({"x": [np.nan]}), pd.DataFrame({"x": [1.0]}), schema
    ).details
    assert d["numeric_profile_summary"].status.iloc[0] == "insufficient_data"
    assert d["wasserstein_regions"].contribution.isna().all()


def test_permutation_ties_reproducible_and_attestation():
    r = pd.DataFrame({"x": [1, 1, 1, 1], "c": ["a"] * 4})
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    with pytest.raises(ValueError, match="exchangeable"):
        ss.pair_localization.evaluate(r, r, schema, reference=r, n_permutations=99)
    d = ss.pair_localization.evaluate(r, r, schema, reference=r, n_permutations=99, exchangeable=True).details
    assert d["localized_pairs"].permutation_p.iloc[0] == 1
    s = r.assign(c="b")

    def run():
        return ss.pair_localization.evaluate(
            r, s, schema, reference=r, n_permutations=999, exchangeable=True
        ).details

    a, b = run(), run()
    pd.testing.assert_frame_equal(a["localized_pairs"], b["localized_pairs"])
    assert 0.001 <= a["localized_pairs"].permutation_p.iloc[0] < 0.08


def test_report_integration(tmp_path):
    pytest.importorskip("matplotlib")
    data = pd.DataFrame({"x": np.tile([0.0, 1.0, 2.0, 3.0], 10), "c": np.tile(["a", "b"], 20)})
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    opts = dict(
        pair_tvd_resamples=20,
        pair_partition="atom_aware_v1",
        localized_pairs=[("x", "c")],
        profile_columns=["x"],
    )
    comparison = ss.compare_runs(
        data, {"a": {0: data}, "b": {0: data.assign(x=data.x + 1)}}, schema, reference=data, **opts
    )
    before = comparison.reports["a"][0].details["pair_tvd_calibration"].copy(deep=True)
    notes = []
    list(_sections(comparison, notes, skip_perfect=False))
    assert any("not confidence intervals" in n for n in notes)
    assert any("sparse_reference_warning=" in n for n in notes)
    assert (
        ss.reporting.write_comparison_report(comparison, tmp_path / "comparison.pdf")
        .read_bytes()
        .startswith(b"%PDF")
    )
    pd.testing.assert_frame_equal(before, comparison.reports["a"][0].details["pair_tvd_calibration"])
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    table = pd.concat([data.iloc[:20].assign(repeat=0, fold=f, seed=0) for f in (0, 1)])
    cv = ss.evaluate_samples(data, {"a": table}, schema, splits=splits, **opts)
    notes = []
    _gap_metrics(cv, ["a"], notes, False)
    assert any("not confidence intervals" in n for n in notes)
    assert (
        ss.reporting.write_cross_validation_report(cv, tmp_path / "cv.pdf").read_bytes().startswith(b"%PDF")
    )


def test_partition_stability_and_all_missing():
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    ref = pd.DataFrame({"x": [np.nan] * 3, "c": ["a", "b", None]})
    r = pd.DataFrame({"x": [np.nan, 1.0], "c": ["a", None]})
    s = pd.DataFrame({"x": [1.0, 2.0], "c": ["<NA>", "new"]})
    d = ss.pair_localization.evaluate(r, s, schema, reference=ref).details
    e = ss.pair_localization.evaluate(r, s.assign(x=100.0), schema, reference=ref.iloc[::-1]).details
    assert (
        d["localized_pairs"].partition_fingerprint.iloc[0]
        == e["localized_pairs"].partition_fingerprint.iloc[0]
    )
    assert "missing" in set(d["joint_cells"].cell_a)
    assert "category:<NA>" in set(d["joint_cells"].cell_b)
    assert "category:\\<NA>" in set(d["joint_cells"].cell_b)
    assert not any(c.startswith("atom:") for c in d["joint_cells"].cell_a)
    single = ss.TableSchema(numerical=["x"])
    assert ss.pair_localization.evaluate(r, s, single, reference=ref).details["localized_pairs"].empty


def test_pure_categorical_calibration_report(tmp_path):
    pytest.importorskip("matplotlib")
    d = pd.DataFrame({"c": ["a", "b"] * 10, "d": ["x", "y", "x", "x"] * 5})
    schema = ss.TableSchema(categorical=["c", "d"])
    report = ss.compare_runs(d, {"a": {0: d}}, schema, reference=d, pair_tvd_resamples=20)
    assert ss.reporting.write_comparison_report(report, tmp_path / "cat.pdf").read_bytes().startswith(b"%PDF")
