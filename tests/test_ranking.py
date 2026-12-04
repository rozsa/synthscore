import numpy as np
import pandas as pd
import pytest

import synthscore as ss


def _samples():
    x = np.tile([-1.0, 1.0], 50)
    real = pd.DataFrame({"x": x, "y": x, "z": np.tile([-1.0, -1.0, 1.0, 1.0], 25)})
    other = real.assign(y=-x)
    return real, other, ss.TableSchema(numerical=["x", "y", "z"])


def test_rank_automatically_localizes_reversed_association():
    real, other, schema = _samples()
    ranked = ss.rank_weaknesses(ss.diagnose(real, other, schema, coverage=True), top_k=1)
    assert ranked.groupby("family").size().max() == 1
    association = ranked.loc[ranked["family"] == "association_spearman"].iloc[0]
    assert association["columns"] == ("x", "y")
    assert association["rank"] == 1
    assert association["target_value"] == pytest.approx(1)
    assert association["generated_value"] == pytest.approx(-1)
    assert association["signed_gap"] == pytest.approx(-2)
    assert association["min_generated_support"] == len(real)
    assert association["n_below"] == association["n_scored"] == 1


def test_rank_matches_baseline_only_on_shared_seeds():
    real, other, schema = _samples()
    report = ss.compare_runs(real, {"candidate": {0: other, 1: real}, "base": {1: real}}, schema)
    result = ss.rank_weaknesses(report, generator="candidate", baseline="base", top_k=None)
    association = result.loc[result["family"] == "association_spearman"].iloc[0]
    assert association["severity"] == pytest.approx(1)
    assert association["n_runs"] == association["n_scored"] == 2
    assert association["n_nonzero"] == association["n_below"] == 1
    assert association["n_paired"] == 1
    assert association["excess_vs_baseline"] == pytest.approx(0)
    with pytest.raises(ValueError, match="choose a generator"):
        ss.rank_weaknesses(report, generator="missing")


def test_rank_keeps_undefined_association_out_of_the_mean():
    real, other, schema = _samples()
    report = ss.compare_runs(real, {"candidate": {0: other, 1: real.assign(y=np.nan)}}, schema)
    result = ss.rank_weaknesses(report, generator="candidate")
    association = result.loc[result["family"] == "association_spearman"].iloc[0]
    assert association["columns"] == ("x", "y")
    assert association["n_runs"] == 2
    assert association["n_scored"] == 1
    assert association["severity"] == pytest.approx(2)


def test_rank_supports_folds_and_reports_absent_baseline_overlap():
    real, other, schema = _samples()
    first = ss.compare_runs(real, {"candidate": {0: other}, "base": {1: real}}, schema)
    second = ss.compare_runs(real, {"candidate": {1: real}, "base": {0: real}}, schema)
    report = ss.CrossValidationReport(
        folds={(0, 0): first, (0, 1): second},
        per_fold=pd.DataFrame(),
        summary=pd.DataFrame(),
        sizes=pd.DataFrame(),
        target="holdout",
        split_method="custom",
        strata=pd.DataFrame(),
    )
    result = ss.rank_weaknesses(report, generator="candidate", baseline="base")
    association = result.loc[result["family"] == "association_spearman"].iloc[0]
    assert association["n_scored"] == 2
    assert association["n_paired"] == 0
    assert np.isnan(association["baseline_severity"])


def test_rank_missingness_when_marginal_distribution_is_undefined():
    real = pd.DataFrame({"x": range(30), "category": ["observed"] * 30})
    generated = pd.DataFrame({"x": [np.nan] * 20, "category": [pd.NA] * 20})
    schema = ss.TableSchema(numerical=["x"], categorical=["category"])
    report = ss.diagnose(real, generated, schema)
    ranking = ss.rank_weaknesses(report).query("family == 'missing_rate_gap'").set_index("columns")
    assert set(ranking.index) == {("x",), ("category",)}
    assert ranking["signed_gap"].tolist() == [1, 1]
    assert ranking["min_target_support"].tolist() == [30, 30]
    assert ranking["min_generated_support"].tolist() == [20, 20]


def test_rank_includes_opt_in_rare_higher_order_and_tail_findings():
    rng = np.random.default_rng(42)
    n = 1200
    a = rng.integers(0, 2, n).astype(str)
    b = rng.integers(0, 2, n).astype(str)
    c = (a != b).astype(str)
    rare = np.where(rng.random(n) < 0.025, "rare", "common")
    x = rng.normal(size=n)
    y = x.copy()
    real = pd.DataFrame({"a": a, "b": b, "c": c, "rare": rare, "x": x, "y": y})
    synth = real.copy()
    synth["c"] = rng.integers(0, 2, n).astype(str)
    synth["rare"] = "common"
    synth["y"] = rng.normal(size=n)
    schema = ss.TableSchema(categorical=["a", "b", "c", "rare"], numerical=["x", "y"])

    report = ss.diagnose(
        real,
        synth,
        schema,
        reference=real,
        full=True,
        rare_slices=True,
        higher_order=True,
        joint_tails=True,
        joint_tail_modes=("reference",),
    )
    ranked = ss.rank_weaknesses(report, top_k=None)
    families = set(ranked.family)
    assert "rare_level_mass" in families
    assert "rare_slice_tvd" in families
    assert "higher_order_triple_tvd" in families
    assert "higher_order_conditional_tvd" in families
    assert "joint_tail_coexceedance" in families
    added = ranked[
        ranked.family.isin(
            {
                "rare_level_mass",
                "rare_slice_tvd",
                "higher_order_triple_tvd",
                "higher_order_conditional_tvd",
                "joint_tail_coexceedance",
            }
        )
    ]
    assert added.min_target_support.notna().all()
    assert added.min_generated_support.notna().all()


def test_rank_uses_exact_coverage_metric_for_pair_support():
    report = ss.MetricReport(
        scores={},
        details={
            "pairs": pd.DataFrame(
                [{
                    "a": "x",
                    "b": "y",
                    "kind": "num_num",
                    "measure": "spearman",
                    "pair_tvd": 0.2,
                    "defined_abs_diff": 0.5,
                    "real": 0.8,
                    "synth": 0.3,
                }]
            ),
            "joint_coverage": pd.DataFrame(
                [
                    {
                        "a": "x",
                        "b": "y",
                        "metric": "joint.num_num_spearman_mae",
                        "n_valid_real": 11,
                        "n_valid_synth": 9,
                    },
                    {
                        "a": "x",
                        "b": "y",
                        "metric": "joint.pair_tvd",
                        "n_valid_real": 20,
                        "n_valid_synth": 20,
                    },
                ]
            ),
        },
    )
    ranked = ss.rank_weaknesses(report, top_k=None).set_index("family")
    assert ranked.loc["association_spearman", "min_target_support"] == 11
    assert ranked.loc["association_spearman", "min_generated_support"] == 9
    assert ranked.loc["pair_tvd", "min_target_support"] == 20
    assert ranked.loc["pair_tvd", "min_generated_support"] == 20


def test_rank_skips_unavailable_opt_in_detail_tables():
    report = ss.MetricReport(
        scores={},
        details={
            "rare_levels": pd.DataFrame(
                columns=[
                    "column",
                    "level",
                    "abs_gap",
                    "p_real",
                    "p_synth",
                    "signed_gap",
                    "count_real",
                    "count_synth",
                ]
            ),
            "higher_order_triples": pd.DataFrame(
                columns=[
                    "a",
                    "b",
                    "c",
                    "triple_tvd",
                    "n_real",
                    "n_synth",
                ]
            ),
            "joint_tail_pairs": pd.DataFrame(
                columns=[
                    "conditioning",
                    "target",
                    "quantile",
                    "side",
                    "threshold_mode",
                    "direction",
                    "abs_gap",
                    "lambda_real",
                    "lambda_synth",
                    "signed_gap",
                    "n_cond_real",
                    "n_cond_synth",
                ]
            ),
        },
    )
    assert ss.rank_weaknesses(report).empty
