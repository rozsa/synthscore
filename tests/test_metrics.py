"""Schema, marginal and joint metrics: exact values on constructed cases, and
sanity checks against generators that are bad in a known way."""

import numpy as np
import pandas as pd
import pytest

from synthscore import MISSING, TableSchema, joint, marginal


@pytest.fixture
def table():
    g = np.random.default_rng(0)
    n = 2000
    x = g.normal(size=n)
    c = g.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2])
    shift = pd.Series(c).map({"a": 0.0, "b": 1.5, "c": -1.5}).to_numpy()
    df = pd.DataFrame({
        "x": x,
        "y": 0.9 * x + 0.3 * g.normal(size=n),      # strong num-num
        "z": shift + g.normal(size=n),               # depends on c (num-cat)
        "c": c,
        "d": np.where(g.random(n) < 0.8, c, "a"),    # depends on c (cat-cat)
    })
    schema = TableSchema(numerical=["x", "y", "z"], categorical=["c", "d"])
    return df, schema


def independent_marginals(df, seed=1):
    """Shuffle every column on its own: marginals are exact, dependence is destroyed."""
    g = np.random.default_rng(seed)
    return pd.DataFrame({c: g.permutation(df[c].to_numpy()) for c in df.columns})


class TestSchema:
    def test_integral_floats_and_ints_are_the_same_category(self):
        s = TableSchema(categorical=["k"])
        a = s.prepare(pd.DataFrame({"k": [1, 2, 3]}))
        b = s.prepare(pd.DataFrame({"k": [1.0, 2.0, 3.0]}))
        assert a["k"].tolist() == b["k"].tolist() == ["1", "2", "3"]

    def test_missing_categories_get_sentinel(self):
        s = TableSchema(categorical=["k"])
        out = s.prepare(pd.DataFrame({"k": ["a", None, np.nan]}))
        assert out["k"].tolist() == ["a", MISSING, MISSING]

    def test_literal_missing_label_remains_an_observed_category(self):
        schema = TableSchema(categorical=["k"])
        real = pd.DataFrame({"k": [MISSING, np.datetime64("NaT", "ns")]}, dtype=object)
        synth = pd.DataFrame({"k": ["a", None]})
        prepared = schema.prepare(real)
        pd.testing.assert_frame_equal(prepared, schema.prepare(prepared))
        scores = marginal.evaluate(real, synth, schema).scores
        assert scores["marginal.cat_tvd"] == 1.0
        assert scores["marginal.missing_rate_gap"] == 0.0

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="more than once"):
            TableSchema(["a"], ["a"])
        with pytest.raises(ValueError, match="target"):
            TableSchema(["a"], target="b")
        with pytest.raises(TypeError):
            TableSchema("abc")
        s = TableSchema(["a"])
        with pytest.raises(ValueError, match="missing columns"):
            s.prepare(pd.DataFrame({"b": [1.0]}))
        with pytest.raises(ValueError, match="non-numeric"):
            s.prepare(pd.DataFrame({"a": ["x"]}))
        with pytest.raises(ValueError, match="inf"):
            s.prepare(pd.DataFrame({"a": [np.inf]}))
        with pytest.raises(ValueError, match="at least one row"):
            s.prepare(pd.DataFrame(columns=["a"]))
        with pytest.raises(ValueError, match="duplicate columns"):
            s.prepare(pd.DataFrame([[1, 2]], columns=["a", "a"]))

    def test_task(self):
        assert TableSchema(["a"], ["t"], target="t").task == "classification"
        assert TableSchema(["a", "t"], target="t").task == "regression"
        assert TableSchema(["a"]).task is None

    @pytest.mark.parametrize("values", [pd.to_datetime(["2020-01-01", None]), [1 + 2j]])
    def test_numeric_schema_rejects_datetime_and_complex_values(self, values):
        with pytest.raises(ValueError, match="non-numeric"):
            TableSchema(["a"]).prepare(pd.DataFrame({"a": values}))


class TestMarginal:
    def test_identical_tables_are_ideal(self, table):
        df, schema = table
        scores = marginal.evaluate(df, df, schema).scores
        for name, spec in marginal.SCORES.items():
            assert scores[name] == pytest.approx(spec.ideal, abs=1e-12), name

    def test_translation_by_one_sd(self, table):
        df, schema = table
        syn = df.copy()
        syn["x"] = df["x"] + df["x"].std()
        row = marginal.evaluate(df, syn, schema).details["numerical"].set_index("column").loc["x"]
        # W1 between a distribution and its translate is exactly the shift.
        assert row["wasserstein"] == pytest.approx(1.0)
        assert row["mean_shift"] == pytest.approx(1.0)
        assert row["std_gap"] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("factor", [2.0, 0.5])
    def test_scaling_is_symmetric(self, table, factor):
        df, schema = table
        syn = df.copy()
        syn["x"] = df["x"] * factor
        row = marginal.evaluate(df, syn, schema).details["numerical"].set_index("column").loc["x"]
        assert row["std_gap"] == pytest.approx(0.5)
        assert row["iqr_gap"] == pytest.approx(0.5)
        assert row["tail_gap"] == pytest.approx(0.5)

    def test_collapsed_column_has_maximal_dispersion_gap(self, table):
        df, schema = table
        syn = df.copy()
        syn["x"] = 0.0
        row = marginal.evaluate(df, syn, schema).details["numerical"].set_index("column").loc["x"]
        assert row["std_gap"] == 1.0

    def test_categorical_exact_values(self):
        schema = TableSchema(categorical=["k"])
        real = pd.DataFrame({"k": ["a"] * 50 + ["b"] * 50})
        syn = pd.DataFrame({"k": ["a"] * 50 + ["z"] * 50})
        s = marginal.evaluate(real, syn, schema).scores
        assert s["marginal.cat_tvd"] == pytest.approx(0.5)
        assert s["marginal.cat_coverage"] == pytest.approx(0.5)
        assert s["marginal.cat_novel_mass"] == pytest.approx(0.5)
        assert s["marginal.cat_entropy_gap"] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("observed", "expected_tvd", "expected_gap"),
        [(["a", "b", None, None], 0.0, 0.5),
         (["a", "z", None, None], 0.5, 0.5),
         ([None] * 4, np.nan, 1.0)],
    )
    def test_categorical_tvd_excludes_missing_values(self, observed, expected_tvd, expected_gap):
        schema = TableSchema(categorical=["k"])
        real = pd.DataFrame({"k": ["a", "b"] * 2})
        synth = pd.DataFrame({"k": observed})
        for left, right in ((real, synth), (synth, real)):
            scores = marginal.evaluate(left, right, schema).scores
            assert scores["marginal.cat_tvd"] == pytest.approx(expected_tvd, nan_ok=True)
            assert scores["marginal.missing_rate_gap"] == pytest.approx(expected_gap)

    def test_missing_rate_gap(self):
        schema = TableSchema(["v"], ["k"])
        real = pd.DataFrame({"v": [1.0, 2.0, 3.0, np.nan], "k": ["a", "b", None, None]})
        syn = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0], "k": ["a", "b", "a", None]})
        # |0.25 - 0| and |0.5 - 0.25| -> mean 0.25
        assert marginal.evaluate(real, syn, schema).scores["marginal.missing_rate_gap"] == pytest.approx(0.25)

    def test_shuffled_columns_keep_marginals(self, table):
        df, schema = table
        scores = marginal.evaluate(df, independent_marginals(df), schema).scores
        assert scores["marginal.num_ks"] == pytest.approx(0.0, abs=1e-12)
        assert scores["marginal.cat_tvd"] == pytest.approx(0.0, abs=1e-12)


class TestJoint:
    def test_pair_tvd_uses_observed_cells_for_high_cardinality(self):
        real = pd.DataFrame({"a": np.arange(20_000), "b": np.arange(20_000)})
        synth = real.assign(b=np.roll(real["b"], 1))
        schema = TableSchema(categorical=["a", "b"])
        assert joint.evaluate(real, synth, schema).scores["joint.pair_tvd"] == pytest.approx(1.0)

    def test_identical_tables_are_ideal(self, table):
        df, schema = table
        scores = joint.evaluate(df, df, schema).scores
        for name, spec in joint.SCORES.items():
            assert scores[name] == pytest.approx(spec.ideal, abs=1e-12), name

    def test_independent_marginals_lose_dependence(self, table):
        df, schema = table
        rep = joint.evaluate(df, independent_marginals(df), schema)
        pairs = rep.details["pairs"].set_index(["a", "b"])
        # The synthetic association collapses towards 0, so the gap is about
        # the real association.
        for key in [("x", "y"), ("c", "d"), ("z", "c")]:
            assert abs(pairs.loc[key, "synth"]) < 0.1
            assert pairs.loc[key, "abs_diff"] == pytest.approx(abs(pairs.loc[key, "real"]), abs=0.1)
        assert rep.scores["joint.pair_tvd"] > 0.05

    def test_category_relabelling_does_not_change_scores(self, table):
        df, schema = table
        syn = independent_marginals(df)
        relabel = {"a": "zz", "b": "aa", "c": "mm"}
        df2, syn2 = df.replace({"c": relabel}), syn.replace({"c": relabel})
        a = joint.evaluate(df, syn, schema).scores
        b = joint.evaluate(df2, syn2, schema).scores
        for k in a:
            assert a[k] == pytest.approx(b[k]), k

    def test_pair_tvd_detects_non_monotone_dependence(self):
        # y = x^2: Spearman ~0 in both tables, but the bivariate law differs.
        g = np.random.default_rng(0)
        x = g.normal(size=3000)
        real = pd.DataFrame({"x": x, "y": x**2})
        syn = independent_marginals(real)
        rep = joint.evaluate(real, syn, TableSchema(["x", "y"]))
        assert rep.scores["joint.num_num_spearman_mae"] < 0.1
        assert rep.scores["joint.pair_tvd"] > 0.3

    def test_point_masses_merge_bins(self):
        real = pd.DataFrame({"x": [0.0] * 90 + list(np.arange(1.0, 11.0)), "y": np.arange(100.0)})
        rep = joint.evaluate(real, real, TableSchema(["x", "y"]))
        assert rep.scores["joint.pair_tvd"] == 0.0


class TestStrongPairs:
    def test_selection_uses_real_table_only(self, table):
        df, schema = table
        a = joint.evaluate(df, df, schema).details["pairs"]["strong"]
        b = joint.evaluate(df, independent_marginals(df), schema).details["pairs"]["strong"]
        assert a.tolist() == b.tolist()

    def test_expected_pairs_and_counts(self, table):
        df, schema = table
        rep = joint.evaluate(df, df, schema)
        pairs = rep.details["pairs"]
        strong = {frozenset(p) for p in zip(pairs.a[pairs.strong], pairs.b[pairs.strong], strict=True)}
        assert strong == {frozenset(p) for p in [("x", "y"), ("c", "d"), ("z", "c"), ("z", "d")]}
        counts = rep.details["strong_summary"].set_index("kind")
        assert counts.loc["num_num", ["n_pairs", "n_strong"]].tolist() == [3, 1]

    def test_strong_score_is_not_diluted(self, table):
        df, schema = table
        s = joint.evaluate(df, independent_marginals(df), schema).scores
        # One of three numerical pairs is dependent.
        assert s["joint.num_num_spearman_mae"] < 0.4
        assert s["joint.num_num_spearman_mae_strong"] > 0.8
        assert s["joint.pair_tvd_strong"] > s["joint.pair_tvd"]

    def test_collapsed_column_counts_as_lost_dependence(self, table):
        df, schema = table
        rep = joint.evaluate(df, df.assign(x=0.0), schema)
        real_rho = rep.details["pairs"].set_index(["a", "b"]).loc[("x", "y"), "real"]
        assert rep.scores["joint.num_num_spearman_mae_strong"] == pytest.approx(real_rho)

    def test_sign_flip_is_penalised_twice_the_strength(self, table):
        df, schema = table
        rep = joint.evaluate(df, df.assign(y=-df["y"]), schema)
        real_rho = rep.details["pairs"].set_index(["a", "b"]).loc[("x", "y"), "real"]
        assert rep.scores["joint.num_num_spearman_mae_strong"] == pytest.approx(2 * real_rho)

    def test_nan_when_no_pair_qualifies(self, table):
        df, schema = table
        rep = joint.evaluate(df, df, schema, strong_thresholds={"num_num": 0.999})
        assert np.isnan(rep.scores["joint.num_num_spearman_mae_strong"])
        assert rep.scores["joint.cat_cat_cramers_v_mae_strong"] == 0.0

    def test_unknown_threshold_key_is_rejected(self, table):
        df, schema = table
        with pytest.raises(ValueError, match="unknown pair kinds"):
            joint.evaluate(df, df, schema, strong_thresholds={"numnum": 0.5})


class TestAllMissingSyntheticColumn:
    """A synthetic column with no values must never drop out of an average."""

    def test_joint_counts_it_as_no_association(self, table):
        df, schema = table
        rep = joint.evaluate(df, df.assign(x=np.nan), schema)
        pairs = rep.details["pairs"].set_index(["a", "b"])
        assert pairs.loc[("x", "y"), "synth_undefined"]
        assert pairs.loc[("x", "y"), "abs_diff"] == pytest.approx(pairs.loc[("x", "y"), "real"])
        assert rep.scores["joint.num_num_spearman_mae_strong"] > 0.8
        assert rep.scores["joint.num_num_spearman_mae"] > 0.25

    def test_marginal_takes_worst_values(self, table):
        df, schema = table
        rep = marginal.evaluate(df, df.assign(x=np.nan), schema)
        row = rep.details["numerical"].set_index("column").loc["x"]
        assert row[["std_gap", "iqr_gap", "tail_gap"]].tolist() == [1.0] * 3
        assert np.isnan(row["ks"])
        assert rep.scores["marginal.num_ks"] == 0.0
        assert rep.scores["marginal.missing_rate_gap"] == pytest.approx(1 / 5)
        assert rep.scores["marginal.num_wasserstein"] == np.inf
        assert rep.scores["marginal.num_mean_shift"] == np.inf

    @pytest.mark.parametrize("valid_synth", [0, 1])
    def test_sparse_column_shortfall_is_reported_without_penalty(self, valid_synth):
        real = pd.DataFrame({"x": [0.0, 1.0] * 2 + [np.nan] * 996, "c": ["a", "b"] * 500})
        synth = pd.DataFrame({"x": [0.0] * valid_synth + [np.nan] * (20 - valid_synth),
                              "c": ["a", "b"] * 10})
        schema = TableSchema(numerical=["x"], categorical=["c"])
        shapes = marginal.evaluate(real, synth, schema)
        assert shapes.details["numerical"].loc[0, "synth_shortfall_skipped"]
        if valid_synth:
            assert shapes.scores["marginal.num_ks"] == pytest.approx(0.5)
        else:
            assert np.isnan(shapes.scores["marginal.num_ks"])
        assert np.isnan(shapes.scores["marginal.num_wasserstein"])
        assert shapes.scores["marginal.missing_rate_gap"] > 0
        trends = joint.evaluate(real, synth, schema)
        assert trends.details["pairs"].loc[0, "synth_shortfall_skipped"]
        assert np.isnan(trends.scores["joint.num_cat_eta_mae_strong"])
        assert trends.scores["joint.pair_tvd_strong"] > 0

    def test_numeric_pair_shortfall_uses_overlap(self):
        real = pd.DataFrame({
            "x": [*range(501), *([np.nan] * 499)],
            "y": [*([np.nan] * 499), *range(501)],
        })
        synth = pd.concat([real.head(50), real.tail(50)], ignore_index=True)
        schema = TableSchema(numerical=["x", "y"])
        trends = joint.evaluate(real, synth, schema)
        assert trends.details["strong_summary"].set_index("kind").loc["num_num", "n_strong_skipped"] == 1
        assert np.isnan(trends.scores["joint.num_num_spearman_mae_strong"])
