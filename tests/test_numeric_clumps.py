"""Reference-fitted continuous clump screening."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss


def test_clump_screen_localizes_group_smearing_on_fixed_reference():
    rng = np.random.default_rng(92)

    def sample():
        return pd.DataFrame({
            "x": np.r_[rng.normal(0, 0.002, size=160), rng.normal(4, 1, size=440)],
            "group": ["clump"] * 160 + ["spread"] * 440,
        })

    reference, real = sample(), sample()
    synthetic = real.copy()
    synthetic.loc[synthetic.group == "clump", "x"] *= 20
    schema = ss.TableSchema(numerical=["x"], categorical=["group"])
    comparison = ss.compare_runs(
        real, {"spread": {0: synthetic}, "matched": {0: real}}, schema,
        reference=reference, continuous_clumps=True,
    )
    table = comparison.reports["spread"][0].details["continuous_clumps"]
    row = table.query("category == 'clump'").iloc[0]
    matched = comparison.reports["matched"][0].details["continuous_clumps"]
    same_region = matched.query("category == 'clump'").iloc[0]
    assert row.lower == same_region.lower and row.upper == same_region.upper
    assert row.synth_width / row.real_width == pytest.approx(20)
    assert row.synth_mass < row.real_mass
    assert row.n_valid_real == row.n_valid_synth == 160
    ranking = ss.rank_weaknesses(comparison, generator="spread", baseline="matched")
    width = ranking.query("family == 'continuous_clump_width' and region == 'clump'").iloc[0]
    assert width.columns == ("x", "group")
    assert width.excess_vs_baseline == pytest.approx(0.95)


def test_clump_screen_ignores_smooth_reference_and_atom_only_window():
    x = np.linspace(-1, 1, 500)
    table = pd.DataFrame({"smooth": x, "atom": np.r_[np.zeros(200), x[:300]]})
    schema = ss.TableSchema(numerical=list(table))
    result = ss.numeric_profiles.clumps(table, table, schema, reference=table)
    assert result.details["continuous_clumps"].empty


def test_clump_screen_requires_enough_distinct_values_in_reference_window():
    values = np.r_[0.0, 0.001, 0.002, np.linspace(1, 5, 17)]
    reference = pd.DataFrame({"x": values})
    schema = ss.TableSchema(numerical=["x"])
    default = ss.numeric_profiles.clumps(reference, reference, schema, reference=reference)
    assert default.details["continuous_clumps"].empty

    exploratory = ss.numeric_profiles.clumps(
        reference, reference, schema, reference=reference, min_window_count=3,
    )
    assert exploratory.details["continuous_clumps"]["n_distinct_reference_window"].tolist() == [3]


def test_configurable_clump_window_flows_through_comparison_and_ranking():
    background = np.linspace(-1, 1, 1950)
    reference = pd.DataFrame({"x": np.r_[background, np.linspace(-0.001, 0.001, 50)]})
    real = reference.assign(x=reference.x + 0.000001)
    synthetic = real.assign(x=np.linspace(-1, 1, len(real)))
    schema = ss.TableSchema(numerical=["x"])

    default = ss.diagnose(real, synthetic, schema, reference=reference, continuous_clumps=True)
    assert default.details["continuous_clumps"].empty
    comparison = ss.compare_runs(
        real, {"candidate": {0: synthetic}}, schema, reference=reference,
        continuous_clumps={"column_mass": 0.02},
    )
    rank = ss.rank_weaknesses(comparison).query("family == 'continuous_clump_width'").iloc[0]
    assert rank.columns == ("x",)
    assert rank.generated_value > 10 * rank.target_value


def test_clump_reference_endpoints_include_boundary_observations():
    # For 90 rows, converting order statistic 23 to a quantile and back can
    # round its position upward. The discovery bounds must use the exact rows.
    narrow = np.linspace(1, 1.001, 10)
    reference = pd.DataFrame({"x": np.r_[np.linspace(-50, -5, 23), narrow, np.linspace(5, 60, 57)]})
    schema = ss.TableSchema(numerical=["x"])
    result = ss.numeric_profiles.clumps(reference, reference, schema, reference=reference)
    row = result.details["continuous_clumps"].iloc[0]
    assert (row.lower, row.upper) == (narrow[0], narrow[-1])
    assert row.n_distinct_reference_window == 10
    assert row.reference_mass == pytest.approx(10 / 90)


def test_diagnose_rejects_invalid_clump_configuration():
    table = pd.DataFrame({"x": range(30)})
    with pytest.raises(TypeError, match="boolean or a mapping"):
        ss.diagnose(table, table, ss.TableSchema(numerical=["x"]), reference=table, continuous_clumps="yes")
