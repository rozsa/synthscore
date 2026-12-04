"""Checks for the association, marginal, rare-level, joint-tail and many-table plots against their inputs."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore._stats import ks_distance
from synthscore.metrics import joint_tails, rare_slices

pytest.importorskip("matplotlib")
R = ss.reporting


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _tables(seed=0, n=3000, shift=0.0, rho=0.6, rare=(0.03, 0.015, 0.005)):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    probs = [0.95 - sum(rare) - 0.3, 0.3 + 0.0, *rare]
    probs = np.array(probs) / sum(probs)
    return pd.DataFrame({
        "x": z[:, 0] + shift,
        "y": rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1],
        "g": rng.choice(["a", "b", "r1", "r2", "r3"], size=n, p=probs),
        "h": rng.choice(["u", "v"], size=n),
    })


SCHEMA = ss.TableSchema(numerical=["x", "y"], categorical=["g", "h"])


def _draw(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig).draw()


# ---- association heatmaps ----------------------------------------------------------------------------------


def test_association_cells_are_the_absolute_pair_values_and_the_signed_difference():
    pairs = pd.DataFrame({
        "a": ["x", "x", "y"], "b": ["y", "g", "g"], "kind": ["num_num", "num_cat", "num_cat"],
        "real": [-0.6, 0.4, 0.1], "synth": [0.2, 0.1, 0.1],
    })
    fig = R.plot_association_heatmaps(pairs)
    real, synth, diff = (ax.images[0].get_array() for ax in fig.axes[:3])
    names = ["x", "y", "g"]
    assert real[names.index("x"), names.index("y")] == pytest.approx(0.6)  # absolute value
    assert real[names.index("y"), names.index("x")] == pytest.approx(0.6)  # symmetric
    assert synth[0, 1] == pytest.approx(0.2)
    assert diff[0, 1] == pytest.approx(0.2 - (-0.6))  # signed: a reversed correlation is a large difference
    assert diff[0, 2] == pytest.approx(0.1 - 0.4)
    assert np.ma.is_masked(real[0, 0])  # the diagonal is blank


def test_association_heatmaps_accept_a_report_and_reject_a_table_without_pairs():
    report = ss.diagnose(_tables(), _tables(1), SCHEMA)
    assert len(R.plot_association_heatmaps(report).axes) >= 3
    with pytest.raises(TypeError, match="pairs"):
        R.plot_association_heatmaps(object())
    with pytest.raises(ValueError, match="missing columns"):
        R.plot_association_heatmaps(pd.DataFrame({"a": [1]}))
    with pytest.raises(ValueError, match="do not appear"):
        R.plot_association_heatmaps(report, columns=["x", "nope"])


# ---- ECDF and category shares ------------------------------------------------------------------------------


def test_ecdf_curves_are_the_empirical_cdfs_and_the_gap_is_the_ks_statistic():
    real, synth = _tables(0), _tables(1, shift=0.5)
    fig = R.plot_ecdf_comparison(real, synth, SCHEMA, columns=["x"])
    ax = fig.axes[0]
    real_line, synth_line = ax.lines[0], ax.lines[1]
    grid = real_line.get_xdata()
    at = np.searchsorted(grid, 0.0)
    expected = (np.sort(real["x"].to_numpy()) <= grid[at]).mean()
    assert real_line.get_ydata()[at] == pytest.approx(expected)
    assert real_line.get_ydata()[-1] == 1.0 and synth_line.get_ydata()[-1] == 1.0
    ks = ks_distance(real["x"].to_numpy(), synth["x"].to_numpy())
    assert any(text.get_text() == f"KS {ks:.3f}" for text in ax.texts)
    assert max(abs(real_line.get_ydata() - synth_line.get_ydata())) == pytest.approx(ks, abs=0.01)


def test_ecdf_with_several_models_draws_one_curve_each_and_names_the_ones_left_out():
    fig = R.plot_ecdf_comparison(_tables(), {"m1": _tables(1), "m2": _tables(2)}, SCHEMA, max_columns=1)
    assert len(fig.axes[0].lines) == 3  # real and two models
    assert "Not drawn, because of max_columns=1: y" in fig.synthscore_note
    assert not any(t.get_text().startswith("KS") for t in fig.axes[0].texts)


def test_category_shares_are_the_value_counts_and_tvd_uses_every_level():
    real, synth = _tables(0), _tables(1, rare=(0.0, 0.0, 0.0))
    fig = R.plot_category_shares(real, synth, SCHEMA, columns=["g"], top=3)
    ax = fig.axes[0]
    widths = [patch.get_width() for patch in ax.patches]
    shown = len(widths) // 2  # the real bars come first, then the synthetic ones: top 3 levels and "other"
    shares = real["g"].value_counts(normalize=True)
    assert widths[:shown][: 3] == pytest.approx(list(shares.iloc[:3]))
    assert widths[:shown][3] == pytest.approx(shares.iloc[3:].sum())
    assert widths[shown:][0] == pytest.approx(synth["g"].eq(shares.index[0]).mean())
    levels = set(real["g"]) | set(synth["g"])
    tvd = 0.5 * sum(
        abs(real["g"].eq(level).mean() - synth["g"].eq(level).mean()) for level in levels
    )
    assert any(t.get_text() == f"TVD {tvd:.3f}" for t in ax.texts)
    assert any(label.get_text().startswith("other (") for label in ax.get_yticklabels())


def test_marginal_plots_refuse_unknown_columns_and_bad_inputs():
    with pytest.raises(ValueError, match="not numerical columns"):
        R.plot_ecdf_comparison(_tables(), _tables(1), SCHEMA, columns=["g"])
    with pytest.raises(ValueError, match="not categorical columns"):
        R.plot_category_shares(_tables(), _tables(1), SCHEMA, columns=["x"])
    with pytest.raises(ValueError, match="top"):
        R.plot_category_shares(_tables(), _tables(1), SCHEMA, top=0)
    with pytest.raises(ValueError, match="mapping"):
        R.plot_ecdf_comparison(_tables(), {}, SCHEMA)


# ---- rare levels and joint tails ---------------------------------------------------------------------------


def test_rare_level_points_are_the_shares_and_an_absent_level_sits_on_the_zero_line():
    real = _tables(0, rare=(0.03, 0.015, 0.005))
    synth = _tables(1, rare=(0.02, 0.01, 0.0))
    levels = rare_slices.evaluate(real, synth, SCHEMA).details["rare_levels"]
    fig = R.plot_rare_levels(levels)
    ax = fig.axes[0]
    drawn = np.vstack([collection.get_offsets() for collection in ax.collections])
    present = levels[levels["p_synth"] > 0]
    for _, row in present.iterrows():
        assert np.isclose(drawn, [row["p_real"], row["p_synth"]]).all(axis=1).any()
    absent = levels[levels["p_synth"] == 0]
    assert len(absent) >= 1
    ticks = zip(ax.get_yticks(), ax.get_yticklabels(), strict=False)
    floor = [float(v) for v, t in ticks if t.get_text() == "0"]
    assert floor and np.isclose(drawn[:, 1], floor[0]).sum() == len(absent)
    assert any(t.get_text().startswith("g=r3") for t in ax.texts)  # the worst level is named


def test_rare_level_plot_accepts_a_report_and_refuses_empty_tables():
    report = rare_slices.evaluate(_tables(0), _tables(1), SCHEMA)
    assert R.plot_rare_levels(report) is not None
    with pytest.raises(ValueError, match="no rare levels"):
        R.plot_rare_levels(report.details["rare_levels"].iloc[0:0])
    with pytest.raises(ValueError, match="missing columns"):
        R.plot_rare_levels(pd.DataFrame({"column": []}))


def test_joint_tail_points_are_the_valid_lambda_pairs_of_the_chosen_mode():
    real, synth = _tables(0, rho=0.7), _tables(1, rho=0.2)
    table = joint_tails.evaluate(real, synth, SCHEMA, quantiles=(0.9, 0.95)).details["joint_tail_pairs"]
    fig = R.plot_joint_tails(table, mode="reference")
    usable = table[(table["threshold_mode"] == "reference") & (table["status_real"] == "valid")
                   & (table["status_synth"] == "valid")]
    drawn = sum(len(c.get_offsets()) for ax in fig.axes for c in ax.collections)
    assert drawn == len(usable)
    upper = fig.axes[0].collections[0].get_offsets()
    cell = usable[(usable["side"] == "upper") & (usable["quantile"] == 0.9)]
    assert sorted(map(tuple, np.round(upper, 9))) == sorted(
        zip(np.round(cell["lambda_real"], 9), np.round(cell["lambda_synth"], 9), strict=True)
    )
    with pytest.raises(ValueError, match="mode"):
        R.plot_joint_tails(table, mode="nope")
    with pytest.raises(TypeError):
        R.plot_joint_tails(object())


# ---- paired summary over many tables -----------------------------------------------------------------------


def _results(k=12, seed=0):
    rs = np.random.default_rng(seed)
    rows = []
    for i in range(k):
        d = rs.normal(-0.03, 0.04)
        rows.append(dict(dataset=f"t{i}", metric="crps", delta=d, ci_lower=d - 0.02, ci_upper=d + 0.02))
    return pd.DataFrame(rows)


def test_summary_mean_row_and_interval_are_the_mean_and_t_interval_over_tables():
    from matplotlib.collections import LineCollection, PathCollection
    from scipy import stats

    results = _results(12)
    fig = R.plot_paired_summary(results, candidate="A", baseline="B", confidence=0.9)
    ax = fig.axes[0]
    delta = results["delta"].to_numpy()
    half = stats.t.ppf(0.95, 11) * delta.std(ddof=1) / np.sqrt(12)
    points = [c for c in ax.collections if isinstance(c, PathCollection) and len(c.get_offsets()) == 1]
    mean_point = points[0].get_offsets()[0]
    assert mean_point[0] == pytest.approx(delta.mean()) and mean_point[1] == 0.5
    segments = [seg for c in ax.collections if isinstance(c, LineCollection) for seg in c.get_segments()]
    (x0, _), (x1, _) = next(seg for seg in segments if seg[0][1] == 0.5)
    assert (x0, x1) == pytest.approx((delta.mean() - half, delta.mean() + half))


def test_summary_counts_the_tables_the_candidate_wins_and_colours_by_the_interval():
    results = _results(12)
    fig = R.plot_paired_summary(results, candidate="A", baseline="B")
    wins = int((results["delta"] < 0).sum())
    assert f"A scores lower on {wins} of 12 tables" in fig.synthscore_note
    from matplotlib.colors import to_hex

    colors = {to_hex(c) for c in fig.axes[0].collections[0].get_colors()}
    assert colors <= {to_hex(fig.axes[0].collections[0].get_colors()[0]), "#3f8a3c", "#c0392b", "#777777"}


def test_summary_rows_are_sorted_and_long_lists_are_not_named():
    few = R.plot_paired_summary(_results(8))
    labels = [t.get_text() for t in few.axes[0].get_yticklabels()]
    assert labels[0] == "mean" and len(labels) == 9
    many = R.plot_paired_summary(_results(45))
    assert [t.get_text() for t in many.axes[0].get_yticklabels()] == ["mean"]
    scatter = next(c for c in few.axes[0].collections if len(c.get_offsets()) == 8)
    ordered = scatter.get_offsets()[:, 0]
    assert list(ordered) == sorted(ordered, reverse=False)


def test_summary_without_intervals_or_with_two_tables_still_draws_and_says_less():
    plain = _results(2).drop(columns=["ci_lower", "ci_upper"])
    fig = R.plot_paired_summary(plain)
    assert fig.axes  # no per-table interval, and no interval for the mean with fewer than three tables
    with pytest.raises(ValueError, match="missing columns"):
        R.plot_paired_summary(pd.DataFrame({"dataset": ["a"]}))
    with pytest.raises(ValueError, match="not in results"):
        R.plot_paired_summary(_results(4), metrics=["nope"])
    with pytest.raises(ValueError, match="confidence"):
        R.plot_paired_summary(_results(4), confidence=1.5)


def test_panels_leave_no_empty_cell_when_a_tidier_layout_exists():
    from synthscore.reporting._panels import choose_columns

    assert choose_columns(4, 3) == 2 and choose_columns(6, 3) == 3 and choose_columns(5, 3) == 3
    assert choose_columns(1, 3) == 1 and choose_columns(3, 2) == 2 and choose_columns(7, 3) == 2


def test_every_panel_of_the_share_and_summary_plots_has_a_y_title():
    shares = R.plot_category_shares(_tables(), _tables(1), SCHEMA)
    assert [ax.get_ylabel() for ax in shares.axes] == ["Level", "Level"]
    summary = R.plot_paired_summary(_results(6))
    assert summary.axes[0].get_ylabel() == "Table, sorted by difference"
    assert R.plot_paired_summary(_results(6), sort=False).axes[0].get_ylabel() == "Table"


def test_heatmap_axes_carry_the_column_names_as_ticks_and_no_redundant_titles():
    fig = R.plot_association_heatmaps(ss.diagnose(_tables(), _tables(1), SCHEMA))
    for ax in fig.axes[:3]:
        across = [t.get_text() for t in ax.get_xticklabels()]
        assert sorted(across) == ["g", "h", "x", "y"]
        assert [t.get_text() for t in ax.get_yticklabels()] == across  # the same order on both axes
        assert ax.get_xlabel() == "" and ax.get_ylabel() == ""


def _benchmark(k=15, seed=0):
    rs = np.random.default_rng(seed)
    rows = []
    for d in range(k):
        for metric, base in (("marginal.num_ks", 0.05), ("joint.pair_tvd", 0.2)):
            b = base * (1 + rs.normal(0, 0.2))
            rows.append(dict(dataset=f"d{d}", generator="TabPFN", metric=metric, value=b))
            value = b * (0.8 + rs.normal(0, 0.1))
            rows.append(dict(dataset=f"d{d}", generator="DiT", metric=metric, value=value))
    return ss.reporting.summarize_benchmark(pd.DataFrame(rows), baseline="TabPFN")


def test_a_benchmark_report_is_drawn_from_its_matched_effects_with_the_mean_over_datasets():
    report = _benchmark()
    fig = R.plot_paired_summary(report)
    effects = report.dataset_effects
    ks = effects[effects["metric"] == "marginal.num_ks"]
    wins = int((ks["error_delta"] < 0).sum())
    assert f"DiT scores lower on {wins} of 15 tables" in fig.synthscore_note
    assert fig.axes[0].get_title(loc="left") == "Numeric KS Distance"
    assert fig.axes[0].get_xlabel() == "Error difference, DiT \u2212 TabPFN"
    row = report.summary[report.summary["metric"] == "marginal.num_ks"].iloc[0]
    singles = [c for c in fig.axes[0].collections if type(c).__name__ == "PathCollection"]
    mean = next(c for c in singles if len(c.get_offsets()) == 1).get_offsets()[0, 0]
    assert mean == pytest.approx(row["mean_error_delta"])


def test_tied_datasets_are_grey_and_do_not_count_as_wins():
    report = _benchmark()
    report.dataset_effects.loc[report.dataset_effects.index[0], ["tied", "error_delta"]] = [True, -0.5]
    fig = R.plot_paired_summary(report)
    from matplotlib.colors import to_hex

    first = report.dataset_effects.iloc[0]["metric"]
    ks = report.dataset_effects[report.dataset_effects["metric"] == first]
    # the tied table has the lowest difference, so it is the first point of the sorted panel
    points = next(c for c in fig.axes[0].collections if len(c.get_offsets()) == 15)
    colors = [to_hex(c).upper() for c in points.get_facecolor()]
    assert colors[0] == "#4E5E62"  # tied: grey, although its difference is the most negative
    assert "#3F8A3C" in colors[1:]  # untied tables below zero are the "better" colour
    wins = int(((ks["error_delta"] < 0) & ~ks["tied"].astype(bool)).sum())
    assert f"scores lower on {wins} of 15 tables" in fig.synthscore_note


def test_a_report_with_several_generators_needs_to_be_told_which():
    report = _benchmark()
    extra = report.dataset_effects.assign(generator="Other")
    report.dataset_effects = pd.concat([report.dataset_effects, extra])
    with pytest.raises(ValueError, match="several generators"):
        R.plot_paired_summary(report)
    with pytest.raises(ValueError, match="not in the report"):
        R.plot_paired_summary(report, generator="Nope")
    assert R.plot_paired_summary(report, generator="Other") is not None


def test_per_table_deltas_average_columns_with_equal_weight_and_carry_no_interval():
    def table(deltas):
        return pd.DataFrame({
            "slice": "all", "column": [f"c{i}" for i in range(len(deltas))], "metric": "crps",
            "delta": deltas,
        })

    result = R.per_table_deltas({"a": table([-0.2, -0.4]), "b": table([0.1, 0.1, 0.1, 0.4])})
    assert list(result["dataset"]) == ["a", "b"]
    assert result["delta"].tolist() == pytest.approx([-0.3, 0.175])
    assert "ci_lower" not in result
    assert R.plot_paired_summary(result) is not None
    with pytest.raises(ValueError, match="no rows for slice"):
        R.per_table_deltas({"a": table([0.1])}, slice="rare")
    with pytest.raises(ValueError, match="empty"):
        R.per_table_deltas({})
