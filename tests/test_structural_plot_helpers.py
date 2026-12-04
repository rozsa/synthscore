"""Checks for the public structural plot helpers: nothing clipped, names kept, one visual language."""

import itertools

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting._shared import COLORS, INK, PAPER
from synthscore.reporting._structural import fit_cluster_region

pytest.importorskip("matplotlib")

R = ss.reporting


@pytest.fixture(autouse=True)
def _close_figures():
    """The helpers return pyplot figures, which stay open until closed."""
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _tables(count, columns=("x", "y"), n=300, seed=0):
    rng = np.random.default_rng(seed)
    names = ["reference"] + [f"model {i}" for i in range(1, count)]
    return {
        name: pd.DataFrame(rng.normal(shift, 1.0, (n, len(columns))), columns=list(columns))
        for shift, name in enumerate(names)
    }


def _figures(count):
    tables = _tables(count)
    strata = list(itertools.product([0, 1], [0, 1]))
    cat = {
        name: frame.assign(c1=(frame.x > 0).astype(int), c2=(frame.y > 0).astype(int))
        for name, frame in tables.items()
    }
    bars = pd.DataFrame({"KS x": np.linspace(0, 0.3, count), "KS y": np.linspace(0, 0.2, count)},
                        index=list(tables))
    return {
        "cluster": R.plot_cluster_scatters(
            tables, "x", "y", fit_cluster_region(tables["reference"], "x", "y"), reference_name="reference",
        ),
        "tail": R.plot_tail_scatters(tables, "x", "y", 2.0, reference_name="reference"),
        "boxplots": R.plot_conditional_boxplots(cat, "x", ["c1", "c2"], strata, reference_name="reference"),
        "ks": R.plot_ks_bars(tables, ["x", "y"], reference="reference"),
        "densities": R.plot_marginal_densities(tables, ["x", "y"], reference_name="reference"),
        "bars": R.plot_metric_bars(bars, ["KS x", "KS y"], reference="reference"),
    }


def _overflow(fig):
    """Largest number of pixels any title or axis label sticks out past the canvas."""
    fig.canvas.draw()  # the layout is solved at draw time
    renderer = fig.canvas.get_renderer()
    canvas, worst = fig.bbox, 0.0
    for ax in fig.axes:
        for text in (ax._left_title, ax.title, ax.xaxis.label, ax.yaxis.label):
            if text.get_text():
                box = text.get_window_extent(renderer)
                sides = (canvas.y0 - box.y0, box.y1 - canvas.y1, canvas.x0 - box.x0, box.x1 - canvas.x1)
                worst = max(worst, *sides)
    return worst


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_no_title_or_axis_label_is_cut_off_by_the_canvas(count):
    for name, fig in _figures(count).items():
        assert _overflow(fig) <= 0.5, f"{name} with {count} panels is clipped"


def test_every_figure_has_the_same_paper_background():
    from matplotlib.colors import to_hex

    for name, fig in _figures(2).items():
        assert to_hex(fig.get_facecolor()).upper() == to_hex(PAPER).upper(), name


def test_column_names_are_shown_as_written_not_recased():
    tables = _tables(2, columns=("BMI", "x_ray"))
    fig = R.plot_marginal_densities(tables, ["BMI", "x_ray"], reference_name="reference")
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["BMI", "x_ray"]
    bars = pd.DataFrame({"KS x": [0.0, 0.2]}, index=["reference", "late"])
    fig = R.plot_metric_bars(bars, ["KS x"], reference="reference")
    assert fig.axes[0].get_title(loc="left") == "KS x"
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["Reference", "Late"]


def test_bars_tell_the_models_apart_with_the_reference_dark_like_the_other_plots():
    from matplotlib.colors import to_hex

    bars = pd.DataFrame({"m": [0.0, 0.1, 0.2]}, index=["reference", "a", "b"])
    (ax,) = R.plot_metric_bars(bars, ["m"], reference="reference").axes
    faces = [to_hex(patch.get_facecolor()).upper() for patch in ax.patches]
    assert faces[0] == to_hex(INK).upper()
    assert len(set(faces)) == 3
    assert faces[1] == to_hex(COLORS[1]).upper()


def test_every_bar_states_its_value_so_a_zero_reference_is_not_invisible():
    bars = pd.DataFrame({"m": [0.0, 0.123456, 0.2]}, index=["reference", "a", "b"])
    (ax,) = R.plot_metric_bars(bars, ["m"], reference="reference").axes
    assert [t.get_text() for t in ax.texts] == ["0", "0.123", "0.2"]


def test_boxplot_strata_are_labelled_with_the_values_of_the_conditioning_columns():
    tables = _tables(2)
    cat = {n: f.assign(c1=(f.x > 0).astype(int), c2=(f.y > 0).astype(int)) for n, f in tables.items()}
    strata = list(itertools.product([0, 1], [0, 1]))
    ax = R.plot_conditional_boxplots(cat, "x", ["c1", "c2"], strata).axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0, 0", "0, 1", "1, 0", "1, 1"]
    assert ax.get_xlabel() == "Stratum: c1, c2"


def test_ks_bars_label_the_value_axis_on_every_panel_and_draw_a_visible_axis_line():
    from matplotlib.colors import to_hex

    fig = R.plot_ks_bars(_tables(3), ["x", "y"], reference="reference")
    assert [ax.get_ylabel() for ax in fig.axes] == ["KS statistic", "KS statistic"]
    for ax in fig.axes:
        assert ax.spines["left"].get_visible()
        assert to_hex(ax.spines["left"].get_edgecolor()).upper() == "#4E5E62"  # not the pale rule colour


def test_metric_bars_always_label_the_value_axis_and_the_label_can_be_set_or_turned_off():
    bars = pd.DataFrame({"KS x": [0.0, 0.2], "bridge_mass": [0.0, 0.1]}, index=["reference", "a"])
    auto = R.plot_metric_bars(bars, ["KS x", "bridge_mass"], reference="reference")
    assert [ax.get_ylabel() for ax in auto.axes] == ["KS statistic", "Bridge mass"]
    named = R.plot_metric_bars(bars, ["KS x"], ylabel="distance")
    assert [ax.get_ylabel() for ax in named.axes] == ["distance"]
    assert [ax.get_ylabel() for ax in R.plot_metric_bars(bars, ["KS x"], ylabel="").axes] == [""]


def test_value_labels_follow_value_format_and_are_not_doubled_or_forced():
    bars = pd.DataFrame({"m": [0.0, 0.12345]}, index=["reference", "a"])
    (ax,) = R.plot_metric_bars(bars, ["m"], value_format="%.3f").axes
    assert [t.get_text() for t in ax.texts] == ["0.000", "0.123"]
    (ax,) = R.plot_metric_bars(bars, ["m"], value_format=None).axes
    assert len(ax.texts) == 0
