"""Checks that figures drawn for a paper meet what a paper needs: width, type size, colour, fonts, caption."""

import itertools

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting._style import SCREEN, current_style

pytest.importorskip("matplotlib")

R = ss.reporting
OKABE_ITO = {"#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _compare_table():
    rows = []
    cases = [("a", "crps", -0.3, 0.1), ("b", "crps", 0.2, 0.1), ("k", "brier", -0.1, 0.2)]
    for column, metric, delta, spread in cases:
        rows.append(dict(
            slice="all", column=column, metric=metric, n_inputs=325, n_candidate=325, n_baseline=325,
            n_paired=325,
            candidate=0.4, baseline=0.5, delta=delta, ci_lower=delta - spread, ci_upper=delta + spread,
            candidate_ci_lower=0.3, candidate_ci_upper=0.5, baseline_ci_lower=0.4, baseline_ci_upper=0.6,
        ))
    return pd.DataFrame(rows)


def _tables(count=3, n=300, seed=0):
    rng = np.random.default_rng(seed)
    names = ["reference"] + [f"model {i}" for i in range(1, count)]
    return {
        name: pd.DataFrame(rng.normal(shift, 1.0, (n, 2)), columns=["x", "y"])
        for shift, name in enumerate(names)
    }


def _every_figure(width="double"):
    """One figure from each plot helper, drawn inside the paper style."""
    from synthscore.reporting._structural import fit_cluster_region

    tables = _tables()
    categorical = {k: f.assign(c1=(f.x > 0).astype(int), c2=(f.y > 0).astype(int)) for k, f in tables.items()}
    scores = pd.DataFrame(
        {"marginal.num_ks": [0.01, 0.03], "marginal.cat_tvd": [0.02, 0.2], "joint.pair_tvd": [0.05, 0.4]},
        index=["a", "b"],
    )
    rng = np.random.default_rng(1)
    index = np.arange(200)
    target = pd.DataFrame({"y": rng.normal(size=200)}, index=index)
    synth = pd.DataFrame({"y": rng.normal(size=200 * 9)}, index=np.tile(index, 9))
    bars = pd.DataFrame({"KS x": [0.0, 0.1, 0.2], "KS y": [0.0, 0.2, 0.1]}, index=list(tables))
    def with_rare(frame, every):
        rows = np.arange(len(frame))
        common = np.where(frame.y > 0, "a", "b")
        rare = np.where(rows % every == 0, "r1", np.where(rows % 150 == 0, "r2", common))
        return frame.assign(g=rare)

    wide = {k: with_rare(f, 40 if k == "reference" else 90) for k, f in categorical.items()}
    schema = ss.TableSchema(numerical=["x", "y"], categorical=["c1", "c2", "g"])
    from synthscore.metrics import joint_tails, rare_slices

    levels = rare_slices.evaluate(wide["reference"], wide["model 1"], schema).details["rare_levels"]
    tails = joint_tails.evaluate(wide["reference"], wide["model 1"], schema).details["joint_tail_pairs"]
    summary = pd.DataFrame([
        dict(dataset=f"t{i}", metric="crps", delta=d, ci_lower=d - 0.02, ci_upper=d + 0.02)
        for i, d in enumerate(np.linspace(-0.08, 0.05, 9))
    ])
    with R.paper_style(width):
        return {
            "paired": R.plot_paired_deltas(_compare_table(), candidate="DiT", baseline="TabPFN"),
            "overview": R.plot_score_overview(scores, floor={"marginal.num_ks": 0.005}),
            "rank": R.plot_rank_histograms(target, synth, ss.TableSchema(numerical=["y"], categorical=[])),
            "cluster": R.plot_cluster_scatters(
                tables, "x", "y", fit_cluster_region(tables["reference"], "x", "y"),
                reference_name="reference",
            ),
            "tail": R.plot_tail_scatters(tables, "x", "y", 2.0, reference_name="reference"),
            "boxplots": R.plot_conditional_boxplots(
                categorical, "x", ["c1", "c2"], list(itertools.product([0, 1], [0, 1])),
                reference_name="reference",
            ),
            "ks": R.plot_ks_bars(tables, ["x", "y"], reference="reference"),
            "densities": R.plot_marginal_densities(tables, ["x", "y"], reference_name="reference"),
            "bars": R.plot_metric_bars(bars, ["KS x", "KS y"], reference="reference"),
            "heatmaps": R.plot_association_heatmaps(
                ss.diagnose(wide["reference"], wide["model 1"], schema)
            ),
            "ecdf": R.plot_ecdf_comparison(
                wide["reference"], {k: v for k, v in wide.items() if k != "reference"}, schema
            ),
            "shares": R.plot_category_shares(wide["reference"], wide["model 1"], schema),
            "rare": R.plot_rare_levels(levels),
            "jointtails": R.plot_joint_tails(tails),
            "summary": R.plot_paired_summary(summary, candidate="A", baseline="B"),
        }


def _draw(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()


def _texts(fig):
    """The text that is actually drawn: Matplotlib also lists tick labels outside the view, which it skips."""
    from matplotlib.text import Text

    hidden = set()
    for ax in fig.axes:
        for axis, (low, high) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks():
                if not low - 1e-9 <= tick.get_loc() <= high + 1e-9:
                    hidden.update((id(tick.label1), id(tick.label2)))
    return [t for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible() and id(t) not in hidden]


def test_the_style_is_scoped_to_the_block_and_nests():
    assert current_style() is SCREEN
    with R.paper_style("column") as outer:
        assert current_style() is outer and outer.width == 3.4
        with R.paper_style(5.0) as inner:
            assert current_style() is inner and inner.width == 5.0
        assert current_style() is outer
    assert current_style() is SCREEN


def test_the_text_settings_are_restored_when_the_block_ends():
    import matplotlib

    before = (matplotlib.rcParams["font.family"], matplotlib.rcParams["pdf.fonttype"])
    with R.paper_style("double"):
        assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert (matplotlib.rcParams["font.family"], matplotlib.rcParams["pdf.fonttype"]) == before


def test_a_failing_block_still_restores_the_style():
    with pytest.raises(RuntimeError), R.paper_style("column"):
        raise RuntimeError("boom")
    assert current_style() is SCREEN


@pytest.mark.parametrize("bad, message", [("huge", "width must be"), (1.0, "at least 2 inches")])
def test_bad_widths_are_refused_with_the_choices_named(bad, message):
    with pytest.raises(ValueError, match=message):
        R.paper_style(bad)
    with pytest.raises(ValueError, match="font"):
        R.paper_style("column", font="comic")


@pytest.mark.parametrize("width, inches", [("column", 3.4), ("text", 5.5), ("double", 7.0), (6.25, 6.25)])
def test_a_figure_is_drawn_at_the_requested_width(width, inches):
    figures = _every_figure(width) if inches >= 5 else {"paired": _every_figure("double")["paired"]}
    if inches < 5:
        with R.paper_style(width):
            figures = {
                "paired": R.plot_paired_deltas(_compare_table()),
                "ks": R.plot_ks_bars(_tables(), ["x", "y"], reference="reference"),
            }
    for name, fig in figures.items():
        assert fig.get_figwidth() == pytest.approx(inches), name


def test_no_text_is_smaller_than_six_points_in_any_plot():
    for width in ("text", "double"):
        for name, fig in _every_figure(width).items():
            _draw(fig)
            small = sorted({round(t.get_fontsize(), 1) for t in _texts(fig) if t.get_fontsize() < 6.0})
            assert not small, f"{name} at {width} has text at {small} pt"


def test_no_text_runs_past_the_canvas_in_any_plot():
    for name, fig in _every_figure("double").items():
        renderer = _draw(fig)
        canvas = fig.bbox
        for text in _texts(fig):
            box = text.get_window_extent(renderer)
            over = max(canvas.y0 - box.y0, box.y1 - canvas.y1, canvas.x0 - box.x0, box.x1 - canvas.x1)
            assert over <= 1.0, f"{name}: {text.get_text()[:40]!r} sticks out by {over:.1f} px"


def test_the_background_is_white_and_the_text_is_serif_in_paper_style():
    from matplotlib.colors import to_hex

    for name, fig in _every_figure().items():
        assert to_hex(fig.get_facecolor()).upper() == "#FFFFFF", name
        assert all(to_hex(ax.get_facecolor()).upper() == "#FFFFFF" for ax in fig.axes), name
        _draw(fig)
        # resolved here, after the block has ended, as it is when a figure is saved
        from matplotlib import font_manager

        files = {font_manager.findfont(t.get_fontproperties()) for t in _texts(fig)}
        assert all("STIX" in path for path in files), (name, files)


def test_the_screen_look_is_unchanged_outside_the_block():
    from matplotlib.colors import to_hex

    fig = R.plot_ks_bars(_tables(), ["x", "y"], reference="reference")
    assert to_hex(fig.get_facecolor()).upper() == "#F7F5EF"
    assert fig.get_figwidth() == pytest.approx(6.0)


def test_the_colours_are_colour_blind_safe_and_the_verdict_and_models_do_not_share_one():
    style = next(iter(_every_figure().values()))  # drawn inside the block
    del style
    with R.paper_style("double") as paper:
        assert set(paper.palette) <= OKABE_ITO
        assert {paper.better, paper.worse, paper.candidate, paper.baseline} <= OKABE_ITO
        assert len({paper.better, paper.worse, paper.unclear, paper.candidate, paper.baseline}) == 5


def test_the_note_is_kept_for_the_caption_and_drawn_only_on_screen():
    paper = _every_figure()
    for name in ("paired", "overview", "rank"):
        fig = paper[name]
        assert isinstance(fig.synthscore_note, str) and fig.synthscore_note, name
        assert not [t for t in fig.texts if len(t.get_text()) > 60], f"{name} draws its note on the figure"
    assert "325 inputs" in paper["paired"].synthscore_note
    screen = R.plot_paired_deltas(_compare_table())
    assert screen.synthscore_note == paper["paired"].synthscore_note
    assert any(len(t.get_text()) > 60 for t in screen.texts)


def test_a_narrow_paired_figure_keeps_the_difference_panel_and_a_wide_one_adds_the_scores():
    with R.paper_style("column"):
        narrow = R.plot_paired_deltas(_compare_table())
    with R.paper_style("double"):
        wide = R.plot_paired_deltas(_compare_table())
    assert len(narrow.axes) == 2  # one difference panel per score
    assert len(wide.axes) == 4  # a scores panel and a difference panel per score


def test_save_figure_embeds_truetype_fonts_where_the_default_uses_type3(tmp_path):
    fig = _every_figure()["paired"]
    path = R.save_figure(fig, tmp_path / "paired.pdf")
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and b"/FontFile2" in data and b"/Type3" not in data
    import io

    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")  # what a plain savefig does: Type 3 fonts
    assert b"/Type3" in buffer.getvalue()


def test_save_figure_writes_png_at_the_requested_resolution_and_keeps_the_background(tmp_path):
    import matplotlib.image as mpimg

    fig = _every_figure()["ks"]
    path = R.save_figure(fig, tmp_path / "ks.png", dpi=200)
    image = mpimg.imread(path)
    assert image.shape[1] == pytest.approx(7.0 * 200, rel=0.05)
    assert tuple(image[0, 0, :3]) == (1.0, 1.0, 1.0)


def test_every_paper_figure_has_a_small_even_margin_on_all_four_sides():
    for width in ("text", "double"):
        for name, fig in _every_figure(width).items():
            renderer = _draw(fig)
            box = fig.get_tightbbox(renderer)
            w, h = fig.get_size_inches()
            sides = {"left": box.x0, "right": w - box.x1, "top": h - box.y1, "bottom": box.y0}
            assert all(0.0 <= side <= 0.15 for side in sides.values()), (name, width, sides)


def test_fitting_the_margins_keeps_the_figure_size_and_the_axes_inside_it():
    for name, fig in _every_figure("double").items():
        assert fig.get_figwidth() == pytest.approx(7.0), name
        for ax in fig.axes:
            p = ax.get_position()
            assert -1e-6 <= p.x0 < p.x1 <= 1 + 1e-6 and -1e-6 <= p.y0 < p.y1 <= 1 + 1e-6, name
