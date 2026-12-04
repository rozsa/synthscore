"""Checks for the paired-difference forest plot."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting import plot_paired_deltas

pytest.importorskip("matplotlib")

# The verdict on the difference (candidate better, worse, unclear), and the two models in the own-score panel.
GREEN, RED, GREY = "#3F8A3C", "#C0392B", "#4E5E62"
BLUE, AMBER = "#2A6FBF", "#C08512"


def _key_labels(fig):
    """Text of every legend entry on the figure, in order."""
    return [t.get_text() for legend in fig.legends for t in legend.get_texts()]


def _table(rows):
    """A compare()-shaped table from (slice, column, metric, delta, lo, hi, n) tuples."""
    return pd.DataFrame(
        [
            dict(slice=s, column=c, metric=m, n_inputs=n, n_candidate=n, n_baseline=n, n_paired=n,
                 candidate=0.0, baseline=0.0, delta=d, ci_lower=lo, ci_upper=hi)
            for s, c, m, d, lo, hi, n in rows
        ]
    )


def _hex(color):
    from matplotlib.colors import to_hex

    return to_hex(color).upper()


def _bars(ax):
    return next(c for c in ax.collections if hasattr(c, "get_segments") and c.get_segments())


def _scatter(ax):
    return next(c for c in ax.collections if not hasattr(c, "get_segments") or not c.get_segments())


CASES = _table([
    ("all", "a", "crps", -0.30, -0.45, -0.15, 100),   # interval below zero: candidate better
    ("all", "b", "crps", 0.20, 0.05, 0.35, 100),      # interval above zero: baseline better
    ("all", "c", "crps", 0.02, -0.10, 0.14, 100),     # includes zero
    ("all", "d", "crps", np.nan, np.nan, np.nan, 0),  # not scorable
    ("all", "e", "crps", 0.10, np.nan, np.nan, 1),    # one input: no interval
    ("all", "k", "brier", -0.1, -0.2, -0.05, 100),
    ("all", None, "energy", 0.4, 0.1, 0.7, 100),
    ("all", None, "variogram", np.nan, np.nan, np.nan, 0),
    ("all", "a", "tail_excess", 0.3, 0.2, 0.4, 100),
    ("rare", "a", "crps", 0.5, 0.4, 0.6, 7),
])


def test_each_scorable_row_is_drawn_at_its_delta_with_its_interval_and_a_matching_label():
    fig = plot_paired_deltas(CASES, candidate="DiT", baseline="TabPFN")
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == ["CRPS, numerical columns", "Brier score, categorical columns",
                      "Energy score, jointly generated numerical columns"]
    crps = fig.axes[0]
    labels = [t.get_text() for t in crps.get_yticklabels()]
    assert labels == ["a", "b", "c", "d", "e"]  # top to bottom, in table order
    offsets = _scatter(crps).get_offsets()
    y_of = dict(zip(labels, np.arange(len(labels))[::-1], strict=True))
    drawn = {label: x for (x, y) in offsets for label in labels if y_of[label] == y}
    assert drawn == {"a": pytest.approx(-0.30), "b": pytest.approx(0.20), "c": pytest.approx(0.02),
                     "e": pytest.approx(0.10)}  # "d" has no delta and is not drawn
    segments = _bars(crps).get_segments()
    ends = sorted((float(s[0][0]), float(s[1][0])) for s in segments)
    # pytest.approx no longer accepts nested sequences; compare flattened ends.
    assert [value for pair in ends for value in pair] == pytest.approx(
        [-0.45, -0.15, -0.10, 0.14, 0.05, 0.35])  # "e" has no interval


def test_colours_follow_whether_the_interval_clears_zero():
    fig = plot_paired_deltas(CASES)
    crps = fig.axes[0]
    labels = [t.get_text() for t in crps.get_yticklabels()]
    colours = {}
    for (_, y), face in zip(_scatter(crps).get_offsets(), _scatter(crps).get_facecolors(), strict=True):
        colours[labels[int(len(labels) - 1 - y)]] = _hex(face)
    assert colours == {"a": GREEN, "b": RED, "c": GREY, "e": GREY}


def test_the_joint_row_is_labelled_and_unscorable_scores_are_reported_not_hidden():
    fig = plot_paired_deltas(CASES)
    energy = next(ax for ax in fig.axes if ax.get_title(loc="left").startswith("Energy"))
    assert [t.get_text() for t in energy.get_yticklabels()] == ["all columns (joint)"]
    footer = " ".join(text.get_text() for text in fig.texts)
    assert "because no row could be scored: variogram" in footer
    assert "at least two numerical columns" in footer
    # naming a score explicitly draws it even when nothing is scorable
    fig = plot_paired_deltas(CASES, metrics=["variogram"])
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == ["Variogram score, jointly generated numerical columns"]
    assert "not scorable" in " ".join(t.get_text() for t in fig.axes[0].texts)


def test_axes_are_symmetric_about_zero_and_hold_every_interval():
    for ax in plot_paired_deltas(CASES).axes:
        low, high = ax.get_xlim()
        assert low == pytest.approx(-high)
    crps = plot_paired_deltas(CASES).axes[0]
    assert crps.get_xlim()[1] > 0.45


def test_signed_tail_scores_have_no_better_direction_and_are_drawn_grey():
    fig = plot_paired_deltas(CASES, metrics=["tail_excess"])
    (ax,) = fig.axes
    assert _hex(_scatter(ax).get_facecolors()[0]) == GREY
    assert _key_labels(fig) == ["signed shift: no better direction"]


def test_a_slice_is_selected_and_the_key_names_the_models():
    fig = plot_paired_deltas(CASES, slice="rare", candidate="new", baseline="old")
    (ax,) = fig.axes
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a"]
    assert _key_labels(fig) == ["new better (lower score)", "old better (lower score)", "no clear difference"]
    assert not any("scores lower" in t.get_text() for t in ax.texts)  # no caption repeated under each panel


def test_bad_input_is_rejected_with_a_message_that_names_the_fix():
    with pytest.raises(ValueError, match=r"per_input\.compare"):
        plot_paired_deltas(CASES.drop(columns=["ci_lower"]))
    with pytest.raises(ValueError, match="slices are"):
        plot_paired_deltas(CASES, slice="missing")
    with pytest.raises(ValueError, match="not in the table"):
        plot_paired_deltas(CASES, metrics=["nope"])
    with pytest.raises(ValueError, match="no scores to plot"):
        plot_paired_deltas(CASES[CASES["metric"] == "tail_excess"])


def test_the_figure_is_not_attached_to_pyplot_and_saves(tmp_path):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    fig = plot_paired_deltas(CASES)
    assert plt.get_fignums() == before
    for name in ("deltas.png", "deltas.pdf"):
        fig.savefig(tmp_path / name)
        assert (tmp_path / name).stat().st_size > 1000


def test_it_draws_the_table_that_per_input_compare_returns():
    rng = np.random.default_rng(0)
    n, m = 120, 20
    names = np.array(["a", "b", "c"], dtype=object)
    truth = rng.choice(names, n)
    reference = pd.DataFrame(
        {"c": rng.choice(names, 2000), "y": rng.normal(size=2000), "z": rng.normal(size=2000)}
    )
    target = pd.DataFrame({"c": truth, "y": rng.normal(size=n), "z": rng.normal(size=n)}, index=np.arange(n))

    def draws(correct, noise):
        keep = rng.random((m, n)) < correct
        labels = np.where(keep, truth, rng.choice(names, (m, n)))
        frame = pd.DataFrame({"c": labels.ravel()}, index=np.tile(np.arange(n), m))
        for column in ("y", "z"):
            frame[column] = (target[column].to_numpy() + noise * rng.normal(size=(m, n))).ravel()
        return frame

    schema = ss.TableSchema(numerical=["y", "z"], categorical=["c"])
    table = ss.per_input.compare(target, draws(0.9, 0.3), draws(0.4, 1.5), schema, reference=reference)
    fig = plot_paired_deltas(table, candidate="good", baseline="poor")
    # each score gets a panel of the models' own scores, then the difference panel
    score_axes = fig.axes[0::2]
    difference_axes = fig.axes[1::2]
    titles = [ax.get_title(loc="left") for ax in score_axes]
    assert titles == ["Brier score, categorical columns", "CRPS, numerical columns",
                      "Energy score, jointly generated numerical columns",
                      "Variogram score, jointly generated numerical columns"]
    assert all(ax.get_title(loc="left") == "Paired difference" for ax in difference_axes)
    for ax in difference_axes[:3]:  # the better arm is the candidate everywhere
        assert all(_hex(c) == GREEN for c in _scatter(ax).get_facecolors())


def test_each_panel_states_its_units_and_the_sign_of_the_difference():
    fig = plot_paired_deltas(CASES, candidate="DiT", baseline="TabPFN")
    # CASES has no own intervals, so there is a difference panel only
    labels = {ax.get_title(loc="left").split(",")[0]: ax.get_xlabel() for ax in fig.axes}
    assert labels["CRPS"] == "Difference in CRPS, in training standard deviations: DiT \u2212 TabPFN"
    assert "training class rates" in labels["Brier score"]
    assert labels["Brier score"].endswith("DiT \u2212 TabPFN")
    assert "standardized units" in labels["Energy score"]


def test_the_footer_states_the_interval_level_only_when_it_is_given():
    def footer(**kwargs):
        return " ".join(" ".join(t.get_text() for t in plot_paired_deltas(CASES, **kwargs).texts).split())

    assert "level is not recorded" in footer()
    assert "Bars are 90% intervals" in footer(confidence=0.9)
    assert "level is not recorded" not in footer(confidence=0.9)
    with pytest.raises(ValueError, match="confidence"):
        plot_paired_deltas(CASES, confidence=1.5)


def test_every_row_prints_its_estimate_and_both_ends_of_its_interval():
    fig = plot_paired_deltas(CASES)
    text = {t.get_text() for t in fig.axes[0].texts}
    assert "-0.3   [-0.45, -0.15]   n=100" in text
    assert "+0.2   [+0.05, +0.35]   n=100" in text
    assert "+0.1   no interval   n=1" in text
    assert "not scorable" in text
    # one cap at each end of every drawn interval
    vertical = [line for line in fig.axes[0].lines if len(set(line.get_xdata())) == 1]
    caps = [line for line in vertical if line.get_color() != "#132A2E"]
    assert sorted(float(line.get_xdata()[0]) for line in caps) == pytest.approx(
        sorted([-0.45, -0.15, 0.05, 0.35, -0.10, 0.14]))


OWN = _table([
    ("all", "a", "crps", -0.3, -0.45, -0.15, 100),
    ("all", "b", "crps", 0.2, 0.05, 0.35, 100),
    ("all", "k", "brier", -0.1, -0.2, -0.05, 100),
]).assign(
    candidate=[0.40, 0.70, 0.30],
    candidate_ci_lower=[0.30, 0.55, 0.20],
    candidate_ci_upper=[0.50, 0.85, 0.40],
    baseline=[0.70, 0.50, 0.40],
    baseline_ci_lower=[0.55, 0.42, 0.31],
    baseline_ci_upper=[0.85, 0.58, 0.49],
)


def _scatters(ax):
    from matplotlib.collections import PathCollection

    return [c for c in ax.collections if isinstance(c, PathCollection)]


def _horizontal_bars(ax):
    """{colour: [(left, right), ...]} for the horizontal interval bars of an axis."""
    from matplotlib.collections import LineCollection

    found = {}
    for collection in ax.collections:
        if not isinstance(collection, LineCollection):
            continue
        segments = collection.get_segments()
        colours = list(collection.get_colors()) * (len(segments) if len(collection.get_colors()) == 1 else 1)
        for segment, colour in zip(segments, colours, strict=True):
            if segment[0][1] == segment[1][1]:  # the caps are vertical
                found.setdefault(_hex(colour), []).append((float(segment[0][0]), float(segment[1][0])))
    return found


def test_a_table_with_own_intervals_gets_a_panel_of_each_models_score_beside_the_difference():
    fig = plot_paired_deltas(OWN, candidate="DiT", baseline="TabPFN")
    assert len(fig.axes) == 4  # two scores, two panels each
    scores, difference = fig.axes[0], fig.axes[1]
    assert scores.get_title(loc="left") == "CRPS, numerical columns"
    assert difference.get_title(loc="left") == "Paired difference"
    assert [t.get_text() for t in scores.get_yticklabels()] == ["a", "b"]
    assert not any(t.get_text() for t in difference.get_yticklabels() if t.get_visible())
    assert _key_labels(fig) == [
        "DiT", "TabPFN", "DiT better (lower score)", "TabPFN better (lower score)", "no clear difference",
    ]
    assert [legend.get_title().get_text() for legend in fig.legends] == [
        "Models (left panels)", "Difference (right panels)",
    ]
    # candidate in teal, baseline in rust, at the table's means and with the table's interval ends
    means = {
        _hex(c.get_facecolors()[0]): sorted(float(x) for x, _ in c.get_offsets()) for c in _scatters(scores)
    }
    assert means[BLUE] == pytest.approx([0.40, 0.70])
    assert means[AMBER] == pytest.approx([0.50, 0.70])
    bars = _horizontal_bars(scores)
    blue = sorted(bars[BLUE])
    amber = sorted(bars[AMBER])
    assert [value for pair in blue for value in pair] == pytest.approx([0.30, 0.50, 0.55, 0.85])
    assert [value for pair in amber for value in pair] == pytest.approx([0.42, 0.58, 0.55, 0.85])


def test_the_two_models_marks_are_offset_within_each_row_so_they_never_overlap():
    teal, rust = (c.get_offsets() for c in _scatters(plot_paired_deltas(OWN).axes[0]))
    assert sorted({round(float(y)) for _, y in teal}) == [0, 1]  # one mark per row, centred on the row
    assert (np.sort(teal[:, 1]) - np.sort(rust[:, 1]) > 0.2).all()  # the candidate sits above the baseline


def test_scores_axis_starts_at_zero_for_nonnegative_scores_and_holds_every_interval():
    low, high = plot_paired_deltas(OWN).axes[0].get_xlim()
    assert low < 0.0 and low > -0.05  # a little room, so a mark at zero is not cut
    assert high > 0.85
    # a table without the own columns still draws, with the difference panel only
    assert len(plot_paired_deltas(OWN.drop(columns=["candidate_ci_lower"])).axes) == 2


def test_own_score_panel_survives_when_every_mean_is_missing():
    table = OWN.assign(
        candidate=np.nan, baseline=np.nan,
        candidate_ci_lower=np.nan, candidate_ci_upper=np.nan,
        baseline_ci_lower=np.nan, baseline_ci_upper=np.nan,
    )
    fig = plot_paired_deltas(table, metrics=["crps"])
    assert len(fig.axes) == 2
    low, high = fig.axes[0].get_xlim()
    assert low < high


def test_the_footer_explains_the_scores_panel_only_when_it_is_drawn():
    def footer(table):
        return " ".join(" ".join(t.get_text() for t in plot_paired_deltas(table).texts).split())

    assert "Left: each model's mean score with its own interval" in footer(OWN)
    assert "These can overlap even when the difference is clear" in footer(OWN)
    assert "Left:" not in footer(CASES)


def test_a_faint_line_separates_neighbouring_rows_in_every_panel():
    def separators(ax):
        return sorted(float(line.get_ydata()[0]) for line in ax.lines if line.get_gid() == "row-separator")

    for table, panels in ((OWN, 4), (CASES, 3)):
        fig = plot_paired_deltas(table)
        assert len(fig.axes) == panels
        for ax in fig.axes:
            rows = len(ax.get_yticks())
            assert separators(ax) == [k + 0.5 for k in range(rows - 1)]
    # the separators sit between rows, never on a row, so they cannot be read as a mark
    ax = plot_paired_deltas(OWN).axes[0]
    marks = {round(float(y), 2) for c in _scatters(ax) for _, y in c.get_offsets()}
    assert not {round(v, 2) for v in separators(ax)} & marks


def test_the_models_and_the_verdict_never_share_a_colour():
    assert len({BLUE, AMBER, GREEN, RED, GREY}) == 5
    fig = plot_paired_deltas(OWN)
    own_colours = {_hex(c.get_facecolors()[0]) for ax in fig.axes[0::2] for c in _scatters(ax)}
    verdict_colours = {_hex(c) for ax in fig.axes[1::2] for c in _scatter(ax).get_facecolors()}
    assert own_colours == {BLUE, AMBER}
    assert not own_colours & verdict_colours


def test_each_side_has_its_own_key_and_a_table_without_own_intervals_has_only_the_verdict_key():
    assert len(plot_paired_deltas(OWN).legends) == 2
    fig = plot_paired_deltas(CASES)
    assert [legend.get_title().get_text() for legend in fig.legends] == ["Difference"]


def test_a_zero_width_or_missing_interval_is_named_so_it_does_not_look_dropped():
    table = _table([("all", "a", "crps", 0.1, 0.0, 0.2, 10), ("all", "b", "crps", 0.1, 0.0, 0.2, 10)]).assign(
        candidate=[0.5, 0.0], candidate_ci_lower=[0.4, 0.0], candidate_ci_upper=[0.6, 0.0],
        baseline=[0.4, 0.3], baseline_ci_lower=[0.3, np.nan], baseline_ci_upper=[0.5, np.nan],
    )
    words = sorted(t.get_text() for t in plot_paired_deltas(table).axes[0].texts)
    assert words == ["no interval", "zero spread"]


def test_the_difference_label_beside_the_scores_panel_is_short_so_the_two_labels_cannot_collide():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = plot_paired_deltas(OWN, candidate="DiT", baseline="TabPFN")
    scores, difference = fig.axes[2], fig.axes[3]  # the Brier pair has the longest units label
    assert scores.get_title(loc="left") == "Brier score, categorical columns"
    assert difference.get_xlabel() == "Difference in the units on the left: DiT \u2212 TabPFN"
    assert "training class rates" in scores.get_xlabel()
    renderer = FigureCanvasAgg(fig).get_renderer()
    left_box = scores.xaxis.label.get_window_extent(renderer)
    right_box = difference.xaxis.label.get_window_extent(renderer)
    assert left_box.x1 < right_box.x0


def test_the_footer_is_one_short_paragraph_per_topic_not_a_wall_of_text():
    (footer,) = plot_paired_deltas(OWN, confidence=0.95).texts
    lines = footer.get_text().split("\n")
    assert [line[:5] for line in lines if line[:5] in ("Left:", "Right")] == ["Left:", "Right"]
    assert max(len(line) for line in lines) <= 190
    assert len(lines) <= 5


def test_both_panels_of_a_score_share_one_title_style():
    fig = plot_paired_deltas(OWN)
    # matplotlib keeps the left-aligned title in a private attribute; there is no public getter for its style
    titles = [ax._left_title for ax in fig.axes]
    styles = {(t.get_fontsize(), t.get_fontweight(), t.get_color()) for t in titles}
    assert len(styles) == 1
