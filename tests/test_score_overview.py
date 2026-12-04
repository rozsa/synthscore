"""Checks for the score overview figure: positions follow the definition, nothing is dropped silently."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.reporting import plot_score_overview
from synthscore.reporting._specs import score_span

pytest.importorskip("matplotlib")

KS, COVERAGE, TVD = "marginal.num_ks", "marginal.cat_coverage", "marginal.cat_tvd"
SPEARMAN = "joint.num_num_spearman_mae"


def _frame(**rows):
    return pd.DataFrame.from_dict(rows, orient="index")


def _dots(fig):
    """{model colour: [(x, y, marker)]} of every dot, from the scatter collections."""
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_hex

    found = []
    for collection in fig.axes[0].collections:
        if isinstance(collection, PathCollection):
            (x, y), = collection.get_offsets()
            found.append((to_hex(collection.get_facecolors()[0]).upper(), float(x), float(y)))
    return found


def _texts(fig):
    return [t.get_text() for t in fig.axes[0].texts]


def test_a_dot_sits_at_the_distance_from_the_ideal_over_the_typical_range():
    assert score_span(KS) == 0.05
    fig = plot_score_overview(_frame(a={KS: 0.01}, b={KS: 0.03}))
    xs = sorted(x for _, x, _ in _dots(fig))
    assert xs == pytest.approx([0.2, 0.6])


def test_a_higher_is_better_score_is_measured_from_its_ideal_not_from_zero():
    assert score_span(COVERAGE) == 1.0  # ideal 1, higher is better
    fig = plot_score_overview(_frame(a={COVERAGE: 0.7}, b={COVERAGE: 1.0}))
    xs = sorted(x for _, x, _ in _dots(fig))
    assert xs == pytest.approx([0.0, 0.3])


def test_a_value_beyond_the_range_is_pinned_to_the_edge_and_its_exact_value_is_printed():
    fig = plot_score_overview(_frame(a={KS: 0.01}, b={KS: 0.5}))
    xs = sorted(x for _, x, _ in _dots(fig))
    assert xs == pytest.approx([0.2, 1.0])  # 0.5 is ten times the 0.05 range
    assert "0.5" in _texts(fig)  # the exact value is still printed
    assert "0.01" in _texts(fig)


def test_the_floor_is_a_tick_at_its_own_distance_and_has_a_key():
    fig = plot_score_overview(_frame(a={KS: 0.2}), floor={KS: 0.025})
    ticks = [c for c in fig.axes[0].collections if type(c).__name__ == "LineCollection"]
    positions = sorted(float(seg[0][0]) for c in ticks for seg in c.get_segments())
    assert positions == pytest.approx([0.5])  # 0.025 over the 0.05 range
    assert [t.get_text() for legend in fig.legends for t in legend.get_texts()] == ["real data vs real data"]
    assert not plot_score_overview(_frame(a={KS: 0.2})).legends  # no key without a floor


def test_models_get_distinct_colours_that_are_not_the_floors_grey_and_separate_rows():
    fig = plot_score_overview(_frame(a={KS: 0.1}, b={KS: 0.1}, c={KS: 0.1}))
    dots = _dots(fig)
    assert len({colour for colour, _, _ in dots}) == 3
    assert "#5F6B64" not in {colour for colour, _, _ in dots}
    assert len({round(y, 3) for _, _, y in dots}) == 3  # equal scores do not hide each other


def test_scores_are_grouped_by_family_with_a_heading_and_labelled_rows():
    fig = plot_score_overview(_frame(a={KS: 0.1, SPEARMAN: 0.2, TVD: 0.05}))
    texts = _texts(fig)
    assert texts.index("Marginals") < texts.index("Pairwise association")
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == ["Numeric KS Distance", "Categorical TVD", "Spearman Correlation Error"]


def test_a_score_nobody_has_and_an_unknown_column_are_named_not_dropped():
    fig = plot_score_overview(_frame(a={KS: 0.1, SPEARMAN: np.nan, "mystery": 1.0}))
    footer = " ".join(" ".join(t.get_text() for t in fig.texts).split())
    assert "no model has a value" in footer
    assert "mystery" in footer
    assert len(_dots(fig)) == 1


def test_reports_dicts_and_frames_give_the_same_figure():
    scores = {"a": {KS: 0.1, TVD: 0.2}, "b": {KS: 0.3, TVD: 0.1}}

    class Report:
        def __init__(self, scores):
            self.scores = scores

    from_frame = plot_score_overview(pd.DataFrame.from_dict(scores, orient="index"))
    from_dicts = plot_score_overview(scores)
    from_reports = plot_score_overview({name: Report(values) for name, values in scores.items()})
    assert _dots(from_frame) == _dots(from_dicts) == _dots(from_reports)


def test_families_filter_keeps_only_those_and_rejects_absent_ones():
    table = _frame(a={KS: 0.1, SPEARMAN: 0.2})
    fig = plot_score_overview(table, families=["marginal"])
    assert "Pairwise association" not in _texts(fig)
    with pytest.raises(ValueError, match="have no scores"):
        plot_score_overview(table, families=["rare"])


def test_bad_input_is_rejected_with_a_message_that_says_what_to_pass():
    with pytest.raises(ValueError, match="no scores to plot"):
        plot_score_overview(_frame(a={"mystery": 1.0}))
    with pytest.raises(ValueError, match="non-empty mapping"):
        plot_score_overview({})


def test_a_figure_too_narrow_for_the_overview_is_refused_with_the_fix_named():
    with ss.reporting.paper_style("column"), pytest.raises(ValueError, match="at least 5 inches"):
        plot_score_overview(_frame(a={KS: 0.1}))
    assert plot_score_overview(_frame(a={KS: 0.1}), figsize=(5.0, 3.0)) is not None
