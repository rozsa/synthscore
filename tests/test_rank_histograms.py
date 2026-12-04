"""Checks for the rank histograms: the shares follow the rank definition and match per_input_calibration."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore.metrics import per_input
from synthscore.reporting import plot_rank_histograms
from synthscore.reporting._calibration_plots import _rank_shares

pytest.importorskip("matplotlib")

SCHEMA = ss.TableSchema(numerical=["y"], categorical=[])


def _tables(spread=1.0, shift=0.0, n=400, m=9, seed=0, columns=("y",)):
    rng = np.random.default_rng(seed)
    index = np.arange(n)
    target = pd.DataFrame({c: rng.normal(size=n) for c in columns}, index=index)
    draws = {c: shift + spread * rng.normal(size=n * m) for c in columns}
    synth = pd.DataFrame(draws, index=np.tile(index, m))
    return target, synth


def _bars(fig, panel=0):
    """Heights of the histogram bars (the shaded band is a patch too, so read the bar container)."""
    (container,) = fig.axes[panel].containers
    return np.array([patch.get_height() for patch in container])


def _band(fig, panel=0):
    """(bottom, top) of the shaded pointwise band: the one patch that spans the whole x range."""
    (patch,) = [p for p in fig.axes[panel].patches if p.get_width() == pytest.approx(1.0)]
    return patch.get_y(), patch.get_y() + patch.get_height()


def test_a_hand_computed_rank_interval_is_spread_evenly_over_its_bins():
    # outcome 2 among draws 1, 2, 3: lo = 1/4 and hi = 3/4, so its mass covers [0.25, 0.75] evenly
    shares, scored = _rank_shares({"a": np.array([2.0])}, {"a": np.array([1.0, 2.0, 3.0])}, bins=5)
    assert scored == 1
    assert shares == pytest.approx([0.0, 0.3, 0.4, 0.3, 0.0])


def test_ties_among_all_draws_spread_the_rank_over_the_whole_interval():
    shares, _ = _rank_shares({"a": np.array([5.0])}, {"a": np.array([5.0, 5.0, 5.0])}, bins=10)
    assert shares == pytest.approx(np.full(10, 0.1))


def test_inputs_are_weighted_equally_whatever_their_number_of_outcomes():
    draws = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([1.0, 2.0, 3.0])}
    one, _ = _rank_shares({"a": np.array([0.0])}, {"a": draws["a"]}, bins=5)
    many, _ = _rank_shares({"b": np.array([4.0, 4.0, 4.0])}, {"b": draws["b"]}, bins=5)
    both, scored = _rank_shares({"a": np.array([0.0]), "b": np.array([4.0, 4.0, 4.0])}, draws, bins=5)
    assert scored == 2
    assert both == pytest.approx((one + many) / 2)  # not weighted 1 to 3


def test_the_shares_always_sum_to_one():
    target, synth = _tables(spread=0.4, shift=0.3)
    shares, scored = _rank_shares(per_input._by_input(target["y"]), per_input._by_input(synth["y"]), bins=10)
    assert scored == 400
    assert shares.sum() == pytest.approx(1.0)


def test_the_outer_fifths_equal_the_rates_in_per_input_calibration():
    target, synth = _tables(spread=0.5, shift=0.2, seed=3)
    report = per_input.evaluate(target, synth, SCHEMA, reference=target)
    row = report.details["per_input_calibration"].iloc[0]
    fig = plot_rank_histograms(target, synth, SCHEMA)
    bars = _bars(fig)
    assert bars[:2].sum() == pytest.approx(row["lower_rate"])
    assert bars[-2:].sum() == pytest.approx(row["upper_rate"])


def test_calibrated_draws_give_a_flat_histogram_inside_the_band():
    target, synth = _tables(n=2000, m=19, seed=1)
    bars = _bars(plot_rank_histograms(target, synth, SCHEMA))
    assert bars.shape == (10,)
    assert np.abs(bars - 0.1).max() < 0.03


@pytest.mark.parametrize(
    "spread, shift, shape",
    [(0.4, 0.0, "u"), (2.5, 0.0, "hump"), (1.0, 1.0, "falling"), (1.0, -1.0, "rising")],
)
def test_each_kind_of_miscalibration_has_its_signature(spread, shift, shape):
    bars = _bars(plot_rank_histograms(*_tables(spread=spread, shift=shift, n=1500, m=19), SCHEMA))
    ends, middle = bars[[0, -1]].mean(), bars[4:6].mean()
    if shape == "u":
        assert ends > 2 * middle
    elif shape == "hump":
        assert middle > 2 * ends
    elif shape == "falling":  # draws sit above the outcomes, so outcomes rank low
        assert bars[0] > 3 * bars[-1]
    else:
        assert bars[-1] > 3 * bars[0]


def test_the_band_is_the_pointwise_binomial_range_for_one_bar():
    from statistics import NormalDist

    fig = plot_rank_histograms(*_tables(n=400), SCHEMA, confidence=0.9)
    half = NormalDist().inv_cdf(0.95) * np.sqrt(0.1 * 0.9 / 400)
    assert _band(fig) == pytest.approx((0.1 - half, 0.1 + half))
    # more inputs, narrower band
    wide = _band(plot_rank_histograms(*_tables(n=100), SCHEMA))
    narrow = _band(plot_rank_histograms(*_tables(n=1600), SCHEMA))
    assert (narrow[1] - narrow[0]) < 0.3 * (wide[1] - wide[0])


def test_each_column_gets_its_own_panel_titled_with_its_name_and_the_fifths_printed():
    target, synth = _tables(columns=("a", "b", "c", "d"))
    schema = ss.TableSchema(numerical=["a", "b", "c", "d"], categorical=[])
    fig = plot_rank_histograms(target, synth, schema)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["a", "b", "c", "d"]
    assert all("below 20%" in ax.texts[0].get_text() for ax in fig.axes)
    only = plot_rank_histograms(target, synth, schema, columns=["c"])
    assert [ax.get_title(loc="left") for ax in only.axes] == ["c"]


def test_a_column_with_nothing_to_score_is_named_in_the_footer():
    target, synth = _tables(columns=("a", "b"))
    target["b"] = np.nan  # no observed value for any input
    schema = ss.TableSchema(numerical=["a", "b"], categorical=[])
    fig = plot_rank_histograms(target, synth, schema)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["a"]
    assert "no input has an observed value and two draws: b" in " ".join(fig.texts[0].get_text().split())


def test_bad_input_is_rejected_with_a_message_that_says_what_to_pass():
    target, synth = _tables()
    with pytest.raises(ValueError, match="multiple of 5"):
        plot_rank_histograms(target, synth, SCHEMA, bins=7)
    with pytest.raises(ValueError, match="confidence"):
        plot_rank_histograms(target, synth, SCHEMA, confidence=1.0)
    with pytest.raises(ValueError, match="not numerical columns"):
        plot_rank_histograms(target, synth, SCHEMA, columns=["nope"])
    with pytest.raises(ValueError, match="same input labels"):
        plot_rank_histograms(target, synth.set_axis(synth.index + 1000, axis=0), SCHEMA)
    nothing = target.assign(y=np.nan)
    with pytest.raises(ValueError, match="no column has an input"):
        plot_rank_histograms(nothing, synth, SCHEMA)
