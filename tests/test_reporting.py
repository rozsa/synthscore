from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import synthscore as ss
from synthscore._results import SCORES
from synthscore.reporting._comparison import _sections
from synthscore.reporting._cv_figures import _plot_folds
from synthscore.reporting._cv_metrics import (
    _charts,
    _gap_metrics,
    _Metric,
    _model_gap,
    _ordered,
    _score_metrics,
)
from synthscore.reporting._distributions import category_shares, cumulative_curve, pooled_tables
from synthscore.reporting._shared import (
    FIELDS,
    SCORE_MEANINGS,
    Chart,
    field_spec,
    gap_span,
    row_context,
    score_span,
    separation,
    set_y_scale,
    style_axis,
    write_grid_pages,
)


def test_plot_grid_leaves_room_for_page_header_and_wrapped_chart_labels():
    pytest.importorskip("matplotlib")

    class Pages:
        def savefig(self, figure):
            pass

    def draw(ax, title):
        style_axis(ax, title, "First line explaining this metric.\nSecond line with split counts.", None)
        ax.set_xticks([0, 1], ["First model\nwithout indicator\nwon 3", "Second model\nwon 0"])

    figures = write_grid_pages(
        Pages(),
        "Pipeline report",
        "A long heading comparing generated samples from two settings",
        "Cross-validation on saved payout runs.\nEach split uses an independent target table for scoring.\n"
        "Dots show splits. The horizontal mark shows their mean.",
        ["Spike retention (recovery) · payout exactly 1,000"] * 6,
        draw,
        11.7,
    )
    for figure in figures:
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        top = min(text.get_window_extent(renderer).y0 for text in figure.texts)
        for start in range(0, len(figure.axes), 2):
            row = [ax.get_tightbbox(renderer) for ax in figure.axes[start : start + 2]]
            assert max(box.y1 for box in row) < top
            top = min(box.y0 for box in row)


def _is_judged(note):
    return "better" in note or "perfect" in note


def test_skip_perfect_omits_ideal_plots_in_every_section():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "x": rng.normal(size=200),
            "y": rng.integers(0, 3, size=200).astype(float),
            "c": rng.choice(["a", "b"], size=200),
            "d": rng.choice(["u", "v"], size=200),
        }
    )
    schema = ss.schema.TableSchema(numerical=["x", "y"], categorical=["c", "d"])
    report = ss.compare_runs(
        table,
        {"copy": {0: table}},
        schema,
        full=True,
        grids={"y": ss.metrics.numeric_grid.Grid(1.0)},
    )
    notes = []
    for section, charts in _sections(report, notes, skip_perfect=True):
        # An identical table is ideal everywhere, so no judged panel may remain.
        judged = [
            (chart.title, chart.note)
            for chart in charts
            if _is_judged(chart.note) and chart.data["mean"].notna().any()
        ]
        assert not judged, (section, judged)
        zeros = [
            (chart.title, chart.note)
            for chart in charts
            if not _is_judged(chart.note)
            and chart.data["mean"].eq(0).all()
            and (chart.line is None or chart.line[1] == 0)
        ]
        assert not zeros, (section, zeros)
    assert any(note.startswith("Quantiles / ") and "Gap" in note for note in notes)


def test_group_iqr_gap_is_signed():
    assert field_spec("iqr_gap", "groups").judgement == "Closer to zero is better"
    assert field_spec("iqr_gap", "numerical").judgement == "↓"


def _spike_charts(real_mass, synth_mass, **extra):
    frames = {
        name: ss.MetricReport(
            scores={},
            details={
                "spikes": pd.DataFrame(
                    [
                        {
                            "column": "x",
                            "atom": 0.0,
                            "real_mass": real,
                            "synth_mass": synth,
                            "mass_gap": synth - real,
                            "retention": 0.5,
                            **extra,
                        }
                    ]
                )
            },
        )
        for name, real, synth in zip(("a", "b"), real_mass, synth_mass, strict=True)
    }
    summary = pd.DataFrame(columns=["generator", "metric", "mean", "worst", "n_undefined"])
    report = ss.ComparisonReport(
        reports={name: {0: frame} for name, frame in frames.items()},
        per_seed=pd.DataFrame(),
        summary=summary,
    )
    sections = dict(_sections(report, [], skip_perfect=True))
    spike_section = next(title for title in sections if title.startswith("Spike"))
    return {
        chart.title: None if chart.line is None else (chart.line.label, chart.line.level)
        for chart in sections[spike_section]
    }


def test_shared_holdout_value_becomes_a_line():
    charts = _spike_charts((0.4, 0.4), (0.3, 0.2))
    assert "Holdout Frequency" not in charts
    assert charts["Generated Frequency"] == ("Observed\nholdout", 0.4)
    assert charts["Spike frequency gap · x exactly 0"] == ("Perfect", 0.0)
    assert charts["Spike retention (recovery) · x exactly 0"] == ("Perfect", 1.0)


def test_varying_holdout_value_keeps_both_plots():
    charts = _spike_charts((0.4, 0.5), (0.3, 0.2))
    assert charts["Holdout Frequency"] is None
    assert charts["Generated Frequency"] is None


def test_zero_generated_values_are_kept_when_holdout_is_nonzero():
    assert _spike_charts((0.4, 0.4), (0.0, 0.0))["Generated Frequency"] == ("Observed\nholdout", 0.4)
    assert "Generated Frequency" not in _spike_charts((0.0, 0.0), (0.0, 0.0))


@pytest.mark.parametrize(
    ("values", "scale"),
    [
        ([0.2, 0.4], "zero"),
        ([0.0, 0.0], "zero"),
        ([192.0, 192.0], "zero"),
        ([-0.2, 0.05], "signed"),
        ([0.0, 0.0], "signed"),
        ([456.0, 487.0], "data"),
        ([1000.0, 1000.0], "data"),
        ([-5.0, -3.0], "data"),
    ],
)
def test_y_scale(values, scale):
    figure = pytest.importorskip("matplotlib.figure")
    ax = figure.Figure().add_subplot()
    set_y_scale(ax, values, scale)
    bottom, top = ax.get_ylim()
    assert bottom < min(values) and max(values) < top
    ticks = ax.get_yticks()
    assert len(ticks) >= 2
    if min(values) >= 0 and scale != "signed":
        assert min(ticks) >= 0
    if scale == "signed":
        assert bottom == -top


def test_constant_context_is_omitted_but_differences_stay():
    assert "Generated Frequency" not in _spike_charts((0.4, 0.4), (0.4, 0.4))
    assert "Generated Frequency" in _spike_charts((0.4, 0.4), (0.3, 0.3))
    # A constant generated value stays when the holdout varies between series.
    assert "Generated Frequency" in _spike_charts((0.4, 0.5), (0.3, 0.3))


def test_zero_generated_values_are_kept_when_holdout_varies():
    assert "Generated Frequency" in _spike_charts((0.4, 0.5), (0.0, 0.0))


def test_holdout_label_shows_the_row_count():
    charts = _spike_charts((0.4, 0.4), (0.3, 0.2), n_valid_real=192)
    assert charts["Generated Frequency"] == ("Observed\nholdout\n(n=192)", 0.4)


@pytest.mark.parametrize(
    ("means", "spreads", "expected"),
    [
        ([0.1, 0.3], [0.1, 0.1], 2.0),
        ([100.0, 300.0], [100.0, 100.0], 2.0),  # units do not matter
        ([0.5, 0.5], [0.1, 0.1], 0.0),
        ([192.0, 192.0], [0.0, 0.0], 0.0),
        ([0.1, 0.2], [0.0, 0.0], np.inf),
        ([0.1, np.inf], [0.1, np.nan], np.inf),
        ([0.1, np.nan], [0.1, np.nan], np.inf),
        ([np.inf, np.inf], [np.nan, np.nan], 0.0),
        ([2.0, 4.0], [np.nan, np.nan], 0.5),  # one run each: relative gap
    ],
)
def test_separation(means, spreads, expected):
    assert separation(means, spreads) == pytest.approx(expected)


def _errors(**series):
    return pd.concat(
        [
            pd.DataFrame({"generator": name, "repeat": 0, "fold": range(len(values)), "value": values})
            for name, values in series.items()
        ],
        ignore_index=True,
    )


def test_ranking_looks_only_at_differences_between_models():
    models = ["a", "b"]
    # A reference far from both models must not make a metric rank higher.
    far_reference = _errors(a=[1.0, 2.0, 3.0], b=[1.1, 1.9, 3.1], truth=[50.0, 50.0, 50.0])
    models_differ = _errors(a=[1.0, 2.0, 3.0], b=[1.5, 2.6, 3.4], truth=[1.0, 2.0, 3.0])
    metrics = [
        _Metric(Chart(name, "note", table), table, name)
        for name, table in (("far reference", far_reference), ("models differ", models_differ))
    ]
    assert [metric.name for metric, _ in _ordered(metrics, models)] == ["models differ", "far reference"]


def test_no_difference_is_called_too_small_unless_the_caller_sets_a_limit():
    tiny = _errors(a=[1e-4, 1e-4], b=[5e-5, 5e-5])  # 50% apart
    real = _errors(a=[0.040, 0.040], b=[0.038, 0.038])  # 5% apart

    def ordered(**limits):
        metrics = [
            _Metric(Chart(name, "note", table), table, name, limit=limits.get(name, 0.0))
            for name, table in (("tiny", tiny), ("real", real))
        ]
        return [(metric.name, gap.negligible) for metric, gap in _ordered(metrics, ["a", "b"])]

    assert ordered() == [("tiny", False), ("real", False)]
    assert ordered(tiny=0.001) == [("real", False), ("tiny", True)]


def test_a_limit_applies_to_the_difference_not_to_the_size_of_the_errors():
    large_but_close = _errors(a=[5.000], b=[5.001])
    gap = _model_gap(large_but_close, ["a", "b"], 0.01)
    assert gap.negligible and gap.difference == pytest.approx(0.001)
    small_but_apart = _errors(a=[0.0], b=[0.02])
    assert not _model_gap(small_but_apart, ["a", "b"], 0.01).negligible


def test_model_gap_reports_percentage_wins_and_ties():
    # "b" has the lower average although "a" wins more folds.
    gap = _model_gap(_errors(a=[1.0, 1.0, 1.0, 9.0], b=[2.0, 2.0, 1.0, 1.0]), ["a", "b"])
    assert (gap.better, gap.worse) == ("b", "a")
    assert gap.percent == pytest.approx((3.0 - 1.5) / 3.0)
    assert gap.percent_text() == "50%"
    assert list(gap.split_wins().items()) == [("a", 2), ("b", 1)]
    assert gap.tied == 1
    assert gap.note() == "Tied splits: 1"


@pytest.mark.parametrize(
    ("a", "b", "better", "text"),
    [
        ([1.0, 2.0], [1.0, 2.0], None, "0%"),
        ([1.0, 2.0], [np.nan, 2.0], "a", "no result"),  # undefined counts as worse
        ([np.inf, 2.0], [1.0, 2.0], "b", "no result"),
        ([1.0, 1.0], [1.001, 1.001], "a", "under 1%"),
        ([0.0, 0.0], [0.5, 0.5], "a", "100%"),
        ([2.0], [1.0], "b", "50%"),
    ],
)
def test_model_gap_edge_cases(a, b, better, text):
    gap = _model_gap(_errors(a=a, b=b), ["a", "b"])
    assert gap.percent_text() == text
    if better is None:
        assert gap.identical
    else:
        assert gap.better == better


def test_a_metric_no_model_has_is_not_compared():
    assert _model_gap(_errors(a=[np.nan], b=[np.nan]), ["a", "b"]) is None


def test_more_than_two_models_compare_the_lowest_and_highest_error():
    gap = _model_gap(_errors(a=[2.0, 2.0], b=[1.0, 1.0], c=[4.0, 4.0]), ["a", "b", "c"])
    assert (gap.better, gap.worse, gap.pair) == ("b", "c", ("b", "c"))
    assert gap.percent == pytest.approx(0.75)


def test_every_holdout_partner_is_a_known_or_unjudged_field():
    partners = {spec.holdout for spec in FIELDS.values() if spec.holdout}
    # A holdout partner is data to compare with, so it is never judged itself.
    assert all(field_spec(name, "spikes").judgement is None for name in partners)


def _limits(values, scale, **options):
    figure = pytest.importorskip("matplotlib.figure")
    ax = figure.Figure().add_subplot()
    set_y_scale(ax, values, scale, **options)
    return ax.get_ylim(), ax.get_yticks()


def test_retention_is_centred_on_one_not_stretched_from_zero():
    (bottom, top), _ = _limits([0.87, 1.0, 1.08], "ratio", min_span=0.2)
    assert (bottom + top) / 2 == pytest.approx(1.0)
    assert 0.7 < bottom < 0.87 and 1.08 < top < 1.3


def test_a_negligible_gap_is_not_stretched_to_fill_the_plot():
    (bottom, top), _ = _limits([-3e-4, 2e-4], "signed", min_span=0.01)
    assert (bottom, top) == (-0.01, 0.01)


def test_ticks_stop_at_the_largest_possible_value():
    (_, top), ticks = _limits([0.9, 1.0], "zero", highest=1.0)
    assert top > 1.0 and max(ticks) <= 1.0


@pytest.mark.parametrize(
    ("table", "key", "text"),
    [
        ("spikes", ("payout", 1000.0), "payout exactly 1,000"),
        ("spikes", ("payout", 0.0), "payout exactly 0"),
        ("quantiles", ("payout", 0.5), "payout, median"),
        ("quantiles", ("payout", 0.01), "payout, 1st percentile"),
        ("quantiles", ("payout", 0.95), "payout, 95th percentile"),
        ("tails", ("payout", "upper", 0.99), "payout, share above the training 99th percentile"),
        ("groups", ("amount", "group", "B"), "amount where group = B"),
        ("asymmetry", "payout", "payout"),
    ],
)
def test_gaps_are_described_in_words(table, key, text):
    assert row_context(table, key) == text


def test_every_overall_score_has_a_plain_explanation():
    names = {name.rsplit(".", 1)[-1].removesuffix("_strong") for name in SCORES}
    assert names <= set(SCORE_MEANINGS)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_report_text_avoids_unexplained_shorthand(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"y": rng.normal(size=60)})
    splits = ss.make_splits(len(data), folds=3, repeats=2)
    samples = {
        name: pd.concat(
            [
                pd.DataFrame({"y": rng.normal(shift, size=40), "repeat": r, "fold": f, "seed": 0})
                for r, f in splits[["repeat", "fold"]].drop_duplicates().itertuples(index=False)
            ]
        )
        for name, shift in (("a", 0.0), ("b", 0.4))
    }
    result = ss.evaluate_samples(data, samples, ss.TableSchema(numerical=["y"]), splits=splits)
    text, original = [], PdfPages.savefig

    def record(self, figure=None, **options):
        for item in [*figure.texts, *(t for ax in figure.axes for t in ax.texts)]:
            text.append(item.get_text())
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        ss.reporting.write_cross_validation_report(result, tmp_path / "r.pdf", baseline="a")
    finally:
        PdfPages.savefig = original
    words = " ".join(text)
    for shorthand in (" SD", "fold SDs", "seed-averaged", "repeat means", "not significance"):
        assert shorthand not in words, shorthand


def test_every_overall_score_has_a_default_axis_range():
    assert all(score_span(name) > 0 for name in SCORES)


def test_a_tiny_score_does_not_fill_its_axis():
    (_, top), _ticks = _limits([0.0, 0.0029], "zero", min_span=score_span("marginal.num_iqr_gap"))
    assert top == pytest.approx(0.05)


def test_gaps_in_column_units_are_drawn_against_the_column_spread():
    assert gap_span("quantiles", "gap", "income", {"income": 2000.0}) == pytest.approx(200.0)
    assert gap_span("quantiles", "gap", "ratio", {"ratio": 0.02}) == pytest.approx(0.002)
    assert gap_span("quantiles", "gap", "unknown", {}) == 0.0
    # Shares have the same range whatever the column.
    assert gap_span("spikes", "mass_gap", "income", {"income": 2000.0}) == 0.05


def test_a_ratio_axis_does_not_extend_below_zero():
    (bottom, top), ticks = _limits([0.17, 1.08, 1.8], "ratio", min_span=0.2)
    assert -0.06 < bottom < 0.17 and top > 1.8 and min(ticks) >= 0


def test_win_counts_sit_under_their_names_without_repeating_them():
    gap = _model_gap(_errors(a=[1.0, 1.0], b=[2.0, 2.0]), ["a", "b"])
    chart = Chart("t", "↓", _errors(a=[1.0, 1.0], b=[2.0, 2.0]))
    [shown] = _charts([(_Metric(chart, chart.data, "t"), gap)], total=2)
    assert shown.wins == {"a": 2, "b": 0}
    # With no ties the note gains nothing.
    assert shown.note == "↓"
    figure = pytest.importorskip("matplotlib.figure")
    ax = figure.Figure().add_subplot()
    _plot_folds(ax, shown, ["a", "b"], {"a": "C0", "b": "C1"})
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["a\nwon 2", "b\nwon 0"]


def test_errors_in_opposite_directions_do_not_cancel_across_runs():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"y": rng.normal(size=400)})
    splits = ss.make_splits(len(data), folds=2, repeats=1)

    def table(shifts):
        parts = []
        for (repeat, fold), rows in splits.groupby(["repeat", "fold"]):
            held_out = data["y"].to_numpy()[rows.loc[rows["part"] == "holdout", "row"]]
            parts += [
                pd.DataFrame({"y": held_out + shift, "repeat": repeat, "fold": fold, "seed": seed})
                for seed, shift in enumerate(shifts)
            ]
        return pd.concat(parts)

    report = ss.evaluate_samples(
        data,
        {"swings": table([1.0, -1.0]), "close": table([0.1, 0.1])},
        ss.TableSchema(numerical=["y"]),
        splits=splits,
    )
    [median] = [
        metric
        for metric in _gap_metrics(report, ["swings", "close"], [], False)
        if metric.key == "quantiles.gap" and "median" in metric.name
    ]
    gap = _model_gap(median.errors, ["swings", "close"])
    assert gap.errors["swings"] == pytest.approx(1.0)
    assert gap.errors["close"] == pytest.approx(0.1)
    assert (gap.better, gap.wins, gap.losses) == ("close", 2, 0)
    # The plot still shows the signed average, which does cancel.
    signed = median.chart.data.query("generator == 'swings'")["value"]
    assert signed.abs().max() < 1e-9


def test_a_split_no_model_can_be_scored_on_does_not_hide_a_difference():
    errors = _errors(a=[np.nan, 1.0, 1.0], b=[np.nan, 9.0, 9.0], truth=[0.5, 0.5, 0.5])
    gap = _model_gap(errors, ["a", "b"])
    assert gap.errors == {"a": 1.0, "b": 9.0, "truth": 0.5}
    assert (gap.better, gap.wins, gap.losses, gap.folds, gap.splits) == ("a", 2, 0, 2, 2)
    assert gap.percent == pytest.approx(8 / 9)
    chart = Chart("t", "↓", errors)
    [(metric, found)] = _ordered([_Metric(chart, errors, "t")], ["a", "b"])
    assert sorted(metric.chart.data["fold"].unique()) == [1, 2]
    [shown] = _charts([(metric, found)], total=3)
    assert "Uses 2 of 3 splits" in shown.note


def test_a_split_only_one_model_lacks_still_counts_against_it():
    gap = _model_gap(_errors(a=[np.nan, 1.0], b=[9.0, 9.0]), ["a", "b"])
    assert (gap.better, gap.worse, gap.missing, gap.splits) == ("b", "a", True, 2)
    # A reference that has the split does not make it scorable for the models.
    assert _model_gap(_errors(a=[np.nan], b=[np.nan], truth=[1.0]), ["a", "b"]) is None


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_both_reports_describe_the_same_measures_in_the_same_words(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"y": rng.normal(size=200)})
    schema = ss.TableSchema(numerical=["y"])
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    samples = {
        "a": pd.concat(
            [
                pd.DataFrame({"y": rng.normal(0.5, size=100), "repeat": 0, "fold": fold, "seed": 0})
                for fold in (0, 1)
            ]
        )
    }
    across_splits = ss.evaluate_samples(data, samples, schema, splits=splits)
    single = across_splits.folds[0, 0]

    def notes_by_title(write, report):
        found, original = {}, PdfPages.savefig

        def record(self, figure=None, **options):
            for ax in figure.axes:
                found.setdefault(
                    ax.get_title(loc="left"), " ".join(ax.texts[0].get_text().split()) if ax.texts else ""
                )
            return original(self, figure, **options)

        PdfPages.savefig = record
        try:
            write(report, tmp_path / "r.pdf")
        finally:
            PdfPages.savefig = original
        return found

    one = notes_by_title(ss.reporting.write_comparison_report, single)
    many = notes_by_title(ss.reporting.write_cross_validation_report, across_splits)
    for title in ("Numeric KS Distance (↓)", "Percentile Gap", "Asymmetry Gap"):
        # Cross-validation may add a line about the split, so compare the shared start.
        assert title in one and title in many
        assert many[title].startswith(one[title][:40]), (one[title], many[title])
    assert not any(" / 0." in note for note in one.values())


def test_report_averages_uneven_groups_of_splits_like_the_summary():
    data = pd.DataFrame({"y": np.random.default_rng(0).normal(size=120)})
    rows = np.arange(len(data))
    four = [(np.setdiff1d(rows, part), part) for part in np.array_split(rows, 4)]
    one = [(rows[:90], rows[90:])]
    splits = ss.make_splits(len(data), splits=[four, one])
    samples = {}
    for (repeat, fold), part in splits.groupby(["repeat", "fold"]):
        held_out = data["y"].to_numpy()[part.loc[part["part"] == "holdout", "row"]]
        for name, shift in (("a", 1.0), ("b", 0.1 if repeat == 0 else 3.0)):
            samples.setdefault(name, []).append(
                pd.DataFrame({"y": held_out + shift, "repeat": repeat, "fold": fold, "seed": 0})
            )
    report = ss.evaluate_samples(
        data,
        {name: pd.concat(tables) for name, tables in samples.items()},
        ss.TableSchema(numerical=["y"]),
        splits=splits,
    )
    scores = _score_metrics(report, ["a", "b"], [], False)
    [metric] = [m for m in scores if m.key == "marginal.num_mean_shift"]
    gap = _model_gap(metric.errors, ["a", "b"])
    summary = report.summary.query("metric == 'marginal.num_mean_shift'").set_index("generator")["mean"]
    assert gap.errors == pytest.approx(summary.to_dict())
    # b wins four of the five splits, but its one bad group outweighs them.
    assert (gap.better, gap.worse) == ("a", "b")
    assert gap.split_wins() == {"a": 1, "b": 4}


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::RuntimeWarning")
@pytest.mark.parametrize("names", [["a"], ["a", "b"]])
def test_report_is_written_when_no_series_has_a_usable_split_average(names, tmp_path):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"y": rng.normal(size=60)})
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    # In every split, one of each series' two runs produces only missing values.
    table = pd.concat(
        [
            pd.DataFrame({"y": values, "repeat": 0, "fold": fold, "seed": seed})
            for fold in (0, 1)
            for seed, values in enumerate([rng.normal(size=30), np.full(30, np.nan)])
        ]
    )
    report = ss.evaluate_samples(
        data,
        dict.fromkeys(names, table),
        ss.TableSchema(numerical=["y"]),
        splits=splits,
    )
    assert ss.reporting.write_cross_validation_report(report, tmp_path / "r.pdf").stat().st_size


def _distribution_data():
    rng = np.random.default_rng(0)

    def table(n, zeros):
        return pd.DataFrame(
            {
                "y": np.where(rng.random(n) < zeros, 0.0, rng.gamma(2, 1, n)),
                "c": rng.choice(list("abc"), n),
            }
        )

    schema = ss.TableSchema(numerical=["y"], categorical=["c"])
    report = ss.compare_runs(
        table(300, 0.4),
        {"a": {1: table(200, 0.1), 0: table(100, 0.1)}},
        schema,
    )
    return report


def test_reports_keep_the_rows_behind_their_distributions():
    report = _distribution_data()
    assert list(report.target_data.columns) == ["y", "c"]
    assert (len(report.target_data), len(report.samples["a"])) == (300, 300)
    tables = pooled_tables([report, report], ["a"], "Observed holdout")
    assert list(tables) == ["Observed holdout", "a"]
    assert [len(table) for table in tables.values()] == [600, 600]
    # A report built without the rows simply has no distribution plots.
    assert pooled_tables([replace(report, target_data=None)], ["a"], "Observed holdout") == {}


def test_missing_note_explains_absent_line():
    from synthscore.reporting._distributions import _missing_note

    tables = {"Baseline": pd.DataFrame({"x": [1, 2]}), "Model C": pd.DataFrame({"x": [np.nan]})}
    assert _missing_note(tables, "x") == "No line for Model C: all values are missing."


def test_the_cumulative_curve_shows_a_repeated_value_as_a_jump():
    values = np.r_[np.zeros(40), np.linspace(1, 2, 59), 1000.0]
    x, y = cumulative_curve(values, -1.0, 2000.0)
    assert (x[0], y[0], x[-1], y[-1]) == (-1.0, 0.0, 2000.0, 1.0)
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0)
    # Exact empirical staircase: atom at 0 is a vertical jump of 40/100.
    zero_ys = y[x == 0.0]
    assert zero_ys.size >= 2
    assert zero_ys.min() == pytest.approx(0.0)
    assert zero_ys.max() == pytest.approx(0.4)
    for point in (0.0, 1.5, 2.0, 999.0, 1000.0):
        shown = y[x <= point].max()
        assert shown == pytest.approx((values <= point).mean())


def test_category_shares_keep_new_categories_and_group_the_rare_ones():
    target = pd.DataFrame({"c": ["a"] * 6 + ["b"] * 4})
    shares = category_shares({"target": target, "made": pd.DataFrame({"c": ["b", "z"]})}, "c")
    assert shares.index.tolist() == ["a", "b", "z"]
    assert shares.loc["z"].tolist() == [0.0, 0.5]
    many = pd.DataFrame({"c": [str(i) for i in range(25) for _ in range(25 - i)]})
    shares = category_shares({"target": many, "made": many}, "c")
    assert len(shares) == 10 and shares.index[-1] == "16 others"
    assert shares.index[0] == "0"
    assert shares.sum().tolist() == pytest.approx([1, 1])


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_reports_draw_one_overlay_per_column(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_pdf import PdfPages

    report = _distribution_data()
    report.samples["a"].loc[:29, "y"] = np.nan
    columns = set(report.target_data.columns)
    drawn, original = {}, PdfPages.savefig

    def record(self, figure=None, **options):
        if any("Distributions of each column" in text.get_text() for text in figure.texts):
            [legend] = figure.legends
            for ax in figure.axes:
                title = ax.get_title(loc="left")
                # One overlay per data column; skip companion panels (ΔCDF, etc.).
                if title not in columns:
                    continue
                drawn[title] = (
                    [text.get_text() for text in legend.get_texts()],
                    " ".join(text.get_text() for text in ax.texts).replace("\n", " "),
                )
        return original(self, figure, **options)

    PdfPages.savefig = record
    try:
        ss.reporting.write_comparison_report(report, tmp_path / "r.pdf")
    finally:
        PdfPages.savefig = original
    assert set(drawn) == columns
    assert all(legend == ["Observed holdout", "a"] for legend, _ in drawn.values())
    note = " ".join(drawn["y"][1].split())
    assert "Missing values: a 10.0%." in note
    assert "Observed holdout 0.0%" not in note


def test_discrepancy_plot_helpers_draw_finite_artists():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from synthscore.reporting._plots import (
        plot_diverging_bars,
        plot_paired_slopes,
        plot_relative_improvement,
    )

    fig = Figure()
    ax = fig.add_subplot(1, 3, 1)
    plot_diverging_bars(
        ax,
        title="model",
        note="note",
        labels=["y = 0"],
        mass_gaps=[-0.2],
        smear_gaps=[0.15],
        retentions=[0.5],
        color="#1E7C86",
        xlim=(-0.5, 0.5),
    )
    assert ax.containers
    assert ax.get_xlim() == pytest.approx((-0.5, 0.5))
    ax = fig.add_subplot(1, 3, 2)
    plot_paired_slopes(
        ax,
        title="score",
        note="note",
        left_name="base",
        right_name="other",
        left_values=[1.0, 1.2, 0.9],
        right_values=[0.8, 1.1, 1.0],
        left_color="#1E7C86",
        right_color="#C25A34",
    )
    assert any(line.get_xdata().tolist() == [0, 1] for line in ax.lines)
    ax = fig.add_subplot(1, 3, 3)
    plot_relative_improvement(
        ax,
        title="compare",
        note="note",
        metrics=["CRPS", "Spike gap"],
        left_name="base",
        right_name="other",
        left_values=[0.1, 0.2],
        right_values=[0.2, 0.1],
        color="#1E7C86",
    )
    assert ax.containers


def test_spike_fold_panels_skip_mass_smear_retention():
    from synthscore.reporting._cv_metrics import _spike_fold_metric

    keep = _Metric(
        Chart("t", "", pd.DataFrame()), pd.DataFrame(), "t", key="spikes.leakage_gap", family="spikes"
    )
    drop = _Metric(
        Chart("t", "", pd.DataFrame()), pd.DataFrame(), "t", key="spikes.mass_gap", family="spikes"
    )
    assert not _spike_fold_metric(keep)
    assert _spike_fold_metric(drop)
