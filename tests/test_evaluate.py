"""Checks for repeated-split evaluation."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss

SCHEMA = ss.TableSchema(numerical=["y"])


def _data(n=60):
    return pd.DataFrame({"x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float) % 7})


def _resample(train, inputs, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"y": rng.choice(train["y"].to_numpy(), 3 * len(inputs))})


def _evaluate(
    data, generators, *, seeds=(0,), target=None, per_input=False, folds=None, repeats=None,
    stratify=None, splits=None,
):
    """Generate sample tables as a user's script would, then evaluate them."""
    table = ss.make_splits(len(data), folds=folds, repeats=repeats, stratify=stratify, splits=splits)
    samples, truth = {name: [] for name in generators}, []
    inputs = [column for column in data.columns if column not in SCHEMA.columns]
    for (repeat, fold), rows in table.groupby(["repeat", "fold"], sort=False):
        train = data.iloc[rows.loc[rows["part"] == "train", "row"]]
        held_out = data.iloc[rows.loc[rows["part"] == "holdout", "row"]][inputs]
        for name, generate in generators.items():
            for run in seeds:
                sample = generate(train.copy(), held_out.copy(), 1000 * repeat + 100 * fold + run)
                keys = dict(repeat=repeat, fold=fold, seed=run)
                if per_input:
                    keys["row"] = data.index.get_indexer(sample.index)
                samples[name].append(sample.assign(**keys))
        if target is not None:
            sample = target(held_out.copy(), 10_000 + 100 * repeat + fold)
            truth.append(sample.assign(repeat=repeat, fold=fold, row=data.index.get_indexer(sample.index)))
    return ss.evaluate_samples(
        data, {name: pd.concat(parts, ignore_index=True) for name, parts in samples.items()}, SCHEMA,
        splits=table, target=pd.concat(truth, ignore_index=True) if truth else None, per_input=per_input,
    )


def _truth(inputs, seed):
    return pd.DataFrame({"y": np.tile(inputs["x"].to_numpy() % 7, 50)}, index=np.tile(inputs.index, 50))


def test_each_row_is_held_out_once_per_repeat_and_never_trained_on_there():
    table = ss.make_splits(60, folds=3, repeats=2)
    for _, repeat in table.groupby("repeat"):
        assert sorted(repeat.loc[repeat["part"] == "holdout", "row"]) == list(range(60))
        for _, fold in repeat.groupby("fold"):
            assert sorted(fold["row"]) == list(range(60))


def test_identical_generators_have_no_paired_difference():
    report = _evaluate(_data(), {"a": _resample, "b": _resample}, folds=3, repeats=2, seeds=[0, 1])
    assert len(report.folds) == 6
    assert report.target_label == "Observed holdout"
    # Scores that do not apply to this table stay undefined.
    assert report.paired("a")["error_delta"].dropna().eq(0).all()


def test_a_true_process_target_is_named_and_sized_correctly():
    report = _evaluate(_data(), {"a": _resample}, target=_truth, folds=3, repeats=2, seeds=[0, 1])
    assert report.target_label == "True process sample"
    assert (report.sizes["n_target"] == 50 * report.sizes["n_holdout"]).all()
    assert (report.sizes["n_generated"] == 3 * report.sizes["n_holdout"]).all()
    assert all(fold.target_label == "True process sample" for fold in report.folds.values())


def test_summary_averages_seeds_then_folds_then_repeats():
    report = _evaluate(_data(), {"a": _resample}, folds=3, repeats=2, seeds=[0, 1])
    ks = report.per_fold.query("metric == 'marginal.num_ks'")
    first = report.folds[0, 0].per_seed.query("metric == 'marginal.num_ks'")["value"].mean()
    assert ks.query("repeat == 0 and fold == 0")["value"].item() == pytest.approx(first)
    repeat_means = ks.groupby("repeat")["value"].mean()
    row = report.summary.query("metric == 'marginal.num_ks'").iloc[0]
    assert row["mean"] == pytest.approx(repeat_means.mean())
    assert row["repeat_std"] == pytest.approx(repeat_means.std(ddof=1))
    assert row["n_folds"] == 6


def test_an_undefined_fold_is_not_averaged_away():
    def sometimes_empty(train, inputs, seed):
        sample = _resample(train, inputs, seed)
        return sample.assign(y=np.nan) if 0 in inputs["x"].to_numpy() else sample

    report = _evaluate(_data(300), {"a": sometimes_empty}, folds=3, repeats=1)
    row = report.summary.query("metric == 'marginal.num_ks'").iloc[0]
    assert row["n_undefined"] == 1
    assert np.isnan(row["mean"])


def test_fixed_split_and_invalid_protocols():
    split = (np.arange(40), np.arange(40, 60))
    report = _evaluate(_data(), {"a": _resample}, splits=[[split]])
    assert report.sizes[["n_train", "n_holdout"]].iloc[0].tolist() == [40, 20]
    with pytest.raises(ValueError, match="overlap"):
        ss.make_splits(60, splits=[[(np.arange(40), np.arange(39, 60))]])
    with pytest.raises(ValueError, match="reference"):
        ss.evaluate_samples(_data(), {}, SCHEMA, splits=ss.make_splits(60), reference=_data())


# Importing the PDF backend warns inside some fontTools releases.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("use_target", [False, True])
def test_cross_validation_report_is_written(tmp_path, use_target):
    pytest.importorskip("matplotlib")
    target = _truth if use_target else None
    report = _evaluate(_data(), {"a": _resample, "b": _resample}, target=target, folds=3, repeats=2)
    with pytest.raises(ValueError, match="unknown reference"):
        ss.reporting.write_cross_validation_report(report, tmp_path / "no.pdf", references=["z"])
    path = ss.reporting.write_cross_validation_report(
        report, tmp_path / "report.pdf", baseline="a", skip_perfect=True, preview_path=tmp_path / "first.png",
    )
    assert path.stat().st_size > 0
    assert (tmp_path / "first.png").stat().st_size > 0


@pytest.mark.parametrize("option", [{"folds": 3}, {"repeats": 2}, {"stratify": np.zeros(60)}])
def test_custom_splits_reject_options_they_would_ignore(option):
    split = (np.arange(40), np.arange(40, 60))
    with pytest.raises(ValueError, match=f"do not pass {next(iter(option))}"):
        ss.make_splits(60, splits=[[split]], **option)


@pytest.mark.parametrize(("train", "holdout", "message"), [
    (np.array([0, 0, 1]), np.array([2, 3]), "repeated"),
    (np.array([0, 1]), np.array([2, 2]), "repeated"),
    (np.array([0, 59]), np.array([-1, 2]), "between"),
    (np.array([0, 1]), np.array([2, 60]), "between"),
    (np.arange(60) < 40, np.arange(60) >= 40, "integer"),
    (np.array([], dtype=int), np.array([1]), "needs training and holdout"),
])
def test_bad_split_positions_are_rejected_before_anything_is_generated(train, holdout, message):
    good = (np.arange(40), np.arange(40, 60))
    with pytest.raises(ValueError, match=message):
        ss.make_splits(60, splits=[[good, (train, holdout)]])


def test_split_method_and_stratum_counts_are_recorded():
    data = _data()
    labels = np.where(data["x"] < 20, "low", "high")
    options = dict(folds=4, repeats=2)
    stratified = _evaluate(data, {"a": _resample}, stratify=labels, **options)
    assert stratified.split_method == "stratified"
    assert len(stratified.strata) == 4 * 2 * 2
    low = stratified.strata.query("stratum == 'low'")
    assert (low["n_holdout"] == 5).all()
    assert (low["n_train"] == 15).all()
    shuffled = _evaluate(data, {"a": _resample}, **options)
    assert shuffled.split_method == "shuffled"
    assert shuffled.strata.empty


@pytest.mark.parametrize("splitter", ["grouped", "ordered"])
def test_grouped_and_time_ordered_splits_are_labelled_custom(splitter):
    from sklearn.model_selection import GroupKFold, TimeSeriesSplit

    from synthscore.reporting._cross_validation import _header

    data = _data()
    if splitter == "grouped":
        parts = list(GroupKFold(3).split(data, groups=np.repeat(np.arange(6), 10)))
    else:
        parts = list(TimeSeriesSplit(3).split(data))
    report = _evaluate(data, {"a": _resample}, splits=[parts])
    assert report.split_method == "custom"
    text = _header(report).lower()
    assert "custom splits" in text
    assert "cross-validation" not in text
    assert "fold" not in text


def _two_people(n=400):
    """Person A is usually capped and person B rarely, so the pooled rate is half."""
    person = np.arange(n) % 2
    rate = np.where(person == 0, 0.9, 0.1)
    y = np.where(np.random.default_rng(0).random(n) < rate, 1000.0, 0.0)
    return pd.DataFrame({"person": person, "y": y})


def _draws(inputs, seed, rates, draws):
    rate = np.asarray(rates)[inputs["person"].to_numpy()]
    hits = np.random.default_rng(seed).random((draws, len(inputs))) < rate
    return pd.DataFrame({"y": np.where(hits, 1000.0, 0.0).ravel()}, index=np.tile(inputs.index, draws))


@pytest.mark.parametrize("use_target", [True, False])
def test_per_input_scores_catch_a_model_with_correct_overall_rates(use_target):
    generators = {
        "right": lambda train, inputs, seed: _draws(inputs, seed, [0.9, 0.1], 50),
        "swapped": lambda train, inputs, seed: _draws(inputs, seed, [0.1, 0.9], 50),
    }
    target = (lambda inputs, seed: _draws(inputs, seed, [0.9, 0.1], 400)) if use_target else None
    report = _evaluate(
        _two_people(), generators, target=target, folds=4, repeats=1, per_input=True,
        stratify=_two_people()["person"],
    )
    for fold in report.folds.values():
        calibration = fold.reports["right"][0].details["per_input_calibration"].iloc[0]
        assert calibration["n_scored_inputs"] == calibration["n_observed_inputs"] > 0
    mean = report.summary.set_index(["generator", "metric"])["mean"]
    # The pooled distributions look alike.
    assert abs(mean["swapped", "marginal.num_ks"] - mean["right", "marginal.num_ks"]) < 0.05
    assert mean["swapped", "per_input.crps"] > 2 * mean["right", "per_input.crps"]
    if use_target:
        assert mean["swapped", "per_input.atom_error"] > 0.3 > 0.1 > mean["right", "per_input.atom_error"]
    else:
        assert np.isnan(mean["right", "per_input.atom_error"])


def test_per_input_crps_matches_its_definition_and_ignores_row_order():
    draws = {"a": np.array([0.0, 1.0, 4.0]), "b": np.array([2.0, 2.0, 5.0])}
    observed = {"a": 1.5, "b": 4.0}
    reference = pd.DataFrame({"y": [0.0, 2.0, 4.0, 6.0]})
    synth = pd.DataFrame({"y": np.concatenate(list(draws.values()))}, index=["a"] * 3 + ["b"] * 3)
    real = pd.DataFrame({"y": list(observed.values())}, index=list(observed))
    expected = []
    for key, x in draws.items():
        pairs = np.abs(x[:, None] - x).sum() / (x.size * (x.size - 1))
        expected.append(np.abs(x - observed[key]).mean() - pairs / 2)
    for order in (np.arange(6), np.array([5, 0, 3, 2, 4, 1])):
        scores = ss.per_input.evaluate(real, synth.iloc[order], SCHEMA, reference=reference).scores
        assert scores["per_input.crps"] == pytest.approx(np.mean(expected) / reference["y"].std(ddof=0))


def test_per_input_rejects_tables_that_do_not_name_their_inputs():
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    unnamed = pd.DataFrame({"y": 1.0, "repeat": 0, "fold": [0, 1, 2], "seed": 0})
    with pytest.raises(ValueError, match="missing columns \\['row'\\]"):
        ss.evaluate_samples(data, {"a": unnamed}, SCHEMA, splits=splits, per_input=True)
    real = pd.DataFrame({"y": [1.0, 2.0]}, index=["a", "b"])
    with pytest.raises(ValueError, match="same input labels"):
        ss.per_input.evaluate(real, pd.DataFrame({"y": [1.0, 2.0]}, index=["a", "c"]), SCHEMA, reference=real)
    uneven = pd.DataFrame({"y": [1.0, 2.0, 3.0]}, index=["a", "a", "b"])
    with pytest.raises(ValueError, match="same number"):
        ss.per_input.evaluate(real, uneven, SCHEMA, reference=real)


def _page_text(report, path, **options):
    from matplotlib.backends.backend_pdf import PdfPages

    pages, original = [], PdfPages.savefig

    def record(self, figure=None, **kwargs):
        pages.append(" ".join(t.get_text() for t in figure.texts))
        return original(self, figure, **kwargs)

    PdfPages.savefig = record
    try:
        ss.reporting.write_cross_validation_report(report, path, **options)
    finally:
        PdfPages.savefig = original
    return pages


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_each_comparison_gets_its_own_summary_with_only_its_series(tmp_path):
    pytest.importorskip("matplotlib")

    def shifted(amount):
        return lambda train, inputs, seed: _resample(train, inputs, seed) + amount

    series = {
        "model": _resample, "model, setting on": shifted(2), "second version": shifted(1),
        "truth": _resample,
    }
    report = _evaluate(_data(), series, folds=3, repeats=2)
    pages = _page_text(
        report, tmp_path / "r.pdf", references=["truth"],
        comparisons={
            "Does the setting help?": ["model", "model, setting on"],
            "Which model?": ["model", "second version"],
        },
    )
    summaries = [flat for page in pages if "Lower error by" in (flat := page.replace("\n", " "))]
    first = [page for page in summaries if "Does the setting help?: " in page]
    second = [page for page in summaries if "Which model?: " in page]
    assert len(first) + len(second) == len(summaries)
    # One table for overall scores and one for detailed gaps.
    for group in (first, second):
        assert 1 <= len(group) <= 2 and "overall scores" in group[0]
    assert not any("second version" in page for page in first)
    assert not any("setting on" in page for page in second)
    assert all("(reference)" in page for page in summaries)
    assert any("Which model?: overall scores" in page for page in pages)


@pytest.mark.parametrize(("options", "message"), [
    ({"comparisons": {}}, "must not be empty"),
    ({"comparisons": {"q": ["a"]}}, "at least two"),
    ({"comparisons": {"q": ["a", "a"]}}, "at least two"),
    ({"comparisons": {"q": ["a", "zzz"]}}, "unknown series"),
    ({"comparisons": {"q": ["a", "b"]}, "references": ["b"]}, "includes references"),
    ({"comparisons": {"q": ["a", "b"]}, "baseline": "a"}, "first series"),
])
def test_invalid_comparisons_are_rejected(tmp_path, options, message):
    pytest.importorskip("matplotlib")
    report = _evaluate(_data(), {"a": _resample, "b": _resample}, folds=3, repeats=1)
    with pytest.raises(ValueError, match=message):
        ss.reporting.write_cross_validation_report(report, tmp_path / "r.pdf", **options)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_caller_limits_are_checked_and_shown(tmp_path):
    pytest.importorskip("matplotlib")
    series = {"a": _resample, "b": lambda *args: _resample(*args) + 0.01}
    report = _evaluate(_data(), series, folds=3, repeats=1)
    for limits, message in (({"marginal.num_kss": 0.1}, "unknown measures"),
                            ({"marginal.num_ks": 0.0}, "positive")):
        with pytest.raises(ValueError, match=message):
            ss.reporting.write_cross_validation_report(report, tmp_path / "x.pdf", negligible=limits)
    plain = " ".join(_page_text(report, tmp_path / "a.pdf")).replace("\n", " ")
    assert "under your limit" not in plain and "Largest" not in plain
    marked = " ".join(_page_text(report, tmp_path / "b.pdf", negligible={"marginal.num_wasserstein": 10.0}))
    assert "under your limit" in marked and "Normalized Wasserstein Distance 10" in marked


def _spiky(n_inputs=2, draws=20):
    """Two columns with a point mass at 0 in training, and many target draws per input."""
    values = [0.0] * 50 + list(range(1, 51))
    reference = pd.DataFrame({"u": values, "v": values})
    index = np.repeat(range(n_inputs), draws)
    target = pd.DataFrame({"u": [0.0, 5.0] * (n_inputs * draws // 2)}, index=index)
    return reference, target.assign(v=target["u"])


TWO_COLUMNS = ss.TableSchema(numerical=["u", "v"])


def test_a_column_the_generator_cannot_fill_is_not_dropped_from_its_scores():
    reference, target = _spiky()
    wrong = target.assign(v=5.0)
    scores = ss.per_input.evaluate(target, wrong, TWO_COLUMNS, reference=reference).scores
    assert scores["per_input.atom_error"] == pytest.approx(0.25)
    absent = target.assign(v=np.nan)
    scores = ss.per_input.evaluate(target, absent, TWO_COLUMNS, reference=reference).scores
    assert np.isnan(scores["per_input.atom_error"])
    assert np.isnan(scores["per_input.crps"])


def test_columns_a_score_cannot_cover_are_skipped_for_every_generator():
    reference, target = _spiky()
    only_u = ss.per_input.evaluate(
        target, target, ss.TableSchema(numerical=["u"]), reference=reference,
    ).scores
    # A constant training column has no scale for CRPS.
    constant = reference.assign(v=7.0)
    for synth in (target, target.assign(v=123.0)):
        scores = ss.per_input.evaluate(target, synth, TWO_COLUMNS, reference=constant).scores
        assert scores["per_input.crps"] == pytest.approx(only_u["per_input.crps"])
    # A column the target never observes cannot be scored for anyone.
    blank = target.assign(v=np.nan)
    scores = ss.per_input.evaluate(blank, target, TWO_COLUMNS, reference=reference).scores
    assert scores == pytest.approx(only_u, nan_ok=True)


@pytest.mark.parametrize("population", [[0., 1., 2.], [0., 0., 2.], [2., 2., 2.]])
def test_predictive_ranks_are_uniform_under_exchangeability(population):
    # Each member of a fixed exchangeable triplet serves once as the outcome.
    target = pd.DataFrame({"y": population})
    draws = pd.DataFrame({
        "y": [value for i in range(3) for j, value in enumerate(population) if j != i],
    }, index=np.repeat(np.arange(3), 2))
    report = ss.per_input.evaluate(target, draws, SCHEMA, reference=target)
    profile = report.details["per_input_calibration"].iloc[0]
    assert profile["n_scored_inputs"] == 3
    assert profile["lower_rate"] == pytest.approx(0.2)
    assert profile["upper_rate"] == pytest.approx(0.2)


@pytest.mark.parametrize("values, excess, imbalance", [
    ([0.] * 9, 0.6, 0.0),
    ([-2.] * 4 + [2.] * 5, -0.4, 0.0),
    ([-2.] * 9, 0.6, 1.0),
])
def test_predictive_rank_tails_localize_spread_and_location_errors(values, excess, imbalance):
    target = pd.DataFrame({"y": [-1., 1.]})
    draws = pd.DataFrame({"y": values * 2}, index=np.repeat(np.arange(2), 9))
    report = ss.per_input.evaluate(target, draws, SCHEMA, reference=target)
    profile = report.details["per_input_calibration"].iloc[0]
    assert profile["tail_excess"] == pytest.approx(excess)
    assert profile["tail_imbalance"] == pytest.approx(imbalance)


@pytest.mark.parametrize("members", [[0, 1], [-2, -1, 0, 0, 2, 3], [0] * 9])
@pytest.mark.parametrize("observation", [-3, 0, 4])
def test_predictive_rank_tails_match_uniform_tie_rank_enumeration(members, observation):
    from scipy.stats import rankdata

    # xskillscore draws uniformly between these inclusive, one-based ranks.
    combined = [observation, *members]
    first = rankdata(combined, method="min")[0]
    last = rankdata(combined, method="max")[0]
    # Split each discrete rank into five equal subintervals to integrate
    # the uniform jitter exactly at the 20% and 80% cutoffs.
    n_cells = 5 * len(combined)
    tied_cells = np.arange(5 * (first - 1), 5 * last)
    target = pd.DataFrame({"y": [observation]})
    draws = pd.DataFrame({"y": members}, index=np.zeros(len(members), dtype=int))
    report = ss.per_input.evaluate(target, draws, SCHEMA, reference=draws)
    profile = report.details["per_input_calibration"].iloc[0]
    assert profile["lower_rate"] == pytest.approx((tied_cells < n_cells // 5).mean())
    assert profile["upper_rate"] == pytest.approx((tied_cells >= 4 * n_cells // 5).mean())


def test_joint_scores_detect_wrong_dependence_with_correct_marginals():
    schema = ss.TableSchema(numerical=["x", "y"])
    positives = pd.DataFrame({"x": [-1., 1.] * 4, "y": [-1., 1.] * 4}, index=[0] * 8)
    negatives = positives.assign(y=-positives["y"])
    target = positives.iloc[:2]
    right = ss.per_input.evaluate(target, positives, schema, reference=target)
    wrong = ss.per_input.evaluate(target, negatives, schema, reference=target)
    assert right.scores["per_input.crps"] == pytest.approx(wrong.scores["per_input.crps"])
    pd.testing.assert_frame_equal(
        right.details["per_input_calibration"], wrong.details["per_input_calibration"],
    )
    assert right.scores["per_input.energy"] < wrong.scores["per_input.energy"]
    assert right.scores["per_input.variogram"] == pytest.approx(0)
    assert wrong.scores["per_input.variogram"] == pytest.approx(2)


def test_joint_scores_use_distinct_pairs_and_bias_correct_the_variogram():
    schema = ss.TableSchema(numerical=["x", "y"])
    target = pd.DataFrame({"x": [0.], "y": [1.]})
    draws = pd.DataFrame({"x": [0., 0.], "y": [0., 4.]}, index=[0, 0])
    reference = pd.DataFrame({"x": [-1., 1.], "y": [-1., 1.]})
    report = ss.per_input.evaluate(target, draws, schema, reference=reference)
    # Distances to the observation are 1 and 3. The distinct draw distance is 4.
    assert report.scores["per_input.energy"] == pytest.approx(0)
    # The two square-root gaps are 0 and 2. Their mean is the observed gap,
    # and their unbiased variance is 2, so the correction is 1.
    assert report.scores["per_input.variogram"] == pytest.approx(-1)


def test_joint_scores_report_missing_draws_without_changing_the_input_set():
    schema = ss.TableSchema(numerical=["x", "y"])
    target = pd.DataFrame({"x": [-1., 1.], "y": [-1., 1.]})
    draws = pd.DataFrame({
        "x": [-1., 1., -1., 1.],
        "y": [-1., 1., np.nan, 1.],
    }, index=[0, 0, 1, 1])
    report = ss.per_input.evaluate(target, draws, schema, reference=target)
    details = report.details["per_input_joint"]
    assert details["n_draws"].tolist() == [2, 1]
    assert details["n_outcomes"].tolist() == [1, 1]
    assert np.isfinite(details.loc[0, "energy"])
    assert np.isnan(report.scores["per_input.energy"])
    assert np.isnan(report.scores["per_input.variogram"])


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_joint_scores_work_in_saved_fold_evaluation_and_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    schema = ss.TableSchema(numerical=["x", "y"])
    data = pd.DataFrame({"x": [-1., 1.] * 16, "y": [-1., 1.] * 16})
    splits = ss.make_splits(len(data), folds=2, repeats=1)
    holdout = splits.loc[splits["part"] == "holdout"]
    template = holdout.loc[holdout.index.repeat(4), ["repeat", "fold", "row"]].assign(
        seed=0, x=np.tile([-1., 1.] * 2, len(holdout)),
    )
    samples = {"same": template.assign(y=template["x"]), "flipped": template.assign(y=-template["x"])}
    report = ss.evaluate_samples(data, samples, schema, splits=splits, per_input=True)
    values = report.summary.query("metric == 'per_input.variogram'").set_index("generator")["mean"]
    assert values["same"] == pytest.approx(0)
    assert values["flipped"] > 1.9
    path = ss.reporting.write_cross_validation_report(report, tmp_path / "joint.pdf")
    assert path.read_bytes().startswith(b"%PDF")


def test_per_input_compare_pairs_rows_and_reports_missing_support():
    target = pd.DataFrame({"y": [0.0, 1.0, 2.0]}, index=["a", "b", "c"])
    reference = pd.DataFrame({"y": [-1.0, 1.0]})
    candidate = pd.DataFrame({"y": [2, 2, 0, 0, 1, np.nan]}, index=list("ccaabb"))
    baseline = pd.DataFrame({"y": [1, 1, 3, 3, 2, 2]}, index=list("aaccbb"))

    result = ss.per_input.compare(
        target, candidate, baseline, SCHEMA, reference=reference, slices={"first": ["a", "b"]},
    )
    crps = result.query("metric == 'crps'").set_index("slice")
    assert crps.loc["all", ["n_candidate", "n_baseline", "n_paired"]].tolist() == [2, 3, 2]
    assert crps.loc["all", ["candidate", "baseline", "delta"]].tolist() == [0, 1, -1]
    assert crps.loc["all", ["ci_lower", "ci_upper"]].tolist() == [-1, -1]
    assert crps.loc["first", "n_paired"] == 1
    assert np.isnan(crps.loc["first", "ci_lower"])


def test_per_input_supports_composite_input_labels():
    index = pd.MultiIndex.from_tuples([("group", 1), ("group", 2)])
    target = pd.DataFrame({"y": [0.0, 2.0], "x": [1.0, 3.0]}, index=index)
    schema = ss.TableSchema(numerical=["y", "x"])
    candidate = pd.concat([target.iloc[::-1], target])
    baseline = candidate + 1

    report = ss.per_input.evaluate(target, baseline, schema, reference=target)
    assert report.scores["per_input.crps"] == pytest.approx(1)
    assert report.details["per_input_joint"].index.tolist() == list(index)
    result = ss.per_input.compare(
        target, candidate, baseline, schema, reference=target, slices={"one": [("group", 2)]},
    )
    scores = result.query("metric == 'crps' and column == 'y'").set_index("slice")
    assert scores["n_paired"].to_dict() == {"all": 2, "one": 1}
    assert scores["delta"].to_dict() == {"all": -1.0, "one": -1.0}
