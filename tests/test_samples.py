"""Checks for evaluating saved samples."""

import numpy as np
import pandas as pd
import pytest

import synthscore as ss

SCHEMA = ss.TableSchema(numerical=["y"], categorical=["c"])


def _data(n=60):
    x = np.arange(n, dtype=float)
    return pd.DataFrame({"x": x, "y": x % 7 + 0.1, "c": np.where(x % 3 == 0, "a", "b")})


def _generate(train, inputs, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    rows = train.iloc[rng.integers(0, len(train), 4 * len(inputs))][["y", "c"]].copy()
    rows["y"] += shift + rng.normal(size=len(rows)) / 3
    return rows.set_axis(np.tile(inputs.index, 4))


def _positions(splits, repeat, fold, part):
    chosen = splits.query("repeat == @repeat and fold == @fold and part == @part")
    return chosen["row"].to_numpy()


def _saved(data, splits, shift=0.0, seeds=(0, 1)):
    """What a user's own generation step would write."""
    tables = []
    for repeat, fold in splits[["repeat", "fold"]].drop_duplicates().itertuples(index=False):
        train = data.iloc[_positions(splits, repeat, fold, "train")]
        inputs = data.iloc[_positions(splits, repeat, fold, "holdout")][["x"]]
        for seed in seeds:
            state = np.random.SeedSequence([0, 0, repeat, fold, seed]).generate_state(1)
            sample = _generate(train, inputs, int(state[0] % 2**31), shift)
            tables.append(sample.assign(repeat=repeat, fold=fold, seed=seed, row=sample.index))
    return pd.concat(tables, ignore_index=True)


def _round_trip(table, path):
    table.to_csv(path, index=False)
    # pandas 3.1 reads numbers back exactly by default and deprecates the option.
    old = tuple(int(part) for part in pd.__version__.split(".")[:2]) < (3, 1)
    return pd.read_csv(path, **({"float_precision": "round_trip"} if old else {}))


@pytest.mark.parametrize("per_input", [False, True])
def test_saved_files_score_exactly_like_the_tables_in_memory(tmp_path, per_input):
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=2, stratify=data["c"])
    samples = {name: _saved(data, splits, shift) for name, shift in (("a", 0.0), ("b", 1.0))}
    reloaded = {
        name: _round_trip(table, tmp_path / f"{name}.csv.gz") for name, table in samples.items()
    }
    in_memory = ss.evaluate_samples(data, samples, SCHEMA, splits=splits, per_input=per_input)
    from_files = ss.evaluate_samples(
        data, reloaded, SCHEMA, splits=_round_trip(splits, tmp_path / "splits.csv"), per_input=per_input,
    )
    for name in ("per_fold", "summary", "sizes", "strata"):
        pd.testing.assert_frame_equal(
            getattr(from_files, name), getattr(in_memory, name), check_dtype=False, check_exact=True)
    assert from_files.split_method == "stratified"


def test_rows_are_optional_unless_scores_are_per_input():
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    without = _saved(data, splits).drop(columns="row")
    report = ss.evaluate_samples(data, {"a": without}, SCHEMA, splits=splits)
    assert report.target_label == "Observed holdout"
    with pytest.raises(ValueError, match="missing columns \\['row'\\]"):
        ss.evaluate_samples(data, {"a": without}, SCHEMA, splits=splits, per_input=True)


def test_a_target_file_needs_no_seeds_or_simulator():
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    target = _saved(data, splits, seeds=[0]).drop(columns="seed")
    report = ss.evaluate_samples(
        data, {"a": _saved(data, splits)}, SCHEMA, splits=splits, target=target, per_input=True,
    )
    assert report.target_label == "True process sample"
    with pytest.raises(ValueError, match="target is missing columns \\['row'\\]"):
        ss.evaluate_samples(data, {"a": _saved(data, splits)}, SCHEMA, splits=splits,
                            target=target.drop(columns="row"), per_input=True)
    with pytest.raises(ValueError, match="target has no rows"):
        ss.evaluate_samples(data, {"a": _saved(data, splits)}, SCHEMA, splits=splits,
                            target=target.query("fold != 2"))


def test_pooled_scores_need_no_row_in_the_target():
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    samples = {"a": _saved(data, splits)}
    target = _saved(data, splits, seeds=[0]).drop(columns="seed")

    def score(table):
        return ss.evaluate_samples(data, samples, SCHEMA, splits=splits, target=table)

    pd.testing.assert_frame_equal(
        score(target.drop(columns="row")).per_fold, score(target).per_fold, check_exact=True)
    # Whole generated rows belong to no input, so any number of them will do.
    whole = target.drop(columns="row").groupby(["repeat", "fold"]).head(7)
    assert score(whole).target_label == "True process sample"
    # A row column is still checked when the caller supplies one.
    with pytest.raises(ValueError, match="target needs the same number of rows"):
        score(target.drop(index=target.index[0]))
    with pytest.raises(ValueError, match="target has rows that were not held out"):
        score(target.assign(row=target["row"] + 1000))


def _first_row_of_fold_zero(table):
    return table.index[(table["fold"] == 0) & (table["seed"] == 0)][0]


def _not_held_out(table, splits):
    broken = table.copy()
    broken.loc[_first_row_of_fold_zero(table), "row"] = _positions(splits, 0, 0, "train")[0]
    return broken


@pytest.mark.parametrize(("damage", "message"), [
    (lambda t, s: t.query("fold != 1"), "has no rows for"),
    (lambda t, s: t.assign(fold=t["fold"].where(t["fold"] != 2, 7)), "has no rows for|unknown"),
    (lambda t, s: pd.concat([t, t.query("fold == 0").assign(repeat=9)]), "unknown"),
    (lambda t, s: t.query("not (fold == 1 and seed == 1)"), "same seeds"),
    (_not_held_out, "not held out"),
    (lambda t, s: t.assign(row=t["row"] + 1000), "not held out"),
    (lambda t, s: t.drop(index=_first_row_of_fold_zero(t)), "same number of rows"),
    (lambda t, s: t.assign(seed=t["seed"] + 0.5), "integers"),
    (lambda t, s: t.drop(columns="y"), "missing columns"),
])
def test_damaged_sample_files_are_rejected(damage, message):
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    good = _saved(data, splits)
    with pytest.raises(ValueError, match=message):
        ss.evaluate_samples(data, {"good": good, "bad": damage(good, splits)}, SCHEMA, splits=splits)


def test_generators_need_matching_seeds_and_output_sizes():
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    good = _saved(data, splits)
    with pytest.raises(ValueError, match="same seeds"):
        ss.evaluate_samples(data, {"a": good, "b": _saved(data, splits, seeds=(0, 2))}, SCHEMA, splits=splits)
    # Half the draws for every input is even within the file but unlike the other one.
    half = good.groupby(["repeat", "fold", "seed", "row"]).head(2)
    with pytest.raises(ValueError, match="equal row counts"):
        ss.evaluate_samples(data, {"a": good, "b": half}, SCHEMA, splits=splits)


@pytest.mark.parametrize(("damage", "message"), [
    (lambda s: s.drop(columns="method"), "missing columns"),
    (lambda s: s.assign(part="test"), "'train' or 'holdout'"),
    (lambda s: s.assign(method="bootstrap"), "one method"),
    (lambda s: pd.concat([s, s.head(1)]), "repeated"),
    (lambda s: pd.concat([s, s.query("part == 'holdout'").head(1).assign(part="train")]), "overlap"),
    (lambda s: s.query("not (fold == 0 and part == 'holdout')"), "needs training and holdout"),
])
def test_damaged_split_files_are_rejected(damage, message):
    data = _data()
    splits = ss.make_splits(len(data), folds=3, repeats=1)
    with pytest.raises(ValueError, match=message):
        ss.evaluate_samples(data, {"a": _saved(data, splits)}, SCHEMA, splits=damage(splits))
