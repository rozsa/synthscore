"""Checks for the training transforms and their inverses."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from synthscore import TableSchema
from synthscore.preprocessing import (
    AtomIndicator,
    AtomIndicatorStep,
    CategoricalEncodingStep,
    ClipBoundsStep,
    Indicator,
    IndicatorStep,
    NumericStep,
    clip_bounds,
    fit_numeric,
    fit_pipeline,
    fit_table_pipeline,
)


def test_standard_scaling_uses_only_observed_training_rows():
    train = np.array([[1, 4, np.nan], [3, 4, np.nan], [np.nan, 4, np.nan]])
    transform = fit_numeric(train)
    np.testing.assert_allclose(
        transform.training_values,
        [[-1, 0, np.nan], [1, 0, np.nan], [np.nan, 0, np.nan]],
    )
    new = [[5, 7, 11], [np.nan, 4, 3]]
    np.testing.assert_allclose(transform.transform(new), [[3, 3, 11], [np.nan, 0, 3]])
    np.testing.assert_allclose(transform.inverse_transform(transform.transform(new)), new)


def test_robust_scaling_uses_iqr_and_can_handle_a_zero_iqr():
    train = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [100, 5]])
    transform = fit_numeric(train, "robust")
    normal_iqr = 2 * ndtri(0.75)
    expected = np.column_stack(((train[:, 0] - 2) * normal_iqr / 2, train[:, 1] / train[:, 1].std()))
    np.testing.assert_allclose(transform.training_values, expected)
    np.testing.assert_allclose(transform.inverse_transform(transform.training_values), train, atol=1e-12)


@pytest.mark.parametrize("output", ["uniform", "normal"])
def test_quantile_midrank_ties_and_inverse(output):
    train = np.array([[-4], [0], [0], [1], [8], [np.nan]])
    transform = fit_numeric(train, "quantile", output_distribution=output)
    expected = np.array([0.1, 0.4, 0.4, 0.7, 0.9, np.nan])
    if output == "normal":
        expected = ndtri(expected)
    np.testing.assert_allclose(transform.training_values[:, 0], expected)
    np.testing.assert_array_equal(transform.inverse_transform(transform.training_values), train)
    values = np.array([[-5], [0.4], [2], [12]])
    transformed = transform.transform(values)
    np.testing.assert_allclose(transform.inverse_transform(transformed), [[-4], [0.4], [2], [8]])
    assert np.all(np.diff(transformed[:, 0]) > 0)


def test_quantile_constant_maps_to_one_value():
    transform = fit_numeric([[2], [2], [np.nan]], "quantile")
    np.testing.assert_allclose(transform.transform([[1], [2], [3]]), [[0], [0], [0]])
    np.testing.assert_allclose(transform.inverse_transform([[-2], [0], [2]]), [[2], [2], [2]])


def test_rtdl_quantile_is_seeded_and_standardizes_without_splitting_ties():
    train = np.r_[np.zeros(160), np.linspace(0.1, 5, 239), 30][:, None]
    fitted = fit_numeric(train, "quantile_rtdl", random_state=3)
    repeated = fit_numeric(train, "quantile_rtdl", random_state=3)
    different_seed = fit_numeric(train, "quantile_rtdl", random_state=4)
    np.testing.assert_array_equal(fitted.training_values, repeated.training_values)
    assert not np.allclose(fitted.training_values, different_seed.training_values)
    assert np.unique(fitted.training_values[:160]).size == 1
    assert fitted.training_values.mean() == pytest.approx(0, abs=1e-12)
    assert fitted.training_values.std() == pytest.approx(1)
    np.testing.assert_allclose(fitted.inverse_transform(fitted.training_values), train, atol=1e-12)


def test_rtdl_quantile_preserves_endpoints_constants_and_nulls():
    fitted = fit_numeric([[1, 7], [3, 7], [np.nan, 7]], "quantile_rtdl", noise=0)
    values = [[0, 9], [2, 7], [4, 6], [np.nan, np.nan]]
    np.testing.assert_allclose(
        fitted.inverse_transform(fitted.transform(values)), [[1, 7], [2, 7], [3, 7], [np.nan, np.nan]],
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_power_transform_round_trips_both_branches_and_extrapolates(sign):
    train = sign * np.r_[[-2, -1, 0], np.geomspace(1, 100, 80)][:, None]
    transform = fit_numeric(train, "power")
    assert transform.training_values.mean() == pytest.approx(0, abs=1e-12)
    assert transform.training_values.std() == pytest.approx(1)
    values = sign * np.array([[-200], [-2], [0], [2], [200], [np.nan]])
    np.testing.assert_allclose(transform.inverse_transform(transform.transform(values)), values, atol=1e-12)


def test_identity_copies_and_validation_is_explicit():
    data = np.array([[0, 2.0]])
    transform = fit_numeric(data, "off")
    transform.training_values[0, 0] = 1
    assert data[0, 0] == 0
    assert transform.transform(np.empty((0, 2))).shape == (0, 2)
    with pytest.raises(ValueError, match="expected 2 numeric columns"):
        transform.inverse_transform([[1]])
    with pytest.raises(ValueError, match="infinite values"):
        fit_numeric([[np.inf]])
    with pytest.raises(ValueError, match="at least one training row"):
        fit_numeric(np.empty((0, 2)))


def test_nullable_frame_preserves_nulls_and_checks_column_order():
    data = pd.DataFrame({"count": pd.array([1, None, 3], dtype="Int64"), "amount": [1.0, 2.0, 3.0]})
    transform = fit_numeric(data, "standard")
    np.testing.assert_allclose(
        transform.inverse_transform(transform.transform(data)), [[1, 1], [np.nan, 2], [3, 3]],
    )
    with pytest.raises(ValueError, match="training columns in order"):
        transform.transform(data[["amount", "count"]])


def test_pipeline_fits_in_order_and_reverses_in_decode():
    train = pd.DataFrame({"amount": [-2, 0, 1, 4, 20, np.nan], "count": [1, 2, 3, 4, 5, 6]})
    first = fit_numeric(train, "power")
    second = fit_numeric(first.training_values, "robust")
    pipeline = fit_pipeline(train, ["power", "robust"])
    np.testing.assert_allclose(pipeline.training_values, second.training_values)
    probe = pd.DataFrame({"amount": [-3, 21, np.nan], "count": [0, 7, 4]})
    encoded = pipeline.transform(probe)
    np.testing.assert_allclose(encoded, second.transform(first.transform(probe)))
    np.testing.assert_allclose(pipeline.inverse_transform(encoded), probe.to_numpy(), atol=1e-12)
    with pytest.raises(ValueError, match="training columns in order"):
        pipeline.transform(probe[["count", "amount"]])


def test_pipeline_accepts_step_settings_and_retains_quantile_endpoints():
    steps = ["standard", NumericStep("quantile", output_distribution="uniform")]
    pipeline = fit_pipeline([[0], [2], [4]], steps)
    np.testing.assert_allclose(pipeline.training_values[:, 0], [1 / 6, 0.5, 5 / 6])
    np.testing.assert_allclose(pipeline.inverse_transform([[0], [1]]), [[0], [4]], atol=1e-12)
    with pytest.raises(ValueError, match="nonempty sequence"):
        fit_pipeline([[0], [1]], [])


def test_bounds_are_an_explicit_step_in_original_units():
    values = np.array([[-2.0, 4.0], [2.0, np.nan], [8.0, -1.0]])
    pipeline = fit_pipeline(values, ["power", "robust"])
    decoded = pipeline.inverse_transform(pipeline.training_values)
    bounded = clip_bounds(decoded, {0: (0, None), 1: (0, 3)})
    np.testing.assert_allclose(decoded, values)
    np.testing.assert_allclose(bounded, [[0, 3], [2, np.nan], [8, 0]])
    with pytest.raises(ValueError, match="lower bound"):
        clip_bounds(values, {0: (1, 0)})
    with pytest.raises(ValueError, match="column index"):
        clip_bounds(values, {2: (0, None)})


def test_table_pipeline_adds_binary_feature_and_consumes_it_after_numeric_decode():
    train = pd.DataFrame({"income": [0.0, 0.003, 0.0, 1.0, np.nan], "group": ["a", "b", "a", "b", "a"]})
    schema = TableSchema(numerical=["income"], categorical=["group"])
    step = IndicatorStep({"income": Indicator("is_zero", boundary="floor")})
    fitted = fit_table_pipeline(train, schema, [step, "power", "robust"])
    flags = fitted.training_values["is_zero"]
    assert flags.iloc[:4].tolist() == [1, 0, 1, 0]
    assert pd.isna(flags.iloc[4])
    assert flags.dtype == "Int8"
    pd.testing.assert_frame_equal(fitted.transform(train), fitted.training_values)

    sample = pd.DataFrame({"income": [0.003, 0.003, -0.1, np.nan], "group": ["a", "b", "a", "b"]},
                          index=[10, 20, 30, 40])
    generated = fitted.transform(sample).assign(is_zero=[1, 0, 0, np.nan])
    decoded = fitted.inverse_transform(generated)
    assert decoded.columns.tolist() == ["income", "group"]
    pd.testing.assert_series_equal(decoded["group"], sample["group"])
    np.testing.assert_allclose(decoded["income"], [0, 0.003, -0.1, np.nan], atol=1e-12)
    assert "is_zero" in generated
    assert "is_zero" not in train


def test_table_pipeline_interprets_atom_at_its_step_and_can_clip():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    schema = TableSchema(numerical=["x"])
    indicator = IndicatorStep({"x": Indicator("at_center", boundary="floor")}, clip=True)
    fitted = fit_table_pipeline(train, schema, ["standard", indicator])
    assert fitted.training_values["at_center"].tolist() == [0, 1, 0]
    generated = fitted.training_values.assign(at_center=[0, 1, 0])
    np.testing.assert_allclose(fitted.inverse_transform(generated)["x"], [1, 1, 2])
    with pytest.raises(ValueError, match="missing columns"):
        fitted.inverse_transform(generated.drop(columns="at_center"))


def test_table_pipeline_uses_one_flag_for_zero_and_cap():
    train = pd.DataFrame({"payout": [0.0, 100.0, 1000.0, 0.0, 1000.0, np.nan]})
    schema = TableSchema(numerical=["payout"])
    step = AtomIndicatorStep({"payout": AtomIndicator("payout_state", {"zero": 0, "cap": 1000})})
    fitted = fit_table_pipeline(train, schema, [step, "power", "robust"])
    states = fitted.training_values["payout_state"]
    assert states.iloc[:5].tolist() == ["zero", "ordinary", "cap", "zero", "cap"]
    assert pd.isna(states.iloc[5])
    pd.testing.assert_frame_equal(fitted.transform(train), fitted.training_values)

    proposed = pd.DataFrame({"payout": [0.05, 999.90, 999.90, 45.0]})
    generated = fitted.transform(proposed).assign(payout_state=["zero", "cap", "ordinary", None])
    decoded = fitted.inverse_transform(generated)
    assert decoded.columns.tolist() == ["payout"]
    assert decoded.loc[0, "payout"] == 0
    assert decoded.loc[1, "payout"] == 1000
    assert decoded.loc[2, "payout"] == pytest.approx(999.90)
    assert decoded.loc[3, "payout"] == pytest.approx(45.0)
    with pytest.raises(ValueError, match="unknown atom state"):
        fitted.inverse_transform(generated.assign(payout_state="other"))
    with pytest.raises(ValueError, match="missing indicator columns"):
        fitted.inverse_transform(generated.drop(columns="payout_state"))


def test_atom_indicators_require_unambiguous_labels_and_values():
    with pytest.raises(ValueError, match="other than 'ordinary'"):
        AtomIndicator("state", {"ordinary": 0})
    with pytest.raises(ValueError, match="must be distinct"):
        AtomIndicator("state", {"zero": 0, "also_zero": 0})


def test_atom_indicator_discovers_multiple_atoms_from_training_only():
    train = pd.DataFrame({
        "x": [0, 0, 3, 5, 9, 9, np.nan, np.nan],
        "constant": [2] * 8,
        "unique": range(8),
        "empty": [np.nan] * 8,
    })
    schema = TableSchema(numerical=list(train))
    fitted = fit_table_pipeline(train, schema, [AtomIndicatorStep(min_mass=0.3)])
    flags = fitted.training_values["x_state"]
    assert list(flags.cat.categories) == ["ordinary", "0.0", "9.0"]
    assert flags.iloc[:6].tolist() == ["0.0", "0.0", "ordinary", "ordinary", "9.0", "9.0"]
    assert flags.iloc[6:].isna().all()
    assert list(fitted.training_values) == [*train, "x_state"]

    holdout = train.assign(x=3)
    encoded = fitted.transform(holdout)
    assert encoded["x_state"].eq("ordinary").all()
    encoded.loc[0, "x_state"] = "9.0"
    decoded = fitted.inverse_transform(encoded)
    assert list(decoded) == list(train)
    assert decoded["x"].tolist() == [9, 3, 3, 3, 3, 3, 3, 3]


def test_vocabulary_step_composes_with_numeric_transforms():
    train = pd.DataFrame({
        "size": [10, 2, 5, 2],
        "color": pd.Series(["blue", "red", None, "red"], dtype="string"),
        "amount": [10., 20., 30., 40.],
    })
    schema = TableSchema(numerical=["size", "amount"], categorical=["color"])
    fitted = fit_table_pipeline(train, schema, [CategoricalEncodingStep(["size", "color"]), "standard"])
    encoded = fitted.training_values
    assert list(encoded["size"].cat.categories) == [0, 1, 2]
    assert encoded["size"].tolist() == [0, 1, 2, 1]
    assert encoded["color"].isna().tolist() == [False, False, True, False]
    assert encoded["amount"].mean() == pytest.approx(0)
    pd.testing.assert_frame_equal(fitted.inverse_transform(encoded), train)
    pd.testing.assert_frame_equal(fitted.transform(train.iloc[::-1]), encoded.iloc[::-1])

    with pytest.raises(ValueError, match="outside its fitted vocabulary"):
        fitted.transform(train.assign(size=11))
    with pytest.raises(ValueError, match="invalid vocabulary codes"):
        fitted.inverse_transform(encoded.assign(size=1.5))


def test_vocabulary_step_preserves_large_integers_and_decodes_missing_codes():
    train = pd.DataFrame({"level": [2**60, 2**60 + 1]})
    schema = TableSchema(numerical=["level"])
    fitted = fit_table_pipeline(train, schema, [CategoricalEncodingStep(["level"]), "standard"])
    codes = pd.DataFrame({"level": pd.array([1, None, 0], dtype="Int64")})
    result = fitted.inverse_transform(codes)
    expected = pd.Series([2**60 + 1, None, 2**60], dtype="Int64", name="level")
    pd.testing.assert_series_equal(result["level"], expected)


def test_onehot_encoding_selects_low_cardinality_numeric_columns_from_training():
    train = pd.DataFrame(
        {"size": [2, 5, np.nan], "weight": [1., 3., 7.], "color": ["red", None, "blue"]},
        index=[5, 5, 8],
    )
    schema = TableSchema(numerical=["size", "weight"], categorical=["color"])
    step = CategoricalEncodingStep(["color"], encoding="onehot", max_unique=2)
    pipeline = fit_table_pipeline(train, schema, [step, "standard"])
    encoded = pipeline.training_values
    assert encoded.columns.tolist() == [
        "size__0", "size__1", "size__missing", "weight", "color__0", "color__1", "color__missing",
    ]
    np.testing.assert_array_equal(encoded.iloc[:, :3], np.eye(3))
    assert encoded["weight"].mean() == pytest.approx(0)
    pd.testing.assert_frame_equal(pipeline.inverse_transform(encoded), train)
    pd.testing.assert_frame_equal(pipeline.transform(train.iloc[::-1]), encoded.iloc[::-1])
    with pytest.raises(ValueError, match="outside its fitted vocabulary"):
        pipeline.transform(train.assign(size=11))
    with pytest.raises(ValueError, match="exactly one active binary flag"):
        pipeline.inverse_transform(encoded.assign(size__0=1))
    with pytest.raises(ValueError, match="missing one-hot columns"):
        pipeline.inverse_transform(encoded.drop(columns="size__missing"))


def test_automatic_ordinal_encoding_skips_unobserved_and_categorical_columns():
    train = pd.DataFrame({"level": [1, 1], "empty": [np.nan, np.nan], "category": ["a", "a"]})
    schema = TableSchema(numerical=["level", "empty"], categorical=["category"])
    pipeline = fit_table_pipeline(train, schema, [CategoricalEncodingStep(max_unique=1)])
    assert pipeline.training_values["level"].cat.categories.tolist() == [0]
    assert pipeline.training_values["empty"].isna().all()
    assert pipeline.training_values["category"].tolist() == ["a", "a"]
    pd.testing.assert_frame_equal(pipeline.inverse_transform(pipeline.training_values), train)


def test_clip_step_uses_training_bounds_only_on_decode():
    train = pd.DataFrame({
        "payout": [0., 10., 5.], "fixed": [4., 4., np.nan],
        "empty": [np.nan] * 3, "group": ["a", "b", "a"],
    })
    schema = TableSchema(numerical=["payout", "fixed", "empty"], categorical=["group"])
    pipeline = fit_table_pipeline(train, schema, [ClipBoundsStep(), "standard"])
    holdout = train.assign(payout=[-1., 11., np.nan], fixed=[8., np.nan, 2.], empty=[9., 7., 3.])
    encoded = pipeline.transform(holdout)
    assert encoded["payout"].iloc[0] < pipeline.training_values["payout"].min()
    assert encoded["payout"].iloc[1] > pipeline.training_values["payout"].max()
    decoded = pipeline.inverse_transform(encoded)
    expected = holdout.assign(payout=[0., 10., np.nan], fixed=[4., np.nan, 4.])
    pd.testing.assert_frame_equal(decoded, expected)


def test_clip_step_preserves_integer_bounds_when_decoding_categorical_codes():
    train = pd.DataFrame({"count": [2**60, 2**60 + 1]})
    schema = TableSchema(numerical=["count"])
    pipeline = fit_table_pipeline(train, schema, [ClipBoundsStep(), CategoricalEncodingStep(["count"])])
    pd.testing.assert_frame_equal(pipeline.inverse_transform(pipeline.training_values), train)


@pytest.mark.parametrize("null", [None, np.nan])
def test_vocabulary_step_restores_the_kind_of_missing_value(null):
    train = pd.DataFrame({"color": pd.Series(["red", null, "blue"], dtype=object)})
    schema = TableSchema(categorical=["color"])
    fitted = fit_table_pipeline(train, schema, [CategoricalEncodingStep(["color"])])
    restored = fitted.inverse_transform(fitted.training_values)["color"]
    assert restored.dtype == object
    assert restored.iloc[1] is None if null is None else np.isnan(restored.iloc[1])
    assert restored.iloc[[0, 2]].tolist() == ["red", "blue"]


def test_vocabulary_step_tells_large_integers_apart_when_values_are_missing():
    train = pd.DataFrame({"level": [2**60, 2**60 + 1]})
    schema = TableSchema(numerical=["level"])
    fitted = fit_table_pipeline(train, schema, [CategoricalEncodingStep(["level"])])
    values = pd.DataFrame({"level": pd.array([2**60 + 1, None, 2**60], dtype="Int64")})
    encoded = fitted.transform(values)["level"]
    assert encoded.iloc[[0, 2]].tolist() == [1, 0]
    assert pd.isna(encoded.iloc[1])
    unseen = pd.DataFrame({"level": pd.array([2**60 + 2, None], dtype="Int64")})
    with pytest.raises(ValueError, match="outside its fitted vocabulary"):
        fitted.transform(unseen)
