"""Finite-threshold joint-tail co-exceedance (opt-in)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthscore as ss


def _gaussian_pair(n: int, rho: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1.0 - rho**2) * rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y})


def _student_t_pair(n: int, rho: float, df: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.normal(size=n)
    w = rng.chisquare(df, size=n) / df
    return pd.DataFrame({"x": z1 / np.sqrt(w), "y": z2 / np.sqrt(w)})


def test_t_copula_gap_exceeds_gaussian_null():
    schema = ss.TableSchema(numerical=["x", "y"])
    real = _student_t_pair(8000, rho=0.7, df=3.0, seed=1)
    synth = _gaussian_pair(8000, rho=0.7, seed=2)
    null_synth = _student_t_pair(8000, rho=0.7, df=3.0, seed=3)
    gap = ss.joint_tails.evaluate(
        real, synth, schema, reference=real,
        quantiles=(0.9, 0.95), sides=("upper",), modes=("reference", "rank"),
        min_cond=20,
    )
    null = ss.joint_tails.evaluate(
        real, null_synth, schema, reference=real,
        quantiles=(0.9, 0.95), sides=("upper",), modes=("reference", "rank"),
        min_cond=20,
    )
    ctx = gap.details["joint_tail_context"]
    assert ctx.loc[ctx["threshold_mode"] == "reference", "n_eligible"].item() > 0
    assert gap.scores["joint_tail.ref_max_abs_lambda_gap"] > null.scores["joint_tail.ref_max_abs_lambda_gap"]
    assert (
        gap.scores["joint_tail.rank_max_abs_lambda_gap"]
        > null.scores["joint_tail.rank_max_abs_lambda_gap"]
    )
    assert gap.scores["joint_tail.ref_max_abs_lambda_gap"] > 0.05
    # Spearman association alone need not isolate the same finite-q weakness.
    joint = ss.joint.evaluate(real, synth, schema)
    assert joint.scores["joint.num_num_spearman_mae"] < 0.05
    assert gap.scores["joint_tail.ref_max_abs_lambda_gap"] > 0.05


def test_identical_draws_near_zero():
    schema = ss.TableSchema(numerical=["x", "y"])
    real = _gaussian_pair(5000, rho=0.6, seed=11)
    synth = _gaussian_pair(5000, rho=0.6, seed=12)
    report = ss.joint_tails.evaluate(
        real, synth, schema, reference=real,
        quantiles=(0.9,), sides=("upper", "lower"), modes=("reference",),
        min_cond=15,
    )
    assert report.scores["joint_tail.ref_mean_abs_lambda_gap"] < 0.06
    assert "joint_tail.rank_max_abs_lambda_gap" not in report.scores


def test_insufficient_conditioning_and_atoms():
    schema = ss.TableSchema(numerical=["x", "y"])
    real = _gaussian_pair(80, rho=0.5, seed=21)
    synth = _gaussian_pair(80, rho=0.5, seed=22)
    report = ss.joint_tails.evaluate(
        real, synth, schema, reference=real,
        quantiles=(0.99,), sides=("upper",), modes=("reference",),
        min_cond=10, coverage=True,
    )
    pairs = report.details["joint_tail_pairs"]
    assert (pairs.status_real == "insufficient").any() or (pairs.status_synth == "insufficient").any()
    assert "marginal_y_p_real" in pairs.columns
    cov = report.details["joint_tail_coverage"]
    assert set(cov.status) & {"inapplicable_real", "insufficient_synthetic", "valid", "undefined"}
    ctx = report.details["joint_tail_context"]
    assert ctx.loc[ctx["threshold_mode"] == "reference", "n_eligible"].item() == int(
        np.isfinite(pairs.abs_gap.to_numpy(dtype=float)).sum()
    )

    atoms = ss.joint_tails.evaluate(
        pd.DataFrame({"x": [1.0] * 50, "y": [1.0] * 50}),
        pd.DataFrame({"x": [1.0] * 50, "y": [1.0] * 50}),
        schema, quantiles=(0.9,), sides=("upper",), modes=("reference",), min_cond=1,
    )
    assert (atoms.details["joint_tail_pairs"].status_real == "insufficient").all()


def test_empty_pairs_keep_schema():
    schema = ss.TableSchema(numerical=["x"], categorical=["c"])
    frame = pd.DataFrame({"x": [1.0, 2.0], "c": ["a", "b"]})
    report = ss.joint_tails.evaluate(frame, frame, schema, coverage=True)
    pairs = report.details["joint_tail_pairs"]
    assert pairs.empty
    assert "abs_gap" in pairs.columns
    assert "marginal_y_p_real" in pairs.columns
    assert report.details["joint_tail_coverage"].empty
    assert "status" in report.details["joint_tail_coverage"].columns
    assert np.isnan(report.scores["joint_tail.ref_max_abs_lambda_gap"])


def test_reference_thresholds_differ_from_eval_real():
    schema = ss.TableSchema(numerical=["x", "y"])
    rng = np.random.default_rng(41)
    reference = pd.DataFrame({"x": rng.normal(size=2000), "y": rng.normal(size=2000)})
    # Shifted evaluation real: same dependence shape, different location.
    real = reference + 3.0
    synth = real.copy()
    with_ref = ss.joint_tails.evaluate(
        real, synth, schema, reference=reference,
        quantiles=(0.9,), sides=("upper",), modes=("reference",), min_cond=20,
    )
    leak = ss.joint_tails.evaluate(
        real, synth, schema, reference=real,
        quantiles=(0.9,), sides=("upper",), modes=("reference",), min_cond=20,
    )
    # Shared independent thresholds are not the evaluation-real quantiles.
    wr = with_ref.details["joint_tail_pairs"].iloc[0]
    lr = leak.details["joint_tail_pairs"].iloc[0]
    assert wr.threshold_x_real != pytest.approx(lr.threshold_x_real)
    assert wr.threshold_x_real == wr.threshold_x_synth


def test_deterministic_lambda_fixture():
    schema = ss.TableSchema(numerical=["x", "y"])
    # Ten points 0..9; q=0.8 → threshold 7.2. Strict > keeps {8,9}; both y exceed → λ=1.
    # Synth zeros those y values → λ=0.
    real = pd.DataFrame({"x": np.arange(10.0), "y": np.arange(10.0)})
    synth = pd.DataFrame({"x": np.arange(10.0), "y": np.array([0.0] * 8 + [0.0, 0.0])})
    report = ss.joint_tails.evaluate(
        real, synth, schema, reference=real,
        quantiles=(0.8,), sides=("upper",), modes=("reference",),
        min_cond=2,
    )
    row = report.details["joint_tail_pairs"].query(
        "direction == 'y_given_x' and threshold_mode == 'reference'"
    ).iloc[0]
    assert row.lambda_real == pytest.approx(1.0)
    assert row.lambda_synth == pytest.approx(0.0)
    assert row.abs_gap == pytest.approx(1.0)
    assert report.scores["joint_tail.ref_max_abs_lambda_gap"] == pytest.approx(1.0)


def test_diagnose_opt_in_modes_and_coverage_fold():
    schema = ss.TableSchema(numerical=["x", "y"], categorical=["c"])
    rng = np.random.default_rng(31)
    real = _gaussian_pair(400, rho=0.5, seed=31).assign(c=rng.choice(["a", "b"], 400))
    synth = _gaussian_pair(400, rho=0.5, seed=32).assign(c=rng.choice(["a", "b"], 400))
    off = ss.diagnose(real, synth, schema, full=True, n_resamples=20)
    assert "joint_tail.ref_max_abs_lambda_gap" not in off.scores
    on = ss.diagnose(
        real, synth, schema, full=True, n_resamples=20,
        joint_tails=True, coverage=True, joint_tail_quantiles=(0.9,),
        joint_tail_sides=("upper",), joint_tail_modes=("reference",),
        joint_tail_min_cond=5,
    )
    assert "joint_tail.ref_max_abs_lambda_gap" in on.scores
    assert "joint_tail.rank_max_abs_lambda_gap" not in on.scores
    assert set(on.details["joint_tail_pairs"]["threshold_mode"]) == {"reference"}
    assert "joint_tail_context" in on.details
    assert (on.details["metric_coverage"].metric == "joint_tail.abs_gap").any()
    with pytest.raises(ValueError, match="unique"):
        ss.joint_tails.evaluate(
            real, synth, schema, quantiles=(0.9, 0.9), modes=("reference",),
        )


def test_paired_inference_reuses_reference_rates_and_matches_row_labels():
    rng = np.random.default_rng(22)
    reference = pd.DataFrame(rng.normal(size=(800, 3)), columns=list("abc"))
    real = pd.DataFrame(rng.normal(size=(600, 3)), columns=reference.columns)
    schema = ss.TableSchema(numerical=list(real.columns))
    draw = real.assign(b=real.b + 2)
    result = ss.joint_tails.paired_inference(
        real, [draw.iloc[::-1]], schema, reference=reference, quantiles=(0.8,),
        n_resamples=499,
    )
    expected = ss.joint_tails.evaluate(
        real, draw, schema, reference=reference, quantiles=(0.8,), modes=("reference",),
    ).details["joint_tail_pairs"]
    np.testing.assert_allclose(result.signed_gap, expected.signed_gap)
    changed = result.query("conditioning == 'a' and target == 'b' and side == 'upper'").iloc[0]
    assert changed.ci_lower > 0
    assert changed.p_value_adjusted < 0.05
    unchanged = result.query("conditioning == 'a' and target == 'c'")
    assert unchanged.status.eq("zero_variance").all()
    assert unchanged.p_value_adjusted.isna().all()


def test_paired_inference_requires_fixed_reference():
    real = _gaussian_pair(100, rho=0.5, seed=125)
    schema = ss.TableSchema(numerical=["x", "y"])
    with pytest.raises(ValueError, match="independent reference"):
        ss.joint_tails.paired_inference(real, [real], schema, reference=None)


@pytest.mark.parametrize("confidence", [0.95, 0.99])
def test_paired_inference_inverts_finite_resample_test(confidence):
    reference = _gaussian_pair(500, rho=0.2, seed=93)
    real = _gaussian_pair(600, rho=0.2, seed=94)
    draw = real.assign(y=real.y + 3)
    result = ss.joint_tails.paired_inference(
        real, [draw], ss.TableSchema(numerical=["x", "y"]), reference=reference,
        quantiles=(0.8,), n_resamples=20, confidence=confidence,
    )
    valid = result.query("status == 'valid'")
    excluded = (valid.ci_lower > 0) | (valid.ci_upper < 0)
    assert excluded.equals(valid.p_value_adjusted <= 1 - confidence)
    assert excluded.any() == (confidence == 0.95)
