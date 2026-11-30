"""Rare-slice and higher-order interaction probes (Rev 7 blind spots)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import synthscore as ss


def _rare_frame(n, severity, seed):
    rng = np.random.default_rng(seed)
    u, v = rng.random((2, n))
    c = np.where(u < 0.02, "rare", np.where(u < 0.51, "a", "b"))
    change = v < severity
    c = np.where((c == "rare") & change, "a", c)
    b = np.where(rng.random(n) < 0.5, "0", "1")
    return pd.DataFrame({"c": c, "b": b})


def _xor_frame(n, severity, seed):
    rng = np.random.default_rng(seed)
    a = np.where(rng.random(n) < 0.5, "0", "1")
    b = np.where(rng.random(n) < 0.5, "0", "1")
    flip = rng.random(n) < severity
    c = np.where((a != b) ^ flip, "1", "0")
    return pd.DataFrame({"a": a, "b": b, "c": c})


def test_rare_slice_localizes_missed_level():
    schema = ss.TableSchema(categorical=["c", "b"])
    real = _rare_frame(2000, 0.0, 1)
    synth = _rare_frame(2000, 1.0, 2)
    report = ss.rare_slices.evaluate(real, synth, schema, reference=real, max_mass=0.05)
    levels = report.details["rare_levels"]
    rare = levels.loc[levels.level == "rare"].iloc[0]
    assert not bool(rare.present_synth)
    assert rare.status == "valid"
    assert rare.signed_gap == pytest.approx(-rare.p_real)
    assert report.scores["rare.missed_rate"] == 1.0
    assert report.scores["rare.level_coverage"] == 0.0
    assert report.scores["rare.max_abs_gap"] == pytest.approx(rare.p_real)
    # Average categorical TVD can stay modest; the rare table isolates the cell.
    marginal = ss.marginal.evaluate(real, synth, schema)
    assert report.scores["rare.max_abs_gap"] > marginal.scores["marginal.cat_tvd"]


def test_rare_null_preserves_levels():
    schema = ss.TableSchema(categorical=["c", "b"])
    real = _rare_frame(3000, 0.0, 11)
    synth = _rare_frame(3000, 0.0, 12)
    report = ss.rare_slices.evaluate(real, synth, schema, reference=real, max_mass=0.05)
    assert report.scores["rare.missed_rate"] == 0.0
    assert report.scores["rare.level_coverage"] == 1.0
    assert report.scores["rare.max_abs_gap"] < 0.02


def test_xor_triple_detects_pair_blind_spot():
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = _xor_frame(2000, 0.0, 21)
    synth = _xor_frame(2000, 1.0, 22)
    order = ss.higher_order.evaluate(real, synth, schema)
    joint = ss.joint.evaluate(real, synth, schema)
    assert order.scores["higher_order.max_triple_tvd"] > 0.4
    assert order.scores["higher_order.max_conditional_tvd"] > 0.4
    assert order.scores["higher_order.max_pair_contrast"] > 0.3
    # Pairwise screens remain near null under a pure parity flip.
    assert joint.scores["joint.pair_tvd"] < 0.08
    assert joint.scores["joint.cat_cat_cramers_v_mae"] < 0.08


def test_xor_null_near_zero():
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = _xor_frame(2000, 0.0, 31)
    synth = _xor_frame(2000, 0.0, 32)
    order = ss.higher_order.evaluate(real, synth, schema)
    assert order.scores["higher_order.max_triple_tvd"] < 0.08
    assert order.scores["higher_order.max_conditional_tvd"] < 0.08


def test_diagnose_opt_in_preserves_legacy_scores():
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = _xor_frame(400, 0.0, 41)
    synth = _xor_frame(400, 1.0, 42)
    base = ss.diagnose(real, synth, schema, reference=real, full=True)
    both = ss.diagnose(
        real, synth, schema, reference=real, full=True,
        rare_slices=True, higher_order=True,
    )
    for key, value in base.scores.items():
        assert both.scores[key] == value or (
            np.isnan(value) and np.isnan(both.scores[key])
        )
    assert "higher_order.max_triple_tvd" in both.scores
    assert "rare_levels" in both.details or both.details.get("rare_levels") is not None
    # No rare levels under fair bits with max_mass=0.05; scores may be NaN.
    assert "higher_order_triples" in both.details


def test_higher_order_rejects_bad_triples():
    schema = ss.TableSchema(categorical=["a", "b"])
    frame = pd.DataFrame({"a": ["0", "1"], "b": ["0", "1"]})
    with pytest.raises(ValueError, match="unknown categorical"):
        ss.higher_order.evaluate(frame, frame, schema, columns=["a", "b", "c"])


def test_rare_both_absent_is_unobserved_not_missed():
    """Reference-rare level missing from both eval tables is unobserved, not real_only."""
    schema = ss.TableSchema(categorical=["c"])
    reference = pd.DataFrame({"c": ["rare"] + ["a"] * 99})
    real = pd.DataFrame({"c": ["a"] * 100})
    synth = pd.DataFrame({"c": ["a"] * 100})
    report = ss.rare_slices.evaluate(
        real, synth, schema, reference=reference, max_mass=0.05, companions=False,
    )
    levels = report.details["rare_levels"]
    rare = levels.loc[levels.level == "rare"].iloc[0]
    assert rare.observation == "unobserved"
    assert bool(rare.low_power)
    assert rare.expected_synth_count == pytest.approx(1.0)
    assert np.isnan(report.scores["rare.missed_rate"])
    assert "rare.unobserved_rate" not in report.scores
    assert report.details["rare_context"].iloc[0].unobserved_rate == 1.0
    assert report.scores["rare.mean_abs_gap"] == 0.0
    assert np.isnan(report.scores["rare.level_coverage"])


def test_rare_real_only_flags_missed_rate():
    schema = ss.TableSchema(categorical=["c"])
    reference = pd.DataFrame({"c": ["rare"] + ["a"] * 99})
    real = pd.DataFrame({"c": ["rare"] + ["a"] * 99})
    synth = pd.DataFrame({"c": ["a"] * 100})
    report = ss.rare_slices.evaluate(
        real, synth, schema, reference=reference, max_mass=0.05, companions=False,
    )
    rare = report.details["rare_levels"].iloc[0]
    assert rare.observation == "real_only"
    assert report.scores["rare.missed_rate"] == 1.0
    assert report.details["rare_context"].iloc[0].unobserved_rate == 0.0
    assert report.details["rare_context"].iloc[0].n_real_only == 1
    assert report.scores["rare.level_coverage"] == 0.0


def test_higher_order_exposes_cells_and_skipped_stratum_mass():
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    # One rare conditioning stratum (a=1,b=1) holds the corruption; others are fine.
    rows = []
    for a, b, c, n in [
        ("0", "0", "0", 40), ("0", "1", "0", 40), ("1", "0", "0", 40),
        ("1", "1", "1", 4),  # rare stratum below default min_stratum=5
    ]:
        rows.extend([{"a": a, "b": b, "c": c}] * n)
    real = pd.DataFrame(rows)
    synth_rows = []
    for a, b, c, n in [
        ("0", "0", "0", 40), ("0", "1", "0", 40), ("1", "0", "0", 40),
        ("1", "1", "0", 4),  # flipped target inside rare stratum
    ]:
        synth_rows.extend([{"a": a, "b": b, "c": c}] * n)
    synth = pd.DataFrame(synth_rows)
    order = ss.higher_order.evaluate(real, synth, schema, min_stratum=5, coverage=True)
    cells = order.details["higher_order_cells"]
    assert not cells.empty
    assert (cells["signed_gap"].abs() > 0).any()
    strata = order.details["higher_order_strata"]
    skipped = strata.loc[strata.status == "skipped_support"]
    assert not skipped.empty
    cond = order.details["higher_order_conditionals"]
    # The z=c | a,b conditioning should report positive skipped mass for the rare cell.
    target_c = cond.loc[(cond.x == "a") & (cond.y == "b") & (cond.z == "c")].iloc[0]
    assert target_c.skipped_mass == pytest.approx(4 / 124)
    assert target_c.comparable_tvd == pytest.approx(0.0)
    assert target_c.penalized_conditional_tvd == pytest.approx(0.0)
    assert "higher_order_coverage" in order.details
    assert "higher_order_target_gaps" in order.details


def test_missing_synth_stratum_separates_comparable_and_penalized():
    """Missing half the conditioning mass: penalized 0.5, comparable 0, coverage honest."""
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    rows = []
    for a, b, c, n in [("0", "0", "0", 50), ("1", "1", "1", 50)]:
        rows.extend([{"a": a, "b": b, "c": c}] * n)
    real = pd.DataFrame(rows)
    synth = pd.DataFrame([{"a": "0", "b": "0", "c": "0"}] * 100)
    order = ss.higher_order.evaluate(real, synth, schema, min_stratum=5, coverage=True)
    target_c = order.details["higher_order_conditionals"].loc[
        (order.details["higher_order_conditionals"].x == "a")
        & (order.details["higher_order_conditionals"].y == "b")
        & (order.details["higher_order_conditionals"].z == "c")
    ].iloc[0]
    assert target_c.comparable_mass == pytest.approx(0.5)
    assert target_c.missing_synth_mass == pytest.approx(0.5)
    assert target_c.comparable_tvd == pytest.approx(0.0)
    assert target_c.penalized_conditional_tvd == pytest.approx(0.5)
    assert target_c.n_strata_comparable == 1
    assert target_c.n_strata_missing_synth == 1
    cov = order.details["higher_order_coverage"]
    cond_cov = cov.loc[cov.metric == "higher_order.conditional_tvd"]
    row = cond_cov.loc[
        (cond_cov.a == "a") & (cond_cov.b == "b") & (cond_cov.c == "c")
    ].iloc[0]
    assert row.n_valid_real == 2
    assert row.n_valid_synth == 1
    assert row.status == "valid"
    assert row.value == pytest.approx(0.0)  # measured comparable TVD only
    # Undefined synth conditionals are NaN; penalty is a separate stratum field.
    gaps = order.details["higher_order_target_gaps"]
    missing = gaps.loc[
        (gaps.x == "a") & (gaps.y == "b") & (gaps.z == "c")
        & (gaps.x_value == "1") & (gaps.y_value == "1")
    ]
    assert missing.p_synth.isna().all()
    assert missing.signed_gap.isna().all()
    assert missing.p_real.notna().all()
    strata = order.details["higher_order_strata"]
    miss_stratum = strata.loc[
        (strata.x == "a") & (strata.y == "b") & (strata.z == "c")
        & (strata.x_value == "1") & (strata.y_value == "1")
    ].iloc[0]
    assert miss_stratum.status == "insufficient_synthetic"
    assert miss_stratum.missing_synth_penalty == 1.0
    assert np.isnan(miss_stratum.conditional_tvd)
    scov = order.details["higher_order_stratum_coverage"]
    assert "higher_order_stratum_coverage" in order.details
    assert scov.loc[scov.status == "insufficient_synthetic", "value"].isna().all()


def test_matched_stratum_coverage_uses_common_real_mass():
    """Matched conditional TVD aligns strata; unequal supports do not silently average."""
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = pd.DataFrame(
        [{"a": "0", "b": "0", "c": "0"}] * 60
        + [{"a": "1", "b": "1", "c": "1"}] * 40
    )
    base = real.copy()
    # Candidate corrupts only the minority stratum's target.
    cand = pd.DataFrame(
        [{"a": "0", "b": "0", "c": "0"}] * 60
        + [{"a": "1", "b": "1", "c": "0"}] * 40
    )
    # Other model misses the minority stratum entirely.
    missing = pd.DataFrame([{"a": "0", "b": "0", "c": "0"}] * 100)
    report = ss.compare_runs(
        real,
        {"base": {0: base}, "flip": {0: cand}, "missing": {0: missing}},
        schema,
        baseline="base",
        coverage=True,
        full=True,
        higher_order=True,
    )
    paired = report.coverage_paired.set_index(["generator", "metric"])
    flip = paired.loc[("flip", "higher_order.conditional_tvd")]
    miss = paired.loc[("missing", "higher_order.conditional_tvd")]
    # Flip corrupts c on the 40% stratum: c|a,b stays measured on both strata, but
    # other conditionings lose the minority real stratum → matched mass < 1.
    assert flip.n_matched == 4 and flip.n_applicable == 6
    assert flip.error_delta > 0
    assert flip.matched_mass_fraction == pytest.approx(2.2 / 3.0)
    assert flip.candidate_valid_mass_fraction == pytest.approx(2.2 / 3.0)
    assert flip.baseline_valid_mass_fraction == pytest.approx(1.0)
    # Missing synth on minority strata: 3/6 matched counts, but only 60% mass.
    assert miss.n_applicable == 6 and miss.n_matched == 3
    assert miss.n_baseline_valid == 6
    assert miss.matched_mass_fraction == pytest.approx(0.6)
    assert miss.candidate_valid_mass_fraction == pytest.approx(0.6)
    assert miss.baseline_valid_mass_fraction == pytest.approx(1.0)
    # Measured TVD understates omission (error_delta can be 0); penalized does not.
    assert miss.error_delta == pytest.approx(0.0)
    miss_pen = paired.loc[("missing", "higher_order.penalized_conditional_tvd")]
    assert miss_pen.n_matched == miss_pen.n_applicable == 6
    assert miss_pen.matched_mass_fraction == pytest.approx(1.0)
    assert miss_pen.error_delta == pytest.approx(0.4)  # mass 0.4 × penalty 1 on three dirs / 3
    flip_pen = paired.loc[("flip", "higher_order.penalized_conditional_tvd")]
    assert flip_pen.error_delta > flip.error_delta
    # Non-HO paired rows leave mass fractions undefined.
    other = paired.loc[("flip", "higher_order.triple_tvd")]
    assert np.isnan(other.matched_mass_fraction)


def test_coverage_without_localize_skips_target_gaps():
    """Coverage-aware screening builds stratum coverage without localization tables."""
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = _xor_frame(400, 0.0, 51)
    synth = _xor_frame(400, 1.0, 52)
    lean = ss.higher_order.evaluate(
        real, synth, schema, localize=False, coverage=True,
    )
    full = ss.higher_order.evaluate(
        real, synth, schema, localize=True, coverage=True,
    )
    assert "higher_order_stratum_coverage" in lean.details
    assert "higher_order_strata" not in lean.details
    assert "higher_order_target_gaps" not in lean.details
    assert "higher_order_cells" not in lean.details
    assert "higher_order_strata" in full.details
    assert "higher_order_target_gaps" in full.details
    assert lean.details["higher_order_stratum_coverage"]["value"].notna().any()
    assert lean.scores["higher_order.max_conditional_tvd"] == pytest.approx(
        full.scores["higher_order.max_conditional_tvd"]
    )


def test_pair_contrast_positive_under_marginal_only_shift():
    """Independent marginal shifts inflate pair_contrast without dependence change."""
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    n = 5000

    def _independent(p, seed):
        r = np.random.default_rng(seed)
        return pd.DataFrame({
            col: np.where(r.random(n) < p, "1", "0") for col in ("a", "b", "c")
        })

    real = _independent(0.5, 1)
    synth = _independent(0.7, 2)
    order = ss.higher_order.evaluate(real, synth, schema)
    # Positive contrast is expected and must not be read as interaction failure.
    assert order.scores["higher_order.max_pair_contrast"] > 0.02


def test_higher_order_localize_false_skips_detail_tables():
    schema = ss.TableSchema(categorical=["a", "b", "c"])
    real = _xor_frame(400, 0.0, 51)
    synth = _xor_frame(400, 1.0, 52)
    lean = ss.higher_order.evaluate(real, synth, schema, localize=False)
    full = ss.higher_order.evaluate(real, synth, schema, localize=True)
    assert "higher_order_cells" not in lean.details
    assert "higher_order_strata" not in lean.details
    assert "higher_order_target_gaps" not in lean.details
    assert "higher_order_cells" in full.details
    assert lean.scores["higher_order.max_triple_tvd"] == pytest.approx(
        full.scores["higher_order.max_triple_tvd"]
    )


def test_rare_calibration_flags_complete_real_only_above_null():
    schema = ss.TableSchema(categorical=["c", "b"])
    reference = pd.DataFrame({
        "c": ["rare"] * 20 + ["a"] * 480 + ["b"] * 500,
        "b": ["0", "1"] * 500,
    })
    real = reference.sample(n=200, random_state=1).reset_index(drop=True)
    synth = pd.DataFrame({"c": ["a"] * 100 + ["b"] * 100, "b": ["0", "1"] * 100})
    report = ss.rare_slices.evaluate(
        real, synth, schema, reference=reference, max_mass=0.05,
        companions=False, n_resamples=40, random_state=0,
    )
    cal = report.details["rare_calibration"].set_index("metric")
    assert report.scores["rare.missed_rate"] == 1.0
    assert bool(cal.loc["rare.missed_rate", "elevated"])
