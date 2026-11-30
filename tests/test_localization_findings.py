"""Shared Finding object + structural localization recovery (deterministic MVP)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthscore.reporting._findings import (
    KIND_CLUSTER_GEOMETRY,
    KIND_CONDITIONAL_VARIANCE,
    KIND_SPIKE,
    KIND_TAIL_ATTRIBUTION,
    Finding,
    SpikeFinding,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from localization.fixtures import (  # noqa: E402
    AFFINE,
    CB,
    CR,
    MB,
    MR,
    draw,
    fit,
    means,
    tail_stats,
)
from localization.characterize import characterize_pair, rank_findings  # noqa: E402
from localization.score import score_trial  # noqa: E402


def test_spike_finding_lifts_to_shared_finding():
    spike = SpikeFinding(
        generator="blurred",
        column="y",
        atom=0.0,
        mass_gap=-0.2,
        smear_gap=0.22,
        retention=0.45,
        band_width=10.0,
        severity=0.55,
    )
    finding = spike.as_finding()
    assert isinstance(finding, Finding)
    assert finding.kind == KIND_SPIKE
    assert finding.columns == ("y",)
    assert finding.evidence["mass_gap"] == pytest.approx(-0.2)
    assert "underrepresents" in finding.summary.lower()


def test_cluster_population_covariance_match():
    np.testing.assert_allclose(AFFINE.T @ CB @ AFFINE, CR, atol=1e-12)
    np.testing.assert_allclose((MB - MB) @ AFFINE + MR, MR)


def test_tail_decomposition_exact():
    rng = np.random.default_rng(22)
    fitted = fit("tails", draw("tails", "null", 12_000, rng))
    for variant in ("null", "early", "late"):
        frame = draw("tails", variant, 2000, rng)
        stats = tail_stats(frame, fitted)
        np.testing.assert_allclose(
            stats["central_contrib"] + stats["tail_contrib"],
            np.corrcoef(frame.x, frame.y)[0, 1],
            atol=1e-12,
        )


def test_category_population_variance_identity():
    groups = np.array([[a, b, c] for a in range(2) for b in range(2) for c in range(2)])
    weights = np.where(groups[:, 0] == groups[:, 1], 0.75, 0.25) / 4
    group_means = means(groups)
    overall = weights @ group_means
    between = weights @ ((group_means - overall) ** 2)
    for rate in (0.60, 0.65):
        mixed = (1 - rate) * group_means + rate * overall
        between_mixed = weights @ ((mixed - overall) ** 2)
        within = 0.16 + rate * between + rate * (1 - rate) * between
        np.testing.assert_allclose(within + between_mixed, 0.16 + between, atol=1e-12)


def test_positive_fixtures_recover_expected_kind():
    rng = np.random.default_rng(20261130)
    cases = {
        "tails": KIND_TAIL_ATTRIBUTION,
        "clusters": KIND_CLUSTER_GEOMETRY,
        "categories": KIND_CONDITIONAL_VARIANCE,
    }
    for case, expected in cases.items():
        fitted = fit(case, draw(case, "null", 12_000, rng))
        real = draw(case, "null", 2000, rng)
        for variant in ("early", "late"):
            synth = draw(case, variant, 2000, rng)
            scored = score_trial(case, real, synth, fitted, expected, generator=variant)
            assert scored["correct"], (case, variant, scored)


def test_null_and_key_negatives_do_not_force_positive_kind():
    rng = np.random.default_rng(20261131)
    specs = (
        ("tails", "null", None),
        ("clusters", "null", None),
        ("categories", "null", None),
        ("tails", "marginal_rescale", None),
        ("clusters", "weights_only", None),
        ("clusters", "side_mode", None),
        ("clusters", "sharp_reweight", None),
        ("categories", "freq_shift", None),
    )
    for case, variant, expected in specs:
        fitted = fit(case, draw(case, "null", 12_000, rng))
        real = draw(case, "null", 2000, rng)
        synth = draw(case, variant, 2000, rng)
        scored = score_trial(case, real, synth, fitted, expected, generator=variant)
        assert scored["correct"], (case, variant, scored)
        assert scored["predicted_kind"] == ""


def test_rank_findings_orders_by_severity():
    findings = [
        Finding(kind="a", generator="g", columns=("x",), severity=0.1),
        Finding(kind="b", generator="g", columns=("x",), severity=0.4),
    ]
    ranked = rank_findings(findings)
    assert [item.kind for item in ranked] == ["b", "a"]
