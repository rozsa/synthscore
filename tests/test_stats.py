"""Primitives checked against closed-form values and reference implementations."""

import numpy as np
import pytest
from scipy.stats import spearmanr
from scipy.stats.contingency import association

from synthscore._stats import (
    correlation_ratio,
    cramers_v,
    entropy,
    spearman,
    spearman_matrix,
    symmetric_ratio_gap,
    total_variation,
)

rng = np.random.default_rng(0)


class TestCramersV:
    @pytest.mark.parametrize("k", [2, 3, 7])
    @pytest.mark.parametrize("n", [30, 1000])
    def test_perfect_association_is_exactly_one(self, k, n):
        # For a = b with k equal-mass levels: phi^2 = k-1, and the corrected
        # numerator and denominator are both (k-1) - (k-1)^2/(n-1), so V = 1.
        a = np.arange(n) % k
        assert cramers_v(a, a) == pytest.approx(1.0, abs=1e-12)

    def test_exact_independence_is_zero(self):
        a = np.tile([0, 0, 1, 1], 25)
        b = np.tile([0, 1, 0, 1], 25)
        assert cramers_v(a, b) == 0.0

    def test_uncorrected_matches_scipy(self):
        a, b = rng.integers(0, 4, 500), rng.integers(0, 3, 500)
        b[:200] = a[:200] % 3
        assert cramers_v(a, b, bias_correction=False) == pytest.approx(
            association(np.array([[np.sum((a == i) & (b == j)) for j in range(3)] for i in range(4)]),
                        method="cramer"))

    def test_correction_reduces_small_sample_bias(self):
        # Under independence the plain estimator is biased upward; the
        # corrected one is much closer to the true value 0.
        plain, corr = [], []
        for seed in range(200):
            g = np.random.default_rng(seed)
            a, b = g.integers(0, 6, 60), g.integers(0, 6, 60)
            plain.append(cramers_v(a, b, bias_correction=False))
            corr.append(cramers_v(a, b))
        assert np.mean(corr) < 0.5 * np.mean(plain)

    @pytest.mark.parametrize(
        ("n", "bias_plain", "rmse_corrected"),
        [(100, 0.196, 0.074), (1000, 0.0623, 0.023)],
    )
    def test_reproduces_bergsma_table_1(self, n, bias_plain, rmse_corrected):
        # Bergsma (2013), Table 1: independent 5x5 table, uniform marginals,
        # true V = 0. At n=1000 the plain-estimator target is the large-sample
        # value E[sqrt(chi2_16 / (4n))] = 0.0623; the table prints 0.060.
        g = np.random.default_rng(0)
        plain, corrected = [], []
        for _ in range(4000):
            a, b = g.integers(0, 5, n), g.integers(0, 5, n)
            plain.append(cramers_v(a, b, bias_correction=False))
            corrected.append(cramers_v(a, b))
        assert np.mean(plain) == pytest.approx(bias_plain, abs=0.05 * bias_plain)
        assert np.sqrt(np.mean(np.square(corrected))) == pytest.approx(rmse_corrected, rel=0.08)

    def test_label_invariance(self):
        a, b = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
        b[:150] = a[:150]
        relabel = np.array(["z", "b", "q", "a"])
        assert cramers_v(relabel[a], b) == pytest.approx(cramers_v(a, b))

    def test_constant_variable_is_zero(self):
        assert cramers_v(np.zeros(50), rng.integers(0, 3, 50)) == 0.0


class TestCorrelationRatio:
    def test_unadjusted_equals_anova_r2(self):
        cat = rng.integers(0, 5, 400)
        x = cat * 0.7 + rng.normal(size=400)
        onehot = np.eye(5)[cat]
        beta, *_ = np.linalg.lstsq(onehot, x, rcond=None)
        r2 = 1 - np.sum((x - onehot @ beta) ** 2) / np.sum((x - x.mean()) ** 2)
        assert correlation_ratio(cat, x, adjusted=False) == pytest.approx(np.sqrt(r2))

    def test_adjusted_matches_kelley_epsilon(self):
        cat = rng.integers(0, 4, 100)
        x = cat * 0.3 + rng.normal(size=100)
        sst = np.sum((x - x.mean()) ** 2)
        ssw = sum(np.sum((x[cat == g] - x[cat == g].mean()) ** 2) for g in range(4))
        eps2 = 1 - (100 - 1) / (100 - 4) * ssw / sst
        assert correlation_ratio(cat, x) == pytest.approx(np.sqrt(eps2))

    def test_deterministic_relation_is_one(self):
        cat = np.arange(90) % 3
        assert correlation_ratio(cat, cat * 2.0 + 1.0) == pytest.approx(1.0)

    def test_equal_group_means_is_zero(self):
        cat = np.repeat([0, 1], 50)
        x = np.tile(np.arange(50.0), 2)
        assert correlation_ratio(cat, x) == 0.0

    def test_label_and_order_invariance(self):
        cat = rng.integers(0, 4, 300)
        x = np.sin(cat) + rng.normal(size=300)
        relabel = np.array(["d", "a", "c", "b"])
        assert correlation_ratio(relabel[cat], x) == pytest.approx(correlation_ratio(cat, x))

    def test_nonfinite_dropped(self):
        cat = np.array([0, 0, 1, 1, 1])
        x = np.array([0.0, 0.1, 5.0, np.nan, 5.1])
        keep = [0, 1, 2, 4]
        assert correlation_ratio(cat, x) == pytest.approx(correlation_ratio(cat[keep], x[keep]))


class TestSpearman:
    def test_matches_scipy_with_ties(self):
        X = rng.integers(0, 5, size=(200, 4)).astype(float)
        X[:, 1] += X[:, 0]
        ref = spearmanr(X).statistic
        np.testing.assert_allclose(spearman_matrix(X), ref, atol=1e-12)
        assert spearman(X[:, 0], X[:, 1]) == pytest.approx(ref[0, 1])

    def test_pairwise_complete_with_nan(self):
        X = rng.normal(size=(100, 3))
        X[::7, 0] = np.nan
        keep = np.isfinite(X[:, 0])
        C = spearman_matrix(X)
        assert C[0, 1] == pytest.approx(spearmanr(X[keep, 0], X[keep, 1]).statistic)
        assert C[1, 2] == pytest.approx(spearmanr(X[:, 1], X[:, 2]).statistic)

    def test_constant_column_is_zero(self):
        X = np.column_stack([np.ones(20), np.arange(20.0)])
        assert spearman_matrix(X)[0, 1] == 0.0


def test_entropy_and_tvd():
    assert entropy([0.25] * 4) == pytest.approx(np.log(4))
    assert entropy([1.0, 0.0]) == 0.0
    assert total_variation([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]) == pytest.approx(0.5)


@pytest.mark.parametrize(("a", "b", "expected"), [(2.0, 1.0, 0.5), (1.0, 2.0, 0.5), (3.0, 3.0, 0.0),
                                                  (0.0, 1.0, 1.0), (0.0, 0.0, 0.0)])
def test_symmetric_ratio_gap(a, b, expected):
    assert symmetric_ratio_gap(a, b) == pytest.approx(expected)
