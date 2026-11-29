"""Statistical primitives shared by the metric modules.

Every function here is a pure function of numpy arrays, has no knowledge of
schemas or DataFrames, and is tested against closed-form values in
``tests/test_stats.py``.

Degenerate-input convention
---------------------------
An association measure between two variables is mathematically undefined when
one of them is constant (zero variance / a single level). For *comparing*
association between a real and a synthetic table, however, returning NaN would
silently drop exactly the pairs where a generator has collapsed a column. A
constant variable is statistically independent of every other variable, so the
association functions below return ``0.0`` in that case. NaN is reserved for
inputs that carry too few observations to estimate anything.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import binom, rankdata
from sklearn.metrics.cluster import contingency_matrix

__all__ = [
    "codes",
    "correlation_ratio",
    "cramers_v",
    "entropy",
    "nanmean",
    "spearman",
    "spearman_matrix",
    "symmetric_ratio_gap",
    "total_variation",
]


def plausible_observation_shortfall(
    real_count: int, real_rows: int, synth_count: int, synth_rows: int,
) -> bool:
    """Whether the observed count or fewer has at least 5% binomial probability."""
    return bool(binom.cdf(synth_count, synth_rows, real_count / real_rows) >= 0.05)


def sample_quantiles(values: np.ndarray, levels: ArrayLike) -> np.ndarray:
    """Return sample quantiles, or one NaN per level for an empty sample."""
    return np.quantile(values, levels) if values.size else np.full(np.size(levels), np.nan)


def ks_distance(real: np.ndarray, synth: np.ndarray) -> float:
    """Return the maximum empirical CDF gap for two observed samples."""
    if not real.size or not synth.size:
        return np.nan
    support = np.concatenate((real, synth))
    real_cdf = np.searchsorted(np.sort(real), support, side="right") / real.size
    synth_cdf = np.searchsorted(np.sort(synth), support, side="right") / synth.size
    return float(np.abs(real_cdf - synth_cdf).max())


def bootstrap_ks_cutoff(
    reference: np.ndarray,
    n_real: int,
    n_synth: int,
    *,
    n_resamples: int,
    quantile: float,
    random_state: int,
) -> float:
    """Estimate a KS cutoff for two draws from the empirical real distribution."""
    if reference.size < 20 or min(n_real, n_synth) < 2:
        return np.nan
    _, counts = np.unique(reference, return_counts=True)
    if counts.size == 1:
        return 0.0

    probabilities = counts / reference.size
    rng = np.random.default_rng(random_state)
    distances = np.empty(n_resamples)
    batch_size = max(1, 200_000 // counts.size)
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        # Counts over shared, sorted support are equivalent to drawing rows and sorting.
        real_cdf = rng.multinomial(n_real, probabilities, size=stop - start).cumsum(axis=1) / n_real
        synth_cdf = rng.multinomial(n_synth, probabilities, size=stop - start).cumsum(axis=1) / n_synth
        distances[start:stop] = np.abs(real_cdf - synth_cdf).max(axis=1)
    return float(np.quantile(distances, quantile, method="higher"))


def tail_fraction(values: np.ndarray, cutoff: float, *, lower: bool) -> float:
    """Return the share strictly beyond a cutoff, excluding values tied at it."""
    if not values.size or np.isnan(cutoff):
        return np.nan
    beyond = values < cutoff if lower else values > cutoff
    return float(beyond.mean())


def codes(values: ArrayLike, vocabulary: NDArray | None = None) -> tuple[NDArray[np.intp], NDArray]:
    """Integer-code ``values`` against a sorted ``vocabulary``.

    If ``vocabulary`` is None it is the sorted set of distinct ``values``.
    Values absent from a supplied vocabulary raise ``ValueError``.
    """
    values = np.asarray(values)
    if vocabulary is None:
        vocabulary, inverse = np.unique(values, return_inverse=True)
        return inverse.astype(np.intp).ravel(), vocabulary
    vocabulary = np.asarray(vocabulary)
    idx = np.searchsorted(vocabulary, values)
    idx_clipped = np.minimum(idx, len(vocabulary) - 1)
    if len(vocabulary) == 0 or not np.all(vocabulary[idx_clipped] == values):
        raise ValueError("values contain entries absent from the vocabulary")
    return idx_clipped.astype(np.intp), vocabulary


def cramers_v(a: ArrayLike, b: ArrayLike, bias_correction: bool = True) -> float:
    """Cramér's V between two nominal variables.

    ``chi2`` is the plain Pearson statistic (no Yates continuity correction)
    and ``phi2 = chi2 / n``. With ``bias_correction`` (default) the estimator is
    that of Bergsma (2013):

        phi2_tilde = max(0, phi2 - (r-1)(c-1)/(n-1))
        r_tilde    = r - (r-1)^2/(n-1),   c_tilde = c - (c-1)^2/(n-1)
        V_tilde    = sqrt(phi2_tilde / min(r_tilde-1, c_tilde-1))

    The subtracted term is E[phi2] under independence, (r-1)(c-1)/(n-1)
    (Eq. 1 of the paper, proven by Bartlett, 1937). The plain estimator is
    therefore biased upward, more so for large tables and small n. Real and
    synthetic tables usually differ in n, so comparing uncorrected values mixes
    that bias into the gap.

    The correction reduces this bias but does not remove it:

    * Clipping at 0 leaves a positive bias at independence (noted in the
      paper), so independent columns do not score exactly 0 on average.
    * The paper's simulations compare V^2, not V. They report little
      difference for 2x2 tables, and its Figures 4-6 show a slightly higher
      RMSE than the plain estimator for strong association at small n.

    Choices made here that the paper does not specify: r and c count the
    levels *observed* in the sample, and the result is clipped to at most 1.

    Returns 0.0 if either variable has a single observed level (see module
    docstring) and NaN if n < 3, where the correction is undefined.

    References
    ----------
    W. Bergsma (2013). A bias-correction for Cramér's V and Tschuprow's T.
    Journal of the Korean Statistical Society 42(3):323-328.
    doi:10.1016/j.jkss.2012.10.002. Formula checked against the author's
    manuscript, https://stats.lse.ac.uk/bergsma/pdf/cramerV3.pdf, Section 2
    (not against the typeset journal version).
    """
    labels_a, labels_b = np.ravel(a), np.ravel(b)
    n = labels_a.size
    if n != labels_b.size:
        raise ValueError("a and b must have the same length")
    table = contingency_matrix(labels_a, labels_b, sparse=True).tocoo(copy=False)
    r, c = table.shape
    if r < 2 or c < 2:
        return 0.0
    if bias_correction and n < 3:
        return float("nan")
    counts = table.data.astype(float)
    row = np.bincount(table.row, weights=counts, minlength=r)
    col = np.bincount(table.col, weights=counts, minlength=c)
    # Unobserved cells contribute zero to sum_ij O_ij^2 / (R_i C_j).
    phi2 = max(float(np.sum(counts**2 / (row[table.row] * col[table.col])) - 1), 0.0)
    if not bias_correction:
        return float(np.sqrt(phi2 / min(r - 1, c - 1)))
    phi2_t = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_t = r - (r - 1) ** 2 / (n - 1)
    c_t = c - (c - 1) ** 2 / (n - 1)
    denom = min(r_t - 1.0, c_t - 1.0)
    if denom <= 0:
        return float("nan")
    return float(min(1.0, np.sqrt(phi2_t / denom)))


def correlation_ratio(categories: ArrayLike, x: ArrayLike, adjusted: bool = True) -> float:
    """Correlation ratio (eta) between a nominal and a numerical variable.

    eta^2 = SS_between / SS_total is the R^2 of a one-way ANOVA of ``x`` on
    ``categories``. It does not depend on how the categories are labelled or
    ordered, so it is the appropriate dependence measure for a nominal-numerical
    pair. A rank correlation on integer category codes is not, because its
    value changes with an arbitrary relabelling.

    Like R^2, eta^2 is biased upward under independence: for normal ``x`` its
    expectation is (k-1)/(n-1) rather than 0. With ``adjusted`` (default) the
    bias-reduced epsilon^2 of Kelley (1935) is used instead,

        eps^2 = 1 - (n-1)/(n-k) * SS_within/SS_total  (= 1 - MS_within / MS_total),

    clipped at 0, and its square root is returned. This mirrors the bias
    correction applied to Cramér's V, for the same reason. The correction is
    derived under normality (Liu, 2022), so it removes the bias only
    approximately for skewed or heavy-tailed columns. The real-vs-holdout
    reference absorbs whatever bias remains.

    Non-finite ``x`` entries are dropped together with their category.
    Returns 0.0 for a constant ``x`` or a single category with at least two
    observations, and NaN with fewer observations or insufficient within-group
    degrees of freedom for the bias adjustment.

    References
    ----------
    T. L. Kelley (1935). An unbiased correlation ratio measure. Proceedings of
    the National Academy of Sciences 21(9):554-559. PMC1076656.
    X. S. Liu (2022). Bias correction for eta squared in one-way ANOVA.
    Methodology 18(1):44-57. Formula checked against Eq. 3 of Liu, which
    attributes the correction to Kelley (not checked against Kelley's paper).
    """
    cat = np.asarray(categories)
    x = np.asarray(x, dtype=np.float64)
    if cat.shape != x.shape:
        raise ValueError("categories and x must have the same shape")
    keep = np.isfinite(x)
    cat, x = cat[keep], x[keep]
    n = x.size
    if n < 2:
        return float("nan")
    cc, vocab = codes(cat)
    k = len(vocab)
    centered = x - x.mean()
    ss_total = float(np.dot(centered, centered))
    if k < 2 or ss_total <= 0.0:
        return 0.0
    counts = np.bincount(cc, minlength=k).astype(np.float64)
    group_sums = np.bincount(cc, weights=centered, minlength=k)
    ss_between = float(np.sum(group_sums**2 / counts))
    ss_within = max(ss_total - ss_between, 0.0)
    if not adjusted:
        return float(np.sqrt(min(1.0, ss_between / ss_total)))
    if n - k < 1:
        return float("nan")
    eps2 = 1.0 - (n - 1) / (n - k) * ss_within / ss_total
    return float(np.sqrt(min(1.0, max(0.0, eps2))))


def spearman(x: ArrayLike, y: ArrayLike) -> float:
    """Spearman rank correlation with average ranks for ties.

    Pairs where either value is non-finite are dropped. Returns 0.0 if either
    variable is constant over the remaining pairs and NaN if fewer than 2 remain.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2:
        return float("nan")
    rx, ry = rankdata(x[keep]), rankdata(y[keep])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def spearman_matrix(X: ArrayLike) -> NDArray[np.float64]:
    """Spearman correlation matrix of the columns of ``X`` (diagonal = 1).

    Uses one global ranking when ``X`` is fully finite and falls back to
    pairwise-complete observations otherwise. Constant columns get 0
    correlation with every other column.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    p = X.shape[1]
    out = np.eye(p)
    if p < 2:
        return out
    if np.isfinite(X).all():
        if X.shape[0] < 2:
            out[~np.eye(p, dtype=bool)] = np.nan
            return out
        R = rankdata(X, axis=0)
        R -= R.mean(axis=0)
        norms = np.sqrt(np.sum(R**2, axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = (R.T @ R) / np.outer(norms, norms)
        C[np.outer(norms == 0, np.ones(p, bool)) | np.outer(np.ones(p, bool), norms == 0)] = 0.0
        C = np.clip(C, -1.0, 1.0)
        np.fill_diagonal(C, 1.0)
        return C
    for i in range(p):
        for j in range(i + 1, p):
            out[i, j] = out[j, i] = spearman(X[:, i], X[:, j])
    return out


def entropy(p: ArrayLike) -> float:
    """Shannon entropy in nats of a probability vector (zeros are ignored)."""
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def total_variation(p: ArrayLike, q: ArrayLike) -> float:
    """Total variation distance 0.5 * ||p - q||_1 of two aligned probability vectors."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("p and q must be aligned on the same support")
    return float(0.5 * np.abs(p - q).sum())


def symmetric_ratio_gap(a: float, b: float) -> float:
    """``1 - min(a, b) / max(a, b)`` for non-negative scales ``a``, ``b``.

    A bounded, symmetric discrepancy between two scale statistics such as two
    standard deviations: 0 iff a == b, 1 iff exactly one of them is 0, and the
    same value whether the synthetic scale is k times too large or k times too
    small (gap = 1 - 1/k). Unlike the mean of raw ratios s/r, over- and
    under-dispersed columns cannot cancel when averaged. Unlike |log(s/r)|, it
    stays finite when a generator collapses a column to a constant.

    Returns 0.0 when both are 0, and NaN if either is negative or non-finite.
    """
    if not (np.isfinite(a) and np.isfinite(b)) or a < 0 or b < 0:
        return float("nan")
    hi = max(a, b)
    if hi == 0:
        return 0.0
    return float(1.0 - min(a, b) / hi)


def nanmean(values: ArrayLike) -> float:
    """Mean ignoring NaN (= undefined); NaN, without a RuntimeWarning, if nothing is left.

    Infinite entries are kept: they mark a failed comparison and must not vanish
    from an average.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else float("nan")
