"""Controlled structural analogues from the structural-report pilot.

Isolates selected mechanisms; does not recreate micro_deep tables. Negative
controls follow the pilot acceptance table (clean draws, marginal rescaling,
weights-only clusters, category frequency shift with conditional laws fixed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.mixture import GaussianMixture

import synthscore as ss
from synthscore.reporting._findings import (
    KIND_CLUSTER_GEOMETRY,
    KIND_CONDITIONAL_VARIANCE,
    KIND_TAIL_ATTRIBUTION,
)

CASES = ("tails", "clusters", "categories")
N_DEFAULT = 2000
N_REF = 12_000

MU = np.array([[-1.0, -1.0], [3.0, 3.0], [1.0, 1.0]])
CW = np.array([0.85, 0.15, 0.0])
BW = np.array([0.80, 0.12, 0.08])
CC = np.array(
    [
        [[0.16, 0.04], [0.04, 0.16]],
        np.eye(2) * 0.0144,
        np.eye(2) * 0.18,
    ]
)
BC = CC.copy()
BC[1] = np.eye(2) * 0.36
# Two off-corridor satellites (not one on-diagonal bridge mode): similar trimodal
# marginal imprint to late, but little mass in the reference corridor.
SW = np.array([0.80, 0.12, 0.05, 0.05])
SW = SW / SW.sum()
MU_SIDE = np.array([[-1.0, -1.0], [3.0, 3.0], [1.4, -1.4], [-1.4, 1.4]])
SC = np.array([CC[0], BC[1], BC[2], BC[2]])


def _moments(weights, covs, means=None):
    centers = MU if means is None else means
    mean = weights @ centers
    delta = centers - mean
    return mean, np.einsum("i,ijk->jk", weights, covs) + np.einsum("i,ij,ik->jk", weights, delta, delta)


def _root(cov, power):
    values, vectors = np.linalg.eigh(cov)
    return (vectors * values**power) @ vectors.T


MR, CR = _moments(CW, CC)
MB, CB = _moments(BW, BC)
MS, CS = _moments(SW, SC, means=MU_SIDE)
AFFINE = _root(CB, -0.5) @ _root(CR, 0.5)
AFFINE_SIDE = _root(CS, -0.5) @ _root(CR, 0.5)

# (fixture_id, case, synth_variant, expected_kind or None)
POSITIVES = (
    ("tails_early", "tails", "early", KIND_TAIL_ATTRIBUTION),
    ("tails_late", "tails", "late", KIND_TAIL_ATTRIBUTION),
    ("clusters_early", "clusters", "early", KIND_CLUSTER_GEOMETRY),
    ("clusters_late", "clusters", "late", KIND_CLUSTER_GEOMETRY),
    ("categories_early", "categories", "early", KIND_CONDITIONAL_VARIANCE),
    ("categories_late", "categories", "late", KIND_CONDITIONAL_VARIANCE),
)
NEGATIVES = (
    ("tails_null", "tails", "null", None),
    ("clusters_null", "clusters", "null", None),
    ("categories_null", "categories", "null", None),
    ("tails_marginal_rescale", "tails", "marginal_rescale", None),
    ("clusters_weights_only", "clusters", "weights_only", None),
    # Pearson/KS near late; trimodal-ish margins via off-corridor satellites.
    ("clusters_side_mode", "clusters", "side_mode", None),
    # Sharp separated modes, wrong mix weights — KS can look as bad as late without a bridge.
    ("clusters_sharp_reweight", "clusters", "sharp_reweight", None),
    ("categories_freq_shift", "categories", "freq_shift", None),
)


def schema(case: str) -> ss.TableSchema:
    if case == "categories":
        return ss.TableSchema(numerical=["y"], categorical=["c1", "c2", "c3"])
    return ss.TableSchema(numerical=["x", "y"])


def _group(rng, n):
    a = rng.integers(0, 2, n)
    b = a ^ (rng.random(n) < 0.25).astype(int)
    return np.column_stack([a, b, rng.integers(0, 2, n)])


def means(groups):
    return 1.5 * groups[:, 0] + 2 * groups[:, 1] + 1.25 * (groups[:, 0] ^ groups[:, 2])


def draw(case: str, variant: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if case == "tails":
        if variant == "marginal_rescale":
            # Same dependence as null; stretch one margin (should not claim tail attribution).
            frame = draw("tails", "null", n, rng)
            frame["x"] = frame["x"] * 1.35
            return frame
        rho = 0.35 if variant == "null" else 0.05
        align = {"null": 0.72, "early": 0.70, "late": 0.80}[variant]
        values = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
        extreme = rng.random(n) < 0.02
        signs = rng.choice([-1, 1], extreme.sum())
        same = rng.random(extreme.sum()) < align
        values[extreme, 0] = 8 * signs
        values[extreme, 1] = 8 * signs * np.where(same, 1, -1)
        return pd.DataFrame(values, columns=["x", "y"])

    if case == "clusters":
        if variant == "weights_only":
            # Reweight components without a bridge mode (no third center).
            weights = np.array([0.70, 0.30, 0.0])
            covs = CC
            centers = MU
        elif variant == "sharp_reweight":
            # Still two tight, separated modes; only the mix weight changes.
            # Minority weight ~0.19 so Pearson and KS sit near late (seed 20261130).
            weights = np.array([0.810, 0.190, 0.0])
            covs = CC
            centers = MU
        elif variant == "side_mode":
            # Off-corridor satellite pair; covariance-matched like late.
            weights, covs, centers = SW, SC, MU_SIDE
        elif variant == "null":
            weights, covs, centers = CW, CC, MU
        else:
            weights, covs, centers = BW, BC, MU
        labels = rng.choice(len(weights), n, p=weights)
        values = np.empty((n, 2))
        for index in range(len(weights)):
            count = (labels == index).sum()
            if count:
                values[labels == index] = rng.multivariate_normal(
                    centers[index], covs[index], count
                )
        if variant == "late":
            # Same corrupted geometry as early; affine map matches mean/covariance
            # (hence Pearson) to the reference while bridge/core structure remains.
            values = (values - MB) @ AFFINE + MR
        elif variant == "side_mode":
            values = (values - MS) @ AFFINE_SIDE + MR
        return pd.DataFrame(values, columns=["x", "y"])

    # categories
    groups = _group(rng, n)
    latent = groups.copy()
    if variant in {"early", "late"}:
        rate = {"early": 0.65, "late": 0.60}[variant]
        swap = rng.random(n) < rate
        latent[swap] = _group(rng, int(swap.sum()))
    elif variant == "freq_shift":
        # Change observed category frequencies; keep y | latent group law.
        # Bias c3 toward 1 while still drawing y from the observed group's mean.
        groups[:, 2] = (rng.random(n) < 0.75).astype(int)
        latent = groups
    frame = pd.DataFrame(groups, columns=["c1", "c2", "c3"])
    frame["y"] = means(latent) + rng.normal(0, 0.4, n)
    return frame


def fit(case: str, reference: pd.DataFrame) -> dict:
    if case == "tails":
        return {
            "threshold": float(np.quantile(np.abs(reference[["x", "y"]]).max(axis=1), 0.975)),
            "mu": reference[["x", "y"]].mean().to_numpy(),
            "sd": reference[["x", "y"]].std(ddof=0).to_numpy(),
        }
    if case == "clusters":
        model = GaussianMixture(2, random_state=0, n_init=2).fit(reference[["x", "y"]].to_numpy())
        order = np.argsort(model.weights_)[::-1]
        return {"mu": model.means_[order], "cov": model.covariances_[order]}
    weights = reference.groupby(["c1", "c2", "c3"]).size() / len(reference)
    return {"weights": weights}


def tail_stats(frame: pd.DataFrame, fitted: dict) -> dict[str, float]:
    values = frame[["x", "y"]].to_numpy()
    extreme = np.abs(values).max(axis=1) > fitted["threshold"]
    standardized = (values - values.mean(0)) / values.std(0)
    cross = standardized.prod(1)
    fixed = ((values - fitted["mu"]) / fitted["sd"]).prod(1)
    return {
        "pearson": float(cross.mean()),
        "spearman": float(spearmanr(values[:, 0], values[:, 1]).statistic),
        "central_pearson": float(np.corrcoef(values[~extreme].T)[0, 1]),
        "central_contrib": float((cross * ~extreme).mean()),
        "tail_contrib": float((cross * extreme).mean()),
        "central_fixed": float((fixed * ~extreme).mean()),
        "tail_fixed": float((fixed * extreme).mean()),
        "tail_mass": float(extreme.mean()),
    }


def cluster_stats(frame: pd.DataFrame, fitted: dict) -> dict[str, float]:
    values = frame[["x", "y"]].to_numpy()
    delta = values[:, None, :] - fitted["mu"]
    mahalanobis = np.einsum("nki,kij,nkj->nk", delta, np.linalg.inv(fitted["cov"]), delta)
    inside = mahalanobis <= chi2.ppf(0.99, 2)
    axis = fitted["mu"][1] - fitted["mu"][0]
    projection = (values - fitted["mu"][0]) @ axis / (axis @ axis)
    perpendicular = np.linalg.norm(values - fitted["mu"][0] - projection[:, None] * axis, axis=1)
    normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    width = 2 * np.sqrt(normal @ fitted["cov"][0] @ normal)
    bridge = (projection > 0.15) & (projection < 0.85) & (perpendicular < width) & ~inside.any(1)
    nearest_small = mahalanobis.argmin(1) == 1
    rms = (
        float(np.sqrt(np.mean(mahalanobis[nearest_small, 1])))
        if nearest_small.any()
        else float("nan")
    )
    return {
        "pearson": float(np.corrcoef(values.T)[0, 1]),
        "spearman": float(spearmanr(values[:, 0], values[:, 1]).statistic),
        "bridge_mass": float(bridge.mean()),
        "outside_mass": float((~inside.any(1)).mean()),
        "small_core_mass": float(inside[:, 1].mean()),
        "small_nearest_rms": rms,
    }


def category_stats(frame: pd.DataFrame, fitted: dict) -> dict:
    stats = (
        frame.groupby(["c1", "c2", "c3"])["y"]
        .agg(["mean", "var", "size"])
        .reindex(fitted["weights"].index)
    )
    weights = fitted["weights"].to_numpy()
    means_ = stats["mean"].to_numpy()
    variances = stats["var"].to_numpy()
    center = weights @ means_
    return {
        "within": float(weights @ variances),
        "between": float(weights @ ((means_ - center) ** 2)),
        "conditional_means": means_,
        "counts": stats["size"].to_numpy(),
    }
