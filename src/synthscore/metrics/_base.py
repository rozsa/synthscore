"""Common result type and score metadata for all metric modules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["MetricReport", "ScoreSpec"]

_KSCutoff = Callable[[np.ndarray, int, int], float]


def _ks_selection(
    ks: float,
    reference: np.ndarray | None,
    n_real: int,
    n_synth: int,
    *,
    skip_matching: bool,
    cutoff: _KSCutoff | None,
) -> tuple[str, float]:
    if np.isnan(ks):
        return "insufficient_data", np.nan
    if skip_matching and ks == 0.0:
        return "skipped_match", np.nan
    if cutoff is not None and reference is not None:
        baseline = cutoff(reference, n_real, n_synth)
        return ("skipped_within_baseline" if ks <= baseline else "evaluated"), baseline
    return "evaluated", np.nan


@dataclass(frozen=True)
class ScoreSpec:
    """Metadata describing how to read one scalar score.

    Attributes
    ----------
    name: fully qualified score name, e.g. ``"marginal.num_ks"``.
    ideal: value attained when the synthetic distribution equals the real one
        *in the population*. With finite samples the expected value differs;
        compare against a real-vs-holdout reference.
    better: ``"lower"`` or ``"higher"``.
    bounds: range of the score.
    description: one-line definition.
    """

    name: str
    ideal: float
    better: Literal["lower", "higher"]
    bounds: tuple[float, float]
    description: str


@dataclass
class MetricReport:
    """Scalar scores plus per-column / per-pair detail tables."""

    scores: dict[str, float]
    details: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __repr__(self) -> str:
        body = ", ".join(f"{k}={v:.4g}" for k, v in self.scores.items())
        return f"MetricReport({body})"
