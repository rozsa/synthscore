"""Localization benchmark: recover intended structural weakness IDs.

Fixtures reuse the structural-report pilot analogues (tails / clusters /
categories). Characterization is descriptive and opt-in for this benchmark;
it does not change production diagnose or report defaults.
"""

from .characterize import characterize_pair, rank_findings
from .fixtures import CASES, NEGATIVES, POSITIVES, draw, fit, schema
from .score import score_trial, summarize_recovery

__all__ = [
    "CASES",
    "NEGATIVES",
    "POSITIVES",
    "characterize_pair",
    "draw",
    "fit",
    "rank_findings",
    "schema",
    "score_trial",
    "summarize_recovery",
]
