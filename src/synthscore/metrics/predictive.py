"""Experimental predictive diagnostics; explicit opt-in, no changes to diagnose().

Public API: ``c2st``, ``utility``, report dataclasses, and dependence helpers.
Implementation is split across ``_predictive_*`` modules. Shared preprocessing
helpers live in ``_predictive_pipeline`` for internal and benchmark use.
"""
from __future__ import annotations

from ._predictive_audit import audit_c2st_support
from ._predictive_c2st import C2STDependenceError, C2STReport, c2st
from ._predictive_utility import (
    DependencyProfileSummary,
    UtilityReport,
    summarize_dependency_profiles,
    utility,
)

__all__ = [
    "C2STDependenceError",
    "C2STReport",
    "DependencyProfileSummary",
    "UtilityReport",
    "audit_c2st_support",
    "c2st",
    "summarize_dependency_profiles",
    "utility",
]
