"""Localization recovery: correct weakness ID, not detection-only power."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from synthscore.reporting._findings import Finding

from .characterize import characterize_pair, rank_findings


def score_trial(
    case: str,
    real,
    synth,
    fitted: dict,
    expected_kind: str | None,
    *,
    generator: str = "synth",
) -> dict:
    """Score one comparison.

    ``expected_kind`` is the intended weakness ID, or ``None`` for negatives that
    must not force a structural finding of the positive kinds for that case.
    """
    findings = rank_findings(characterize_pair(case, real, synth, fitted, generator=generator))
    top = findings[0] if findings else None
    predicted = top.kind if top is not None else None
    if expected_kind is None:
        correct = predicted is None
        false_discovery = predicted is not None
    else:
        correct = predicted == expected_kind
        false_discovery = predicted is not None and predicted != expected_kind
    return {
        "expected_kind": expected_kind if expected_kind is not None else "",
        "predicted_kind": predicted if predicted is not None else "",
        "correct": bool(correct),
        "false_discovery": bool(false_discovery),
        "n_findings": len(findings),
        "top_severity": float(top.severity) if top is not None else 0.0,
        "top_region": top.region if top is not None else "",
        "top_summary": top.summary if top is not None else "",
    }


def summarize_recovery(trials: pd.DataFrame) -> pd.DataFrame:
    """Per-fixture recovery rates with Wilson-style counts only (no p-values)."""
    rows = []
    for fixture_id, group in trials.groupby("fixture_id", sort=False):
        n = len(group)
        correct = int(group["correct"].sum())
        false_discovery = int(group["false_discovery"].sum())
        rows.append(
            {
                "fixture_id": fixture_id,
                "case": group["case"].iloc[0],
                "variant": group["variant"].iloc[0],
                "expected_kind": group["expected_kind"].iloc[0],
                "n": n,
                "recovery_rate": correct / n,
                "n_correct": correct,
                "false_discovery_rate": false_discovery / n,
                "n_false_discovery": false_discovery,
                "mean_top_severity": float(group["top_severity"].mean()),
            }
        )
    return pd.DataFrame(rows)


def findings_table(findings: Sequence[Finding]) -> pd.DataFrame:
    rows = []
    for item in findings:
        row = {
            "kind": item.kind,
            "generator": item.generator,
            "columns": ",".join(item.columns),
            "region": item.region or "",
            "severity": item.severity,
            "summary": item.summary,
        }
        for key, value in item.evidence.items():
            row[f"evidence.{key}"] = value
        for key, value in item.support.items():
            row[f"support.{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)
