"""Opt-in C2ST appendix pages for comparison PDFs.

Defaults unchanged: callers must pass ``predictive_c2st=True`` (or a config
mapping) to ``write_comparison_report``. AUC is always shown; permutation
p-values only when explicitly requested and the dependence guard allows.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .._compare import ComparisonReport
from ..metrics import predictive
from ..schema import TableSchema
from ._shared import INK, MUTED, PAPER, _masthead, require_matplotlib, write_note_pages


def _options(predictive_c2st: bool | Mapping[str, Any]) -> dict[str, Any]:
    if predictive_c2st is False:
        raise ValueError("predictive appendix disabled")
    cfg = dict(predictive_c2st) if isinstance(predictive_c2st, Mapping) else {}
    return {
        "learners": tuple(cfg.get("learners", ("linear", "tree", "forest"))),
        "n_train": cfg.get("n_train"),
        "n_test": cfg.get("n_test"),
        "n_permutations": int(cfg.get("n_permutations", 0)),
        "exchangeable": bool(cfg.get("exchangeable", False)),
        "allow_dependent_rows": bool(cfg.get("allow_dependent_rows", False)),
        "importance_repeats": int(cfg.get("importance_repeats", 0)),
        "seed": int(cfg.get("seed", 0)),
        "near_dup_decimals": int(cfg.get("near_dup_decimals", 3)),
        "min_category_count": int(cfg.get("min_category_count", 5)),
        "by_seed": bool(cfg.get("by_seed", True)),
    }


def _score_rows(name: str, seed: int | None, result: predictive.C2STReport) -> list[dict]:
    rows = []
    for _, score in result.scores.iterrows():
        rows.append(
            {
                "generator": name,
                "seed": seed,
                "learner": score.learner,
                "auc": float(score.auc),
                "auc_excess": float(score.auc_excess),
                "accuracy": float(score.accuracy),
                "n_train_per_source": int(score.n_train_per_source),
                "n_test_per_source": int(score.n_test_per_source),
                "p_value": (
                    float(score["p_value"])
                    if "p_value" in score and pd.notna(score["p_value"])
                    else np.nan
                ),
                "p_holm": (
                    float(score["p_holm"])
                    if "p_holm" in score and pd.notna(score["p_holm"])
                    else np.nan
                ),
                "p_values_status": result.metadata.get("p_values_status", "not_requested"),
            }
        )
    return rows


def collect_c2st_appendix(
    report: ComparisonReport,
    schema: TableSchema | None = None,
    *,
    predictive_c2st: bool | Mapping[str, Any] = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Run opt-in C2ST of the holdout against each generator sample.

    Uses per-seed tables when ``by_seed`` is true (default) and
    ``report.seed_samples`` is populated; otherwise falls back to pooled
    ``report.samples`` (built lazily from ``seed_samples``).
    """
    resolved_schema = schema or report.schema
    if resolved_schema is None:
        raise ValueError("schema is required (pass schema=... or store it on ComparisonReport)")
    if report.target_data is None:
        raise ValueError("comparison report must retain target_data")

    opts = _options(predictive_c2st)
    notes: list[str] = [
        "Experimental C2ST appendix (opt-in). AUC is a discovery pointer, not a quality grade.",
        "Do not average these values with TVD/KS. "
        "Pair categorical support warnings with marginal.cat_* scores.",
    ]
    rows: list[dict] = []
    use_seeds = opts["by_seed"] and bool(report.seed_samples)
    if opts["by_seed"] and not report.seed_samples:
        notes.append("Per-seed tables unavailable; scoring pooled generator samples.")

    targets: list[tuple[str, int | None, pd.DataFrame]]
    if use_seeds:
        targets = [
            (name, seed, frame)
            for name, by_seed in report.seed_samples.items()
            for seed, frame in sorted(by_seed.items())
        ]
    else:
        if not report.samples:
            raise ValueError("comparison report must retain pooled samples")
        targets = [(name, None, sample) for name, sample in report.samples.items()]

    for name, seed, sample in targets:
        result = predictive.c2st(
            report.target_data,
            sample,
            resolved_schema,
            learners=opts["learners"],
            n_train=opts["n_train"],
            n_test=opts["n_test"],
            n_permutations=opts["n_permutations"],
            exchangeable=opts["exchangeable"],
            allow_dependent_rows=opts["allow_dependent_rows"],
            on_dependence="auc_only",
            importance_repeats=opts["importance_repeats"],
            seed=opts["seed"] if seed is None else int(seed),
            near_dup_decimals=opts["near_dup_decimals"],
            min_category_count=opts["min_category_count"],
        )
        rows.extend(_score_rows(name, seed, result))
        for warning in result.metadata.get("warnings", []):
            label = name if seed is None else f"{name}[seed={seed}]"
            notes.append(f"{label}: {warning}")
        if result.metadata.get("p_values_status") == "refused_dependence_guard":
            label = name if seed is None else f"{name}[seed={seed}]"
            notes.append(f"{label}: permutation p-values refused by dependence guard; showing AUC only.")
        notes.append(f"{name}: {result.metadata.get('report_contract', '')}")

    return pd.DataFrame(rows), notes


def write_c2st_appendix_pages(pdf, report_title: str, scores: pd.DataFrame, notes: list[str]) -> None:
    """Render a compact C2ST table page plus note pages."""
    _, figure_type = require_matplotlib()
    figure = figure_type(figsize=(11.7, 8.3), facecolor=PAPER)
    _masthead(
        figure,
        report_title,
        "Experimental C2ST appendix",
        "Opt-in. Higher AUC means the holdout and generated tables are more separable.\n"
        "p-values appear only when requested and the dependence guard allows them.",
    )
    if scores.empty:
        figure.text(0.07, 0.70, "No C2ST scores were available for this comparison.", size=11, color=MUTED)
        pdf.savefig(figure)
        write_note_pages(pdf, [("C2ST appendix", notes)], report=report_title)
        return

    show_p = scores["p_holm"].notna().any()
    show_seed = scores["seed"].notna().any()
    columns = ["generator"] + (["seed"] if show_seed else []) + ["learner", "auc", "auc_excess", "accuracy"]
    headers = (
        ["Generator"] + (["Seed"] if show_seed else [])
        + ["Learner", "AUC", "AUC\N{MINUS SIGN}0.5", "Accuracy"]
    )
    if show_p:
        columns += ["p_holm", "p_values_status"]
        headers += ["Holm p", "p status"]

    cell_text = []
    for _, row in scores.loc[:, columns].iterrows():
        cells = [str(row.generator)]
        if show_seed:
            cells.append("—" if pd.isna(row.seed) else str(int(row.seed)))
        cells += [
            str(row.learner),
            f"{row.auc:.3f}",
            f"{row.auc_excess:+.3f}",
            f"{row.accuracy:.3f}",
        ]
        if show_p:
            cells.append("—" if pd.isna(row.p_holm) else f"{row.p_holm:.3f}")
            cells.append(str(row.p_values_status))
        cell_text.append(cells)

    axis = figure.add_axes([0.07, 0.18, 0.86, 0.52])
    axis.axis("off")
    grid = axis.table(cellText=cell_text, colLabels=headers, loc="upper center", cellLoc="center")
    grid.auto_set_font_size(False)
    grid.set_fontsize(8)
    grid.scale(1.0, 1.3)
    for (row_i, _col_i), cell in grid.get_celld().items():
        cell.set_edgecolor("#D5DDD8")
        if row_i == 0:
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#E7EEEA")
        else:
            cell.set_facecolor(PAPER)
            cell.set_text_props(color=INK)

    figure.text(
        0.07,
        0.12,
        "Holdout versus generator samples. Not part of the default score summary.",
        size=9,
        color=MUTED,
    )
    pdf.savefig(figure)
    write_note_pages(pdf, [("C2ST appendix", notes)], report=report_title)
