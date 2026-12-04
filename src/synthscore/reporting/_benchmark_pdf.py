"""Render paired benchmark effects and threshold sensitivity."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from textwrap import fill

import pandas as pd

from ._benchmark import BenchmarkReport
from ._shared import (
    COLORS,
    INK,
    MUTED,
    PAPER,
    new_page,
    require_matplotlib,
    write_grid_pages,
    write_note_pages,
)

PAGE_WIDTH = 11.7


def _name(value) -> str:
    return str(value).replace("_", " ") if pd.notna(value) else "Unspecified"


def _number(value, *, signed: bool = False) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:+.3g}" if signed else f"{value:.3g}"


def _table_pages(pdf, title, heading, note, headers, records, widths) -> None:
    for start in range(0, len(records), 12):
        page = new_page(PAGE_WIDTH, title, heading, note)
        axis = page.add_axes([0.07, 0.11, 0.86, 0.69])
        axis.set_axis_off()
        grid = axis.table(
            cellText=records[start:start + 12], colLabels=headers, colWidths=widths,
            loc="upper center", cellLoc="center",
        )
        grid.auto_set_font_size(False)
        grid.set_fontsize(8)
        for (row, _), cell in grid.get_celld().items():
            cell.set_height(0.067)
            cell.set_edgecolor("#D5DDD8")
            cell.set_facecolor("#E7EEEA" if row == 0 else PAPER)
            cell.set_text_props(color=INK, weight="bold" if row == 0 else "normal")
        pdf.savefig(page)


def _draw_deltas(axis, item) -> None:
    (baseline, candidate, metric), rows = item
    values = rows.error_delta.dropna().sort_values().to_numpy()
    axis.scatter(values, range(1, len(values) + 1), s=15, color=COLORS[0], alpha=0.8)
    axis.axvline(0, color=MUTED, linewidth=1, linestyle="--")
    axis.set_title(
        fill(f"{_name(metric)} / {_name(candidate)} vs {_name(baseline)}", 55),
        loc="left", fontsize=9,
    )
    axis.set_xlabel("Change in error", fontsize=8)
    axis.set_ylabel("Ranked dataset", fontsize=8)
    axis.tick_params(labelsize=8)
    axis.spines[["top", "right"]].set_visible(False)


def write_benchmark_report(
    report: BenchmarkReport,
    path: str | Path,
    *,
    title: str = "SynthScore benchmark",
    notes: Sequence[str] = (),
) -> Path:
    """Write a PDF with matched effects, dataset distributions and sensitivity.

    Requires the reporting extra. The PDF presents the existing benchmark
    results without reweighting datasets or choosing threshold rules. Pass
    notes to document metric definitions, the benchmark design or rule cutoffs.
    """
    pdf_pages, _ = require_matplotlib()
    destination = Path(path)
    with pdf_pages(destination, metadata={"Title": title}) as pdf:
        highlights = report.consistent_effects()
        records = [
            [
                fill(_name(row.metric), 24), fill(_name(row.baseline), 15),
                fill(_name(row.generator), 15), row.direction,
                f"{row.n_agree}/{row.n_paired}", f"{row.n_paired}/{row.n_datasets}",
                _number(row.mean_error_delta, signed=True),
                _number(row.median_error_delta, signed=True),
            ]
            for row in highlights.itertuples(index=False)
        ]
        if records:
            _table_pages(
                pdf, title, "Consistent effects across datasets",
                "Highlights require at least 12 matched datasets, at least two thirds moving "
                "in one direction (ties included), and agreement with the mean and median change. "
                "This is a descriptive screen.",
                ["Metric", "Baseline", "Candidate", "Candidate\nvs baseline", "Agree /\nmatched",
                 "Matched /\nall", "Mean\nchange", "Median\nchange"],
                records, [0.21, 0.11, 0.11, 0.14, 0.10, 0.10, 0.11, 0.12],
            )
        direction_note = ""
        if not report.summary.get("direction_declared", pd.Series(False)).all():
            direction_note = " Undeclared custom metrics use lower-is-better in the detail pages."
        summary = [
            [
                fill(_name(row.metric), 20), fill(_name(row.baseline), 18),
                fill(_name(row.generator), 18), f"{row.n_paired}/{row.n_datasets}",
                _number(row.mean_baseline), _number(row.mean_candidate),
                _number(row.mean_error_delta, signed=True),
                f"{row.improved} / {row.worsened} / {row.tied}",
            ]
            for row in report.summary.itertuples(index=False)
        ]
        _table_pages(
            pdf, title, "Paired dataset effects",
            "Matched datasets have equal weight. A negative change in error favors the candidate. "
            "Coverage shows matched datasets out of the full benchmark." + direction_note,
            ["Metric", "Baseline", "Candidate", "Coverage", "Baseline\nmean", "Candidate\nmean",
             "Mean error\nchange", "Improved /\nworsened / tied"],
            summary, [0.17, 0.13, 0.15, 0.09, 0.10, 0.09, 0.11, 0.16],
        )
        effects = report.dataset_effects
        if "uses_matched_support" in effects:
            support = effects.loc[effects.uses_matched_support]
            records = [
                [fill(_name(metric), 24), fill(_name(candidate), 18),
                 str(rows.n_applicable.count()), _number(rows.n_matched.sum()),
                 _number(rows.n_applicable.sum() - rows.n_matched.sum())]
                for (candidate, metric), rows in support.groupby(
                    ["generator", "metric"], sort=False, observed=True,
                )
            ]
            _table_pages(
                pdf, title, "Within-dataset matched support",
                "Effects for these comparisons use matched values. Counts sum the support "
                "supplied for each metric. Datasets without matched-support inputs are unscored.",
                ["Metric", "Candidate", "Datasets with counts", "Matched", "Excluded"],
                records, [0.26, 0.23, 0.19, 0.16, 0.16],
            )
        paired = report.dataset_effects.dropna(subset=["error_delta"])
        write_grid_pages(
            pdf, title, "Changes across individual datasets",
            "Each point is one matched dataset. Datasets are ordered by their change in error.",
            list(paired.groupby(["baseline", "generator", "metric"], sort=False, observed=True)),
            _draw_deltas, PAGE_WIDTH, rows=2,
        )
        if not report.by_family.empty:
            rows = [
                [
                    fill(_name(row.family), 15), fill(_name(row.metric), 20), fill(_name(row.baseline), 18),
                    fill(_name(row.generator), 18), f"{row.n_paired}/{row.n_datasets}",
                    _number(row.mean_error_delta, signed=True),
                ]
                for row in report.by_family.itertuples(index=False)
            ]
            _table_pages(
                pdf, title, "Effects by dataset family",
                "Each row averages the matched datasets within a family.",
                ["Family", "Metric", "Baseline", "Candidate", "Coverage", "Mean error change"],
                rows, [0.16, 0.19, 0.17, 0.18, 0.12, 0.18],
            )
        if not report.sensitivity.empty:
            rows = [
                [
                    fill(_name(row.rule), 30), fill(_name(row.baseline), 18), fill(_name(row.generator), 18),
                    f"{row.n_paired}/{row.n_datasets}",
                    str(row.baseline_failures), str(row.candidate_failures),
                    f"{row.cleared} / {row.appeared} / {row.persisted}",
                ]
                for row in report.sensitivity.itertuples(index=False)
            ]
            _table_pages(
                pdf, title, "Threshold sensitivity",
                "Counts use caller-defined screening rules on matched datasets. Each result is descriptive.",
                ["Rule", "Baseline", "Candidate", "Coverage", "Baseline\nfailures", "Candidate\nfailures",
                 "Cleared / new /\npersisted"],
                rows, [0.22, 0.14, 0.14, 0.09, 0.11, 0.11, 0.19],
            )
        if notes:
            write_note_pages(pdf, list(notes), report=title, heading="Benchmark methods")
    return destination
