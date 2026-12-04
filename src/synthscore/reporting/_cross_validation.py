"""PDF report for repeated-split evaluation, led by the differences between models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from .._evaluate import CrossValidationReport
from ._cv_figures import (
    _gap_plot_sections,
    _header,
    _legend,
    _paired_section,
    _plot_folds,
    _Section,
    _write_summary_table_pages,
)
from ._cv_metrics import (
    _charts,
    _gap_metrics,
    _Metric,
    _ordered,
    _relative_metric_rows,
    _score_metrics,
)
from ._distributions import pooled_tables, write_distribution_pages
from ._findings import (
    pooled_spike_details,
    spike_findings,
    write_cluster_geometry_pages,
    write_findings_pages,
    write_spike_zoom_pages,
)
from ._overview import (
    PAGE_DEFAULT,
    PAGE_DISTRIBUTIONS,
    PAGE_FIDELITY,
    PAGE_FINDINGS,
    PAGE_OVERALL,
    PAGE_RELATIVE,
    PAGE_STRUCTURAL,
    PAGE_TABLES,
    PAGE_ZOOM,
    page_title,
    question_page_order,
    uses_overall_score_folds,
    write_relative_pages,
    write_spike_fidelity_pages,
)
from ._predictive_appendix import collect_benchmark_c2st_appendix, write_c2st_appendix_pages
from ._shared import (
    COLORS,
    PAPER,
    SPECIAL_DETAIL_TABLES,
    field_spec,
    require_matplotlib,
    special_detail_notes,
    write_grid_pages,
    write_note_pages,
)
from ._structural import collect_structural_findings

# Re-exported for tests and callers that import page constants from this module.
__all__ = [
    "PAGE_DEFAULT",
    "PAGE_DISTRIBUTIONS",
    "PAGE_FIDELITY",
    "PAGE_FINDINGS",
    "PAGE_OVERALL",
    "PAGE_RELATIVE",
    "PAGE_STRUCTURAL",
    "PAGE_TABLES",
    "PAGE_ZOOM",
    "question_page_order",
    "uses_overall_score_folds",
    "write_cross_validation_report",
]


def _check_limits(
    negligible: Mapping[str, float] | None,
    report: CrossValidationReport,
) -> Mapping[str, float]:
    """Reject misspelled measures, which would otherwise be silently ignored."""
    limits = dict(negligible or {})
    known = set(report.per_fold["metric"])
    for comparison in report.folds.values():
        for runs in comparison.reports.values():
            for run in runs.values():
                known.update(
                    f"{table}.{field}"
                    for table, frame in run.details.items()
                    for field in frame.columns
                    if table not in SPECIAL_DETAIL_TABLES
                    and field_spec(field, table).show_ideal
                    and field != "retention"
                )
    if unknown := sorted(set(limits) - known):
        raise ValueError(f"unknown measures in negligible: {unknown}. Choose from {sorted(known)}.")
    if any(not np.isfinite(limit) or limit <= 0 for limit in limits.values()):
        raise ValueError("negligible limits must be positive numbers")
    return limits


def _check_comparisons(
    comparisons: Mapping[str, Sequence[str]] | None,
    names: list[str],
    references: Sequence[str],
    baseline: str | None,
) -> list[tuple[str, list[str], str | None]]:
    """Return ``(heading, compared series, baseline)`` for each question asked."""
    if unknown := sorted(set(references) - set(names)):
        raise ValueError(f"unknown reference series {unknown}")
    if comparisons is None:
        models = [name for name in names if name not in references]
        if not models:
            raise ValueError("at least one series must be a model, not a reference")
        return [("", models, baseline)]
    if baseline is not None:
        raise ValueError("with comparisons, the first series of each one is its baseline")
    if not comparisons:
        raise ValueError("comparisons must not be empty")
    result = []
    for heading, members in comparisons.items():
        members = list(members)
        if len(set(members)) < 2 or len(set(members)) != len(members):
            raise ValueError(f"comparison {heading!r} needs at least two different series")
        if unknown := sorted(set(members) - set(names)):
            raise ValueError(f"comparison {heading!r} has unknown series {unknown}")
        if clash := sorted(set(members) & set(references)):
            raise ValueError(f"comparison {heading!r} includes references {clash}")
        result.append((heading, members, members[0]))
    return result


def write_cross_validation_report(
    report: CrossValidationReport,
    path: str | Path,
    *,
    references: Sequence[str] = (),
    baseline: str | None = None,
    comparisons: Mapping[str, Sequence[str]] | None = None,
    negligible: Mapping[str, float] | None = None,
    title: str = "Synthetic Data Quality Comparison",
    skip_perfect: bool = False,
    preview_path: str | Path | None = None,
    predictive_c2st: bool | Mapping[str, object] = False,
    structural_findings: bool = True,
) -> Path:
    """Write a PDF that leads with the biggest differences between series.

    Set ``predictive_c2st=True`` to append descriptive C2ST scores for each
    benchmark fold and their summary. A config mapping can supply ``splits``
    for classifier cross-validation within each benchmark fold.

    A series is whatever you saved samples for: a model, or one model with one
    setting, such as a column order or a preprocessing choice. Every series is
    compared unless named in ``references``, such as a true-process baseline.
    References are shown beside the others but never affect any ordering.

    To ask separate questions, pass ``comparisons``, mapping a heading to two or
    more series, for example ``{"Does the indicator help?": ["v2, no indicator",
    "v2"]}``. Each one gets its own summary page and plots, ordered by its own
    differences. Vary one thing within a comparison, so a difference has one
    explanation. The first series listed is its baseline. Without
    ``comparisons``, all series that are not references form a single one.
    Asking many questions makes it more likely that some difference looks large
    by chance.

    The report leads with distributional findings (spike atoms plus fold-screened
    structural kinds when present), a two-model relative error page that
    replaces overall-score fold grids, summary tables (without spike mass/smear
    rows already shown as findings/fidelity), pooled ECDFs with signed CDF
    differences, point-mass fidelity bars, zoomed CDFs for surfaced spike atoms,
    then paired slope pages and remaining non-spike gap panels. Structural
    findings use descriptive cutoffs and overlapping-fold persistence screens;
    they add no aggregate scores and are not formal confirmations.

    The first pages are two tables, one for overall scores and one for detailed
    gaps. The error of a series is its distance from the ideal value. Each row
    compares the lowest and highest average error, shows their difference, and
    is ordered by that difference as a share of the higher error. The order does
    not show which difference matters most, since measures have different units.
    No difference is called too small by default. To say what is too small for
    your use, pass ``negligible``, mapping a measure to the smallest difference
    in its average error that matters, in its own units. Keys are score names,
    such as ``"marginal.num_ks"``, or ``"table.field"`` for detailed gaps, such
    as ``"spikes.mass_gap"``. Rows with a smaller difference are marked and
    listed last. Fold wins and ties are counted for the compared pair. Errors in
    detailed gaps are measured for each run before averaging, so runs that err in
    opposite directions do not cancel. Splits that no compared series can be
    scored on are left out of that row and its plot, which say how many remain. A
    series that alone lacks a score on a split has no finite average and counts
    as the worst. With more than two series, the
    extremes are likely to differ more. This is not a significance test. Plots
    follow the same order. Default y-axis ranges depend on what each measure is,
    and affect only how it is drawn.

    Small dots are single folds, averaged over generator seeds, and a short
    horizontal mark is their mean. There are no error bars: folds reuse rows, so
    a bar would be easy to read as an uncertainty range. Set ``baseline`` to add
    per-fold differences in the overall scores from that series. Raw generated
    values are left out, since each fold has its own target. ``skip_perfect``
    omits plots that are ideal in every fold and run. ``preview_path`` also saves
    the first page as an image.
    """
    appendix = (
        collect_benchmark_c2st_appendix(report, predictive_c2st=predictive_c2st)
        if predictive_c2st else None
    )
    pdf_pages, _ = require_matplotlib()
    everything = list(next(iter(report.folds.values())).reports)
    questions = _check_comparisons(comparisons, everything, references, baseline)
    limits = _check_limits(negligible, report)

    # A series keeps its colour on every page.
    colors = {name: COLORS[index % len(COLORS)] for index, name in enumerate(everything)}
    header = _header(report)
    notes: list[tuple[str, list[str]]] = []
    destination = Path(path)
    with pdf_pages(destination, metadata={"Title": title}) as pdf:
        pages = []
        for heading, models, base in questions:
            names = [name for name in everything if name in models or name in references]
            if heading:
                # List the series as the caller did, so the baseline comes first.
                names = [*models, *(name for name in everything if name in references)]
            pages += _write_question(
                pdf,
                report,
                title,
                heading,
                header,
                names,
                models,
                base,
                colors,
                notes,
                skip_perfect,
                limits,
                structural_findings=structural_findings,
            )
        if preview_path is not None and pages:
            pages[0].savefig(preview_path, dpi=108, facecolor=PAPER)
        write_note_pages(pdf, notes, report=title)
        if appendix is not None:
            write_c2st_appendix_pages(pdf, title, *appendix)
    return destination


def _write_question(
    pdf,
    report: CrossValidationReport,
    title: str,
    heading: str,
    header: str,
    names: list[str],
    models: list[str],
    baseline: str | None,
    colors: dict[str, str],
    notes: list[tuple[str, list[str]]],
    skip_perfect: bool,
    limits: Mapping[str, float],
    *,
    structural_findings: bool = True,
) -> list:
    """The summary page and plots for one comparison."""
    found: list[str] = []

    def with_limits(metrics: list[_Metric]) -> list[_Metric]:
        return [replace(metric, limit=limits.get(metric.key, 0.0)) for metric in metrics]

    scores = _ordered(with_limits(_score_metrics(report, names, found, skip_perfect)), models)
    gaps = _ordered(with_limits(_gap_metrics(report, names, found, skip_perfect)), models)
    total = len(report.folds)
    sections: list[_Section] = []
    if uses_overall_score_folds(len(models)):
        sections.append(_Section(PAGE_OVERALL, names, _charts(scores, total)))
    if baseline is not None:
        if all(fold.coverage is not None for fold in report.folds.values()):
            coverage = report.paired_coverage(baseline)
            coverage = coverage[coverage.generator.isin(models)].rename(
                columns={"generator": "_generator", "seed": "_seed"},
            )
            special_detail_notes("matched_metric_coverage", coverage, found)
        sections += [
            _paired_section(report, scores, other, baseline, found) for other in models if other != baseline
        ]
    sections += _gap_plot_sections(gaps, names, total)
    prefix = f"{heading}: " if heading else ""
    if found:
        notes.append((heading, list(dict.fromkeys(found))))

    pages = []
    subject = heading or PAGE_DEFAULT
    width = max(11.7, 2.2 * len(names))
    spike_details = pooled_spike_details(report, models)
    spike_items = spike_findings(spike_details, models)
    structural_items = (
        collect_structural_findings(report.folds, models) if structural_findings else []
    )
    findings = [item.as_finding() for item in spike_items] + list(structural_items)
    findings.sort(key=lambda item: (-item.severity, item.kind, item.generator, item.region or ""))
    cluster_items = [item for item in structural_items if item.kind == "cluster_geometry"]
    has_spike_details = not spike_details.empty and bool(spike_details["_generator"].isin(models).any())
    legend = _legend(report)
    tables = pooled_tables(list(report.folds.values()), names, report.target_label)

    def titled(page: str) -> str:
        return page_title(prefix, page)

    def write_relative() -> list:
        left, right = models[0], models[1]
        metrics, left_vals, right_vals = _relative_metric_rows(scores, left, right)
        return write_relative_pages(
            pdf,
            title,
            titled(PAGE_RELATIVE),
            f"{header}\n{left} vs {right}.",
            metrics,
            left,
            right,
            left_vals,
            right_vals,
            colors,
            width,
        )

    writers = {
        PAGE_FINDINGS: lambda: write_findings_pages(
            pdf,
            title,
            titled(PAGE_FINDINGS),
            header,
            findings,
            colors,
            baseline=baseline,
            width=width,
        ),
        PAGE_STRUCTURAL: lambda: write_cluster_geometry_pages(
            pdf,
            title,
            titled(PAGE_STRUCTURAL),
            f"{header}\nPooled holdout and generated rows for fold-screened "
            f"cluster-geometry findings (descriptive; not formal confirmation).",
            cluster_items,
            tables,
            colors,
            width,
        ),
        PAGE_RELATIVE: write_relative,
        PAGE_TABLES: lambda: _write_summary_table_pages(
            pdf, title, subject, header, scores, gaps, names, models, colors, total
        ),
        PAGE_DISTRIBUTIONS: lambda: write_distribution_pages(
            pdf,
            title,
            titled(PAGE_DISTRIBUTIONS),
            f"{header}\n"
            f"All splits and runs are pooled here, while scores are computed split by split. "
            f"Black: {report.target_label.lower()}. Top: ECDF. Bottom: signed CDF difference.",
            tables,
            colors,
            width,
        ),
        PAGE_FIDELITY: lambda: write_spike_fidelity_pages(
            pdf,
            title,
            titled(PAGE_FIDELITY),
            f"{header}\nSigned exact-mass and near-spike gaps by atom "
            "(replaces separate mass/retention/near-spike fold panels).",
            spike_details,
            models,
            colors,
            width,
        ),
        PAGE_ZOOM: lambda: write_spike_zoom_pages(
            pdf,
            title,
            titled(PAGE_ZOOM),
            f"{header}\n"
            f"Zoomed to surfaced atoms. Black: {report.target_label.lower()}. "
            "Lower panel: generated CDF minus target.",
            spike_items,
            tables,
            colors,
            width,
        ),
    }
    for page in question_page_order(
        n_models=len(models),
        has_findings=bool(findings),
        has_spike_details=has_spike_details,
        has_spike_findings=bool(spike_items),
        has_cluster_geometry=bool(cluster_items),
    ):
        pages += writers[page]()

    for section in sections:
        if not section.charts:
            continue
        pages += write_grid_pages(
            pdf,
            title,
            page_title(prefix, section.title),
            "\n".join(filter(None, (header, legend, section.caveat))),
            section.charts,
            lambda ax, chart, series=section.series: _plot_folds(ax, chart, series, colors),
            width,
        )
    return pages
