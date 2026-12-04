"""Render comparison scores and diagnostics as a PDF."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from textwrap import wrap
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .._compare import ComparisonReport
from .._results import SCORES
from ..schema import TableSchema
from ._distributions import pooled_tables, write_distribution_pages
from ._predictive_appendix import collect_c2st_appendix, write_c2st_appendix_pages
from ._shared import (
    COLORS,
    INK,
    ROW_KEYS,
    SPECIAL_DETAIL_TABLES,
    SPIKE_ROLE_FIELDS,
    Chart,
    Field,
    Line,
    column_spreads,
    field_note,
    field_spec,
    field_title,
    gap_span,
    label,
    rank_charts,
    require_matplotlib,
    row_context,
    score_note,
    score_span,
    score_title,
    set_y_scale,
    special_detail_notes,
    style_axis,
    target_noun,
    write_grid_pages,
    write_note_pages,
)


def _shared_value(rows: pd.DataFrame, field: str, names: set[str]) -> float | None:
    """Return the field's value if every series has it and all runs agree."""
    if set(rows["_generator"]) != names:
        return None
    values = rows[field].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or not np.allclose(values, values[0], rtol=1e-12, atol=0):
        return None
    return float(values[0])


def _holdout_references(rows: pd.DataFrame, table: str, names: set[str]) -> dict[str, float]:
    """Map generated fields to the holdout value they share in every run."""
    references = {}
    for generated in rows.columns:
        holdout = field_spec(generated, table).holdout
        if holdout is not None and holdout in rows and rows[generated].notna().any():
            value = _shared_value(rows, holdout, names)
            if value is not None:
                references[generated] = value
    return references


def _omit_reason(
    rows: pd.DataFrame,
    field: str,
    spec: Field,
    reference: float | None,
    names: set[str],
    target: str,
) -> str | None:
    """Say why a diagnostic plot adds nothing, or return None to keep it."""
    if spec.judgement is not None:
        # Check raw values: signed gaps can average to zero without being perfect.
        ideal = set(rows["_generator"]) == names and rows[field].eq(spec.ideal).fillna(False).all()
        return "Perfect in every run." if ideal else None
    value = _shared_value(rows, field, names)
    if value is None:
        return None
    # A constant generated value still matters unless it matches the holdout.
    matches = reference is not None and np.isclose(value, reference, rtol=1e-12, atol=0)
    if spec.holdout is not None and not matches:
        return None
    if value == 0:
        return "Zero in every run."
    description = f"Matches the {target_noun(target)}" if matches else "Same value"
    return f"{description} in every run: {value:g}"


def _score_charts(report: ComparisonReport, notes: list[str], skip_perfect: bool) -> list[Chart]:
    charts = []
    for name, rows in report.summary.groupby("metric", sort=False):
        score, title = SCORES[name], label(name)
        if skip_perfect and rows["n_undefined"].eq(0).all() and rows["worst"].eq(score.ideal).all():
            notes.append(f"Overall scores / {title}: perfect in every run.")
            continue
        note = score_note(name)
        charts.append(
            Chart(
                score_title(name, score.better),
                note,
                rows.set_index("generator"),
                min_span=score_span(name),
                highest=score.bounds[1],
            )
        )
    return charts


def _holdout_label(rows: pd.DataFrame, names: set[str], target: str) -> str:
    # Narrow lines keep the label inside the right page margin.
    text = "Observed\nholdout" if target == "holdout" else "Target\nsample"
    if "n_valid_real" in rows and (count := _shared_value(rows, "n_valid_real", names)) is not None:
        text += f"\n(n={count:.0f})"
    return text


def _run_summary(rows: pd.DataFrame, field: str) -> pd.DataFrame:
    """Each series' mean and standard deviation across runs."""
    return rows.groupby("_generator", sort=False)[field].agg(
        mean=lambda v: v.dropna().to_numpy().mean() if v.count() else np.nan,
        std=lambda v: v.std() if np.isfinite(v.dropna()).all() else np.nan,
    )


def _detail_chart(
    title: str,
    note: str,
    summary: pd.DataFrame,
    spec: Field,
    holdout: Line | None,
    min_span: float,
) -> Chart:
    """Choose the note and reference line. A holdout line wins over an ideal."""
    line = holdout
    if line is None and spec.show_ideal:
        line = Line("Perfect", spec.ideal, measured=False)
    return Chart(title, note, summary, line, spec.scale, min_span=min_span)


def _detail_charts(
    name: str,
    table: pd.DataFrame,
    names: set[str],
    notes: list[str],
    skip_perfect: bool,
    target: str,
    spreads: dict,
) -> list[Chart]:
    charts = []
    if name in SPECIAL_DETAIL_TABLES:
        special_detail_notes(name, table, notes)
        return charts
    if name not in ROW_KEYS:
        raise ValueError(f"Unregistered diagnostic detail table: {name}")
    keys = ROW_KEYS[name]
    if name == "pairs" and {"association_status", "abs_diff"} <= set(table.columns):
        penalized = table["association_status"].eq("undefined_synth") & table["abs_diff"].notna()
        if penalized.any():
            notes.append("For some pairs, the report used zero for an undefined generated association.")
    for key, rows in table.groupby(keys if len(keys) > 1 else keys[0], dropna=False, sort=False):
        context = row_context(name, key)
        excluded = [*keys, "_generator"]
        if name == "pairs":
            excluded.extend(["legacy_abs_diff", "defined_abs_diff"])
        fields = rows.columns.difference(excluded, sort=False)
        # A shared holdout value becomes a line on the generated plot. A holdout
        # value that varies keeps its own plot.
        references = _holdout_references(rows, name, names)
        merged = {field_spec(field, name).holdout for field in references}
        # Copy checks always compare with held-out rows, whatever the target is.
        holdout_label = _holdout_label(rows, names, "holdout" if name == "copies" else target)
        for field in fields:
            if field in merged:
                continue
            title = field_title(name, field, target)
            # Keep the atom on spike role plots so frequency/retention/leakage stay linked.
            shown = f"{title} · {context}" if name == "spikes" and field in SPIKE_ROLE_FIELDS else title
            path = f"{label(name)} / {context} / {title}"
            if is_bool_dtype(rows[field]) or not is_numeric_dtype(rows[field]):
                for generator, values in rows.groupby("_generator", sort=False)[field]:
                    observed = ", ".join(sorted({str(value) for value in values}))
                    notes.append(f"{path} · {generator} · {observed}")
                continue
            spec, reference = field_spec(field, name), references.get(field)
            if skip_perfect and (reason := _omit_reason(rows, field, spec, reference, names, target)):
                notes.append(f"{path} · {reason}")
                continue
            holdout = None if reference is None else Line(holdout_label, reference, measured=True)
            charts.append(
                _detail_chart(
                    shown,
                    field_note(context, field, spec, table=name),
                    _run_summary(rows, field),
                    spec,
                    holdout,
                    gap_span(name, field, key[0] if isinstance(key, tuple) else key, spreads),
                )
            )
    return charts


def _sections(
    report: ComparisonReport,
    notes: list[str],
    *,
    skip_perfect: bool,
) -> Iterator[tuple[str, list[Chart]]]:
    yield "Overall scores", _score_charts(report, notes, skip_perfect)
    if report.coverage_paired is not None and not report.coverage_paired.empty:
        paired = report.coverage_paired.rename(columns={"generator": "_generator", "seed": "_seed"})
        special_detail_notes("matched_metric_coverage", paired, notes)
    tables: dict[str, list[pd.DataFrame]] = {}
    for generator, runs in report.reports.items():
        for seed, run in runs.items():
            for name, frame in run.details.items():
                tables.setdefault(name, [])
                if not frame.empty:
                    tables[name].append(
                        frame.assign(
                            _generator=generator, **({"_seed": seed} if name in SPECIAL_DETAIL_TABLES else {})
                        )
                    )
    for name, frames in tables.items():
        if not frames:
            notes.append(f"{label(name)} has no applicable rows.")
            continue
        table = pd.concat(frames, ignore_index=True)
        if name in SPECIAL_DETAIL_TABLES:
            special_detail_notes(name, table, notes)
            continue
        if name == "strong_summary" and table["n_strong"].eq(0).all():
            reason = (
                "No column pairs to evaluate."
                if table["n_pairs"].eq(0).all()
                else ("No column pairs meet the strong-association thresholds.")
            )
            notes.append(f"Strong Pairs · {reason}")
            continue
        heading = {
            "spikes": "Spike atoms: frequency, retention, near-spike, and leakage",
        }.get(name, label(name))
        yield (
            heading,
            _detail_charts(
                name,
                table,
                set(report.reports),
                notes,
                skip_perfect,
                report.target,
                column_spreads(tables.get("numerical", [])),
            ),
        )


def _plot(ax, chart: Chart, names: list[str]) -> None:
    style_axis(ax, chart.title, chart.note, chart.line)
    values = chart.data.reindex(names)[["mean", "std"]]
    extent = [] if chart.line is None else [chart.line.level]
    for x, (mean, sd) in enumerate(values.itertuples(index=False, name=None)):
        if not np.isfinite(mean):
            text = "Unavailable" if pd.isna(mean) else f"{mean:g}"
            ax.text(x, 0.35, text, ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
            continue
        spread = sd if pd.notna(sd) else 0
        extent += [mean - spread, mean + spread]
        ax.errorbar(x, mean, yerr=spread, fmt="D", ms=4, capsize=4, color=COLORS[x % len(COLORS)])
        text = f"{mean:.3g} ± {sd:.2g}" if pd.notna(sd) else f"{mean:.3g}"
        ax.annotate(
            text,
            (x, mean + spread),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        )
    ax.set_xticks(range(len(names)), ["\n".join(wrap(name, 14)) for name in names])
    ax.set_xlim(-0.55, len(names) - 0.45)
    set_y_scale(ax, extent, chart.scale, min_span=chart.min_span, highest=chart.highest)


def _statistics(chart: Chart, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    values = chart.data.reindex(names)
    return values["mean"].to_numpy(), values["std"].to_numpy()


def write_comparison_report(
    report: ComparisonReport,
    path: str | Path,
    *,
    title: str = "Synthetic Data Quality Comparison",
    skip_perfect: bool = False,
    schema: TableSchema | None = None,
    predictive_c2st: bool | Mapping[str, Any] = False,
) -> Path:
    """Write aggregate scores and diagnostic plots from a comparison result.

    A real or simulated baseline can be included as a named series in the
    comparison. The report starts with each column's target and generated
    distributions, drawn over each other, with all runs pooled. In the later
    plots, error bars show one sample standard deviation across runs.
    Within each section, plots are ordered by the gap between series relative to
    that spread, so the largest differences come first.
    Set skip_perfect to omit score and gap plots whose values are ideal in
    every run. It also omits other diagnostic plots that share one value across
    all runs. A generated value is omitted only if it matches the holdout.
    Install the reporting extra to render PDFs.

    Set ``predictive_c2st=True`` (or a config mapping) to append an experimental
    C2ST page. Uses ``report.schema`` when ``schema`` is omitted. Defaults stay
    off. AUC is shown; p-values only when the mapping requests permutations and
    the dependence guard allows. Include ``splits`` in the config mapping to share
    a classifier fold plan across generator samples.
    """
    if predictive_c2st and schema is None and report.schema is None:
        raise ValueError("predictive_c2st appendix requires schema=... or report.schema")
    pdf_pages, _ = require_matplotlib()
    names = list(report.reports)
    destination = Path(path)
    notes: list[str] = []
    width = max(11.7, 1.45 * len(names))
    with pdf_pages(destination, metadata={"Title": title}) as pdf:
        tables = pooled_tables([report], names, report.target_label)
        write_distribution_pages(
            pdf,
            title,
            "Distributions of each column",
            f"All runs pooled. Black: {report.target_label.lower()}.",
            tables,
            {name: COLORS[index % len(COLORS)] for index, name in enumerate(names)},
            width,
        )
        for section, charts in _sections(report, notes, skip_perfect=skip_perfect):
            available = []
            for chart in charts:
                if chart.data["mean"].notna().any():
                    available.append(chart)
                else:
                    note = chart.note.replace("\n", ". ") or "No defined values"
                    notes.append(f"{section} / {chart.title}: not available ({note})")
            write_grid_pages(
                pdf,
                title,
                section,
                "Diamond: average of the runs. Bar: standard deviation across runs.\n"
                "Plots where the series differ most come first.",
                rank_charts(available, partial(_statistics, names=names)),
                lambda ax, chart: _plot(ax, chart, names),
                width,
            )
        if predictive_c2st:
            scores, c2st_notes = collect_c2st_appendix(
                report, schema=schema, predictive_c2st=predictive_c2st,
            )
            write_c2st_appendix_pages(pdf, title, scores, c2st_notes)
        write_note_pages(pdf, notes, report=title)
    return destination
