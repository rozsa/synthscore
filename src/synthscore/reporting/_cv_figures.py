"""Figures and table pages of the repeated-split report."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from textwrap import wrap

import numpy as np

from .._evaluate import CrossValidationReport
from .._results import summarize_folds
from ._cv_metrics import _charts, _Metric, _ModelGap, _spike_fold_metric
from ._plots import plot_paired_slopes
from ._shared import (
    COLORS,
    INK,
    MUTED,
    PAPER,
    SPIKE_FIELD_ORDER,
    Chart,
    all_ideal,
    label,
    require_matplotlib,
    set_y_scale,
    style_axis,
)

_SUMMARY_ROWS = 14


# A difference between two series is drawn against at least this share of their error.
_PAIRED_SPAN = 0.25


@dataclass(frozen=True)
class _Section:
    title: str
    series: list[str]
    charts: list[Chart]
    caveat: str = ""


def _header(report: CrossValidationReport) -> str:
    sizes = report.sizes
    groups = sizes["repeat"].nunique()
    if report.split_method == "custom":
        design = f"Tested on {len(sizes)} custom splits chosen by the user"
    else:
        folds = sizes["fold"].nunique()
        repeated = f", repeated {groups} times" if groups > 1 else ""
        balanced = ", stratified" if report.split_method == "stratified" else ""
        design = (
            f"Tested on {len(sizes)} train/test splits ({folds}-fold cross-validation{repeated}{balanced})"
        )
    if report.target == "true_process":
        target = f"about {sizes['n_target'].median():,.0f} samples from the true process"
        caution = ""
    else:
        target = f"the held-out rows, about {sizes['n_target'].median():,.0f}"
        caution = " A closer fit to this holdout can occur by chance."
    return (
        f"{design}. Each uses about {sizes['n_train'].median():,.0f} rows to train and "
        f"{sizes['n_holdout'].median():,.0f} to test.\n"
        f"Each split's generated data is compared with {target}.{caution}"
    )


def _legend(report: CrossValidationReport) -> str:
    runs = len(next(iter(next(iter(report.folds.values())).reports.values())))
    averaged = f" (average of {runs} runs)" if runs > 1 else ""
    return (
        f"Small dot: one test split{averaged}. Horizontal mark: average. "
        "Won: test splits with the lower error. "
        "Paired pages use slope lines between the baseline and the compared series."
    )


def _plot_folds(ax, chart: Chart, names: list[str], colors: dict[str, str]) -> None:
    """Fold dots with a mean mark, or a paired slope when ``chart.baseline`` is set."""
    if chart.paired and chart.baseline is not None and "baseline_value" in chart.data.columns:
        other = names[0] if names else next(iter(chart.data["generator"]), "")
        points = chart.data.sort_values(["repeat", "fold"])
        plot_paired_slopes(
            ax,
            title=chart.title,
            note=chart.note,
            left_name=chart.baseline,
            right_name=other,
            left_values=points["baseline_value"].to_numpy(dtype=float),
            right_values=points["value"].to_numpy(dtype=float),
            left_color=colors.get(chart.baseline, MUTED),
            right_color=colors.get(other, COLORS[0]),
            min_span=chart.min_span,
        )
        return
    style_axis(ax, chart.title, chart.note, chart.line)
    means = summarize_folds(chart.data, ["generator"]).set_index("generator")["mean"]
    extent = [*chart.include] if chart.line is None else [*chart.include, chart.line.level]
    labels: list[tuple[float, float, str, str]] = []
    for x, name in enumerate(names):
        # Soft column behind each series so sparse dots still read as a group.
        ax.axvspan(x - 0.38, x + 0.38, color=colors[name], alpha=0.05, zorder=0, lw=0)
        points = chart.data.loc[chart.data["generator"] == name]
        values = points["value"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            ax.text(x, 0.35, "No result", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
            continue
        offsets = np.linspace(-0.16, 0.16, values.size) if values.size > 1 else np.array([0.0])
        ax.plot(
            x + offsets, values, "o", ms=4.8, alpha=0.72, color=colors[name], mew=0.5, mec=PAPER, zorder=3
        )
        extent += [values.min(), values.max()]
        if np.isfinite(means[name]):
            mean = float(means[name])
            # Short mean stroke across the column; not a full-width guide.
            ax.plot(
                [x - 0.28, x + 0.28],
                [mean, mean],
                color=colors[name],
                lw=2.4,
                solid_capstyle="round",
                zorder=4,
            )
            text = f"{mean:.3g}"
            anchor = mean
        else:
            text = f"finite in {values.size} of {len(points)} splits"
            anchor = float(values.max())
        labels.append((x, anchor, text, colors[name]))
    # Each win count sits under its own name, so long names need not be repeated.
    ticks = [
        "\n".join(wrap(name, 22)) + (f"\nwon {chart.wins[name]}" if name in chart.wins else "")
        for name in names
    ]
    ax.set_xticks(range(len(names)), ticks)
    ax.set_xlim(-0.55, len(names) - 0.45)
    set_y_scale(ax, extent, chart.scale, min_span=chart.min_span, highest=chart.highest)
    bottom, top = ax.get_ylim()
    span = top - bottom or 1.0
    # Keep labels inside the axes (under the title/note), not in the masthead band.
    extra = 0.12 * span
    ax.set_ylim(bottom - 0.06 * span, top + extra)
    bottom, top = ax.get_ylim()
    span = top - bottom or 1.0
    for x, anchor, text, color in labels:
        # Place the label on the side of the mean with more room.
        above = anchor < bottom + 0.5 * span
        ax.annotate(
            text,
            (x, anchor),
            xytext=(0, 8 if above else -8),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=7.5,
            color=color,
            weight="bold",
            zorder=5,
            bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.5, "alpha": 0.92},
        )


_FAMILY_ORDER = (
    "numerical",
    "quantiles",
    "tails",
    "asymmetry",
    "spikes",
    "groups",
    "categorical",
    "pairs",
    "copies",
    "grids",
)


_FAMILY_TITLES = {
    "numerical": "Column shape gaps",
    "quantiles": "Percentile gaps",
    "tails": "Tail share gaps",
    "asymmetry": "Asymmetry gaps",
    "spikes": "Spike atoms: frequency, retention, near-spike, and leakage",
    "groups": "Conditional group gaps",
    "categorical": "Category gaps",
    "pairs": "Pair association gaps",
    "copies": "Copy-rate gaps",
    "grids": "Grid gaps",
}


def _gap_plot_sections(
    gaps: list[tuple[_Metric, _ModelGap | None]],
    names: list[str],
    total: int,
) -> list[_Section]:
    """Keep related diagnostics together; do not scatter a spike family by effect size."""
    by_family: dict[str, list[tuple[_Metric, _ModelGap | None]]] = {}
    for item in gaps:
        if _spike_fold_metric(item[0]):
            continue
        by_family.setdefault(item[0].family or "other", []).append(item)
    caveat = "Dots: fold averages. Spike mass/near-spike/retention: see fidelity pages."
    sections = []
    seen = set()
    for family in [*_FAMILY_ORDER, *sorted(by_family)]:
        if family in seen or family not in by_family:
            continue
        seen.add(family)
        items = by_family[family]
        if family == "spikes":
            items = sorted(
                items,
                key=lambda item: (
                    item[0].bundle,
                    SPIKE_FIELD_ORDER.get(item[0].key.rsplit(".", 1)[-1], 99),
                    item[0].name,
                ),
            )
        if not items:
            continue
        # Other families keep the difference ranking from ``_ordered``.
        title = _FAMILY_TITLES.get(family, f"{label(family)} gaps")
        if family == "spikes":
            title = "Spike leakage and remaining atom diagnostics"
        sections.append(_Section(title, names, _charts(items, total), caveat))
    return sections


def _paired_section(
    report: CrossValidationReport,
    scores: list[tuple[_Metric, _ModelGap | None]],
    other: str,
    baseline: str,
    notes: list[str],
) -> _Section:
    """Per-split paired slopes for each overall score, in the order of the score plots."""
    differences = report.paired(baseline)
    by_label = {
        label(name): rows
        for name, rows in differences.loc[differences["generator"] == other].groupby("metric", sort=False)
    }
    charts = []
    for metric, _ in scores:
        points = by_label.get(metric.name)
        if points is None or points.empty:
            continue
        if points["error_delta"].isna().all():
            continue
        if all_ideal(points["error_delta"], 0.0):
            notes.append(f"{other} and {baseline} / {metric.name}: same result on every split")
            continue
        typical = metric.errors.loc[metric.errors["generator"].isin([other, baseline]), "value"]
        typical = typical[np.isfinite(typical)]
        charts.append(
            Chart(
                metric.chart.title,
                f"Each line is one split. Left: {baseline}. Right: {other}.",
                points[["generator", "repeat", "fold", "value", "baseline_value", "error_delta"]],
                scale="data",
                paired=True,
                baseline=baseline,
                min_span=_PAIRED_SPAN
                * max(float(typical.mean()) if len(typical) else 0.0, metric.chart.min_span),
            )
        )
    return _Section(f"{other} compared with {baseline}", [other], charts)


def _summary_figure(
    title: str,
    subject: str,
    header: str,
    ranked: list[tuple[_Metric, _ModelGap]],
    identical: int,
    names: list[str],
    models: list[str],
    colors: dict[str, str],
    total: int,
):
    """A table of one kind of metric, sorted by percentage difference."""
    _, figure_type = require_matplotlib()
    # Each series beyond three gets its own column, so headings never collide.
    base, extra = 13.0, 1.3 * max(0, len(names) - 3)
    width = base + extra
    figure = figure_type(figsize=(width, 8.3), facecolor=PAPER)

    def across(x, *, after_series=False):
        """Keep the layout's inches fixed while the series columns take the extra width."""
        return (x * base + (extra if after_series else 0)) / width

    def write(x, y, text, **options):
        figure.text(x, y, text, **{"fontsize": 8.5, "color": INK, "va": "center", **options})

    left = across(0.04)
    write(left, 0.975, title, fontsize=9, color=MUTED)
    write(left, 0.93, subject, fontsize=17, weight="bold")
    write(left, 0.86, header, fontsize=9, color=MUTED, linespacing=1.5)
    shown = ranked[:_SUMMARY_ROWS]
    if not shown:
        write(left, 0.797, "These give the same result on every measure.", fontsize=10, weight="bold")

    spacing = (extra + 0.2 * base) / max(1, len(names) - 1)
    columns = [(0.45 * base + spacing * index) / width for index in range(len(names))]
    top = 0.74
    write(
        across(0.36),
        top + 0.047,
        "Average error, with test splits won in brackets",
        fontsize=8.5,
        color=MUTED,
    )
    write(left, top, "Measure", weight="bold")
    for x, name in zip(columns, names, strict=True):
        shade = colors[name] if name in models else MUTED
        heading = "\n".join(wrap(name, 13)) + ("" if name in models else "\n(reference)")
        write(x, top, heading, ha="right", weight="bold", color=shade)
    winner_x, difference_x, percent_x = (across(x, after_series=True) for x in (0.69, 0.865, 0.945))
    write(winner_x, top, "Lower average\nerror", weight="bold")
    write(difference_x, top, "Error\ndifference", ha="right", weight="bold")
    write(percent_x, top, "Lower\nerror by", ha="right", weight="bold")

    for row, (metric, gap) in enumerate(shown):
        y = 0.683 - row * 0.039
        used = f" [{gap.splits}/{total} splits]" if gap.splits < total else ""
        room = 56 - len(used)
        shown_name = metric.chart.title
        name_text = (shown_name if len(shown_name) <= room else shown_name[: room - 1] + "…") + used
        write(left, y, name_text)
        texts = {
            name: "none" if np.isnan(gap.errors.get(name, np.nan)) else f"{gap.errors[name]:.3g}"
            for name in names
        }
        wins = gap.split_wins()
        for x, name in zip(columns, names, strict=True):
            cell = f"{texts[name]}  ({wins[name]})" if name in wins else texts[name]
            write(x, y, cell, ha="right", color=INK if name in models else MUTED)
        # Do not name a winner when the two printed errors look the same.
        tie = texts[gap.better] == texts[gap.worse]
        if gap.negligible:
            write(winner_x, y, "under your limit", color=MUTED)
        else:
            write(
                winner_x,
                y,
                "about equal" if tie else gap.better,
                weight="normal" if tie else "bold",
                color=MUTED if tie else colors[gap.better],
            )
        write(difference_x, y, "no result" if gap.missing else f"{gap.difference:.2g}", ha="right")
        write(percent_x, y, gap.percent_text(), ha="right")

    foot = [
        "Error: each run's distance from a perfect result (a gap of 0, or a ratio of 1), averaged.",
        'Rows are sorted by "Lower error by". Tied splits count for neither side.',
    ]
    if any(gap.splits < total for _, gap in shown):
        foot.append("[k/n splits]: the row uses only the splits that a compared series could be scored on.")
    limits = [f"{metric.name} {metric.limit:g}" for metric, gap in shown if gap.negligible]
    if limits:
        foot += wrap(f"Under your limits: {'; '.join(limits)}.", 170)
    if len(models) > 2:
        foot.append("Each row compares the lowest and highest average error.")
    hidden = len(ranked) - len(shown)
    if hidden:
        foot.append(f"{hidden} more rows are not listed.")
    if identical:
        foot.append(f"Identical results, not listed: {identical}.")
    for index, line in enumerate(foot):
        write(left, 0.105 - index * 0.022, line, fontsize=8, color=MUTED)
    return figure


def _write_summary_table_pages(
    pdf,
    report_title: str,
    subject: str,
    header: str,
    scores: list[tuple[_Metric, _ModelGap | None]],
    gaps: list[tuple[_Metric, _ModelGap | None]],
    names: list[str],
    models: list[str],
    colors: Mapping[str, str],
    total: int,
) -> list:
    """Lowercase table pages; kept distinct from PAGE_OVERALL fold grids."""
    pages = []
    for kind, ordered in (("overall scores", scores), ("detailed gaps", gaps)):
        listed = [item for item in ordered if item[1] and item[0].summarize]
        if not listed:
            continue
        ranked = [item for item in listed if not item[1].identical]
        summary = _summary_figure(
            report_title,
            f"{subject}: {kind}",
            header,
            ranked,
            len(listed) - len(ranked),
            names,
            models,
            colors,
            total,
        )
        pdf.savefig(summary)
        pages.append(summary)
    return pages
