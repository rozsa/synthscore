"""PDF report for repeated-split evaluation, led by the differences between models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from textwrap import wrap

import numpy as np
import pandas as pd

from .._evaluate import CrossValidationReport
from .._results import SCORES, summarize_folds
from ._distributions import pooled_tables, write_distribution_pages
from ._findings import (
    pooled_spike_details,
    spike_findings,
    write_cluster_geometry_pages,
    write_findings_pages,
    write_spike_zoom_pages,
)
from ._structural import collect_structural_findings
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
from ._plots import plot_paired_slopes
from ._shared import (
    COLORS,
    INK,
    MUTED,
    PAPER,
    ROW_KEYS,
    SPECIAL_DETAIL_TABLES,
    SPIKE_FIELD_ORDER,
    SPIKE_ROLE_FIELDS,
    Chart,
    Line,
    all_ideal,
    column_spreads,
    field_note,
    field_spec,
    field_title,
    gap_span,
    label,
    require_matplotlib,
    row_context,
    score_note,
    score_span,
    score_title,
    set_y_scale,
    special_detail_notes,
    style_axis,
    write_grid_pages,
    write_note_pages,
)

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

# Fold scatter panels for these are replaced by diverging bar fidelity pages.
_SPIKE_DIVERGING_FIELDS = frozenset({"mass_gap", "smear_gap", "retention"})

_SCORE_CAVEATS = {
    "per_input.crps": "Even a perfect model scores above 0",
    "per_input.atom_error": "Even a perfect model scores above 0",
}
_SUMMARY_ROWS = 14
# A difference between two series is drawn against at least this share of their error.
_PAIRED_SPAN = 0.25


@dataclass(frozen=True)
class _ModelGap:
    """How the models with the lowest and highest average error differ on one metric."""

    percent: float  # how much lower the better error is, as a share of the worse one
    better: str
    worse: str
    errors: dict[str, float]  # mean distance from the ideal, for every series
    wins: int  # folds where ``better`` had the smaller error
    losses: int  # folds where ``worse`` had the smaller error
    folds: int  # folds compared, including ties
    pair: tuple[str, str]  # the two names in the order the caller listed them
    missing: bool = False  # ``worse`` has no finite average
    difference: float = 0.0  # ``worse`` average error minus ``better``
    negligible: bool = False  # the difference is under the caller's limit
    splits: int = 0  # splits that at least one compared model could be scored on

    def split_wins(self) -> dict[str, int]:
        counts = {self.better: self.wins, self.worse: self.losses}
        return {name: counts[name] for name in self.pair}

    @property
    def tied(self) -> int:
        return self.folds - self.wins - self.losses

    @property
    def identical(self) -> bool:
        return self.percent == 0 and self.wins == self.losses == 0

    def percent_text(self) -> str:
        if self.missing:
            return "no result"
        if 0 < self.percent < 0.01:
            return "under 1%"
        return f"{self.percent:.0%}"

    def note(self) -> str:
        """What the win counts under the names do not show. Often empty."""
        if self.identical:
            return "Same result on every split"
        parts = [f"Tied splits: {self.tied}"] if self.tied else []
        if self.negligible:
            parts.append("Difference is under your limit")
        return ". ".join(parts)


@dataclass(frozen=True, eq=False)
class _Metric:
    chart: Chart
    errors: pd.DataFrame  # generator, repeat, fold, value: distance from the ideal
    name: str  # how the summary page refers to it
    summarize: bool = True
    key: str = ""  # how the caller refers to it, such as "spikes.mass_gap"
    limit: float = 0.0  # differences under this do not matter to the caller
    family: str = ""  # detail table, such as "spikes"
    bundle: str = ""  # shared context within a family, such as "payout exactly 0"


def _scorable(errors: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Drop the splits that none of the compared models can be scored on.

    A split where only some of them lack a value stays, and counts against those.
    """
    shown = errors.loc[errors["generator"].isin(models) & errors["value"].notna()]
    usable = pd.MultiIndex.from_frame(shown[["repeat", "fold"]])
    return errors[pd.MultiIndex.from_frame(errors[["repeat", "fold"]]).isin(usable)]


def _model_gap(
    errors: pd.DataFrame,
    models: Sequence[str],
    limit: float = 0.0,
) -> _ModelGap | None:
    """Compare the models with the lowest and highest average error, fold by fold."""
    errors = _scorable(errors, models)
    if errors.empty:
        return None
    wide = errors.pivot(index=["repeat", "fold"], columns="generator", values="value")
    wide = wide.reindex(columns=pd.unique(errors["generator"]).tolist())
    # Averaged like the plot mean marks. The long form keeps a missing split as NaN.
    long = wide.reset_index().melt(["repeat", "fold"], var_name="generator", value_name="value")
    means = summarize_folds(long, ["generator"]).set_index("generator")["mean"].to_dict()
    shown = [name for name in models if name in wide]
    if len(shown) < 2:
        return None
    # A model without an average counts as the worst.
    ranked = {name: np.inf if np.isnan(means[name]) else means[name] for name in shown}
    ordered = sorted(shown, key=ranked.get)
    better, worse = ordered[0], ordered[-1]
    a, b = wide[better].to_numpy(dtype=float), wide[worse].to_numpy(dtype=float)
    # With three or more models, these two can both lack a split that another has.
    defined = ~(np.isnan(a) & np.isnan(b))
    # An undefined score beside a defined one counts as the worse of the two.
    a, b = (np.where(np.isnan(v), np.inf, v)[defined] for v in (a, b))
    same = (a == b) | np.isclose(a, b, rtol=1e-12, atol=0)
    low, high = ranked[better], ranked[worse]
    missing = bool(np.isinf(high) and not np.isinf(low))
    if missing:
        percent = 1.0
    elif low == high or np.isclose(low, high, rtol=1e-12, atol=0):
        percent = 0.0
    else:
        percent = float((high - low) / high)
    pair = tuple(name for name in shown if name in (better, worse))
    difference = 0.0 if percent == 0 else float(high - low)
    return _ModelGap(
        percent,
        better,
        worse,
        means,
        int((a < b)[~same].sum()),
        int((b < a)[~same].sum()),
        int(a.size),
        pair,
        missing,
        difference,
        negligible=bool(difference < limit),
        splits=len(wide),
    )


def _ordered(metrics: list[_Metric], models: Sequence[str]) -> list[tuple[_Metric, _ModelGap | None]]:
    """Largest percentage difference first, then those under the caller's limits.

    References do not count. Each plot shows the same splits as its table row.
    """
    paired = []
    for metric in metrics:
        gap = _model_gap(metric.errors, models, metric.limit)
        if gap is not None:
            usable = _scorable(metric.errors, models)[["repeat", "fold"]]
            shown = metric.chart.data.merge(usable.drop_duplicates(), on=["repeat", "fold"])
            metric = replace(metric, chart=replace(metric.chart, data=shown))
        paired.append((metric, gap))

    def key(item: tuple[_Metric, _ModelGap | None]) -> tuple[bool, bool, float]:
        gap = item[1]
        return (True, True, 0.0) if gap is None else (False, gap.negligible, -gap.percent)

    return sorted(paired, key=key)


def _charts(ordered: list[tuple[_Metric, _ModelGap | None]], total: int) -> list[Chart]:
    charts = []
    for metric, gap in ordered:
        if gap is None:
            charts.append(metric.chart)
            continue
        used = f"Uses {gap.splits} of {total} splits" if gap.splits < total else ""
        note = "\n".join(filter(None, (metric.chart.note, gap.note(), used)))
        wins = {} if gap.identical else gap.split_wins()
        charts.append(replace(metric.chart, note=note, wins=wins))
    return charts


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


def _distance(points: pd.DataFrame, ideal: float) -> pd.DataFrame:
    return points.assign(value=(points["value"] - ideal).abs())


def _run_average(rows: pd.DataFrame, field: str) -> pd.DataFrame:
    """Average a diagnostic over the runs of each series and split."""
    return (
        rows.groupby(["_generator", "repeat", "fold"], sort=False)[field]
        .agg(lambda v: v.to_numpy(dtype=float).mean())
        .reset_index()
        .rename(columns={"_generator": "generator", field: "value"})
    )


def _score_metrics(
    report: CrossValidationReport,
    names: Sequence[str],
    notes: list[str],
    skip_perfect: bool,
) -> list[_Metric]:
    metrics = []
    shown = report.per_fold.loc[report.per_fold["generator"].isin(names)]
    for name, points in shown.groupby("metric", sort=False):
        score = SCORES[name]
        if points["value"].isna().all():
            notes.append(f"Overall scores / {label(name)}: not available for this data")
        elif skip_perfect and all_ideal(points["value"], score.ideal):
            notes.append(f"Overall scores / {label(name)}: perfect on every split")
        else:
            note = score_note(name, caveat=_SCORE_CAVEATS.get(name, ""))
            chart = Chart(
                score_title(name, score.better),
                note,
                points,
                min_span=score_span(name),
                highest=score.bounds[1],
            )
            metrics.append(_Metric(chart, _distance(points, score.ideal), label(name), key=name))
    return metrics


def _gap_metrics(
    report: CrossValidationReport,
    names: Sequence[str],
    notes: list[str],
    skip_perfect: bool,
) -> list[_Metric]:
    """Signed gaps and retention stay comparable although each fold has its own target."""
    tables: dict[str, list[pd.DataFrame]] = {}
    for (repeat, fold), comparison in report.folds.items():
        for generator, runs in comparison.reports.items():
            if generator not in names:
                continue
            for seed, run in runs.items():
                for name, frame in run.details.items():
                    if not frame.empty:
                        tables.setdefault(name, []).append(
                            frame.assign(
                                _generator=generator,
                                repeat=repeat,
                                fold=fold,
                                **({"_seed": seed} if name in SPECIAL_DETAIL_TABLES else {}),
                            )
                        )
    metrics = []
    spreads = column_spreads(tables.get("numerical", []))
    for name, frames in tables.items():
        table = pd.concat(frames, ignore_index=True)
        if name in SPECIAL_DETAIL_TABLES:
            special_detail_notes(name, table, notes)
            continue
        if name not in ROW_KEYS:
            raise ValueError(f"Unregistered diagnostic detail table: {name}")
        keys = ROW_KEYS[name]
        fields = {field: spec for field in table.columns if (spec := field_spec(field, name)).show_ideal}
        if not fields:
            continue
        for key, rows in table.groupby(keys if len(keys) > 1 else keys[0], dropna=False, sort=False):
            context = row_context(name, key)
            for field, spec in fields.items():
                title = field_title(name, field, report.target)
                # Spike role plots carry the atom in the title so the family stays readable.
                shown = f"{title} · {context}" if name == "spikes" and field in SPIKE_ROLE_FIELDS else title
                path = f"{label(name)} / {context} / {title}"
                if rows[field].isna().all():
                    notes.append(f"{path}: not available")
                    continue
                if skip_perfect and all_ideal(rows[field], spec.ideal):
                    notes.append(f"{path}: perfect on every split")
                    continue
                points = _run_average(rows, field)
                # Measured run by run, so that errors in opposite directions do not cancel.
                distances = _run_average(rows.assign(**{field: (rows[field] - spec.ideal).abs()}), field)
                found = len(points[["repeat", "fold"]].drop_duplicates())
                note = field_note(context, field, spec, table=name)
                if found < len(report.folds):
                    note += f" (only in {found} of {len(report.folds)} splits)"
                # One column's values at 0 and at 1,000, say, share one y-axis, so
                # that their gaps can be compared by eye. Percentile gaps are in
                # the column's units, so only the same column is shared.
                column = key[0] if isinstance(key, tuple) else key
                same_unit = table[table[keys[0]] == column] if len(keys) > 1 else rows
                per_split = same_unit.groupby(["_generator", "repeat", "fold", *keys[1:]])[field]
                averages = per_split.agg(lambda v: v.to_numpy(dtype=float).mean())
                finite = averages[np.isfinite(averages)]
                chart = Chart(
                    shown,
                    note,
                    points,
                    Line("Perfect", spec.ideal, measured=False),
                    spec.scale,
                    min_span=gap_span(name, field, column, spreads),
                    include=(finite.min(), finite.max()) if len(finite) else (),
                )
                # Spike mass/smear/retention appear on fidelity pages, not the summary table
                # or fold grids. Retention also restates mass_gap as a ratio.
                metrics.append(
                    _Metric(
                        chart,
                        distances,
                        f"{title}: {context}",
                        summarize=not (name == "spikes" and field in _SPIKE_DIVERGING_FIELDS),
                        key=f"{name}.{field}",
                        family=name,
                        bundle=str(context),
                    )
                )
    return metrics


def _spike_fold_metric(metric: _Metric) -> bool:
    """True for spike fold-scatter panels replaced by diverging bars."""
    field = metric.key.rsplit(".", 1)[-1] if metric.key else ""
    return metric.family == "spikes" and field in _SPIKE_DIVERGING_FIELDS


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
    structural_findings: bool = True,
) -> Path:
    """Write a PDF that leads with the biggest differences between series.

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
    return destination


def _relative_metric_rows(
    scores: list[tuple[_Metric, _ModelGap | None]],
    left: str,
    right: str,
) -> tuple[list[str], list[float], list[float]]:
    """Up to eight comparable metrics for the two-model relative chart."""
    metrics: list[str] = []
    left_vals: list[float] = []
    right_vals: list[float] = []
    for metric, gap in scores:
        if gap is None or not metric.summarize or gap.identical:
            continue
        if left not in gap.errors or right not in gap.errors:
            continue
        a, b = gap.errors[left], gap.errors[right]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        # chart.title keeps the ↓/↑ direction marker from score_title.
        metrics.append(metric.chart.title)
        left_vals.append(float(a))
        right_vals.append(float(b))
        if len(metrics) >= 8:
            break
    return metrics, left_vals, right_vals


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
