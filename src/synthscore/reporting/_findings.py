"""Findings summary and zoomed spike views built from existing diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from textwrap import wrap

import numpy as np
import pandas as pd

from .._evaluate import CrossValidationReport
from ._distributions import cumulative_curve
from ._shared import INK, MUTED, PAPER, new_page, plot_area_top, require_matplotlib, style_axis

# Descriptive cutoffs only: they select what to surface, not significance.
_MASS = 0.05
_SMEAR = 0.05
_RETENTION = 0.20
_MOST_FINDINGS = 6


@dataclass(frozen=True)
class SpikeFinding:
    """One atom-level weakness assembled from existing spike detail rows."""

    generator: str
    column: str
    atom: float
    mass_gap: float
    smear_gap: float
    retention: float
    band_width: float
    severity: float


def pooled_spike_details(
    report: CrossValidationReport,
    names: Sequence[str],
) -> pd.DataFrame:
    """Spike detail rows pooled over folds and runs for the named series."""
    frames = []
    for comparison in report.folds.values():
        for generator, runs in comparison.reports.items():
            if generator not in names:
                continue
            for run in runs.values():
                spikes = run.details.get("spikes")
                if spikes is not None and not spikes.empty:
                    frames.append(spikes.assign(_generator=generator))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def spike_findings(
    details: pd.DataFrame,
    models: Sequence[str],
    *,
    limit: int = _MOST_FINDINGS,
) -> list[SpikeFinding]:
    """Largest descriptive spike weaknesses for the compared models."""
    if details.empty:
        return []
    shown = details.loc[details["_generator"].isin(models)]
    if shown.empty:
        return []
    keys = ["_generator", "column", "atom"]
    averages = (
        shown.groupby(keys, sort=False)[["mass_gap", "smear_gap", "retention", "band_width"]]
        .mean()
        .reset_index()
    )
    findings = []
    for generator, column, atom, mass, smear, retention, band in averages.itertuples(
        index=False,
        name=None,
    ):
        mass, smear, retention = float(mass), float(smear), float(retention)
        far_mass = abs(mass) >= _MASS if np.isfinite(mass) else False
        far_smear = smear >= _SMEAR if np.isfinite(smear) else False
        far_keep = abs(retention - 1.0) >= _RETENTION if np.isfinite(retention) else False
        if not (far_mass or far_smear or far_keep):
            continue
        severity = max(
            abs(mass) if np.isfinite(mass) else 0.0,
            max(smear, 0.0) if np.isfinite(smear) else 0.0,
            abs(retention - 1.0) if np.isfinite(retention) else 0.0,
        )
        findings.append(
            SpikeFinding(
                generator,
                column,
                float(atom),
                mass,
                smear,
                retention,
                float(band) if np.isfinite(band) else 0.0,
                severity,
            )
        )
    findings.sort(key=lambda item: (-item.severity, item.generator, item.column, item.atom))
    return findings[:limit]


def _pp(value: float) -> str:
    return f"{100 * value:+.1f} pp" if np.isfinite(value) else "n/a"


def _retention_text(value: float) -> str:
    return f"{100 * value:.0f}%" if np.isfinite(value) else "n/a"


def _finding_blurb(item: SpikeFinding) -> str:
    parts = []
    if np.isfinite(item.mass_gap) and abs(item.mass_gap) >= _MASS:
        if item.mass_gap < 0:
            parts.append(f"underrepresents the exact value by {-item.mass_gap:.1%} of rows")
        else:
            parts.append(f"overrepresents the exact value by {item.mass_gap:.1%} of rows")
    if np.isfinite(item.smear_gap) and item.smear_gap >= _SMEAR:
        parts.append(f"puts {item.smear_gap:.1%} excess mass nearby")
    if np.isfinite(item.retention) and abs(item.retention - 1.0) >= _RETENTION:
        parts.append(f"keeps {_retention_text(item.retention)} of the target's mass at the atom")
    return "; ".join(parts).capitalize() + "." if parts else "Notable spike discrepancy."


def write_findings_pages(
    pdf,
    report_title: str,
    subject: str,
    header: str,
    findings: Sequence[SpikeFinding],
    colors: Mapping[str, str],
    *,
    baseline: str | None = None,
    width: float = 11.7,
) -> list:
    """A short page of descriptive spike weaknesses before the metric grids."""
    if not findings:
        return []
    _, figure_type = require_matplotlib()
    figure = figure_type(figsize=(width, 8.3), facecolor=PAPER)
    figure.text(0.07, 0.975, report_title, size=9, color=MUTED)
    figure.text(0.07, 0.93, subject, size=17, weight="bold", color=INK)
    figure.text(0.07, 0.875, header, size=9, color=MUTED, linespacing=1.45)
    figure.text(
        0.07,
        0.82,
        "Descriptive cutoffs only (|mass gap| ≥ 5 pp, nearby excess ≥ 5 pp, or retention off by ≥ 20%). "
        "Not a significance test.",
        size=8.5,
        color=MUTED,
    )
    y = 0.76
    for item in findings:
        label = f"{item.generator} · {item.column} exactly {item.atom:,.6g}"
        figure.text(0.07, y, label, size=11, weight="bold", color=colors.get(item.generator, INK))
        y -= 0.035
        stats = (
            f"Mass gap {_pp(item.mass_gap)}   Nearby excess {_pp(item.smear_gap)}   "
            f"Retention {_retention_text(item.retention)}"
        )
        figure.text(0.07, y, stats, size=9.5, color=INK)
        for line in wrap(_finding_blurb(item), 100):
            y -= 0.032
            figure.text(0.07, y, line, size=9, color=MUTED)
        if baseline is not None and item.generator != baseline:
            y -= 0.030
            figure.text(
                0.07,
                y,
                f"Compared with {baseline} on the paired pages that follow.",
                size=8.5,
                color=MUTED,
            )
        y -= 0.070
        if y < 0.12:
            break
    figure.text(
        0.07,
        0.06,
        "Built from existing spike diagnostics (frequency, retention, near-spike). No new metrics.",
        size=8,
        color=MUTED,
    )
    pdf.savefig(figure)
    return [figure]


def _zoom_half_width(atom: float, band: float, column_values: Sequence[np.ndarray]) -> float:
    finite = [values for values in column_values if values.size]
    span = max((values.max() - values.min() for values in finite), default=1.0) or 1.0
    return max(band * 2.0 if band > 0 else 0.0, 0.05 * span, abs(atom) * 1e-6, 1e-6)


def _plot_spike_zoom(
    ecdf_ax,
    diff_ax,
    item: SpikeFinding,
    tables: Mapping[str, pd.DataFrame],
    styles: Mapping,
) -> None:
    from ._distributions import _style_diff_axis

    observed = {name: table[item.column].dropna().to_numpy() for name, table in tables.items()}
    half = _zoom_half_width(item.atom, item.band_width, list(observed.values()))
    low, high = item.atom - half, item.atom + half
    # Title only (no floating note): notes at axes y>1 collide with ticks in tight grids.
    title = f"{item.column} near {item.atom:,.6g}"
    if item.band_width > 0:
        title = f"{title}  (band ≈ {item.band_width:,.4g})"
    style_axis(ecdf_ax, title, "", None)
    filled = [values for values in observed.values() if values.size]
    if not filled:
        ecdf_ax.text(0.5, 0.5, "No observed values", ha="center", transform=ecdf_ax.transAxes, fontsize=8)
        diff_ax.set_visible(False)
        return
    global_low = min(values.min() for values in filled)
    global_high = max(values.max() for values in filled)
    target_name = next(iter(tables))
    grid = np.linspace(low, high, 301)
    curves: dict[str, np.ndarray] = {}
    for name, values in observed.items():
        if not values.size:
            continue
        x, y = cumulative_curve(values, global_low, global_high)
        if name == target_name:
            ecdf_ax.fill_between(x, y, color=INK, alpha=0.07, zorder=1, lw=0)
        ecdf_ax.plot(x, y, solid_capstyle="round", solid_joinstyle="round", **styles[name])
        curves[name] = np.interp(grid, x, y, left=0.0, right=1.0)
    if item.band_width > 0:
        band_low, band_high = item.atom - item.band_width, item.atom + item.band_width
        ecdf_ax.axvspan(band_low, band_high, color=MUTED, alpha=0.12, zorder=0, lw=0)
    ecdf_ax.axvline(item.atom, color=MUTED, lw=1.0, ls=":", zorder=2)
    ecdf_ax.set_xlim(low, high)
    ecdf_ax.set_ylim(-0.02, 1.02)
    ecdf_ax.tick_params(labelbottom=False)
    _style_diff_axis(diff_ax)
    if item.band_width > 0:
        diff_ax.axvspan(band_low, band_high, color=MUTED, alpha=0.12, zorder=0, lw=0)
    diff_ax.axvline(item.atom, color=MUTED, lw=1.0, ls=":", zorder=2)
    if target_name not in curves or all(name == target_name for name in curves):
        diff_ax.set_visible(False)
        return
    target_cdf = curves[target_name]
    for name, cdf in curves.items():
        if name == target_name:
            continue
        style = styles[name]
        diff_ax.plot(
            grid,
            cdf - target_cdf,
            solid_capstyle="round",
            color=style["color"],
            linewidth=max(1.15, style.get("linewidth", 1.5) * 0.85),
            linestyle=style.get("linestyle", "-"),
            alpha=style.get("alpha", 0.92),
            zorder=3,
        )
    diff_ax.set_xlim(low, high)


def write_spike_zoom_pages(
    pdf,
    report_title: str,
    subject: str,
    detail: str,
    findings: Sequence[SpikeFinding],
    tables: Mapping[str, pd.DataFrame],
    colors: Mapping[str, str],
    width: float,
) -> list:
    """Zoomed ECDFs with signed ΔCDF panels around each surfaced spike atom."""
    if not findings or not tables:
        return []
    # One zoom per atom (column, atom), using the most severe model finding as the label.
    unique: dict[tuple[str, float], SpikeFinding] = {}
    for item in findings:
        key = (item.column, item.atom)
        if key not in unique or item.severity > unique[key].severity:
            unique[key] = item
    items = list(unique.values())
    target, *series = tables
    styles = {target: {"color": INK, "linewidth": 2.9, "linestyle": "-", "zorder": 4}}
    dashes = ("-", (0, (5, 1.6)), (0, (2.2, 1.4)), (0, (5, 1.4, 1.2, 1.4)))
    for index, name in enumerate(series):
        styles[name] = {
            "color": colors[name],
            "linewidth": 1.85,
            "linestyle": dashes[index % 4],
            "alpha": 0.92,
            "zorder": 3,
        }
    from matplotlib.lines import Line2D

    figures = []
    index = 0
    while index < len(items):
        batch = items[index : index + 4]
        page_rows = max(1, (len(batch) + 1) // 2)
        figure = new_page(width, report_title, subject, detail)
        top = plot_area_top(subject, detail)
        outer = figure.add_gridspec(
            page_rows,
            2,
            left=0.08,
            right=0.94,
            top=top,
            bottom=0.1,
            wspace=0.30,
            hspace=0.75,
        )
        for slot, item in enumerate(batch):
            cell = outer[0, :] if len(batch) == 1 else outer[slot // 2, slot % 2]
            inner = cell.subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.18)
            ecdf_ax = figure.add_subplot(inner[0])
            diff_ax = figure.add_subplot(inner[1], sharex=ecdf_ax)
            _plot_spike_zoom(ecdf_ax, diff_ax, item, tables, styles)
        handles = [
            Line2D(
                [],
                [],
                label=name,
                color=style["color"],
                linewidth=style["linewidth"],
                linestyle=style["linestyle"],
                solid_capstyle="round",
            )
            for name, style in styles.items()
        ]
        figure.legend(
            handles=handles,
            loc="lower center",
            ncols=min(len(handles), 4),
            fontsize=9,
            frameon=False,
            handlelength=3.4,
        )
        pdf.savefig(figure)
        figures.append(figure)
        index += len(batch)
    return figures
