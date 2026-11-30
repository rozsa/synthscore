"""Findings summary and zoomed spike views built from existing diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from textwrap import wrap

import numpy as np
import pandas as pd

from .._evaluate import CrossValidationReport
from ._distributions import cumulative_curve, empirical_cdf_at
from ._shared import INK, MUTED, PAPER, new_page, plot_area_top, require_matplotlib, style_axis

# Descriptive cutoffs only: they select what to surface, not significance.
_MASS = 0.05
_SMEAR = 0.05
_RETENTION = 0.20
_MOST_FINDINGS = 6

# Shared weakness IDs for localization (structural pilot acceptance table).
KIND_SPIKE = "spike"
KIND_TAIL_ATTRIBUTION = "tail_attribution"
KIND_CLUSTER_GEOMETRY = "cluster_geometry"
KIND_CONDITIONAL_VARIANCE = "conditional_variance"


@dataclass(frozen=True)
class Finding:
    """Shared diagnostic finding (discover → characterize → fold-screen scaffold).

    ``kind`` is the weakness ID used by localization benchmarks. ``evidence`` and
    ``support`` hold descriptive quantities only; they are not quality scores or
    p-values. ``severity`` ranks within a kind for display and is not comparable
    across failure types. Production PDF lead-ins still use :class:`SpikeFinding`
    today.
    """

    kind: str
    generator: str
    columns: tuple[str, ...]
    severity: float
    region: str | None = None
    evidence: Mapping[str, float] = field(default_factory=dict)
    support: Mapping[str, float] = field(default_factory=dict)
    summary: str = ""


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
    mass_abs: float = float("nan")
    mass_sign_conflict: bool = False
    smear_sign_conflict: bool = False

    def as_finding(self) -> Finding:
        """Lift a spike row into the shared findings object."""
        evidence = {
            "mass_gap": float(self.mass_gap),
            "smear_gap": float(self.smear_gap),
            "retention": float(self.retention),
            "band_width": float(self.band_width),
            "mass_abs": float(self.mass_abs),
        }
        if self.mass_sign_conflict:
            evidence["mass_sign_conflict"] = 1.0
        if self.smear_sign_conflict:
            evidence["smear_sign_conflict"] = 1.0
        return Finding(
            kind=KIND_SPIKE,
            generator=self.generator,
            columns=(self.column,),
            severity=float(self.severity),
            region=f"atom={self.atom:g}",
            evidence=evidence,
            support={},
            summary=_finding_blurb(self),
        )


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


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _mean_abs(values: pd.Series) -> float:
    data = _finite(values.to_numpy(dtype=float))
    return float(np.mean(np.abs(data))) if data.size else np.nan


def _mean_positive(values: pd.Series) -> float:
    """Mean excess (zeros for non-positive values). Empty → NaN."""
    data = _finite(values.to_numpy(dtype=float))
    if not data.size:
        return np.nan
    return float(np.mean(np.maximum(data, 0.0)))


def _mean_signed(values: pd.Series) -> float:
    data = _finite(values.to_numpy(dtype=float))
    return float(np.mean(data)) if data.size else np.nan


def _dominant_signed_mean(values: pd.Series, *, prefer_negative: bool = False) -> float:
    """Signed mean on the majority-sign subset so opposing folds do not cancel display.

    Ties break on larger absolute mass; an exact tie prefers the negative side when
    ``prefer_negative`` (typical for mass deficits) else the positive side.
    Callers must also surface sign conflicts — this alone can hide instability.
    """
    data = _finite(values.to_numpy(dtype=float))
    if not data.size:
        return np.nan
    negative = data[data < 0]
    positive = data[data > 0]
    if not negative.size and not positive.size:
        return 0.0
    if not positive.size:
        return float(np.mean(negative))
    if not negative.size:
        return float(np.mean(positive))
    if negative.size != positive.size:
        return float(np.mean(negative if negative.size > positive.size else positive))
    neg_mass = float(np.sum(np.abs(negative)))
    pos_mass = float(np.sum(np.abs(positive)))
    if neg_mass != pos_mass:
        return float(np.mean(negative if neg_mass > pos_mass else positive))
    return float(np.mean(negative if prefer_negative else positive))


def _has_opposing_signs(values: pd.Series) -> bool:
    data = _finite(values.to_numpy(dtype=float))
    return bool(data.size and (data < 0).any() and (data > 0).any())


def spike_findings(
    details: pd.DataFrame,
    models: Sequence[str],
    *,
    limit: int = _MOST_FINDINGS,
) -> list[SpikeFinding]:
    """Largest descriptive spike weaknesses for the compared models.

    Selection and severity use mean absolute mass / retention gaps and mean
    **positive** near-spike excess across pooled fold or run rows, so opposing
    signed mass errors do not cancel a finding out of view while smear keeps its
    excess-only meaning. Displayed ``mass_gap`` / ``smear_gap`` use the
    majority-sign mean when signs disagree, and ``mass_sign_conflict`` /
    ``smear_sign_conflict`` flag that instability; ``retention`` remains a
    signed mean. Severity ranks within spike findings only.
    """
    if details.empty:
        return []
    shown = details.loc[details["_generator"].isin(models)]
    if shown.empty:
        return []
    keys = ["_generator", "column", "atom"]
    findings = []
    for (generator, column, atom), group in shown.groupby(keys, sort=False):
        mass_abs = _mean_abs(group["mass_gap"])
        smear_excess = _mean_positive(group["smear_gap"])
        retention = _mean_signed(group["retention"])
        retention_dev = (
            float(np.mean(np.abs(_finite(group["retention"].to_numpy(dtype=float)) - 1.0)))
            if group["retention"].notna().any()
            else np.nan
        )
        band = _mean_signed(group["band_width"])
        mass = _dominant_signed_mean(group["mass_gap"], prefer_negative=True)
        smear = _dominant_signed_mean(group["smear_gap"], prefer_negative=False)
        mass_conflict = _has_opposing_signs(group["mass_gap"])
        smear_conflict = _has_opposing_signs(group["smear_gap"])
        far_mass = mass_abs >= _MASS if np.isfinite(mass_abs) else False
        far_smear = smear_excess >= _SMEAR if np.isfinite(smear_excess) else False
        far_keep = retention_dev >= _RETENTION if np.isfinite(retention_dev) else False
        if not (far_mass or far_smear or far_keep):
            continue
        severity = max(
            mass_abs if np.isfinite(mass_abs) else 0.0,
            smear_excess if np.isfinite(smear_excess) else 0.0,
            retention_dev if np.isfinite(retention_dev) else 0.0,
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
                mass_abs=float(mass_abs) if np.isfinite(mass_abs) else float("nan"),
                mass_sign_conflict=mass_conflict,
                smear_sign_conflict=smear_conflict,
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
    elif np.isfinite(item.smear_gap) and item.smear_gap <= -_SMEAR:
        parts.append(f"underfills nearby mass by {-item.smear_gap:.1%} of rows")
    if np.isfinite(item.retention) and abs(item.retention - 1.0) >= _RETENTION:
        parts.append(f"keeps {_retention_text(item.retention)} of the target's mass at the atom")
    if item.mass_sign_conflict or item.smear_sign_conflict:
        abs_note = (
            f"mean |mass gap| {item.mass_abs:.1%}"
            if np.isfinite(item.mass_abs)
            else "mean absolute gaps"
        )
        parts.append(
            f"fold-level signs disagree ({abs_note}; majority-sign display only)"
        )
    return "; ".join(parts).capitalize() + "." if parts else "Notable spike discrepancy."


_KIND_LABELS = {
    KIND_SPIKE: "Spike / point mass",
    KIND_TAIL_ATTRIBUTION: "Tail vs central association",
    KIND_CLUSTER_GEOMETRY: "Cluster geometry (bridge / core)",
    KIND_CONDITIONAL_VARIANCE: "Conditional variance / means",
}


def _as_finding(item: Finding | SpikeFinding) -> Finding:
    return item.as_finding() if isinstance(item, SpikeFinding) else item


def _finding_label(item: Finding) -> str:
    kind = _KIND_LABELS.get(item.kind, item.kind)
    scope = ", ".join(item.columns)
    if item.region:
        return f"{item.generator} · {kind} · {scope} ({item.region})"
    return f"{item.generator} · {kind} · {scope}"


def _finding_stats_line(item: Finding) -> str:
    if item.kind == KIND_SPIKE:
        mass = float(item.evidence.get("mass_gap", np.nan))
        smear = float(item.evidence.get("smear_gap", np.nan))
        retention = float(item.evidence.get("retention", np.nan))
        mass_abs = float(item.evidence.get("mass_abs", np.nan))
        conflict = bool(item.evidence.get("mass_sign_conflict") or item.evidence.get("smear_sign_conflict"))
        mass_text = _pp(mass)
        if conflict and np.isfinite(mass_abs):
            mass_text = f"{mass_text} (mean |gap| {100 * mass_abs:.1f} pp)"
        instability = "   Sign-unstable across folds" if conflict else ""
        return (
            f"Mass gap {mass_text}   "
            f"Nearby excess {_pp(smear)}   "
            f"Retention {_retention_text(retention)}"
            f"{instability}"
        )
    parts = []
    for key, value in list(item.evidence.items())[:4]:
        if np.isfinite(value):
            parts.append(f"{key}={value:.3g}")
    screened = item.support.get("n_folds_passing")
    total = item.support.get("n_folds")
    if np.isfinite(screened) and np.isfinite(total):
        parts.append(f"fold screen {int(screened)}/{int(total)}")
    return "   ".join(parts) if parts else "Descriptive structural finding"


def write_findings_pages(
    pdf,
    report_title: str,
    subject: str,
    header: str,
    findings: Sequence[Finding | SpikeFinding],
    colors: Mapping[str, str],
    *,
    baseline: str | None = None,
    width: float = 11.7,
) -> list:
    """Lead-in page for spike and fold-screened structural findings."""
    items = [_as_finding(item) for item in findings]
    if not items:
        return []
    _, figure_type = require_matplotlib()
    figure = figure_type(figsize=(width, 8.3), facecolor=PAPER)
    figure.text(0.07, 0.975, report_title, size=9, color=MUTED)
    figure.text(0.07, 0.93, subject, size=17, weight="bold", color=INK)
    figure.text(0.07, 0.875, header, size=9, color=MUTED, linespacing=1.45)
    figure.text(
        0.07,
        0.82,
        "Descriptive cutoffs only (spike mass/smear/retention; structural central/bridge/"
        "conditional screens). Discover → characterize → fold screen. Not a significance test. "
        "Severity ranks within a kind; do not compare across failure types.",
        size=8.5,
        color=MUTED,
    )
    y = 0.76
    for item in items:
        figure.text(
            0.07,
            y,
            _finding_label(item),
            size=11,
            weight="bold",
            color=colors.get(item.generator, INK),
        )
        y -= 0.035
        figure.text(0.07, y, _finding_stats_line(item), size=9.5, color=INK)
        for line in wrap(item.summary or "Notable discrepancy.", 100):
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
        "Spike findings use existing atom diagnostics; structural kinds add no aggregate scores. "
        "Fold screens use overlapping CV folds — persistence is descriptive, not confirmation.",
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
    knots = np.unique(np.concatenate([values for values in observed.values() if values.size]))
    in_window = knots[(knots >= low) & (knots <= high)]
    grid = np.unique(np.r_[low, in_window, high])
    curves: dict[str, np.ndarray] = {}
    for name, values in observed.items():
        if not values.size:
            continue
        x, y = cumulative_curve(values, global_low, global_high)
        if name == target_name:
            ecdf_ax.fill_between(x, y, color=INK, alpha=0.07, zorder=1, lw=0)
        ecdf_ax.plot(x, y, solid_capstyle="butt", solid_joinstyle="miter", **styles[name])
        curves[name] = empirical_cdf_at(values, grid)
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
        dx = np.repeat(grid, 2)[1:]
        dy = np.repeat(cdf - target_cdf, 2)[:-1]
        diff_ax.plot(
            dx,
            dy,
            solid_capstyle="butt",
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


def write_cluster_geometry_pages(
    pdf,
    report_title: str,
    subject: str,
    detail: str,
    findings: Sequence[Finding | SpikeFinding],
    tables: Mapping[str, pd.DataFrame],
    colors: Mapping[str, str],
    width: float,
) -> list:
    """Shared-axis scatters with reference 2-GMM envelopes for cluster findings."""
    from ._structural import fit_cluster_region
    from ._structural_plots import _scatter_limits, _series_color, draw_cluster_scatter_panel

    items: list[Finding] = []
    for raw in findings:
        item = _as_finding(raw)
        if item.kind == KIND_CLUSTER_GEOMETRY and len(item.columns) >= 2:
            items.append(item)
    if not items or not tables:
        return []
    pairs: dict[tuple[str, str], Finding] = {}
    for item in items:
        key = (item.columns[0], item.columns[1])
        if key not in pairs or item.severity > pairs[key].severity:
            pairs[key] = item
    target_name = next(iter(tables))
    figures = []
    for (left, right), lead in pairs.items():
        if any(left not in table.columns or right not in table.columns for table in tables.values()):
            continue
        fitted = fit_cluster_region(tables[target_name], left, right)
        if fitted is None:
            continue
        note = (
            f"{detail}\nShared axes; dashed ellipses are 99% Mahalanobis envelopes from a "
            f"2-component GMM fit on {target_name} only (supplied rule, not automatic discovery). "
            f"Lead finding: {lead.generator} bridge gap "
            f"{lead.evidence.get('bridge_mass_gap', float('nan')):.3g}, core gap "
            f"{lead.evidence.get('small_core_mass_gap', float('nan')):.3g}."
        )
        figure = new_page(width, report_title, subject, note)
        top = plot_area_top(subject, note)
        names = list(tables)
        xlim, ylim = _scatter_limits(tables, left, right)
        grid = figure.add_gridspec(
            1,
            len(names),
            left=0.08,
            right=0.97,
            top=top,
            bottom=0.14,
            wspace=0.18,
        )
        for index, name in enumerate(names):
            ax = figure.add_subplot(grid[0, index])
            draw_cluster_scatter_panel(
                ax,
                tables[name],
                left,
                right,
                fitted,
                color=_series_color(name, colors, reference_name=target_name),
                xlim=xlim,
                ylim=ylim,
                title=name,
                xlabel=left,
                ylabel=right if index == 0 else None,
            )
            if index > 0:
                ax.tick_params(labelleft=False)
        pdf.savefig(figure)
        figures.append(figure)
    return figures
