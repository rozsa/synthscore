"""Plots of each column's target and generated values, drawn over each other."""

from __future__ import annotations

from collections.abc import Mapping
from textwrap import wrap

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .._compare import ComparisonReport
from ..schema import MISSING
from ._shared import INK, MUTED, PAPER, RULE, new_page, plot_area_top, style_axis, write_grid_pages

_MOST_CATEGORIES = 10
# Solid target first; dashed series stay visible when curves coincide.
_DASHES = ("-", (0, (5, 1.6)), (0, (2.2, 1.4)), (0, (5, 1.4, 1.2, 1.4)))


def pooled_tables(
    reports: list[ComparisonReport],
    series: list[str],
    target_label: str,
) -> dict[str, pd.DataFrame]:
    """The target and each series' rows, pooled over splits. The target comes first."""
    if any(report.target_data is None for report in reports):
        return {}
    tables = {target_label: pd.concat([r.target_data for r in reports], ignore_index=True)}
    for name in series:
        tables[name] = pd.concat([r.samples[name] for r in reports], ignore_index=True)
    return tables


def cumulative_curve(values: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact empirical CDF staircase for the share of ``values`` at or below each x.

    Vertices include a horizontal run into each distinct sample value, then a
    vertical jump to the new cumulative share, so atoms appear as true
    discontinuities under ordinary line plots (no quantile-grid approximation).
    """
    data = np.sort(np.asarray(values, dtype=float).ravel())
    data = data[np.isfinite(data)]
    if data.size == 0:
        return np.asarray([low, high], dtype=float), np.asarray([0.0, 0.0], dtype=float)
    uniq, counts = np.unique(data, return_counts=True)
    cdf = np.cumsum(counts) / data.size
    x = np.empty(2 * len(uniq) + 2, dtype=float)
    y = np.empty_like(x)
    x[0], y[0] = low, 0.0
    previous = 0.0
    index = 1
    for value, level in zip(uniq, cdf, strict=True):
        x[index], y[index] = value, previous
        index += 1
        x[index], y[index] = value, level
        index += 1
        previous = float(level)
    x[index], y[index] = high, previous
    return x, y


def empirical_cdf_at(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Exact ``P(X ≤ g)`` on ``grid`` via searchsorted (preserves atoms)."""
    data = np.sort(np.asarray(values, dtype=float).ravel())
    data = data[np.isfinite(data)]
    if data.size == 0:
        return np.zeros_like(grid, dtype=float)
    return np.searchsorted(data, grid, side="right") / data.size


def category_shares(tables: Mapping[str, pd.DataFrame], column: str) -> pd.DataFrame:
    """Each table's share of rows per category, one row per category.

    The target's most frequent categories come first. With more than ten, the
    rest are added together in a last row.
    """
    shares = pd.DataFrame(
        {name: table[column].value_counts(normalize=True) for name, table in tables.items()}
    ).fillna(0.0)
    target = next(iter(tables))
    # Categories the target lacks are ordered by how often they were generated.
    order = np.lexsort((shares.index.astype(str), -shares.max(axis=1), -shares[target]))
    shares = shares.iloc[order]
    if len(shares) > _MOST_CATEGORIES:
        rest = shares.iloc[_MOST_CATEGORIES - 1 :]
        shares = pd.concat(
            [
                shares.iloc[: _MOST_CATEGORIES - 1],
                rest.sum().to_frame(f"{len(rest)} others").T,
            ]
        )
    return shares


def _missing_note(tables: Mapping[str, pd.DataFrame], column: str) -> str:
    shares = {name: table[column].isna().mean() for name, table in tables.items()}
    partial = [f"{name} {share:.1%}" for name, share in shares.items() if 0 < share < 1]
    notes = ["Missing values: " + ", ".join(partial) + "."] if partial else []
    notes.extend(
        f"No line for {name}: all values are missing." for name, share in shares.items() if share == 1
    )
    return "\n".join(notes)


DIFF_PANEL = "Δ CDF"  # companion panel under an ECDF; not a data-column title


def _style_diff_axis(ax) -> None:
    ax.axhline(0.0, color=MUTED, lw=1.0, ls=":", zorder=1)
    # Title, not ylabel: a rotated ylabel collides with dense tick labels.
    ax.set_title(DIFF_PANEL, loc="left", fontsize=8, color=MUTED, pad=2)
    ax.tick_params(labelsize=7, colors=INK, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.set_facecolor(PAPER)
    ax.grid(axis="y", color=RULE, lw=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def plot_numeric_ecdf_with_diff(
    ecdf_ax,
    diff_ax,
    column: str,
    tables: Mapping[str, pd.DataFrame],
    styles: Mapping,
) -> None:
    """ECDF overlay on ``ecdf_ax`` and signed ΔCDF on ``diff_ax``."""
    observed = {name: table[column].dropna().to_numpy() for name, table in tables.items()}
    # Short note only: page masthead already explains ECDF vs ΔCDF panels.
    style_axis(ecdf_ax, column, _missing_note(tables, column), None)
    filled = [values for values in observed.values() if values.size]
    if not filled:
        ecdf_ax.text(0.5, 0.5, "No observed values", ha="center", transform=ecdf_ax.transAxes, fontsize=8)
        diff_ax.set_visible(False)
        return
    low = min(values.min() for values in filled)
    high = max(values.max() for values in filled)
    target_name = next(iter(tables))
    # Evaluate ΔCDF on the pooled sample values so jumps stay exact.
    knots = np.unique(np.concatenate([values for values in observed.values() if values.size]))
    grid = np.unique(np.r_[low, knots, high])
    curves: dict[str, np.ndarray] = {}
    for name, values in observed.items():
        if not values.size:
            continue
        x, y = cumulative_curve(values, low, high)
        if name == target_name:
            ecdf_ax.fill_between(x, y, color=INK, alpha=0.07, zorder=1, lw=0)
        ecdf_ax.plot(x, y, label=name, solid_capstyle="butt", solid_joinstyle="miter", **styles[name])
        curves[name] = empirical_cdf_at(values, grid)
    margin = 0.02 * (high - low) or 0.5
    ecdf_ax.set_xlim(low - margin, high + margin)
    ecdf_ax.set_ylim(-0.02, 1.02)
    ecdf_ax.tick_params(labelbottom=False)
    _style_diff_axis(diff_ax)
    if target_name not in curves or all(name == target_name for name in curves):
        diff_ax.set_visible(False)
        return
    target_cdf = curves[target_name]
    for name, cdf in curves.items():
        if name == target_name:
            continue
        style = styles[name]
        # Staircase ΔCDF on the same knots used for the ECDF jumps.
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
    diff_ax.set_xlim(ecdf_ax.get_xlim())
    diff_ax.tick_params(labelbottom=True)


def _plot_categories(ax, column: str, tables: Mapping[str, pd.DataFrame], styles: Mapping) -> None:
    style_axis(ax, column, "Share of rows in each category", None)
    shares = category_shares(tables, column)
    width = 0.8 / len(tables)
    positions = np.arange(len(shares))
    for index, name in enumerate(shares.columns):
        ax.bar(
            positions - 0.4 + (index + 0.5) * width,
            shares[name],
            width,
            label=name,
            color=styles[name]["color"],
        )
    labels = ["(missing)" if value == MISSING else str(value) for value in shares.index]
    if len(labels) > 5:
        # Slanted labels have room to run on one line.
        ticks = [label if len(label) <= 18 else label[:17] + "…" for label in labels]
        ax.set_xticks(positions, ticks, rotation=30, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(
            positions, ["\n".join(wrap(label, 16, max_lines=2, placeholder="…")) for label in labels]
        )
    ax.set_ylim(0, 1.15 * max(shares.to_numpy().max(), 0.05))


def write_distribution_pages(
    pdf,
    report: str,
    heading: str,
    detail: str,
    tables: Mapping[str, pd.DataFrame],
    colors: Mapping[str, str],
    width: float,
) -> list:
    """One plot per column, four to a page. Numeric columns include a ΔCDF panel."""
    if not tables:
        return []
    target, *series = tables
    styles = {target: {"color": INK, "linewidth": 2.9, "linestyle": "-", "zorder": 2}}
    for index, name in enumerate(series):
        styles[name] = {
            "color": colors[name],
            "linewidth": 1.85,
            "linestyle": _DASHES[index % 4],
            "alpha": 0.92,
            "zorder": 3,
        }

    from matplotlib.lines import Line2D

    columns = list(tables[target].columns)
    categorical = [c for c in columns if not is_numeric_dtype(tables[target][c])]
    numeric = [c for c in columns if is_numeric_dtype(tables[target][c])]

    figures = []
    # Categorical columns keep the shared grid helper.
    if categorical:

        def draw_cat(ax, column: str) -> None:
            _plot_categories(ax, column, tables, styles)

        def add_legend(figure) -> None:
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
                columnspacing=1.4,
                handletextpad=0.6,
            )

        figures += write_grid_pages(
            pdf,
            report,
            heading,
            detail,
            categorical,
            draw_cat,
            width,
            rows=2,
            finish=add_legend,
        )

    if not numeric:
        return figures

    index = 0
    while index < len(numeric):
        batch = numeric[index : index + 4]
        page_rows = max(1, (len(batch) + 1) // 2)
        figure = new_page(width, report, heading, detail)
        top = plot_area_top(heading, detail)
        outer = figure.add_gridspec(
            page_rows,
            2,
            left=0.08,
            right=0.94,
            top=top,
            bottom=0.1,
            wspace=0.28,
            hspace=0.75,
        )
        for slot, column in enumerate(batch):
            cell = outer[0, :] if len(batch) == 1 else outer[slot // 2, slot % 2]
            inner = cell.subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.18)
            ecdf_ax = figure.add_subplot(inner[0])
            diff_ax = figure.add_subplot(inner[1], sharex=ecdf_ax)
            plot_numeric_ecdf_with_diff(ecdf_ax, diff_ax, column, tables, styles)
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
            columnspacing=1.4,
            handletextpad=0.6,
        )
        pdf.savefig(figure)
        figures.append(figure)
        index += len(batch)
    return figures
