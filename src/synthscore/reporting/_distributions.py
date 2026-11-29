"""Plots of each column's target and generated values, drawn over each other."""

from __future__ import annotations

from collections.abc import Mapping
from textwrap import wrap

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .._compare import ComparisonReport
from ..schema import MISSING
from ._shared import INK, style_axis, write_grid_pages

# Enough points that a value holding 0.1% of the rows still shows as a jump.
_LEVELS = np.linspace(0.0, 1.0, 1001)
_MOST_CATEGORIES = 10
_DASHES = ("-", "--", "-.", ":")  # lines that coincide stay visible


def pooled_tables(
    reports: list[ComparisonReport], series: list[str], target_label: str,
) -> dict[str, pd.DataFrame]:
    """The target and each series' rows, pooled over splits. The target comes first."""
    if any(report.target_data is None for report in reports):
        return {}
    tables = {target_label: pd.concat([r.target_data for r in reports], ignore_index=True)}
    for name in series:
        tables[name] = pd.concat([r.samples[name] for r in reports], ignore_index=True)
    return tables


def cumulative_curve(values: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Steps giving the share of ``values`` at or below each point from ``low`` to ``high``."""
    points = np.quantile(values, _LEVELS, method="inverted_cdf")
    return np.r_[low, points, high], np.r_[0.0, _LEVELS, 1.0]


def category_shares(tables: Mapping[str, pd.DataFrame], column: str) -> pd.DataFrame:
    """Each table's share of rows per category, one row per category.

    The target's most frequent categories come first. With more than ten, the
    rest are added together in a last row.
    """
    shares = pd.DataFrame({
        name: table[column].value_counts(normalize=True) for name, table in tables.items()
    }).fillna(0.0)
    target = next(iter(tables))
    # Categories the target lacks are ordered by how often they were generated.
    order = np.lexsort((shares.index.astype(str), -shares.max(axis=1), -shares[target]))
    shares = shares.iloc[order]
    if len(shares) > _MOST_CATEGORIES:
        rest = shares.iloc[_MOST_CATEGORIES - 1:]
        shares = pd.concat([
            shares.iloc[:_MOST_CATEGORIES - 1],
            rest.sum().to_frame(f"{len(rest)} others").T,
        ])
    return shares


def _missing_note(tables: Mapping[str, pd.DataFrame], column: str) -> str:
    shares = {name: table[column].isna().mean() for name, table in tables.items()}
    partial = [f"{name} {share:.1%}" for name, share in shares.items() if 0 < share < 1]
    notes = ["Missing values: " + ", ".join(partial) + "."] if partial else []
    notes.extend(
        f"No line for {name}: all values are missing." for name, share in shares.items() if share == 1
    )
    return "\n".join(notes)


def _plot_numbers(ax, column: str, tables: Mapping[str, pd.DataFrame], styles: Mapping) -> None:
    observed = {name: table[column].dropna().to_numpy() for name, table in tables.items()}
    note = "\n".join(filter(None, (
        "Each line shows the share of recorded values at or below each point.",
        _missing_note(tables, column),
    )))
    style_axis(ax, column, note, None)
    filled = [values for values in observed.values() if values.size]
    if not filled:
        ax.text(.5, .5, "No observed values", ha="center", transform=ax.transAxes, fontsize=8)
        return
    low = min(values.min() for values in filled)
    high = max(values.max() for values in filled)
    for name, values in observed.items():
        if values.size:
            ax.plot(*cumulative_curve(values, low, high), label=name, **styles[name])
    margin = .02 * (high - low) or .5
    ax.set_xlim(low - margin, high + margin)
    ax.set_ylim(-.02, 1.02)


def _plot_categories(ax, column: str, tables: Mapping[str, pd.DataFrame], styles: Mapping) -> None:
    style_axis(ax, column, "Share of rows in each category", None)
    shares = category_shares(tables, column)
    width = .8 / len(tables)
    positions = np.arange(len(shares))
    for index, name in enumerate(shares.columns):
        ax.bar(positions - .4 + (index + .5) * width, shares[name], width,
               label=name, color=styles[name]["color"])
    labels = ["(missing)" if value == MISSING else str(value) for value in shares.index]
    if len(labels) > 5:
        # Slanted labels have room to run on one line.
        ticks = [label if len(label) <= 18 else label[:17] + "…" for label in labels]
        ax.set_xticks(positions, ticks, rotation=30, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(positions, [
            "\n".join(wrap(label, 16, max_lines=2, placeholder="…")) for label in labels
        ])
    ax.set_ylim(0, 1.15 * max(shares.to_numpy().max(), .05))


def write_distribution_pages(
    pdf, title: str, subtitle: str, tables: Mapping[str, pd.DataFrame],
    colors: Mapping[str, str], width: float,
) -> list:
    """One plot per column, four to a page. The first table is the target, drawn in black."""
    if not tables:
        return []
    target, *series = tables
    styles = {target: {"color": INK, "linewidth": 2.4, "linestyle": "-"}}
    for index, name in enumerate(series):
        styles[name] = {"color": colors[name], "linewidth": 1.3, "linestyle": _DASHES[index % 4]}

    # Imported here because matplotlib is only needed to draw.
    from matplotlib.lines import Line2D

    def draw(ax, column: str) -> None:
        plot = _plot_numbers if is_numeric_dtype(tables[target][column]) else _plot_categories
        plot(ax, column, tables, styles)

    def add_legend(figure) -> None:
        # One legend below the plots, so that it never covers a curve or a bar.
        handles = [Line2D([], [], label=name, **style) for name, style in styles.items()]
        figure.legend(handles=handles, loc="lower center", ncols=min(len(handles), 4),
                      fontsize=9, frameon=False, handlelength=3)

    return write_grid_pages(
        pdf, title, subtitle, list(tables[target].columns), draw, width, rows=2, finish=add_legend,
    )
