"""Early diagnostic pages: findings order, relative improvement, and spike fidelity."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ._plots import plot_diverging_bars, plot_relative_improvement
from ._shared import COLORS, new_page, plot_area_top

# Large page titles. Prefix with the comparison heading when one is set.
PAGE_FINDINGS = "Distributional findings"
PAGE_STRUCTURAL = "Cluster geometry views"
PAGE_RELATIVE = "Relative error comparison"
PAGE_TABLES = "Summary tables"
PAGE_OVERALL = "Overall scores"
PAGE_DISTRIBUTIONS = "Distributions of each column"
PAGE_FIDELITY = "Point-mass fidelity"
PAGE_ZOOM = "Zoomed CDFs around spike findings"
PAGE_DEFAULT = "Where the models differ most"


def page_title(prefix: str, page: str) -> str:
    return f"{prefix}{page}" if prefix else page


def question_page_order(
    *,
    n_models: int,
    has_findings: bool,
    has_spike_details: bool,
    has_spike_findings: bool | None = None,
    has_cluster_geometry: bool = False,
) -> list[str]:
    """Diagnostic pages before fold grids, in report order.

    ``has_spike_findings`` gates zoomed atom pages. When omitted, it follows
    ``has_findings`` (legacy spike-only callers). ``has_cluster_geometry`` adds
    shared-axis scatter drilldowns with reference envelopes.
    """
    if has_spike_findings is None:
        has_spike_findings = has_findings
    pages: list[str] = []
    if has_findings:
        pages.append(PAGE_FINDINGS)
    if has_cluster_geometry:
        pages.append(PAGE_STRUCTURAL)
    if n_models == 2:
        pages.append(PAGE_RELATIVE)
    if n_models > 1:
        pages.append(PAGE_TABLES)
    pages.append(PAGE_DISTRIBUTIONS)
    if has_spike_details:
        pages.append(PAGE_FIDELITY)
    if has_spike_findings:
        pages.append(PAGE_ZOOM)
    return pages


def uses_overall_score_folds(n_models: int) -> bool:
    """Two-model comparisons use a relative-improvement page instead of overall-score folds."""
    return n_models != 2


def write_spike_fidelity_pages(
    pdf,
    report_title: str,
    subject: str,
    detail: str,
    details: pd.DataFrame,
    models: Sequence[str],
    colors: Mapping[str, str],
    width: float,
) -> list:
    """Diverging bars with a shared atom order and shared x-axis across models."""
    if details.empty:
        return []
    shown = details.loc[details["_generator"].isin(models)]
    if shown.empty:
        return []
    averages = (
        shown.groupby(["_generator", "column", "atom"], sort=False)[["mass_gap", "smear_gap", "retention"]]
        .mean()
        .reset_index()
    )
    # Shared atom ranking: worst max |mass| / smear across the compared models.
    ranked = (
        averages.assign(
            severity=np.nan_to_num(
                np.fmax(
                    np.abs(averages["mass_gap"].to_numpy(dtype=float)),
                    np.maximum(averages["smear_gap"].to_numpy(dtype=float), 0.0),
                ),
                nan=0.0,
            )
        )
        .groupby(["column", "atom"], sort=False)["severity"]
        .max()
        .sort_values(ascending=False)
        .head(8)
        .reset_index()
    )
    if ranked.empty:
        return []
    labels = [
        f"{column} = {atom:,.6g}"
        for column, atom in ranked[["column", "atom"]].itertuples(index=False, name=None)
    ]
    panels = []
    all_mass: list[float] = []
    all_smear: list[float] = []
    for generator in models:
        rows = averages.loc[averages["_generator"] == generator].merge(
            ranked[["column", "atom"]], on=["column", "atom"], how="right"
        )
        mass = rows["mass_gap"].to_numpy(dtype=float)
        smear = rows["smear_gap"].to_numpy(dtype=float)
        retention = rows["retention"].to_numpy(dtype=float)
        all_mass.extend(mass[np.isfinite(mass)].tolist())
        all_smear.extend(smear[np.isfinite(smear)].tolist())
        panels.append((generator, mass.tolist(), smear.tolist(), retention.tolist()))
    if not panels:
        return []
    reach = max((abs(v) for v in [*all_mass, *all_smear, 0.0]), default=0.05)
    xlim = (-max(1.35 * reach, 0.05), max(1.35 * reach, 0.05))

    masthead = (
        f"{detail}\nShared atom order and shared x-axis across models. "
        "Exact-mass gap and near-spike excess (signed shares of rows)."
    )
    figure = new_page(width, report_title, subject, masthead)
    top = plot_area_top(subject, masthead)
    n = len(panels)
    grid = figure.add_gridspec(n, 1, left=0.28, right=0.82, top=top, bottom=0.1, hspace=0.35)
    for index, (generator, mass, smear, retention) in enumerate(panels):
        ax = figure.add_subplot(grid[index])
        plot_diverging_bars(
            ax,
            title=generator,
            note="",
            labels=labels,
            mass_gaps=mass,
            smear_gaps=smear,
            retentions=retention,
            color=colors.get(generator, COLORS[index % len(COLORS)]),
            xlim=xlim,
            show_legend=index == 0,
        )
        if index < n - 1:
            ax.tick_params(labelbottom=False)
    pdf.savefig(figure)
    return [figure]


def write_relative_pages(
    pdf,
    report_title: str,
    subject: str,
    detail: str,
    metrics: Sequence[str],
    left_name: str,
    right_name: str,
    left_values: Sequence[float],
    right_values: Sequence[float],
    colors: Mapping[str, str],
    width: float,
) -> list:
    """Relative error-improvement chart for a two-model comparison."""
    if not metrics:
        return []
    figure = new_page(
        width,
        report_title,
        subject,
        f"{detail}\nBars: relative error drop of {left_name} versus {right_name}, "
        f"(err_right - err_left) / err_right. Positive means {left_name} is better. "
        "Raw errors are annotated; summary tables remain authoritative.",
    )
    ax = figure.add_axes([0.30, 0.14, 0.52, 0.56])
    plot_relative_improvement(
        ax,
        title="",
        note="",
        metrics=metrics,
        left_name=left_name,
        right_name=right_name,
        left_values=left_values,
        right_values=right_values,
        color=colors.get(left_name, COLORS[0]),
    )
    pdf.savefig(figure)
    return [figure]
