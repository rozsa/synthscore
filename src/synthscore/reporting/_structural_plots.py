"""Shared structural diagnostic plots for CV reports and case-study notebooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ._style import current_style
from ._theme import FIGURE_DPI, require_matplotlib, style_panel

_METRIC_TITLES = {
    "pearson": "Pearson",
    "central_pearson": "Central Pearson",
    "tail_contrib": "Tail contribution",
    "bridge_mass": "Bridge mass",
    "minority_core_mass": "Minority-core mass",
    "outside_mass": "Outside-envelope mass",
    "small_core_mass": "Minority-core mass",
    "within": "Within-group variance",
    "between": "Between-group variance",
    "mean_mae": "Mean-profile MAE",
    "max_abs_share_gap": "Max |share gap|",
}


def _metric_title(name: str) -> str:
    if name in _METRIC_TITLES:
        return _METRIC_TITLES[name]
    if name.startswith("KS ("):
        return name
    return _label_name(name)


def _value_label(column: str) -> str:
    """Value-axis label of a metric panel: the statistic's name, since its unit is not known here."""
    title = _metric_title(column)
    return "KS statistic" if title.startswith("KS") else title


def _label_name(name: str) -> str:
    """Underscores to spaces and a capital first letter; the rest is kept, so "KS x" and "BMI" survive."""
    text = str(name).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _scatter_limits(
    tables: Mapping[str, pd.DataFrame],
    left: str,
    right: str,
    *,
    pad_fraction: float = 0.08,
) -> tuple[tuple[float, float], tuple[float, float]]:
    points = []
    for table in tables.values():
        frame = table[[left, right]].dropna()
        if not frame.empty:
            points.append(frame.to_numpy(dtype=float))
    if not points:
        return (0.0, 1.0), (0.0, 1.0)
    stacked = np.vstack(points)
    pad = pad_fraction * max(float(np.ptp(stacked[:, 0])), float(np.ptp(stacked[:, 1])), 1.0)
    xlim = (float(stacked[:, 0].min() - pad), float(stacked[:, 0].max() + pad))
    ylim = (float(stacked[:, 1].min() - pad), float(stacked[:, 1].max() + pad))
    return xlim, ylim


def _ellipse_patch(mean: np.ndarray, cov: np.ndarray):
    from matplotlib.patches import Ellipse
    from scipy.stats import chi2

    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    scale = float(chi2.ppf(0.99, 2))
    return Ellipse(
        xy=mean,
        width=2 * np.sqrt(scale * values[0]),
        height=2 * np.sqrt(scale * values[1]),
        angle=angle,
        fill=False,
        linestyle="--",
        edgecolor=current_style().muted,
        linewidth=1.1,
        zorder=2,
    )


def _axes(ax, *, square: bool) -> None:
    """Axes of the structural plots: visible axis lines, so the value axis reads as an axis."""
    style_panel(ax, square=square, dark_axes=True)
    size = current_style().label
    ax.xaxis.label.set_size(size)
    ax.yaxis.label.set_size(size)


def _default_colors(names) -> dict:
    """One palette colour per series, in order, from the current style."""
    palette = current_style().palette
    return {name: palette[index % len(palette)] for index, name in enumerate(names)}


def _default_size(
    figsize: tuple[float, float] | None, panels: int, *, square: bool, screen: tuple[float, float],
) -> tuple[float, float]:
    """Figure size: as given; else the paper width with panels as tall as they are wide; else ``screen``."""
    if figsize:
        return figsize
    style = current_style()
    if style.width is None:
        return screen
    panel = style.width / panels
    return style.width, (panel + 0.35 if square else 0.75 * panel + 0.85)


def _panel_grid(count: int, width: float, height: float, *, sharex: bool = False, sharey: bool = False):
    """A 1 x ``count`` row of panels on the paper background."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(
        1, count, figsize=(width, height), sharex=sharex, sharey=sharey, constrained_layout=True,
        squeeze=False, dpi=FIGURE_DPI, facecolor=current_style().figure,
    )
    return fig, list(axs[0])


def _series_color(
    name: str,
    colors: Mapping[str, str],
    *,
    reference_name: str | None,
) -> str:
    if reference_name is not None and name == reference_name:
        return current_style().ink
    return colors.get(name, current_style().muted)


def draw_cluster_scatter_panel(
    ax,
    frame: pd.DataFrame,
    left: str,
    right: str,
    fitted: Mapping,
    *,
    color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str,
    xlabel: str | None,
    ylabel: str | None,
) -> None:
    """One shared-axis cluster panel with reference GMM envelopes."""
    values = frame[[left, right]].dropna()
    if not values.empty:
        ax.scatter(
            values[left],
            values[right],
            s=8,
            alpha=0.35,
            color=color,
            rasterized=False,
            linewidths=0,
            zorder=1,
        )
    for mean, cov in zip(fitted["mu"], fitted["cov"], strict=True):
        ax.add_patch(_ellipse_patch(mean, cov))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(_label_name(title), loc="left", fontsize=current_style().title, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or "")
    _axes(ax, square=True)


def plot_cluster_scatters(
    tables: Mapping[str, pd.DataFrame],
    left: str,
    right: str,
    fitted: Mapping,
    *,
    colors: Mapping[str, str] | None = None,
    reference_name: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Aligned 1 x K cluster scatters (same limits, square panels)."""
    require_matplotlib()

    names = list(tables)
    if not names:
        raise ValueError("tables is empty")
    colors = colors or _default_colors(names)
    reference_name = reference_name or names[0]
    xlim, ylim = _scatter_limits(tables, left, right)
    width, height = _default_size(figsize, len(names), square=True, screen=(max(3.4 * len(names), 6.0), 4.2))
    fig, axes = _panel_grid(len(names), width, height, sharex=True, sharey=True)
    for index, (ax, name) in enumerate(zip(axes, names, strict=True)):
        draw_cluster_scatter_panel(
            ax,
            tables[name],
            left,
            right,
            fitted,
            color=_series_color(name, colors, reference_name=reference_name),
            xlim=xlim,
            ylim=ylim,
            title=name,
            xlabel=left,
            ylabel=right if index == 0 else None,
        )
        if index > 0:
            ax.tick_params(labelleft=False)
    return fig


def draw_tail_scatter_panel(
    ax,
    frame: pd.DataFrame,
    left: str,
    right: str,
    threshold: float,
    *,
    color: str,
    title: str,
    xlabel: str | None,
    ylabel: str | None,
    lim: tuple[float, float] = (-9.5, 9.5),
) -> None:
    """One tail-attribution panel with the central max-|coord| box."""
    values = frame[[left, right]].dropna()
    if not values.empty:
        ax.scatter(
            values[left],
            values[right],
            s=8,
            alpha=0.35,
            color=color,
            rasterized=False,
            linewidths=0,
            zorder=1,
        )
    from matplotlib.patches import Rectangle

    ax.add_patch(
        Rectangle(
            (-threshold, -threshold),
            2 * threshold,
            2 * threshold,
            fill=False,
            linestyle="--",
            edgecolor=current_style().muted,
            linewidth=1.1,
            zorder=2,
        )
    )
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_title(_label_name(title), loc="left", fontsize=current_style().title, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or "")
    _axes(ax, square=True)


def plot_tail_scatters(
    tables: Mapping[str, pd.DataFrame],
    left: str,
    right: str,
    threshold: float,
    *,
    colors: Mapping[str, str] | None = None,
    reference_name: str | None = None,
    lim: tuple[float, float] = (-9.5, 9.5),
    figsize: tuple[float, float] | None = None,
):
    """Aligned 1 x K scatters with a shared central-region box."""
    require_matplotlib()

    names = list(tables)
    colors = colors or _default_colors(names)
    reference_name = reference_name or names[0]
    width, height = _default_size(figsize, len(names), square=True, screen=(max(3.4 * len(names), 6.0), 4.2))
    fig, axes = _panel_grid(len(names), width, height, sharex=True, sharey=True)
    for index, (ax, name) in enumerate(zip(axes, names, strict=True)):
        draw_tail_scatter_panel(
            ax,
            tables[name],
            left,
            right,
            threshold,
            color=_series_color(name, colors, reference_name=reference_name),
            title=name,
            xlabel=left,
            ylabel=right if index == 0 else None,
            lim=lim,
        )
        if index > 0:
            ax.tick_params(labelleft=False)
    return fig


def plot_conditional_boxplots(
    tables: Mapping[str, pd.DataFrame],
    outcome: str,
    conditioners: Sequence[str],
    stratum_order: Sequence,
    *,
    colors: Mapping[str, str] | None = None,
    reference_name: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Aligned 1 x K stratum boxplots for a numeric outcome."""
    require_matplotlib()

    names = list(tables)
    colors = colors or _default_colors(names)
    reference_name = reference_name or names[0]
    labels = [", ".join(map(str, key if isinstance(key, tuple) else (key,))) for key in stratum_order]
    width, height = _default_size(figsize, len(names), square=False, screen=(max(3.4 * len(names), 6.0), 3.6))
    fig, axes = _panel_grid(len(names), width, height, sharey=True)
    for index, (ax, name) in enumerate(zip(axes, names, strict=True)):
        frame = tables[name]
        grouped = []
        for key in stratum_order:
            keys = key if isinstance(key, tuple) else (key,)
            mask = np.ones(len(frame), dtype=bool)
            for column, value in zip(conditioners, keys, strict=True):
                mask &= frame[column].to_numpy() == value
            grouped.append(frame.loc[mask, outcome].to_numpy())
        color = _series_color(name, colors, reference_name=reference_name)
        ax.boxplot(
            grouped,
            showfliers=False,
            patch_artist=False,
            medianprops={"color": color, "linewidth": 1.4},
            boxprops={"color": color},
            whiskerprops={"color": color},
            capprops={"color": color},
        )
        ax.set_title(_label_name(name), loc="left", fontsize=current_style().title, fontweight="bold", pad=6)
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=45, fontsize=current_style().tick)
        ax.set_xlabel(f"Stratum: {', '.join(conditioners)}")
        ax.set_ylabel(outcome if index == 0 else "")
        _axes(ax, square=False)
        if index > 0:
            ax.tick_params(labelleft=False)
    return fig


def plot_metric_bars(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    colors: Mapping[str, str] | None = None,
    reference: str | None = None,
    ylabel: str | None = None,
    value_format: str | None = "%.3g",
    figsize: tuple[float, float] | None = None,
):
    """Aligned 1 x K bar panels for comparable metrics (shared category order).

    Every panel has its own scale, so every panel labels its value axis. ``ylabel`` sets that label for all
    panels; left as ``None`` it is "KS statistic" for a KS column and the metric's own title otherwise, and
    an empty string turns the label off. Each bar states its value in ``value_format`` (``None`` for no
    value labels).
    """
    require_matplotlib()

    if frame.empty:
        raise ValueError("frame is empty")
    order = list(frame.index)
    colors = colors or _default_colors(order)
    screen = (max(3.0 * len(columns), 6.0), 3.2)
    width, height = _default_size(figsize, len(columns), square=False, screen=screen)
    fig, axes = _panel_grid(len(columns), width, height)
    bar_colors = [_series_color(name, colors, reference_name=reference) for name in order]
    tick_labels = [_label_name(name) for name in order]
    for ax, column in zip(axes, columns, strict=True):
        values = frame[column].to_numpy(dtype=float)
        bars = ax.bar(range(len(order)), values, color=bar_colors)
        # A value on every bar, so a zero (the reference against itself) is stated, not an invisible bar.
        if value_format:
            style = current_style()
            ax.bar_label(bars, fmt=value_format, fontsize=style.small, color=style.muted, padding=2)
        ax.margins(y=0.12)
        ax.set_ylabel(_value_label(column) if ylabel is None else ylabel)
        ax.set_xticks(range(len(order)), tick_labels, rotation=0, fontsize=current_style().tick)
        title_size = current_style().title
        ax.set_title(_metric_title(column), loc="left", fontsize=title_size, fontweight="bold", pad=6)
        if reference is not None and reference in frame.index:
            ax.axhline(float(frame.loc[reference, column]), color=current_style().muted, ls=":", lw=1)
        _axes(ax, square=False)
    return fig


def marginal_ks_frame(
    tables: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    reference: str,
) -> pd.DataFrame:
    """Two-sample KS statistic vs ``reference`` for each column and table."""
    from scipy.stats import ks_2samp

    if reference not in tables:
        raise KeyError(f"reference {reference!r} is not in tables")
    rows = []
    for name, frame in tables.items():
        row = {}
        for column in columns:
            if name == reference:
                row[column] = 0.0
                continue
            left = tables[reference][column].dropna().to_numpy(dtype=float)
            right = frame[column].dropna().to_numpy(dtype=float)
            if left.size == 0 or right.size == 0:
                row[column] = float("nan")
            else:
                row[column] = float(ks_2samp(left, right).statistic)
        rows.append(row)
    return pd.DataFrame(rows, index=list(tables))


def plot_ks_bars(
    tables: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    reference: str,
    colors: Mapping[str, str] | None = None,
    figsize: tuple[float, float] | None = None,
):
    """KS statistic vs ``reference`` for each column (public helper)."""
    frame = marginal_ks_frame(tables, columns, reference=reference)
    titled = frame.rename(columns={column: f"KS ({column})" for column in columns})
    return plot_metric_bars(
        titled,
        list(titled.columns),
        colors=colors,
        reference=reference,
        ylabel="KS statistic",
        figsize=figsize,
    )


def plot_marginal_densities(
    tables: Mapping[str, pd.DataFrame],
    columns: Sequence[str],
    *,
    colors: Mapping[str, str] | None = None,
    reference_name: str | None = None,
    figsize: tuple[float, float] | None = None,
):
    """Overlaid Gaussian KDEs for each numeric column (public helper)."""
    require_matplotlib()
    from scipy.stats import gaussian_kde

    names = list(tables)
    if not names:
        raise ValueError("tables is empty")
    if not columns:
        raise ValueError("columns is empty")
    colors = colors or _default_colors(names)
    reference_name = reference_name or names[0]
    screen = (max(3.4 * len(columns), 6.0), 3.4)
    width, height = _default_size(figsize, len(columns), square=False, screen=screen)
    fig, axes = _panel_grid(len(columns), width, height)
    for ax, column in zip(axes, columns, strict=True):
        series = {
            name: table[column].dropna().to_numpy(dtype=float)
            for name, table in tables.items()
        }
        filled = [values for values in series.values() if values.size >= 2]
        if not filled:
            ax.set_title(str(column), loc="left", fontsize=current_style().title, fontweight="bold", pad=6)
            _axes(ax, square=False)
            continue
        low = min(float(values.min()) for values in filled)
        high = max(float(values.max()) for values in filled)
        pad = 0.05 * (high - low) if high > low else 0.5
        grid = np.linspace(low - pad, high + pad, 256)
        for name, values in series.items():
            if values.size < 2:
                continue
            # Clip extreme bandwidth blow-ups on near-degenerate samples.
            try:
                density = gaussian_kde(values)(grid)
            except np.linalg.LinAlgError:
                continue
            color = _series_color(name, colors, reference_name=reference_name)
            width_line = 2.0 if name == reference_name else 1.5
            ax.plot(grid, density, color=color, lw=width_line, label=_label_name(name))
            if name == reference_name:
                ax.fill_between(grid, density, color=color, alpha=0.08, lw=0)
        ax.set_title(str(column), loc="left", fontsize=current_style().title, fontweight="bold", pad=6)
        ax.set_ylabel("Density" if ax is axes[0] else "")
        _axes(ax, square=False)
        if ax is axes[0]:
            ax.legend(frameon=False, fontsize=current_style().label, loc="best")
    return fig
