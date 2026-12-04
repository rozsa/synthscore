"""Shared figure set-up for the multi-panel plots: width, panel count per row and room for the footer."""

from __future__ import annotations

from math import ceil

from ._style import Style
from ._theme import FIGURE_DPI

__all__ = ["choose_columns", "panel_figure", "positive_frame"]


def choose_columns(count: int, limit: int) -> int:
    """Panels per row, at most ``limit``: the choice that leaves the fewest empty cells, then the widest.

    Four panels with room for three per row go two and two, not three and one. Never fewer than half of
    ``limit`` per row, so five panels are not stacked in one tall column.
    """
    limit = max(1, min(limit, count))
    smallest = 1 if limit == 1 else max(2, -(-limit // 2))
    return min(range(limit, smallest - 1, -1), key=lambda cols: (cols * ceil(count / cols) - count, -cols))


def panel_figure(
    figure_class,
    style: Style,
    count: int,
    *,
    max_cols: int = 3,
    cols: int | None = None,
    aspect: float = 0.8,
    figsize: tuple[float, float] | None = None,
    screen_panel: float = 3.4,
    min_panel: float = 1.6,
    extra_in: float = 0.0,
):
    """An unattached figure with ``count`` panels, laid out by Matplotlib; returns ``(figure, axes)``.

    The width is ``figsize[0]``, else the paper width of the style, else a width that gives each panel
    ``screen_panel`` inches. The panels per row are as many as keep each at least ``min_panel`` inches wide
    on a page (``screen_panel`` on a screen), unless ``cols`` fixes it. The height follows from the panel
    ``aspect`` (height over width) plus room for titles and labels, and ``extra_in`` for anything else.
    """
    page = style.name == "paper"
    available = figsize[0] if figsize else (style.width or screen_panel * min(max_cols, count) + 0.9)
    fits = int(available / (min_panel if page else screen_panel * 0.95))
    per_row = cols or choose_columns(count, min(max_cols, fits))
    width = figsize[0] if figsize else (style.width or screen_panel * per_row + 0.9)
    rows = ceil(count / per_row)
    panel = (width - 0.9) / per_row
    if figsize:
        height = figsize[1]
    else:
        height = rows * (aspect * panel + (0.8 if page else 0.95)) + (0.15 if page else 1.0) + extra_in
    figure = figure_class(
        figsize=(width, height), dpi=FIGURE_DPI, facecolor=style.figure, layout="constrained"
    )
    if style.notes:  # the footer is drawn at the bottom of the figure
        figure.get_layout_engine().set(rect=(0, 0.1 + 0.02 * ceil(count / 3), 1, 0.9))
    grid = figure.subplots(rows, per_row, squeeze=False).ravel()
    for ax in grid[count:]:
        ax.set_visible(False)
    return figure, list(grid[:count])


def positive_frame(values) -> bool:
    """Whether there is anything finite to draw."""
    import numpy as np

    array = np.asarray(values, dtype=float)
    return bool(np.isfinite(array).any())
