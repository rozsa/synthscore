"""PDF page layout and the axis scaling shared by the report pages."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from textwrap import wrap

import numpy as np

from ._specs import Line
from ._theme import INK, MUTED, PAGE_HEIGHT, PAPER, RULE, require_matplotlib


def set_y_scale(
    ax,
    values: list[float],
    scale: str,
    *,
    min_span: float = 0.0,
    highest: float = np.inf,
) -> None:
    """Set limits and ticks, leaving room above the points for their labels.

    ``signed`` is centred on 0 and ``ratio`` on 1, both ideals. ``zero`` starts
    at 0 when no value is negative, for errors, frequencies and counts. ``data``
    follows the values. ``min_span`` is the smallest half-range of a centred axis,
    or the smallest top of a ``zero`` axis, so that a negligible difference is
    not stretched to fill the plot. No tick is drawn above ``highest``, the
    largest value the quantity can take.
    """
    from matplotlib.ticker import MaxNLocator

    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    lowest_tick = -np.inf
    if scale in ("signed", "ratio"):
        centre = 1.0 if scale == "ratio" else 0.0
        reach = max(abs(low - centre), abs(high - centre))
        half = max(1.5 * reach, min_span) or 1.0
        bottom, top = centre - half, centre + half
        if scale == "ratio":
            # A ratio cannot be negative. The margin keeps markers at zero whole.
            bottom, lowest_tick = max(bottom, -0.05), 0.0
    elif scale == "zero" and low >= 0:
        top = max(1.35 * high, min_span) or 1.0
        # Space below zero keeps markers at zero whole. It gets no ticks.
        bottom, lowest_tick = -0.08 * top, 0.0
    else:
        span = high - low
        # Nearly constant values would otherwise be zoomed in to rounding noise.
        if span <= 1e-9 * max(abs(low), abs(high)):
            span = 0.1 * abs(high) or 1.0
        bottom, top = low - 0.2 * span, high + 0.35 * span
        if low >= 0:
            bottom, lowest_tick = max(bottom, -0.08 * top), 0.0
    ax.set_ylim(bottom, top)
    start = max(bottom, lowest_tick)
    ticks = MaxNLocator(4).tick_values(start, min(top, highest))
    ax.set_yticks([tick for tick in ticks if start <= tick <= min(top, highest)])
    ax.ticklabel_format(axis="y", useOffset=False)


def style_axis(ax, title: str, note: str, line: Line | None) -> None:
    title_lines = wrap(title, 46) or [title]
    note_lines = [part for chunk in note.split("\n") for part in wrap(chunk, 70)] if note else []
    # Title above the note; pad is in points above the axes.
    pad = 7 + 10 * len(note_lines)
    ax.set_title("\n".join(title_lines), loc="left", weight="bold", fontsize=11, pad=pad)
    if note_lines:
        # Just above the axes, under the title — never into the data area.
        ax.text(
            0,
            1.01,
            "\n".join(note_lines),
            transform=ax.transAxes,
            fontsize=7.5,
            color=MUTED,
            linespacing=1.25,
            va="bottom",
        )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.grid(axis="y", color=RULE, lw=0.85, alpha=0.9)
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)
    if line is not None:
        ax.axhline(line.level, color=MUTED, lw=1.15, ls="--" if line.measured else ":", zorder=1, alpha=0.9)
        # The label sits past the right edge so it cannot cover a point's value.
        ax.annotate(
            f"{line.label}\n{line.level:.3g}",
            (1, line.level),
            xycoords=("axes fraction", "data"),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=MUTED,
        )


def plot_area_top(
    heading: str,
    detail: str = "",
    *,
    floor: float = 0.58,
    ceiling: float = 0.78,
) -> float:
    """Axes top in figure coordinates, below the wrapped masthead text."""
    heading_lines = wrap(heading, 72) or [heading]
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    return min(
        ceiling,
        max(floor, 0.945 - 0.028 * len(heading_lines) - 0.022 * len(detail_lines) - 0.05),
    )


def new_page(width: float, report: str, heading: str, detail: str = ""):
    """Create a uniform landscape page with masthead text."""
    _, figure_type = require_matplotlib()
    figure = figure_type(figsize=(width, PAGE_HEIGHT), facecolor=PAPER)
    figure.text(0.07, 0.975, report, size=9, color=MUTED)
    heading_lines = wrap(heading, 72) or [heading]
    figure.text(
        0.07,
        0.945,
        "\n".join(heading_lines),
        size=17,
        weight="bold",
        color=INK,
        linespacing=1.15,
        va="top",
    )
    detail_top = 0.945 - 0.028 * len(heading_lines) - 0.012
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    if detail_lines:
        figure.text(
            0.07,
            detail_top,
            "\n".join(detail_lines),
            color=MUTED,
            size=9,
            linespacing=1.35,
            va="top",
        )
    return figure


def _masthead(figure, report: str, heading: str, detail: str = "") -> None:
    """Add the report name, page heading, and detail to an existing figure."""
    # Kept for write_grid_pages, which creates the figure before fitting rows.
    figure.text(0.07, 0.975, report, size=9, color=MUTED)
    heading_lines = wrap(heading, 72) or [heading]
    figure.text(
        0.07,
        0.945,
        "\n".join(heading_lines),
        size=17,
        weight="bold",
        color=INK,
        linespacing=1.15,
        va="top",
    )
    detail_top = 0.945 - 0.028 * len(heading_lines) - 0.012
    detail_lines = [line for part in detail.split("\n") for line in wrap(part, 118)] if detail else []
    if detail_lines:
        figure.text(
            0.07,
            detail_top,
            "\n".join(detail_lines),
            color=MUTED,
            size=9,
            linespacing=1.35,
            va="top",
        )


def _fit_plot_rows(figure, rows: int) -> bool:
    """Reserve space for the actual text above and below each row."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    figure.draw_without_rendering()
    renderer = canvas.get_renderer()
    height = figure.bbox.height
    gap = 10 * figure.dpi / 72 / height
    above, below = [], []
    for row in range(rows):
        axes = figure.axes[2 * row : 2 * row + 2]
        bounds = [(ax.bbox, ax.get_tightbbox(renderer)) for ax in axes]
        above.append(max(0.0, *(tight.y1 - box.y1 for box, tight in bounds)) / height)
        below.append(max(0.0, *(box.y0 - tight.y0 for box, tight in bounds)) / height)

    top = min(text.get_window_extent(renderer).y0 for text in figure.texts) / height - gap
    bottom = max((legend.get_window_extent(renderer).y1 / height for legend in figure.legends), default=0.04)
    plot_height = (top - bottom - sum(above) - sum(below) - rows * gap) / rows
    if rows > 1 and plot_height * figure.get_figheight() * 72 < 55:
        return False
    for row in range(rows):
        top -= above[row]
        for ax in figure.axes[2 * row : 2 * row + 2]:
            position = ax.get_position()
            ax.set_position((position.x0, top - plot_height, position.width, plot_height))
        top -= plot_height + below[row] + gap
    return True


def write_grid_pages(
    pdf,
    report: str,
    heading: str,
    detail: str,
    items: list,
    draw: Callable,
    width: float,
    *,
    rows: int = 3,
    finish: Callable | None = None,
) -> list:
    """Draw items two to a row and return the figures.

    ``report`` is the small running name; ``heading`` is the large page title.
    ``finish`` can add to each figure before it is saved. Leftover pages use
    fewer rows; page size stays ``PAGE_HEIGHT`` so slides do not resize.
    """
    _, figure_type = require_matplotlib()
    figures = []
    index = 0
    while index < len(items):
        page_rows = min(rows, max(1, (len(items) - index + 1) // 2))
        while True:
            figure = figure_type(figsize=(width, PAGE_HEIGHT), facecolor=PAPER)
            _masthead(figure, report, heading, detail)
            grid = figure.add_gridspec(page_rows, 2, left=0.08, right=0.94, wspace=0.28)
            batch = items[index : index + 2 * page_rows]
            for slot, item in enumerate(batch):
                cell = grid[0, :] if len(batch) == 1 else grid[slot // 2, slot % 2]
                draw(figure.add_subplot(cell), item)
            if finish is not None:
                finish(figure)
            if _fit_plot_rows(figure, page_rows):
                break
            page_rows -= 1
            if page_rows < 1:
                break
        pdf.savefig(figure)
        figures.append(figure)
        index += len(batch)
    return figures


def _note_sections(
    notes: Sequence[str] | Sequence[tuple[str, Sequence[str]]],
) -> list[tuple[str, list[str]]]:
    """Accept a flat note list or ``(heading, notes)`` groups from comparisons."""
    if not notes:
        return []
    if isinstance(notes[0], str):
        return [("", list(dict.fromkeys(notes)))]  # type: ignore[arg-type]
    sections = []
    for heading, items in notes:  # type: ignore[misc]
        unique = list(dict.fromkeys(items))
        if unique:
            sections.append((str(heading), unique))
    return sections


def write_note_pages(
    pdf,
    notes: Sequence[str] | Sequence[tuple[str, Sequence[str]]],
    report: str = "",
    *,
    heading: str = "What is not plotted, and why",
) -> None:
    """Write paginated notes, keeping each note whole where possible."""
    page_heading = heading
    sections = _note_sections(notes)
    if not sections:
        return
    _, figure_type = require_matplotlib()
    # Blocks are atomic: a heading, a blank spacer, or one wrapped note.
    blocks: list[tuple[str, list[str]]] = []
    for index, (heading, items) in enumerate(sections):
        if index and heading:
            blocks.append(("blank", [""]))
        if heading:
            blocks.append(("heading", [heading]))
        for note in items:
            blocks.append(("note", wrap(note, 108) or [note]))

    capacity = 24
    start = 0
    while start < len(blocks):
        used, end = 0, start
        while end < len(blocks):
            kind, lines = blocks[end]
            need = 1 if kind == "blank" else len(lines)
            if end > start and used + need > capacity:
                break
            used += need
            end += 1
        if end == start:
            end = start + 1  # one note longer than a page
        # Do not end a page on a bare section heading.
        if end - start >= 2 and blocks[end - 1][0] == "heading":
            end -= 1
        figure = figure_type(figsize=(11.7, 8.3), facecolor=PAPER)
        _masthead(figure, report or "SynthScore", page_heading)
        row = 0
        for kind, lines in blocks[start:end]:
            if kind == "blank":
                row += 1
                continue
            for line in lines:
                y = 0.86 - row * 0.028
                if kind == "heading":
                    figure.text(0.07, y, line, size=10, weight="bold", color=INK)
                else:
                    figure.text(0.07, y, line, size=9, color=MUTED)
                row += 1
        pdf.savefig(figure)
        start = end
