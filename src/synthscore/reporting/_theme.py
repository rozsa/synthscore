"""Colours, resolution and axis style shared by every figure the reporting package draws."""

from __future__ import annotations

COLORS = (
    "#1E7C86",
    "#C25A34",
    "#5F6B64",
    "#5656A0",
    "#9A6B24",
    "#2A6FBF",
    "#A83D6F",
    "#4A7F24",
    "#C08512",
    "#5A4A42",
)


PAPER, INK, MUTED, RULE = "#F7F5EF", "#132A2E", "#4E5E62", "#D5DDD8"


PAGE_HEIGHT = 8.3  # uniform PDF page height in inches


#: Resolution of every figure the helpers return.
FIGURE_DPI = 120


def style_panel(
    ax, *, square: bool = False, left_spine: bool = True, tick_length: float = 3.0, grid_x: bool = False,
    dark_axes: bool = False,
) -> None:
    """The look shared by the figure helpers: plain panel, thin rules, small ink ticks, in the current style.

    ``square`` forces a square plotting area. ``left_spine`` and ``tick_length`` choose between axes with a
    left rule and ticks and axes without them (forest plots). ``grid_x`` draws faint vertical grid lines.
    ``dark_axes`` draws the axis lines in the secondary text colour, for value axes that must read as axes.
    """
    from ._style import current_style

    style = current_style()
    line = style.muted if dark_axes else style.rule
    ax.set_facecolor(style.panel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left_spine)
    ax.spines["left"].set_color(line)
    ax.spines["bottom"].set_color(line)
    ax.tick_params(length=tick_length, labelsize=style.tick, colors=style.ink)
    ax.grid(False)
    if grid_x:
        ax.grid(axis="x", color=style.rule, lw=style.hairline, alpha=0.9)
        ax.set_axisbelow(True)
    if square:
        ax.set_box_aspect(1)


def require_matplotlib():
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError("PDF export requires the 'reporting' extra") from error
    return PdfPages, Figure
