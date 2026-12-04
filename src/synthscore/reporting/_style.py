"""Looks for the figures: the screen look of the reports, and a look for figures that go into a paper.

Every figure helper reads the current :class:`Style` when it draws, so one ``with paper_style():`` block
changes all of them together: sizes in points, colours, the figure width and whether the explanatory note
is drawn on the figure. Outside the block the helpers draw the screen look.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from ._theme import COLORS, INK, MUTED, PAPER, RULE

__all__ = ["Style", "current_style", "fit_margins", "paper_style", "save_figure"]

#: Figure widths in inches. These are common choices: a column of a two-column template, the text width of a
#: single-column template, and the full width of a two-column template. Pass inches for an exact template.
PAPER_WIDTHS = {"column": 3.4, "text": 5.5, "double": 7.0}
#: Okabe and Ito's colour-blind-safe palette, without the yellow, which is too pale on white.
_OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
_SERIF = ["STIXGeneral", "Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"]
_SANS = ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"]


@dataclass(frozen=True)
class Style:
    """Colours, sizes and behaviour shared by the figure helpers. Sizes are in points."""

    name: str
    figure: str  # background of the figure
    panel: str  # background of each plotting area
    ink: str  # text and axis marks
    muted: str  # secondary text, reference lines
    rule: str  # faint grid and separator lines
    palette: tuple[str, ...]  # one colour per model, in order
    better: str  # a difference whose whole interval favours the candidate
    worse: str  # a difference whose whole interval favours the baseline
    unclear: str  # a difference whose interval includes zero
    candidate: str  # the candidate model in a two-model panel
    baseline: str  # the baseline model in a two-model panel
    title: float
    label: float
    tick: float
    note: float
    small: float
    hairline: float  # width of grid and separator lines, in points
    width: float | None  # default figure width in inches; None lets each helper choose
    notes: bool  # draw the explanatory note on the figure (otherwise it is only stored on it)
    font_family: str | None = None  # None leaves matplotlib's own


SCREEN = Style(
    name="screen",
    figure=PAPER,
    panel=PAPER,
    ink=INK,
    muted=MUTED,
    rule=RULE,
    palette=tuple(color for index, color in enumerate(COLORS) if index != 2),
    better="#3F8A3C",
    worse="#C0392B",
    unclear=MUTED,
    candidate=COLORS[5],
    baseline=COLORS[8],
    title=10.5,
    label=8.0,
    tick=8.0,
    note=7.5,
    small=7.0,
    hairline=0.85,
    width=None,
    notes=True,
)

_current: list[Style] = [SCREEN]


def current_style() -> Style:
    """The style the figure helpers draw with now."""
    return _current[-1]


@contextmanager
def _use(style: Style) -> Iterator[Style]:
    _current.append(style)
    try:
        yield style
    finally:
        _current.pop()


def paper_style(width: str | float = "double", *, font: str = "serif"):
    """Draw every figure helper for a paper: white, colour-blind-safe, sized for the page.

    Use it as a context manager around the plotting calls::

        with ss.reporting.paper_style("column"):
            fig = ss.reporting.plot_paired_deltas(table, candidate="DiT", baseline="TabPFN")
        ss.reporting.save_figure(fig, "paired.pdf")

    ``width`` is ``"column"`` (3.4 in), ``"text"`` (5.5 in), ``"double"`` (7.0 in), or a number of inches for
    your template's exact width. Figures are drawn at that width, so a point on the figure is a point on the
    page when it is included at full width, and no text is smaller than 6 pt. ``font`` is ``"serif"``
    (Times-like STIX, shipped with Matplotlib, so the result does not depend on the machine) or ``"sans"``.
    Colours come from the Okabe-Ito colour-blind-safe palette on a white background. The explanatory
    note is not drawn on the figure, since it belongs in the caption; it is stored as
    ``figure.synthscore_note``. Fonts are embedded as TrueType in PDF and PostScript output, which journals
    accept and which keeps the text selectable.
    """
    if isinstance(width, str):
        if width not in PAPER_WIDTHS:
            choices = sorted(PAPER_WIDTHS)
            raise ValueError(f"width must be a number of inches or one of {choices}; got {width!r}")
        inches = PAPER_WIDTHS[width]
    else:
        inches = float(width)
        if inches < 2.0:
            raise ValueError("width must be at least 2 inches")
    if font not in ("serif", "sans"):
        raise ValueError("font must be 'serif' or 'sans'")
    style = replace(
        SCREEN,
        name="paper",
        figure="#FFFFFF",
        panel="#FFFFFF",
        ink="#111111",
        muted="#555555",
        rule="#D4D4D4",
        palette=_OKABE_ITO,
        better="#009E73",
        worse="#D55E00",
        unclear="#777777",
        candidate="#0072B2",
        baseline="#CC79A7",
        title=8.0,
        label=7.0,
        tick=6.5,
        note=6.0,
        small=6.0,
        hairline=0.4,
        width=inches,
        notes=False,
        font_family=font,
    )
    return _PaperContext(style)


class _PaperContext:
    """Context manager that sets the paper style and the Matplotlib text settings that go with it."""

    def __init__(self, style: Style) -> None:
        self.style = style
        self._stack: list = []

    def __enter__(self) -> Style:
        import matplotlib

        family = self.style.font_family
        # Name the fonts themselves: a generic "serif" is resolved when the figure is drawn, which is
        # usually after this block has ended, and would then fall back to Matplotlib's default font.
        from matplotlib import font_manager

        installed = {font.name for font in font_manager.fontManager.ttflist}
        wanted = _SERIF if family == "serif" else _SANS
        fonts = [name for name in wanted if name in installed] or wanted[-1:]
        rc = {
            "font.family": fonts,
            f"font.{family}": fonts,
            "mathtext.fontset": "stix" if family == "serif" else "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
        }
        context = matplotlib.rc_context(rc)
        context.__enter__()
        use = _use(self.style)
        use.__enter__()
        self._stack = [use, context]
        return self.style

    def __exit__(self, *exc) -> None:
        for manager in self._stack:
            manager.__exit__(*exc)
        self._stack = []


def put_note(figure, text: str, *, x: float = 0.02, y: float = 0.012, width: int = 170) -> None:
    """Keep the note on the figure object; draw it unless the style leaves it to the caption."""
    from textwrap import wrap

    figure.synthscore_note = " ".join(text.split())
    style = current_style()
    if style.notes:
        body = "\n".join("\n".join(wrap(paragraph, width)) for paragraph in text.split("\n"))
        figure.text(x, y, body, fontsize=style.note, color=style.muted, va="bottom", linespacing=1.5)
    fit_margins(figure)


def fit_margins(figure, *, pad: float = 0.05, passes: int = 3) -> None:
    """Move the contents so the space around them is ``pad`` inches on every side, keeping the figure size.

    Axes, figure-level legends and text are remapped together, so their relative positions are kept and the
    drawing grows slightly to fill the width and height. Only for a style that draws for a page. A figure
    laid out by Matplotlib itself (constrained layout) keeps its panels' places and has its height trimmed.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox

    if current_style().name != "paper":
        return
    width, height = figure.get_size_inches()
    canvas = FigureCanvasAgg(figure)
    if figure.get_layout_engine() is not None:  # Matplotlib places the panels; trim the height around them
        for _ in range(max(passes, 8)):
            canvas.draw()
            box = figure.get_tightbbox(canvas.get_renderer())
            slack = box.y0 + (height - box.y1) - 2 * pad
            if abs(slack) < 0.02:
                break
            height = max(height - slack, 1.0)
            figure.set_size_inches(width, height)
        return
    for _ in range(passes):
        canvas.draw()
        box = figure.get_tightbbox(canvas.get_renderer())
        left, bottom = box.x0 - pad, box.y0 - pad
        span_x, span_y = box.x1 - box.x0 + 2 * pad, box.y1 - box.y0 + 2 * pad
        if min(span_x, span_y) <= 0 or (abs(left) < 0.01 and abs(width - span_x - left) < 0.01
                                       and abs(bottom) < 0.01 and abs(height - span_y - bottom) < 0.01):
            break
        sx, sy = width / span_x, height / span_y

        def x_of(x, left=left, sx=sx):  # a figure fraction, remapped
            return (x * width - left) * sx / width

        def y_of(y, bottom=bottom, sy=sy):
            return (y * height - bottom) * sy / height

        for ax in figure.axes:
            p = ax.get_position()
            ax.set_position(Bbox([[x_of(p.x0), y_of(p.y0)], [x_of(p.x1), y_of(p.y1)]]))
        for text in figure.texts:
            x, y = text.get_position()
            text.set_position((x_of(x), y_of(y)))
        for legend in figure.legends:
            anchor = legend.get_bbox_to_anchor().transformed(figure.transFigure.inverted())
            legend.set_bbox_to_anchor(
                Bbox([[x_of(anchor.x0), y_of(anchor.y0)], [x_of(anchor.x1), y_of(anchor.y1)]]),
                transform=figure.transFigure,
            )


def save_figure(figure, path: str | Path, *, dpi: int = 300) -> Path:
    """Save a figure for a paper: tight margins, and TrueType fonts embedded in PDF or PostScript.

    The format comes from the extension. ``.pdf`` and ``.svg`` are vector and are what a paper wants; ``.png``
    is raster at ``dpi``. The figure's own background is kept. Returns the path written.
    """
    import matplotlib

    path = Path(path)
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        figure.savefig(
            path, dpi=dpi, bbox_inches="tight", pad_inches=0.03, facecolor=figure.get_facecolor(),
        )
    return path
