"""Compatibility surface of the reporting helpers.

The code lives in four modules with one-way dependencies: ``_theme`` (colours and axis style),
``_specs`` (names, wording and scales of the scores), ``_pages`` (PDF page layout) and ``_ranking``
(ranking and detail-table notes). Import from them directly in new code; this module only re-exports.
"""

from __future__ import annotations

from ._pages import (  # noqa: F401
    _fit_plot_rows,
    _masthead,
    _note_sections,
    new_page,
    plot_area_top,
    set_y_scale,
    style_axis,
    write_grid_pages,
    write_note_pages,
)
from ._ranking import (  # noqa: F401
    SPECIAL_DETAIL_TABLES,
    Chart,
    _coverage_notes,
    all_ideal,
    rank_charts,
    separation,
    special_detail_notes,
)
from ._specs import (  # noqa: F401
    _ACRONYMS,
    _COLUMN_UNIT_GAPS,
    _DIRECTION_ARROW,
    _GAP_TITLES,
    _LOCATION,
    _LOWER,
    _RELATIVE,
    _SHARE,
    _SIGNED,
    _SPIKE_READINGS,
    _SPIKE_TITLES,
    _TARGET_WORDS,
    FIELDS,
    LABELS,
    MIN_SPAN,
    ROW_KEYS,
    SCORE_MEANINGS,
    SCORE_SPAN,
    SPIKE_FIELD_ORDER,
    SPIKE_ROLE_FIELDS,
    Field,
    Line,
    _percentile,
    column_spreads,
    field_note,
    field_spec,
    field_title,
    gap_span,
    label,
    row_context,
    score_note,
    score_span,
    score_title,
    target_noun,
)
from ._theme import (  # noqa: F401
    COLORS,
    FIGURE_DPI,
    INK,
    MUTED,
    PAGE_HEIGHT,
    PAPER,
    RULE,
    require_matplotlib,
    style_panel,
)
