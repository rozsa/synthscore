"""Discrepancy-first Matplotlib helpers shared by the PDF reports."""

from __future__ import annotations

from collections.abc import Sequence
from textwrap import wrap

import numpy as np

from ._shared import INK, MUTED, PAPER, RULE, set_y_scale, style_axis


def _bare_axis(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)


def plot_diverging_bars(
    ax,
    *,
    title: str,
    note: str,
    labels: Sequence[str],
    mass_gaps: Sequence[float],
    smear_gaps: Sequence[float],
    retentions: Sequence[float] | None = None,
    color: str,
    xlim: tuple[float, float] | None = None,
    show_legend: bool = True,
) -> None:
    """Signed horizontal bars for exact-mass gap and near-spike excess."""
    if title or note:
        style_axis(ax, title, note, None)
    else:
        _bare_axis(ax)
    n = len(labels)
    if n == 0:
        ax.text(0.5, 0.5, "No spike gaps", ha="center", transform=ax.transAxes, fontsize=8)
        return
    y = np.arange(n)[::-1]
    mass = np.asarray(mass_gaps, dtype=float)
    smear = np.asarray(smear_gaps, dtype=float)
    height = 0.32
    ax.barh(y + height / 2, mass, height=height, color=color, alpha=0.9, label="Exact-mass gap")
    ax.barh(
        y - height / 2,
        smear,
        height=height,
        color=color,
        alpha=0.45,
        edgecolor=color,
        linewidth=0.8,
        label="Near-spike excess",
    )
    ax.axvline(0.0, color=MUTED, lw=1.1, ls=":", zorder=1)
    if retentions is not None:
        for yi, keep in zip(y, retentions, strict=True):
            if np.isfinite(keep):
                ax.text(
                    1.02,
                    yi,
                    f"ret {100 * keep:.0f}%",
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=7,
                    color=MUTED,
                )
    ax.set_yticks(y, ["\n".join(wrap(label, 28)) for label in labels])
    ax.set_ylim(-0.7, n - 0.3)
    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        extent = [*(mass[np.isfinite(mass)].tolist()), *(smear[np.isfinite(smear)].tolist()), 0.0]
        reach = max((abs(v) for v in extent), default=0.05)
        half = max(1.35 * reach, 0.05)
        ax.set_xlim(-half, half)
    ax.grid(axis="x", color=RULE, lw=0.85, alpha=0.9)
    ax.grid(axis="y", visible=False)
    if show_legend:
        ax.legend(loc="lower right", fontsize=7.5, frameon=False, handlelength=1.6)


def plot_paired_slopes(
    ax,
    *,
    title: str,
    note: str,
    left_name: str,
    right_name: str,
    left_values: Sequence[float],
    right_values: Sequence[float],
    left_color: str,
    right_color: str,
    min_span: float = 0.0,
) -> None:
    """Connect per-split values from baseline (left) to the compared series (right)."""
    style_axis(ax, title, note, None)
    left = np.asarray(left_values, dtype=float)
    right = np.asarray(right_values, dtype=float)
    ok = np.isfinite(left) & np.isfinite(right)
    left, right = left[ok], right[ok]
    ticks = [
        "\n".join(wrap(left_name, 18)),
        "\n".join(wrap(right_name, 18)),
    ]
    ax.set_xticks([0, 1], ticks)
    ax.set_xlim(-0.25, 1.25)
    if left.size == 0:
        ax.text(0.5, 0.5, "No paired splits", ha="center", transform=ax.transAxes, fontsize=8)
        return
    won = int((right < left).sum())
    lost = int((right > left).sum())
    tied = int(left.size - won - lost)
    for a, b in zip(left, right, strict=True):
        better = b < a
        worse = b > a
        color = right_color if better else (left_color if worse else MUTED)
        ax.plot([0, 1], [a, b], color=color, lw=1.6, alpha=0.75, solid_capstyle="round", zorder=2)
        ax.plot(0, a, "o", ms=5.5, color=left_color, mec=PAPER, mew=0.6, zorder=3)
        ax.plot(1, b, "o", ms=5.5, color=right_color, mec=PAPER, mew=0.6, zorder=3)
    mean_left, mean_right = float(left.mean()), float(right.mean())
    ax.plot([0, 1], [mean_left, mean_right], color=INK, lw=2.2, alpha=0.9, zorder=4)
    delta = mean_right - mean_left
    summary = f"Δ mean {delta:+.3g} · won {won}, lost {lost}"
    if tied:
        summary += f", tied {tied}"
    ax.text(0.5, 1.01, summary, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    set_y_scale(ax, [mean_left, mean_right, *left.tolist(), *right.tolist()], "data", min_span=min_span)
    bottom, top = ax.get_ylim()
    span = top - bottom or 1.0
    ax.set_ylim(bottom - 0.04 * span, top + 0.1 * span)


def plot_relative_improvement(
    ax,
    *,
    title: str,
    note: str,
    metrics: Sequence[str],
    left_name: str,
    right_name: str,
    left_values: Sequence[float],
    right_values: Sequence[float],
    color: str,
    floor: float = 1e-3,
    clip: float = 1.5,
) -> None:
    """Signed relative error change of ``left`` versus ``right``.

    For each metric, ``(right - left) / right`` when ``|right| >= floor``.
    Positive means ``left`` has lower error (improvement of left over right).
    Extreme ratios are clipped to ``±clip`` for display; raw values stay annotated.
    """
    if title or note:
        style_axis(ax, title, note, None)
    else:
        _bare_axis(ax)
    n = len(metrics)
    if n == 0:
        ax.text(0.5, 0.5, "No measures to compare", ha="center", transform=ax.transAxes, fontsize=8)
        return
    y = np.arange(n)[::-1]
    left = np.asarray(left_values, dtype=float)
    right = np.asarray(right_values, dtype=float)
    values = np.full(n, np.nan)
    labels: list[str] = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if not (np.isfinite(a) and np.isfinite(b)) or abs(b) < floor:
            labels.append(f"{a:.3g} vs {b:.3g}" if np.isfinite(a) and np.isfinite(b) else "n/a")
            continue
        raw = (b - a) / b
        values[i] = float(np.clip(raw, -clip, clip))
        tag = f"{100 * raw:+.0f}%"
        if abs(raw) > clip:
            tag += " (clipped)"
        labels.append(f"{tag} · {a:.3g} vs {b:.3g}")
    for yi, value, label in zip(y, values, labels, strict=True):
        if not np.isfinite(value):
            ax.text(0.0, yi, label, ha="left", va="center", fontsize=7.5, color=MUTED)
            continue
        ax.barh(yi, value, height=0.55, color=color, alpha=0.85)
        ax.text(
            1.02,
            yi,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7,
            color=MUTED,
        )
    ax.axvline(0.0, color=MUTED, lw=1.1, ls=":", zorder=1)
    ax.set_yticks(y, ["\n".join(wrap(name, 28)) for name in metrics])
    ax.set_ylim(-0.7, n - 0.3)
    finite = values[np.isfinite(values)]
    reach = max(float(np.max(np.abs(finite))) if finite.size else 0.2, 0.2)
    ax.set_xlim(-reach * 1.15, reach * 1.15)
    ax.grid(axis="x", color=RULE, lw=0.85, alpha=0.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Relative error drop of {left_name} vs {right_name}", fontsize=8, color=MUTED)
