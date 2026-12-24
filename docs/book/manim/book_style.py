"""Shared visual style and helpers for the book's static Manim figures.

All labels use Manim's native Text/MarkupText (no LaTeX). Chapter scripts add
the parent directory to sys.path and import this module.
"""

from __future__ import annotations

import numpy as np
from manim import *

BG = "#FFFFFF"
INK = "#0F172A"
MUTED = "#475569"
AXIS = "#64748B"
GRID = "#CBD5E1"
PANEL = "#F8FAFC"
PANEL_STROKE = "#E2E8F0"

BLUE = "#2563EB"
ORANGE = "#EA580C"
PURPLE = "#7C3AED"
TEAL = "#0D9488"
ROSE = "#E11D48"
AMBER = "#B45309"
AMBER_HL = "#D97706"
AMBER_BG = "#FFF7ED"
AMBER_STROKE = "#FDBA74"
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
GREEN_STROKE = "#86EFAC"

FONT = "Noto Sans"


def T(text, size=22, color=INK, weight=NORMAL, **kwargs):
    return Text(text, font=FONT, font_size=size, color=color, weight=weight, **kwargs)


def M(markup, size=22, color=INK, weight=NORMAL, **kwargs):
    return MarkupText(markup, font=FONT, font_size=size, color=color, weight=weight, **kwargs)


def header(title, subtitle=None):
    title_m = T(title, 34, INK, BOLD).move_to([0, 3.48, 0])
    # keep long titles and subtitles inside the frame instead of clipping at the edges
    if title_m.width > 13.6:
        title_m.scale_to_fit_width(13.6)
    if subtitle is None:
        return VGroup(title_m)
    sub_m = M(subtitle, 20, MUTED) if isinstance(subtitle, str) else subtitle
    if sub_m.width > 13.6:
        sub_m.scale_to_fit_width(13.6)
    sub_m.move_to([0, 2.92, 0])
    return VGroup(title_m, sub_m)


def density_color(rho):
    return interpolate_color(ManimColor("#F8FAFC"), ManimColor("#1E293B"), float(np.clip(rho, 0, 1)))


def soft_blue_color(rho):
    return interpolate_color(ManimColor("#EFF6FF"), ManimColor("#1D4ED8"), float(np.clip(rho, 0, 1)))


def rounded_panel(center, width, height, fill=PANEL, stroke=PANEL_STROKE, radius=0.18):
    rect = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=radius,
        fill_color=fill,
        fill_opacity=1,
        stroke_color=stroke,
        stroke_width=1.5,
    )
    rect.move_to([center[0], center[1], 0])
    return rect


def make_plot_axes(
    origin,
    width,
    height,
    xlim,
    ylim,
    xticks,
    yticks,
    xtick_labels=None,
    ytick_labels=None,
    x_label=None,
    y_label=None,
    tick_font=15,
    label_font=19,
    x_label_buff=0.55,
    y_label_buff=0.82,
    tick_len=0.06,
):
    """Draw a minimal 2-D axis frame with native Text tick labels.

    Returns (c2p, group), where c2p(x, y) maps data coordinates to scene points.
    """
    ox, oy = origin
    xmin, xmax = xlim
    ymin, ymax = ylim
    g = VGroup()
    g.add(
        Line([ox, oy, 0], [ox + width, oy, 0], color=AXIS, stroke_width=2.2),
        Line([ox, oy, 0], [ox, oy + height, 0], color=AXIS, stroke_width=2.2),
    )

    def c2p(x, y):
        return np.array(
            [
                ox + (x - xmin) / (xmax - xmin) * width,
                oy + (y - ymin) / (ymax - ymin) * height,
                0.0,
            ]
        )

    if xtick_labels is None:
        xtick_labels = [f"{v:g}" for v in xticks]
    if ytick_labels is None:
        ytick_labels = [f"{v:g}" for v in yticks]

    for x, lab in zip(xticks, xtick_labels):
        px, py, _ = c2p(x, ymin)
        tick = Line([px, py, 0], [px, py - tick_len, 0], color=AXIS, stroke_width=1.8)
        g.add(tick)
        if lab is not None:
            txt = T(lab, tick_font, MUTED)
            txt.next_to(tick, DOWN, buff=0.07)
            g.add(txt)

    for y, lab in zip(yticks, ytick_labels):
        px, py, _ = c2p(xmin, y)
        tick = Line([px, py, 0], [px - tick_len, py, 0], color=AXIS, stroke_width=1.8)
        g.add(tick)
        if lab is not None:
            txt = T(lab, tick_font, MUTED)
            txt.next_to(tick, LEFT, buff=0.07)
            g.add(txt)

    if x_label is not None:
        g.add(M(x_label, label_font, INK).move_to([ox + width / 2, oy - x_label_buff, 0]))
    if y_label is not None:
        g.add(M(y_label, label_font, INK).rotate(PI / 2).move_to([ox - y_label_buff, oy + height / 2, 0]))

    return c2p, g


def plot_curve(c2p, func, xlim, color, stroke_width=4.2, dashed=False, num_dashes=20):
    curve = ParametricFunction(
        lambda x: c2p(x, func(x)),
        t_range=list(xlim),
        color=color,
        stroke_width=stroke_width,
    )
    if dashed:
        return DashedVMobject(curve, num_dashes=num_dashes, dashed_ratio=0.55, color=color)
    return curve


def legend_line(color, dashed=False, width=0.42):
    if dashed:
        return DashedLine(
            [-width / 2, 0, 0], [width / 2, 0, 0], color=color, stroke_width=2.6, dash_length=0.065, dashed_ratio=0.55
        )
    return Line([-width / 2, 0, 0], [width / 2, 0, 0], color=color, stroke_width=3.6)


def legend_row(label, color, dashed=False, font_size=17, sample_width=0.42):
    text_m = label if isinstance(label, Mobject) else M(label, font_size, INK)
    return VGroup(legend_line(color, dashed, sample_width), text_m).arrange(RIGHT, buff=0.18)


def legend_block(rows, center, buff=0.12):
    group = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=buff)
    group.move_to([center[0], center[1], 0])
    return group


def dashed_segment(c2p, x1, y1, x2, y2, color=MUTED):
    return DashedLine(
        c2p(x1, y1),
        c2p(x2, y2),
        color=color,
        stroke_width=2.0,
        dash_length=0.065,
        dashed_ratio=0.55,
    )


def cell_squares(
    field,
    center,
    cell_size,
    spacing,
    color_func=density_color,
    stroke_color=GRID,
    stroke_width=1.1,
    corner_radius=0.0,
):
    """Draw a rows x cols array of colored cells centered at `center`."""
    arr = np.asarray(field, dtype=float)
    rows, cols = arr.shape
    cx, cy = center
    out = VGroup()
    for r in range(rows):
        for c in range(cols):
            if corner_radius > 0:
                cell = RoundedRectangle(
                    width=cell_size,
                    height=cell_size,
                    corner_radius=corner_radius,
                    fill_color=color_func(arr[r, c]),
                    fill_opacity=1,
                    stroke_color=stroke_color,
                    stroke_width=stroke_width,
                )
            else:
                cell = Square(
                    side_length=cell_size,
                    fill_color=color_func(arr[r, c]),
                    fill_opacity=1,
                    stroke_color=stroke_color,
                    stroke_width=stroke_width,
                )
            cell.move_to([cx + (c - (cols - 1) / 2) * spacing, cy + ((rows - 1) / 2 - r) * spacing, 0])
            out.add(cell)
    return out


def arrow(start, end, color=MUTED, stroke_width=4, tip_length=0.16):
    return Arrow(
        start,
        end,
        buff=0,
        color=color,
        stroke_width=stroke_width,
        tip_length=tip_length,
        max_tip_length_to_length_ratio=0.35,
    )


def on_bg(m, color=BG, opacity=0.92, buff=0.04):
    """A label on a background patch, so grid lines and curves do not run through its text."""
    return VGroup(BackgroundRectangle(m, color=color, fill_opacity=opacity, buff=buff), m)
