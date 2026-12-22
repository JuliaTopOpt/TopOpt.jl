"""Static Manim figures for Chapter 6, "Binary Optimization with TOBS"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Target relaxation
# ---------------------------------------------------------------------------


class TOBSTargetRelaxation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Target relaxation bounds each linearized constraint step",
            "Target is flat far from g and tracks the bound near g; illustrative ε₁ = 0.25, ε₂ = 0.35",
        )

        panel = rounded_panel([0, -0.35, 0], 10.0, 4.55)
        c2p, axes = make_plot_axes(
            origin=(-3.95, -1.95),
            width=7.90,
            height=3.35,
            xlim=(0, 2),
            ylim=(-0.45, 0.50),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[-0.4, -0.2, 0, 0.2, 0.4],
            ytick_labels=["−0.4", "−0.2", "0", "0.2", "0.4"],
            x_label="bound ratio  ḡ / g",
            y_label="target ratio  Δg / g",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.85,
        )
        eps1, eps2 = 0.25, 0.35
        r_lo, r_hi = 1.0 - eps1, 1.0 + eps2

        def rect_region(x0, x1, col, op):
            x_left = c2p(x0, -0.45)[0]
            x_right = c2p(x1, -0.45)[0]
            y_bottom = c2p(0, -0.45)[1]
            y_top = c2p(0, 0.50)[1]
            return Rectangle(
                width=x_right - x_left,
                height=y_top - y_bottom,
                fill_color=col,
                fill_opacity=op,
                stroke_width=0,
            ).move_to([(x_left + x_right) / 2, (y_bottom + y_top) / 2, 0])

        shades = VGroup(
            rect_region(0.0, r_lo, ROSE, 0.07),
            rect_region(r_lo, r_hi, BLUE, 0.06),
            rect_region(r_hi, 2.0, GREEN, 0.07),
        )

        seg1 = Line(c2p(0.0, -eps1), c2p(r_lo, -eps1), color=INK, stroke_width=4.6)
        seg2 = Line(c2p(r_lo, -eps1), c2p(r_hi, eps2), color=INK, stroke_width=4.6)
        seg3 = Line(c2p(r_hi, eps2), c2p(2.0, eps2), color=INK, stroke_width=4.6)
        bp1 = Dot(c2p(r_lo, -eps1), color=INK, radius=0.075).set_stroke(BG, width=1.2)
        bp2 = Dot(c2p(r_hi, eps2), color=INK, radius=0.075).set_stroke(BG, width=1.2)
        guide1 = dashed_segment(c2p, r_lo, -0.45, r_lo, -eps1, color=GRID)
        guide2 = dashed_segment(c2p, r_hi, -0.45, r_hi, eps2, color=GRID)

        lab1 = T("strongly violated", 19, ROSE, BOLD).move_to(c2p(0.375, 0.22))
        lab2 = T("near the bound", 19, BLUE, BOLD).move_to(c2p(1.05, -0.30))
        lab3 = VGroup(
            T("comfortably", 18, GREEN, BOLD),
            T("feasible", 18, GREEN, BOLD),
        ).arrange(DOWN, buff=0.04).move_to(c2p(1.68, 0.14))

        self.add(head, panel, axes, shades, guide1, guide2, seg1, seg2, seg3, bp1, bp2, lab1, lab2, lab3)


# ---------------------------------------------------------------------------
# 2. Move caps on a schematic binary design
# ---------------------------------------------------------------------------


class TOBSMoveCaps(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Move caps limit how many elements flip per iteration",
            "Separate addition and removal caps keep each binary MILP step local",
        )

        panel = rounded_panel([0, -0.35, 0], 11.5, 4.65)

        design = np.array(
            [
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
                [1, 1, 1, 0, 0, 0, 1, 1, 1, 0],
                [1, 1, 1, 1, 0, 0, 0, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            ],
            dtype=float,
        )
        rows, cols = design.shape
        cell = 0.33
        spacing = 0.37
        grid_cx, grid_cy = -3.45, -0.35

        def bin_color(v):
            return ManimColor("#334155") if v > 0.5 else ManimColor("#F8FAFC")

        grid = cell_squares(
            design,
            [grid_cx, grid_cy],
            cell_size=cell,
            spacing=spacing,
            color_func=bin_color,
            stroke_color=GRID,
            stroke_width=1.1,
        )

        def cell_xy(r, c):
            x = grid_cx + (c - (cols - 1) / 2) * spacing
            y = grid_cy + ((rows - 1) / 2 - r) * spacing
            return x, y

        markers = VGroup()
        for r, c in [(0, 7), (2, 4), (8, 8)]:
            x, y = cell_xy(r, c)
            markers.add(
                Circle(radius=0.115, fill_color=GREEN_BG, fill_opacity=1, stroke_color=GREEN, stroke_width=2.0).move_to([x, y, 0]),
                T("+", 15, GREEN, BOLD).move_to([x, y, 0]),
            )
        for r, c in [(4, 9), (6, 3), (9, 4)]:
            x, y = cell_xy(r, c)
            markers.add(
                Circle(radius=0.115, fill_color="#FFF1F2", fill_opacity=1, stroke_color=ROSE, stroke_width=2.0).move_to([x, y, 0]),
                T("−", 15, ROSE, BOLD).move_to([x, y, 0]),
            )

        gnote = T("schematic 10×10 binary design", 18, MUTED).move_to([grid_cx, -2.35, 0])

        xcol = 1.95

        def plus_icon():
            return VGroup(
                Circle(radius=0.14, fill_color=GREEN_BG, fill_opacity=1, stroke_color=GREEN, stroke_width=2.0),
                T("+", 18, GREEN, BOLD),
            ).arrange(ORIGIN)

        def minus_icon():
            return VGroup(
                Circle(radius=0.14, fill_color="#FFF1F2", fill_opacity=1, stroke_color=ROSE, stroke_width=2.0),
                T("−", 18, ROSE, BOLD),
            ).arrange(ORIGIN)

        add_head = VGroup(plus_icon(), T("Addition cap", 22, GREEN, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, 0.85, 0])
        add_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, 0.25, 0])
        rem_head = VGroup(minus_icon(), T("Removal cap", 22, ROSE, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, -0.65, 0])
        rem_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, -1.25, 0])
        note = M("β<sub>a</sub> = β<sub>r</sub> = 0.1", 20, MUTED).move_to([xcol, -2.05, 0])

        self.add(head, panel, grid, markers, gnote, add_head, add_txt, rem_head, rem_txt, note)


# ---------------------------------------------------------------------------
# 3. Target relaxation versus removal cap: iteration count
# ---------------------------------------------------------------------------


class TOBSIterationCount(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Target relaxation, not the removal cap, sets the pace",
            "A 1% target needs about 69 iterations to halve a violated constraint; the 10% removal cap alone needs 5",
        )

        panel = rounded_panel([0, -0.35, 0], 10.0, 4.55)
        c2p, axes = make_plot_axes(
            origin=(-3.55, -1.95),
            width=7.10,
            height=3.35,
            xlim=(0, 80),
            ylim=(0.4, 1.05),
            xticks=[0, 20, 40, 60, 80],
            yticks=[0.5, 0.75, 1.0],
            ytick_labels=["0.50", "0.75", "1.00"],
            x_label="iteration k",
            y_label="constraint value g<sub>k</sub>",
            label_font=20,
            tick_font=16,
            x_label_buff=0.52,
            y_label_buff=0.92,
        )
        target_line = DashedLine(
            c2p(0, 0.5),
            c2p(80, 0.5),
            color=MUTED,
            stroke_width=2.2,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        target_lab = M("bound ḡ = 0.50", 17, MUTED, BOLD).move_to(c2p(34, 0.55))

        curve_target = plot_curve(c2p, lambda k: 0.99**k, (0.0, 80.0), TEAL, stroke_width=4.4)
        curve_cap = plot_curve(c2p, lambda k: 1.0 - 0.1 * k, (0.0, 5.8), ORANGE, stroke_width=3.8, dashed=True)

        k_cap = 5.0
        k_target = np.log(0.5) / np.log(0.99)
        dot_cap = Dot(c2p(k_cap, 0.5), color=ORANGE, radius=0.075).set_stroke(BG, width=1.2)
        lab_cap = M("k = 5", 18, ORANGE, BOLD).move_to(c2p(12.0, 0.60))
        dot_target = Dot(c2p(k_target, 0.5), color=TEAL, radius=0.075).set_stroke(BG, width=1.2)
        lab_target = M("k ≈ 69", 18, TEAL, BOLD).move_to(c2p(65.5, 0.58))

        legend = VGroup(
            legend_row(M("target-limited  (1−ε₁)<sup>k</sup>", 17, INK), TEAL, sample_width=0.38),
            legend_row(M("cap-limited  1 − kβ<sub>r</sub>", 17, INK), ORANGE, dashed=True, sample_width=0.38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(c2p(53.0, 0.85))

        self.add(head, panel, axes, target_line, target_lab, curve_target, curve_cap, dot_cap, lab_cap, dot_target, lab_target, legend)
