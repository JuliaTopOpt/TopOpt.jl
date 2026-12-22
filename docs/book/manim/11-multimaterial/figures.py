"""Static and animated Manim figures for Chapter 25, "Multi-Material Design"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

PHASE_COLORS = ["#CBD5E1", "#60A5FA", "#FDBA74"]
PHASE_STROKES = ["#94A3B8", "#3B82F6", "#F97316"]


def stacked_bar(x0, widths, y, height, colors, labels=None, font_size=20):
    g = VGroup()
    x = x0
    for i, (w, col) in enumerate(zip(widths, colors)):
        rect = Rectangle(
            width=w,
            height=height,
            fill_color=col,
            fill_opacity=1,
            stroke_color=BG,
            stroke_width=1.4,
        ).move_to([x + w / 2, y, 0])
        g.add(rect)
        if labels is not None and labels[i]:
            color = INK if i == 0 else ("#0F172A" if i != 2 else "#431407")
            g.add(T(labels[i], font_size, color, BOLD).move_to(rect.get_center()))
        x += w
    return g


def fraction_stack_cell(center, fracs, cell_size=1.12, bar_width=0.74, height_scale=None):
    values = np.asarray(fracs, dtype=float)
    total = float(values.sum())
    if height_scale is None:
        height_scale = cell_size
    g = VGroup()
    g.add(
        Square(side_length=cell_size, fill_color="#FFFFFF", fill_opacity=1, stroke_width=0).move_to(
            [center[0], center[1], 0]
        )
    )
    y_base = center[1] - 0.5 * height_scale * total
    for val, col, stroke in zip(values, PHASE_COLORS, PHASE_STROKES):
        h = float(val) * height_scale
        if h < 1e-4:
            continue
        seg = Rectangle(
            width=bar_width,
            height=h,
            fill_color=col,
            fill_opacity=1,
            stroke_color=stroke,
            stroke_width=0.8,
        ).move_to([center[0], y_base + h / 2, 0])
        g.add(seg)
        y_base += h
    invalid = abs(total - 1.0) > 0.03
    g.add(
        Square(
            side_length=cell_size,
            fill_opacity=0,
            stroke_color=ROSE if invalid else GRID,
            stroke_width=3.2 if invalid else 1.5,
        ).move_to([center[0], center[1], 0])
    )
    return g


# ---------------------------------------------------------------------------
# 1. Stick-breaking logistic map
# ---------------------------------------------------------------------------


class StickBreaking(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Stick-breaking parameterization of simplex fractions",
            "Cut a unit stick recursively with n<sub>m</sub> − 1 unconstrained variables",
        )

        bar_x0 = -4.6
        bar_w = 9.2
        row1_y = 1.05
        cut1_x = bar_x0 + bar_w / 3
        row1 = VGroup()
        row1.add(M("r<sub>1</sub> = 1", 20, MUTED, BOLD).move_to([bar_x0 + 0.55, 1.74, 0]))
        row1.add(M("z<sub>1</sub> = 1/3", 20, BLUE, BOLD).move_to([cut1_x - 0.62, 1.74, 0]))
        row1.add(
            stacked_bar(
                bar_x0,
                [bar_w / 3, 2 * bar_w / 3],
                row1_y,
                0.72,
                [PHASE_COLORS[0], "#E2E8F0"],
                ["m₁ = 1/3", "r₂ = 2/3 remaining"],
                font_size=22,
            )
        )

        row2_x0 = cut1_x
        row2_w = 2 * bar_w / 3
        row2_y = -0.38
        row2 = VGroup()
        row2.add(M("z<sub>2</sub> = 1/2", 20, BLUE, BOLD).move_to([row2_x0 + row2_w / 2, 0.26, 0]))
        row2.add(
            stacked_bar(
                row2_x0,
                [row2_w / 2, row2_w / 2],
                row2_y,
                0.72,
                [PHASE_COLORS[1], PHASE_COLORS[2]],
                ["m₂ = 1/3", "m₃ = 1/3"],
                font_size=22,
            )
        )
        cut_line = DashedLine(
            [cut1_x, 1.42, 0],
            [cut1_x, 0.26, 0],
            color=BLUE,
            stroke_width=2.2,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        sum_note = M("m<sub>1</sub> + m<sub>2</sub> + m<sub>3</sub> = 1 automatically", 21, INK, BOLD).move_to([0, -1.62, 0])

        content = VGroup(row1, cut_line, row2, sum_note).shift(DOWN * 0.55)
        self.add(head, content)


# ---------------------------------------------------------------------------
# 2. Material interpolation: penalized stiffness, linear mass
# ---------------------------------------------------------------------------


class MaterialInterpolation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Stiffness is penalized; physical mass is linear",
            "soft–stiff mixture  ·  E<sub>soft</sub> = 1, E<sub>stiff</sub> = 4",
        )

        left_panel = rounded_panel([-3.25, -0.35, 0], 6.1, 4.55)
        right_panel = rounded_panel([3.25, -0.35, 0], 6.1, 4.55)

        # Left: stiffness of soft-stiff mixture.
        lt = T("Stiffness", 22, INK, BOLD).move_to([-3.25, 1.55, 0])
        c2p, axes = make_plot_axes(
            origin=(-5.30, -1.85),
            width=4.35,
            height=2.65,
            xlim=(0, 1),
            ylim=(0, 4.2),
            xticks=[0, 0.5, 1],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="stiff fraction m",
            y_label="element modulus E",
            label_font=18,
            tick_font=15,
            x_label_buff=0.47,
            y_label_buff=0.74,
        )
        penalized = plot_curve(c2p, lambda m: (1 - m) ** 3 + 4.0 * m**3, (0, 1), BLUE, stroke_width=4.2)
        chord = plot_curve(c2p, lambda m: (1 - m) + 4.0 * m, (0, 1), ORANGE, stroke_width=3.2, dashed=True)
        mid_line = DashedLine(c2p(0.5, 0), c2p(0.5, 2.5), color=MUTED, stroke_width=1.8, dash_length=0.06, dashed_ratio=0.55)
        dot_pen = Dot(c2p(0.5, 0.625), radius=0.075, color=BLUE)
        dot_lin = Dot(c2p(0.5, 2.5), radius=0.075, color=ORANGE)
        lab_pen = M("0.625", 16, BLUE, BOLD).next_to(dot_pen, DR, buff=0.08)
        lab_lin = M("2.5", 16, ORANGE, BOLD).next_to(dot_lin, DR, buff=0.08)
        legend = legend_block(
            [
                legend_row(M("penalized p = 3", 16, INK), BLUE, sample_width=0.36),
                legend_row(M("linear p = 1", 16, INK), ORANGE, dashed=True, sample_width=0.36),
            ],
            center=c2p(0.28, 3.25),
            buff=0.08,
        )

        # Right: linear physical density.
        rt = T("Mass", 22, INK, BOLD).move_to([3.25, 1.55, 0])
        c2pr, axes_r = make_plot_axes(
            origin=(1.35, -1.85),
            width=4.25,
            height=2.65,
            xlim=(0, 1),
            ylim=(0, 1.2),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="stiff fraction m",
            y_label="density ϱ",
            label_font=18,
            tick_font=15,
            x_label_buff=0.47,
            y_label_buff=0.74,
        )
        mass_line = plot_curve(c2pr, lambda m: 0.5 * (1 - m) + 1.0 * m, (0, 1), TEAL, stroke_width=4.4)
        soft_dot = Dot(c2pr(0, 0.5), radius=0.075, color=TEAL)
        stiff_dot = Dot(c2pr(1, 1.0), radius=0.075, color=TEAL)
        soft_lab = M("soft 0.5", 16, TEAL, BOLD).move_to(c2pr(0.20, 0.33))
        stiff_lab = M("stiff 1.0", 16, TEAL, BOLD).move_to(c2pr(0.72, 1.10))

        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            axes,
            penalized,
            chord,
            mid_line,
            dot_pen,
            dot_lin,
            lab_pen,
            lab_lin,
            legend,
            rt,
            axes_r,
            mass_line,
            soft_dot,
            stiff_dot,
            soft_lab,
            stiff_lab,
        )


# ---------------------------------------------------------------------------
# 3. Filtering preserves the simplex; componentwise projection does not (animation)
# ---------------------------------------------------------------------------


class FilterPreservesSimplex(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Filtering preserves the simplex; projection does not",
            None,
        )
        self.play(FadeIn(head), run_time=0.6)

        raw = np.array(
            [
                [0.70, 0.20, 0.10],
                [0.10, 0.70, 0.20],
                [0.20, 0.10, 0.70],
                [0.55, 0.35, 0.10],
                [0.15, 0.55, 0.30],
                [0.10, 0.25, 0.65],
                [0.40, 0.40, 0.20],
                [0.25, 0.20, 0.55],
                [0.60, 0.10, 0.30],
            ]
        )
        blocks = raw.reshape(3, 3, 3)
        filtered_blocks = np.zeros_like(blocks)
        for r in range(3):
            for c in range(3):
                vals = []
                for rr in range(max(0, r - 1), min(3, r + 2)):
                    for cc in range(max(0, c - 1), min(3, c + 2)):
                        vals.append(blocks[rr, cc])
                filtered_blocks[r, c] = np.mean(vals, axis=0)
        projected_blocks = 1.0 / (1.0 + np.exp(-8.0 * (blocks - 0.35)))

        def build_grid(data, spacing=1.78, cy=-0.48):
            grid = VGroup()
            for r in range(3):
                for c in range(3):
                    center = [(c - 1) * spacing, cy + (1 - r) * spacing, 0]
                    grid.add(fraction_stack_cell(center, data[r, c]))
            return grid

        # Act 1: raw fractions.
        act1 = VGroup()
        act1.add(T("1 · Raw fractions", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act1.add(build_grid(blocks))
        act1.add(M("each element row sums to 1", 24, INK, BOLD).move_to([0, -3.42, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: filtered fractions.
        act2 = VGroup()
        act2.add(T("2 · Filter with row-stochastic P", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act2.add(build_grid(filtered_blocks))
        act2.add(M("rows still sum to 1", 24, BLUE, BOLD).move_to([0, -3.42, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.55)
        self.wait(2.0)

        # Act 3: componentwise projection.
        act3 = VGroup()
        act3.add(T("3 · Project each fraction separately", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act3.add(build_grid(projected_blocks))
        act3.add(M("componentwise projection leaves the simplex", 24, ROSE, BOLD).move_to([0, -3.42, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.55)
        self.wait(4.0)
