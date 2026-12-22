"""Manim figures for Chapter 6, "From Density to Stiffness"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. The interpolation problem
# ---------------------------------------------------------------------------


class DensityToStiffness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Density → stiffness")

        densities = [1.0, 0.75, 0.5, 0.25, 0.0]
        cell_size = 0.66
        spacing = 0.80
        center_x = -0.9
        top_y = 1.25
        bottom_y = -1.25

        def positions(i, y):
            return [center_x + (i - 2) * spacing, y, 0]

        top_cells = VGroup(
            *[
                Square(
                    side_length=cell_size,
                    fill_color=density_color(r),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.6,
                ).move_to(positions(i, top_y))
                for i, r in enumerate(densities)
            ]
        )
        bottom_cells = VGroup(
            *[
                Square(
                    side_length=cell_size,
                    fill_color=density_color(r**3),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.6,
                ).move_to(positions(i, bottom_y))
                for i, r in enumerate(densities)
            ]
        )

        top_vals = VGroup(
            *[
                T(f"{r:.2f}", 18, MUTED).move_to([positions(i, top_y)[0], top_y + cell_size / 2 + 0.27, 0])
                for i, r in enumerate(densities)
            ]
        )
        bottom_vals = VGroup(
            *[
                T(f"{r**3:.3f}", 18, MUTED).move_to(
                    [positions(i, bottom_y)[0], bottom_y - cell_size / 2 - 0.27, 0]
                )
                for i, r in enumerate(densities)
            ]
        )

        top_label = VGroup(
            T("density", 24, INK, BOLD),
            M("ρ ∈ [0, 1]", 21, MUTED),
        ).arrange(DOWN, buff=0.12)
        top_label.move_to([-4.45, top_y, 0])

        bottom_label = VGroup(
            T("stiffness", 24, INK, BOLD),
            M("g(ρ) = ρ<sup>3</sup>", 21, MUTED),
        ).arrange(DOWN, buff=0.12)
        bottom_label.move_to([-4.45, bottom_y, 0])

        down_arrow = Arrow(
            [1.55, 0.48, 0],
            [1.55, -0.48, 0],
            buff=0,
            color=MUTED,
            stroke_width=6,
            tip_length=0.22,
            max_tip_length_to_length_ratio=0.35,
        )
        formula = M("g(ρ) = ρ<sup>3</sup>", 30, BLUE, BOLD).move_to([3.15, 0.0, 0])

        highlights = VGroup(
            SurroundingRectangle(top_cells[2], buff=0.09, color=ORANGE, stroke_width=4, corner_radius=0.06),
            SurroundingRectangle(bottom_cells[2], buff=0.09, color=ORANGE, stroke_width=4, corner_radius=0.06),
        )

        self.add(
            head,
            top_cells,
            bottom_cells,
            top_vals,
            bottom_vals,
            top_label,
            bottom_label,
            down_arrow,
            formula,
            highlights,
        )


# ---------------------------------------------------------------------------
# 2. Why the power law works
# ---------------------------------------------------------------------------


class PowerLaw(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Why the power law penalizes gray", "Stiffness factor g(ρ) = ρ<sup>p</sup>, no void floor")

        c2p, axes = make_plot_axes(
            origin=(-4.6, -2.7),
            width=8.3,
            height=4.55,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xtick_labels=["0", "0.25", "0.50", "0.75", "1"],
            ytick_labels=["0", "0.25", "0.50", "0.75", "1"],
            x_label="density ρ",
            y_label="stiffness g(ρ)",
            tick_font=17,
            label_font=22,
            y_label_buff=0.95,
        )

        curve1 = plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=3.0, dashed=True)
        curve2 = plot_curve(c2p, lambda x: x**2, (0, 1), BLUE, stroke_width=4.5)
        curve3 = plot_curve(c2p, lambda x: x**3, (0, 1), ORANGE, stroke_width=4.8)

        legend = legend_block(
            [
                legend_row(M("p = 1", 19, INK), MUTED, dashed=True),
                legend_row(M("p = 2", 19, INK), BLUE),
                legend_row(M("p = 3", 19, INK), ORANGE),
            ],
            center=c2p(0.14, 0.83),
            buff=0.12,
        )

        point = Dot(c2p(0.5, 0.125), color=ORANGE, radius=0.08)
        vline = dashed_segment(c2p, 0.5, 0, 0.5, 0.125)
        hline = dashed_segment(c2p, 0, 0.125, 0.5, 0.125)
        point_label = VGroup(
            M("ρ = 0.50", 20, INK),
            M("g = 0.125", 20, ORANGE, BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)
        point_label.move_to(c2p(0.73, 0.12))

        self.add(head, axes, curve1, curve2, curve3, legend, vline, hline, point, point_label)


# ---------------------------------------------------------------------------
# 3. Penalty families in TopOpt.jl
# ---------------------------------------------------------------------------


class PenaltyFamilies(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Penalty families in TopOpt.jl", "Normalized penalties at p = 3; the linear law is shown dashed")

        c2p, axes = make_plot_axes(
            origin=(-4.6, -2.7),
            width=8.3,
            height=4.55,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xtick_labels=["0", "0.25", "0.50", "0.75", "1"],
            ytick_labels=["0", "0.25", "0.50", "0.75", "1"],
            x_label="density ρ",
            y_label="penalty P(ρ)",
            tick_font=17,
            label_font=22,
            y_label_buff=0.95,
        )

        linear = plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=3.0, dashed=True)
        power = plot_curve(c2p, lambda x: x**3, (0, 1), BLUE, stroke_width=4.5)
        ramp = plot_curve(c2p, lambda x: x / (1 + 3 * (1 - x)), (0, 1), ORANGE, stroke_width=4.5)
        sinh_curve = plot_curve(c2p, lambda x: np.sinh(3 * x) / np.sinh(3), (0, 1), PURPLE, stroke_width=4.5)

        legend = legend_block(
            [
                legend_row(M("Linear", 19, INK), MUTED, dashed=True),
                legend_row(M("Power", 19, INK), BLUE),
                legend_row(M("RAMP", 19, INK), ORANGE),
                legend_row(M("Sinh", 19, INK), PURPLE),
            ],
            center=c2p(0.15, 0.77),
            buff=0.11,
        )

        self.add(head, axes, linear, power, ramp, sinh_curve, legend)


# ---------------------------------------------------------------------------
# 4. Penalty versus projection
# ---------------------------------------------------------------------------


class PenaltyVsProjection(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Penalty and projection do different jobs")

        # Left: penalty
        left_title = M("Penalty  P(ρ) = ρ<sup>3</sup>", 25, INK, BOLD).move_to([-3.30, 2.50, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.45, -2.45),
            width=4.4,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="density ρ",
            y_label="penalty P(ρ)",
            tick_font=17,
            label_font=20,
            y_label_buff=0.90,
        )
        linear_l = plot_curve(c2p_l, lambda x: x, (0, 1), MUTED, stroke_width=2.8, dashed=True)
        power_l = plot_curve(c2p_l, lambda x: x**3, (0, 1), BLUE, stroke_width=4.5)
        diag_label = M("P = ρ", 17, MUTED).next_to(c2p_l(0.82, 0.82), UL, buff=0.05)

        pt = Dot(c2p_l(0.5, 0.125), color=BLUE, radius=0.075)
        vline = dashed_segment(c2p_l, 0.5, 0, 0.5, 0.125)
        hline = dashed_segment(c2p_l, 0, 0.125, 0.5, 0.125)
        pt_label = M("P(0.5) = 0.125", 19, BLUE, BOLD).move_to(c2p_l(0.64, 0.06), aligned_edge=LEFT)

        # Right: projection
        right_title = M("Projection  Π<sub>β</sub>(x)", 25, INK, BOLD).move_to([3.10, 2.50, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(0.95, -2.45),
            width=4.4,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="filtered density x",
            y_label="projected density",
            tick_font=17,
            label_font=20,
            y_label_buff=0.90,
        )
        identity_r = plot_curve(c2p_r, lambda x: x, (0, 1), MUTED, stroke_width=2.8, dashed=True)

        def heaviside(x, beta):
            return 1 - np.exp(-beta * x) + x * np.exp(-beta)

        beta2 = plot_curve(c2p_r, lambda x: heaviside(x, 2), (0, 1), TEAL, stroke_width=4.2)
        beta5 = plot_curve(c2p_r, lambda x: heaviside(x, 5), (0, 1), PURPLE, stroke_width=4.2)
        beta10 = plot_curve(c2p_r, lambda x: heaviside(x, 10), (0, 1), ROSE, stroke_width=4.5)

        legend_r = legend_block(
            [
                legend_row(M("identity", 17, INK), MUTED, dashed=True, sample_width=0.36),
                legend_row(M("β = 2", 17, INK), TEAL, sample_width=0.36),
                legend_row(M("β = 5", 17, INK), PURPLE, sample_width=0.36),
                legend_row(M("β = 10", 17, INK), ROSE, sample_width=0.36),
            ],
            center=c2p_r(0.77, 0.23),
            buff=0.08,
        )

        self.add(
            head,
            left_title,
            right_title,
            axes_l,
            axes_r,
            linear_l,
            power_l,
            diag_label,
            vline,
            hline,
            pt,
            pt_label,
            identity_r,
            beta2,
            beta5,
            beta10,
            legend_r,
        )


# ---------------------------------------------------------------------------
# 5. The minimum density and the stiffness floor
# ---------------------------------------------------------------------------


class StiffnessFloor(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("The void floor keeps void stiffness nonzero")

        left_title = T("Void stiffness near ρ = 0", 23, INK, BOLD).move_to([-3.15, 2.05, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.55, -2.55),
            width=4.8,
            height=3.9,
            xlim=(0, 0.2),
            ylim=(0, 0.02),
            xticks=[0, 0.05, 0.1, 0.15, 0.2],
            yticks=[0, 0.005, 0.01, 0.015, 0.02],
            xtick_labels=["0", "0.05", "0.10", "0.15", "0.20"],
            ytick_labels=["0", "0.005", "0.010", "0.015", "0.020"],
            x_label="density ρ",
            y_label="stiffness g(ρ)",
            tick_font=15,
            label_font=19,
            y_label_buff=0.92,
        )

        def interp(x, xmin):
            return xmin + (1 - xmin) * x**3

        curve_zero = plot_curve(c2p_l, lambda x: interp(x, 0.0), (0, 0.2), MUTED, stroke_width=2.8, dashed=True)
        curve_1e3 = plot_curve(c2p_l, lambda x: interp(x, 1e-3), (0, 0.2), BLUE, stroke_width=4.2)
        curve_1e2 = plot_curve(c2p_l, lambda x: interp(x, 1e-2), (0, 0.2), ORANGE, stroke_width=4.5)

        origin_dots = VGroup(
            Dot(c2p_l(0, 0.0), color=MUTED, radius=0.065),
            Dot(c2p_l(0, 0.001), color=BLUE, radius=0.07),
            Dot(c2p_l(0, 0.01), color=ORANGE, radius=0.075),
        )

        legend_l = legend_block(
            [
                legend_row(M("x<sub>min</sub> = 10<sup>−2</sup>", 18, INK), ORANGE),
                legend_row(M("x<sub>min</sub> = 10<sup>−3</sup>", 18, INK), BLUE),
                legend_row(M("x<sub>min</sub> = 0", 18, INK), MUTED, dashed=True),
            ],
            center=[-4.0, 0.72, 0],
            buff=0.11,
        )

        right_title = T("Compliance penalty of a weak mode", 23, INK, BOLD).move_to([3.15, 2.05, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.0, -2.55),
            width=4.8,
            height=3.8,
            xlim=(-4, -2),
            ylim=(2, 4),
            xticks=[-4, -3, -2],
            yticks=[2, 3, 4],
            xtick_labels=["10⁻⁴", "10⁻³", "10⁻²"],
            ytick_labels=["10²", "10³", "10⁴"],
            x_label="void floor x<sub>min</sub>",
            y_label="relative compliance penalty",
            tick_font=16,
            label_font=19,
            y_label_buff=0.95,
        )
        scaling_line = Line(c2p_r(-4, 4), c2p_r(-2, 2), color=ORANGE, stroke_width=4.5)
        scaling_dots = VGroup(
            Dot(c2p_r(-4, 4), color=ROSE, radius=0.085),
            Dot(c2p_r(-3, 3), color=ORANGE, radius=0.095),
            Dot(c2p_r(-2, 2), color=BLUE, radius=0.085),
        )
        scaling_label = M("C ∝ 1 / x<sub>min</sub>", 25, ORANGE, BOLD).move_to(c2p_r(-2.55, 3.50))

        self.add(
            head,
            left_title,
            axes_l,
            curve_zero,
            curve_1e3,
            curve_1e2,
            origin_dots,
            legend_l,
            right_title,
            axes_r,
            scaling_line,
            scaling_dots,
            scaling_label,
        )


# ---------------------------------------------------------------------------
# 6. Continuation SIMP (animation)
# ---------------------------------------------------------------------------


class ContinuationSIMP(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Continuation SIMP ramps the penalty",
            "Solve at each penalty; warm-start from the previous design",
        )
        self.play(FadeIn(head), run_time=0.6)

        target = np.array(
            [
                [1, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=float,
        )
        stage_fields = [
            0.5 + 0.10 * (target - 0.5),
            0.5 + 0.30 * (target - 0.5),
            target,
        ]
        stage_ps = [1, 2, 3]
        stage_colors = [BLUE, PURPLE, ORANGE]
        stage_desc = [
            "gray is stiffness-efficient",
            "gray loses stiffness",
            "near-binary design",
        ]

        def build_stage(index):
            p = stage_ps[index]
            color = stage_colors[index]
            g = VGroup()
            g.add(T(f"Stage {index + 1}  ·  p = {p}", 32, color, BOLD).move_to([0, 2.15, 0]))

            c2p, axes = make_plot_axes(
                origin=(-5.8, -2.15),
                width=4.1,
                height=3.25,
                xlim=(0, 1),
                ylim=(0, 1),
                xticks=[0, 1],
                yticks=[0, 1],
                xtick_labels=["0", "1"],
                ytick_labels=["0", "1"],
                x_label="density ρ",
                y_label="stiffness g(ρ)",
                tick_font=17,
                label_font=21,
                x_label_buff=0.50,
                y_label_buff=0.90,
            )
            curve = plot_curve(c2p, lambda x: x**p, (0, 1), color, stroke_width=5.0)
            g.add(axes, curve)

            cell_size = 0.44
            spacing = 0.52
            grid_cy = -0.50
            fields = stage_fields[index]
            cells = VGroup()
            for r in range(4):
                for c in range(8):
                    cell = Square(
                        side_length=cell_size,
                        fill_color=density_color(fields[r, c]),
                        fill_opacity=1,
                        stroke_color=GRID,
                        stroke_width=1.0,
                    )
                    cell.move_to([2.75 + (c - 3.5) * spacing, grid_cy + (1.5 - r) * spacing, 0])
                    cells.add(cell)
            g.add(cells)
            g.add(T(stage_desc[index], 24, MUTED).move_to([2.75, -2.15, 0]))
            return g

        for index in range(3):
            stage = build_stage(index)
            if index == 0:
                self.play(FadeIn(stage, shift=UP * 0.05), run_time=0.8)
                self.wait(2.4)
            else:
                self.play(FadeOut(previous), run_time=0.4)
                self.play(FadeIn(stage, shift=UP * 0.05), run_time=0.4)
                self.wait(2.4 if index < 2 else 4.0)
            previous = stage


# ---------------------------------------------------------------------------
# 7. Grayness (static)
# ---------------------------------------------------------------------------


class Grayness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Grayness counts elements in the gray band",
            "fraction of elements with 0.1 &lt; ρ̂ &lt; 0.9",
        )

        mixed = np.array(
            [
                [1.00, 0.85, 0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85],
                [0.85, 0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00],
                [0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00, 0.85],
                [0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00, 0.85, 0.55],
            ]
        )
        n_cells = mixed.size
        count = int(np.sum((mixed > 0.1) & (mixed < 0.9)))

        # Shared color legend and gray-band marker.
        bar_w = 4.2
        bar_h = 0.26
        bar_x0 = -2.1
        bar_y = 2.05
        legend = VGroup()
        n_seg = 60
        for i in range(n_seg):
            t = (i + 0.5) / n_seg
            seg = Rectangle(
                width=bar_w / n_seg + 0.002,
                height=bar_h,
                fill_color=density_color(t),
                fill_opacity=1,
                stroke_width=0,
            ).move_to([bar_x0 + (i + 0.5) * bar_w / n_seg, bar_y, 0])
            legend.add(seg)
        legend.add(
            Rectangle(
                width=bar_w,
                height=bar_h,
                fill_opacity=0,
                stroke_color=GRID,
                stroke_width=1.2,
            ).move_to([bar_x0 + bar_w / 2, bar_y, 0])
        )
        band_x0 = bar_x0 + 0.1 * bar_w
        band_x1 = bar_x0 + 0.9 * bar_w
        legend.add(
            Rectangle(
                width=band_x1 - band_x0,
                height=bar_h + 0.12,
                fill_opacity=0,
                stroke_color=AMBER_HL,
                stroke_width=2.4,
            ).move_to([(band_x0 + band_x1) / 2, bar_y, 0])
        )
        for t, lab in [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]:
            x = bar_x0 + t * bar_w
            legend.add(
                Line(
                    [x, bar_y - bar_h / 2 - 0.03, 0],
                    [x, bar_y - bar_h / 2 - 0.11, 0],
                    color=AXIS,
                    stroke_width=1.5,
                )
            )
            legend.add(T(lab, 16, MUTED).move_to([x, bar_y - bar_h / 2 - 0.28, 0]))
        legend.add(
            M("gray band  0.1 &lt; ρ̂ &lt; 0.9", 20, AMBER, BOLD).move_to(
                [bar_x0 + bar_w + 0.28, bar_y, 0], aligned_edge=LEFT
            )
        )

        cell_size = 0.45
        spacing = 0.52
        grid_cx = -1.65
        grid_cy = -0.85
        cells = VGroup()
        outlines = VGroup()
        for r in range(4):
            for c in range(10):
                cell = Square(
                    side_length=cell_size,
                    fill_color=density_color(mixed[r, c]),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.0,
                )
                cell.move_to([grid_cx + (c - 4.5) * spacing, grid_cy + (1.5 - r) * spacing, 0])
                cells.add(cell)
                if 0.1 < mixed[r, c] < 0.9:
                    outlines.add(
                        SurroundingRectangle(
                            cell,
                            buff=0.012,
                            corner_radius=0.03,
                            color=AMBER_HL,
                            stroke_width=2.2,
                        )
                    )

        readout = VGroup(
            T("grayness", 24, MUTED),
            T(f"{count / n_cells:.0%}", 76, AMBER, BOLD),
            T(f"{count} of {n_cells} cells in band", 21, MUTED),
        ).arrange(DOWN, buff=0.14)
        readout.move_to([3.85, -0.80, 0])

        self.add(head, legend, cells, outlines, readout)
