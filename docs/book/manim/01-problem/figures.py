"""Manim figures for Chapter 5, "The Standard Problem"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Density and level-set representations
# ---------------------------------------------------------------------------


class Representations(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Three ways to represent a material layout")

        centers = [-4.45, 0.0, 4.45]
        titles = ["Density + SIMP", "Sharp level set", "Nodal level-set map"]
        subtitles = [
            "one density ρ<sub>e</sub> per element",
            "zero contour Γ = {φ = 0}",
            "nodal values φ<sub>a</sub> → smooth map",
        ]

        spacing = 0.47
        cell_size = 0.40
        a_ell, b_ell = 1.36, 0.66
        rows, cols = 4, 7
        grid_cy = -0.52

        panel_groups = VGroup()
        for idx, (xc, title, subtitle) in enumerate(zip(centers, titles, subtitles)):
            group = VGroup()
            group.add(rounded_panel([xc, -0.18, 0], 4.15, 4.05))
            group.add(T(title, 24, INK, BOLD).move_to([xc, 1.42, 0]))
            group.add(M(subtitle, 18, MUTED).move_to([xc, 0.98, 0]))

            def frac_inside(px, py):
                return ((px - xc) / a_ell) ** 2 + ((py - grid_cy) / b_ell) ** 2 <= 1.0

            if idx in (0, 1):
                values = np.zeros((rows, cols))
                n_sub = 10
                for r in range(rows):
                    for c in range(cols):
                        cx = xc + (c - 3) * spacing
                        cy = grid_cy + (1.5 - r) * spacing
                        cnt = 0
                        for sy in np.linspace(-cell_size / 2, cell_size / 2, n_sub):
                            for sx in np.linspace(-cell_size / 2, cell_size / 2, n_sub):
                                if frac_inside(cx + sx, cy + sy):
                                    cnt += 1
                        values[r, c] = cnt / n_sub**2
                group.add(cell_squares(values, [xc, grid_cy], cell_size, spacing, stroke_width=1.1))
                if idx == 1:
                    boundary = ParametricFunction(
                        lambda t: np.array([xc + a_ell * np.cos(t), grid_cy + b_ell * np.sin(t), 0]),
                        t_range=[0, 2 * np.pi],
                        color=INK,
                        stroke_width=3.2,
                    )
                    group.add(boundary)
            else:
                smooth = np.zeros((rows, cols))
                for r in range(rows):
                    for c in range(cols):
                        cx = xc + (c - 3) * spacing
                        cy = grid_cy + (1.5 - r) * spacing
                        phi = 1.0 - ((cx - xc) / (a_ell * 1.05)) ** 2 - ((cy - grid_cy) / (b_ell * 1.05)) ** 2
                        smooth[r, c] = 0.5 * (1 + np.tanh(phi / 0.23))
                group.add(cell_squares(smooth, [xc, grid_cy], cell_size, spacing, stroke_width=1.0))
                zero = ParametricFunction(
                    lambda t: np.array([xc + a_ell * np.cos(t), grid_cy + b_ell * np.sin(t), 0]),
                    t_range=[0, 2 * np.pi],
                    color=INK,
                    stroke_width=2.2,
                )
                group.add(DashedVMobject(zero, num_dashes=30, dashed_ratio=0.55, color=INK))
                nodes = VGroup()
                for r in range(rows + 1):
                    for c in range(cols + 1):
                        nx = xc + (c - 3.5) * spacing
                        ny = grid_cy + (2.0 - r) * spacing
                        phi_geom = 1.0 - ((nx - xc) / (a_ell * 1.05)) ** 2 - ((ny - grid_cy) / (b_ell * 1.05)) ** 2
                        if phi_geom > 0:
                            dot = Dot([nx, ny, 0], radius=0.047, color=BLUE).set_stroke(BG, width=1.2)
                        else:
                            dot = Dot([nx, ny, 0], radius=0.047, color=BG).set_stroke(ORANGE, width=2.0)
                        nodes.add(dot)
                group.add(nodes)

            panel_groups.add(group)

        self.add(head, panel_groups)


# ---------------------------------------------------------------------------
# 2. Sizing, shape, and topology optimization
# ---------------------------------------------------------------------------


class SizingShapeTopology(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Sizing, shape, and topology optimization")

        centers = [-4.55, 0.0, 4.55]
        titles = ["Sizing", "Shape", "Topology"]
        panel_groups = VGroup()
        for xc, title in zip(centers, titles):
            group = VGroup()
            group.add(rounded_panel([xc, -0.30, 0], 4.15, 4.55))
            group.add(T(title, 26, INK, BOLD).move_to([xc, 1.45, 0]))
            panel_groups.add(group)

        beam_center_y = -0.55

        # Panel 1: sizing (variable beam thickness).
        sizing = VGroup()
        fixed_x = centers[0] - 1.45
        sizing.add(
            Line([fixed_x, beam_center_y - 0.55, 0], [fixed_x, beam_center_y + 0.55, 0], color=INK, stroke_width=5)
        )
        for yy in np.linspace(beam_center_y - 0.45, beam_center_y + 0.45, 5):
            sizing.add(Line([fixed_x, yy, 0], [fixed_x - 0.18, yy - 0.13, 0], color=INK, stroke_width=2.5))
        sizing.add(
            Rectangle(
                width=2.55,
                height=0.36,
                fill_color="#CBD5E1",
                fill_opacity=1,
                stroke_color=INK,
                stroke_width=2.2,
            ).move_to([centers[0] - 0.05, beam_center_y, 0])
        )
        sizing.add(
            DashedVMobject(
                Rectangle(width=2.55, height=0.66, stroke_color=BLUE, stroke_width=2.2, fill_opacity=0).move_to(
                    [centers[0] - 0.05, beam_center_y, 0]
                ),
                num_dashes=28,
                dashed_ratio=0.55,
                color=BLUE,
            )
        )
        dim_x = centers[0] + 0.78
        sizing.add(
            Line([dim_x, beam_center_y - 0.33, 0], [dim_x, beam_center_y + 0.33, 0], color=BLUE, stroke_width=2.5)
        )
        sizing.add(
            arrow(
                [dim_x, beam_center_y + 0.12, 0],
                [dim_x, beam_center_y + 0.33, 0],
                color=BLUE,
                stroke_width=3,
                tip_length=0.11,
            )
        )
        sizing.add(
            arrow(
                [dim_x, beam_center_y - 0.12, 0],
                [dim_x, beam_center_y - 0.33, 0],
                color=BLUE,
                stroke_width=3,
                tip_length=0.11,
            )
        )
        sizing.add(M("thickness  t", 19, BLUE, BOLD).move_to([centers[0] - 0.35, beam_center_y + 0.70, 0]))
        self.add(sizing)

        # Panel 2: shape (existing hole and outer boundary move).
        shape = VGroup()
        xc2 = centers[1]
        outer = RoundedRectangle(
            width=2.75,
            height=1.15,
            corner_radius=0.22,
            fill_color="#CBD5E1",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([xc2, beam_center_y, 0])
        hole = Circle(radius=0.27, fill_color=PANEL, fill_opacity=1, stroke_color=INK, stroke_width=2.2).move_to(
            [xc2 - 0.3, beam_center_y, 0]
        )
        shape.add(outer, hole)
        shape.add(
            DashedVMobject(
                RoundedRectangle(
                    width=2.95,
                    height=1.31,
                    corner_radius=0.27,
                    fill_opacity=0,
                    stroke_color=BLUE,
                    stroke_width=2.0,
                ).move_to([xc2 + 0.08, beam_center_y - 0.05, 0]),
                num_dashes=32,
                dashed_ratio=0.55,
                color=BLUE,
            )
        )
        for sx, sy, ex, ey in [
            (xc2 - 1.45, beam_center_y + 0.25, xc2 - 1.63, beam_center_y + 0.29),
            (xc2, beam_center_y + 0.62, xc2, beam_center_y + 0.79),
            (xc2 + 1.46, beam_center_y - 0.2, xc2 + 1.64, beam_center_y - 0.23),
        ]:
            shape.add(arrow([sx, sy, 0], [ex, ey, 0], color=BLUE, stroke_width=3.5, tip_length=0.12))
        self.add(shape)

        # Panel 3: topology (new hole nucleates; void regions merge/split).
        topo = VGroup()
        xc3 = centers[2]
        plate = RoundedRectangle(
            width=2.75,
            height=1.15,
            corner_radius=0.22,
            fill_color="#CBD5E1",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([xc3, beam_center_y, 0])
        hole1 = Circle(radius=0.22, fill_color=PANEL, fill_opacity=1, stroke_color=INK, stroke_width=2.0).move_to(
            [xc3 - 0.65, beam_center_y + 0.12, 0]
        )
        hole2 = Ellipse(
            width=0.56,
            height=0.30,
            fill_color=PANEL,
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.0,
        ).move_to([xc3 + 0.55, beam_center_y - 0.18, 0])
        new_hole = DashedVMobject(
            Circle(radius=0.17, fill_opacity=0, stroke_color=ORANGE, stroke_width=2.6).move_to(
                [xc3 + 0.02, beam_center_y + 0.28, 0]
            ),
            num_dashes=14,
            dashed_ratio=0.55,
            color=ORANGE,
        )
        plus = M("+", 24, ORANGE, BOLD).move_to([xc3 + 0.02, beam_center_y + 0.28, 0])
        topo.add(plate, hole1, hole2, new_hole, plus)
        topo.add(
            arrow(
                [xc3 + 0.02, beam_center_y + 0.82, 0],
                [xc3 + 0.02, beam_center_y + 0.50, 0],
                color=ORANGE,
                stroke_width=3.2,
                tip_length=0.11,
            )
        )
        topo.add(M("new hole", 19, ORANGE, BOLD).move_to([xc3 + 0.02, beam_center_y + 1.04, 0]))
        self.add(topo)

        self.add(head, panel_groups, sizing, shape, topo)


# ---------------------------------------------------------------------------
# 3. Standard problem and the compliance-volume trade-off
# ---------------------------------------------------------------------------


class StandardProblemTradeoff(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Two engineering questions on one trade-off curve")

        def frontier(v):
            return 0.14 + 0.72 / (1 + 4.8 * (v - 0.08))

        # Left: min C s.t. V <= V*
        left_title = T("Volume-budget formulation", 24, INK, BOLD).move_to([-3.25, 2.30, 0])
        left_eq = M("min C   subject to   V ≤ V*", 20, BLUE, BOLD).move_to([-3.25, 1.82, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.45, -2.35),
            width=4.4,
            height=3.55,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 1],
            yticks=[0, 1],
            xtick_labels=[None, None],
            ytick_labels=[None, None],
            x_label="material volume V",
            y_label="compliance C",
            label_font=20,
            y_label_buff=0.80,
        )
        v_star = 0.47
        c_at_v = frontier(v_star)
        feasible_l = Polygon(
            c2p_l(0, 0),
            c2p_l(v_star, 0),
            c2p_l(v_star, 1),
            c2p_l(0, 1),
            fill_color=BLUE,
            fill_opacity=0.08,
            stroke_width=0,
        )
        curve_l = plot_curve(c2p_l, frontier, (0.055, 0.94), ORANGE, stroke_width=4.5)
        vline = dashed_segment(c2p_l, v_star, 0, v_star, c_at_v, color=BLUE)
        dot_l = Dot(c2p_l(v_star, c_at_v), color=BLUE, radius=0.075)
        lab_l = M("V*", 19, BLUE, BOLD).next_to(c2p_l(v_star, 0.10), LEFT, buff=0.10)

        # Right: min V s.t. C <= C*
        right_title = T("Compliance-limit formulation", 24, INK, BOLD).move_to([3.05, 2.30, 0])
        right_eq = M("min V   subject to   C ≤ C*", 20, PURPLE, BOLD).move_to([3.05, 1.82, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(0.85, -2.35),
            width=4.4,
            height=3.55,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 1],
            yticks=[0, 1],
            xtick_labels=[None, None],
            ytick_labels=[None, None],
            x_label="material volume V",
            y_label="compliance C",
            label_font=20,
            y_label_buff=0.80,
        )
        c_star = 0.5
        v_at_c = 0.08 + (0.72 / (c_star - 0.14) - 1) / 4.8
        feasible_r = Polygon(
            c2p_r(0, 0),
            c2p_r(1, 0),
            c2p_r(1, c_star),
            c2p_r(0, c_star),
            fill_color=PURPLE,
            fill_opacity=0.08,
            stroke_width=0,
        )
        curve_r = plot_curve(c2p_r, frontier, (0.055, 0.94), ORANGE, stroke_width=4.5)
        hline = dashed_segment(c2p_r, 0, c_star, v_at_c, c_star, color=PURPLE)
        dot_r = Dot(c2p_r(v_at_c, c_star), color=PURPLE, radius=0.075)
        lab_r = M("C*", 19, PURPLE, BOLD).move_to(c2p_r(v_at_c - 0.12, c_star - 0.11))

        self.add(
            head,
            left_title,
            left_eq,
            right_title,
            right_eq,
            axes_l,
            feasible_l,
            curve_l,
            vline,
            dot_l,
            lab_l,
            axes_r,
            feasible_r,
            curve_r,
            hline,
            dot_r,
            lab_r,
        )


# ---------------------------------------------------------------------------
# 4. Nested versus simultaneous formulations (animation)
# ---------------------------------------------------------------------------


class NestedVsSimultaneous(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Nested versus simultaneous formulations",
            "NAND eliminates the state u; SAND keeps equilibrium as an explicit constraint",
        )
        self.play(FadeIn(head), run_time=0.6)

        def panel_box(center, width, height, content, fill=PANEL, stroke=PANEL_STROKE):
            bg = rounded_panel(center, width, height, fill=fill, stroke=stroke, radius=0.16)
            content.move_to(center)
            return VGroup(bg, content)

        # Act 1: NAND.
        act1 = VGroup()
        act1.add(T("Nested analysis and design (NAND)", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        act1.add(
            panel_box(
                [0, 1.25, 0],
                6.6,
                0.66,
                M("optimizer variables: ρ only", 24, BLUE, BOLD),
                fill="#EFF6FF",
                stroke="#BFDBFE",
            )
        )
        act1.add(arrow([0, 0.85, 0], [0, 0.52, 0], color=BLUE, stroke_width=3.4, tip_length=0.13))
        act1.add(
            panel_box(
                [0, -0.05, 0],
                9.2,
                0.95,
                M("Solve K(ρ)u = f <b>inside the objective</b>", 26, INK),
                fill="#EFF6FF",
                stroke="#BFDBFE",
            )
        )
        act1.add(arrow([0, -0.58, 0], [0, -0.92, 0], color=BLUE, stroke_width=3.4, tip_length=0.13))
        act1.add(
            panel_box(
                [0, -1.50, 0],
                9.2,
                0.95,
                M("Evaluate c(ρ), V(ρ), and sensitivities", 26, INK),
            )
        )
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.6)

        # Act 2: SAND.
        act2 = VGroup()
        act2.add(T("Simultaneous analysis and design (SAND)", 30, ORANGE, BOLD).move_to([0, 2.05, 0]))
        act2.add(
            panel_box(
                [0, 1.25, 0],
                6.8,
                0.66,
                M("optimizer variables: ρ and u", 24, ORANGE, BOLD),
                fill=AMBER_BG,
                stroke=AMBER_STROKE,
            )
        )
        act2.add(arrow([0, 0.85, 0], [0, 0.52, 0], color=ORANGE, stroke_width=3.4, tip_length=0.13))
        act2.add(
            panel_box(
                [0, -0.05, 0],
                9.2,
                0.95,
                M("Equality constraint:  K(ρ)u = f", 26, INK),
                fill=AMBER_BG,
                stroke=AMBER_STROKE,
            )
        )
        act2.add(arrow([0, -0.58, 0], [0, -0.92, 0], color=ORANGE, stroke_width=3.4, tip_length=0.13))
        act2.add(
            panel_box(
                [0, -1.50, 0],
                9.2,
                0.95,
                M("Objective f<sup>T</sup>u with volume and bounds", 26, INK),
            )
        )
        self.play(FadeOut(act1), run_time=0.4)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.4)
        self.wait(2.6)

        # Act 3: side-by-side summary.
        act3 = VGroup()
        left_bg = rounded_panel([-3.45, 0.15, 0], 6.1, 3.6, fill="#EFF6FF", stroke="#BFDBFE", radius=0.18)
        right_bg = rounded_panel([3.45, 0.15, 0], 6.1, 3.6, fill=AMBER_BG, stroke=AMBER_STROKE, radius=0.18)
        left = VGroup(
            T("NAND", 28, BLUE, BOLD),
            M("variables: ρ", 23, INK, BOLD),
            T("solve K(ρ)u = f inside the objective", 21, INK),
            T("objective and constraints depend on ρ", 21, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        left.move_to([-3.45, 0.15, 0])
        right = VGroup(
            T("SAND", 28, ORANGE, BOLD),
            M("variables: ρ and u", 23, INK, BOLD),
            T("equilibrium K(ρ)u = f is a constraint", 21, INK),
            M("joint nonlinear program in (ρ, u)", 21, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        right.move_to([3.45, 0.15, 0])
        summary = T("Same equilibrium constraint; different placement.", 23, MUTED).move_to([0, -2.45, 0])
        act3.add(left_bg, right_bg, left, right, summary)
        self.play(FadeOut(act2), run_time=0.4)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.4)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 5. Fixed regions, excluded domains, and masks
# ---------------------------------------------------------------------------


class FixedRegionsMasks(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Fixed regions and masks play different roles")

        rows, cols = 6, 10
        cell_size = 0.50
        spacing = 0.56
        gcx, gcy = -2.75, -0.20
        kinds = np.array([["free"] * cols for _ in range(rows)], dtype=object)
        kinds[2:4, 0:2] = "solid"
        kinds[1:3, 4:6] = "void"
        kinds[0:2, 8:10] = "masked"

        grid = VGroup()
        for r in range(rows):
            for c in range(cols):
                x = gcx + (c - 4.5) * spacing
                y = gcy + (2.5 - r) * spacing
                kind = kinds[r, c]
                if kind == "free":
                    sq = Square(
                        side_length=cell_size,
                        fill_color="#EFF6FF",
                        fill_opacity=1,
                        stroke_color="#93C5FD",
                        stroke_width=1.3,
                    ).move_to([x, y, 0])
                    grid.add(sq)
                elif kind == "solid":
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color=INK,
                            fill_opacity=1,
                            stroke_color=INK,
                            stroke_width=1.3,
                        ).move_to([x, y, 0])
                    )
                    grid.add(T("1", 20, BG, BOLD).move_to([x, y, 0]))
                elif kind == "void":
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color="#FFFFFF",
                            fill_opacity=1,
                            stroke_color=INK,
                            stroke_width=1.8,
                        ).move_to([x, y, 0])
                    )
                    grid.add(T("0", 20, INK, BOLD).move_to([x, y, 0]))
                else:
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color="#E2E8F0",
                            fill_opacity=1,
                            stroke_color=MUTED,
                            stroke_width=1.5,
                        ).move_to([x, y, 0])
                    )
                    half = cell_size / 2 - 0.055
                    for p1, p2 in [
                        ([x - half, y - half, 0], [x + half, y + half, 0]),
                        ([x - half, y + half, 0], [x + half, y - half, 0]),
                    ]:
                        grid.add(Line(p1, p2, color=MUTED, stroke_width=1.3))

        panel = rounded_panel([3.95, -0.20, 0], 5.65, 4.65)
        legend = VGroup()

        def swatch(kind, x, y):
            if kind == "free":
                return Square(
                    side_length=0.42,
                    fill_color="#EFF6FF",
                    fill_opacity=1,
                    stroke_color="#93C5FD",
                    stroke_width=1.5,
                ).move_to([x, y, 0])
            if kind == "solid":
                return VGroup(
                    Square(side_length=0.42, fill_color=INK, fill_opacity=1, stroke_color=INK, stroke_width=1.2),
                    T("1", 17, BG, BOLD),
                ).arrange(ORIGIN).move_to([x, y, 0])
            if kind == "void":
                return VGroup(
                    Square(side_length=0.42, fill_color="#FFFFFF", fill_opacity=1, stroke_color=INK, stroke_width=1.6),
                    T("0", 17, INK, BOLD),
                ).arrange(ORIGIN).move_to([x, y, 0])
            sq = Square(
                side_length=0.42,
                fill_color="#E2E8F0",
                fill_opacity=1,
                stroke_color=MUTED,
                stroke_width=1.4,
            ).move_to([x, y, 0])
            half = 0.42 / 2 - 0.045
            return VGroup(
                sq,
                Line([x - half, y - half, 0], [x + half, y + half, 0], color=MUTED, stroke_width=1.2),
                Line([x - half, y + half, 0], [x + half, y - half, 0], color=MUTED, stroke_width=1.2),
            )

        rows_legend = [
            ("free", "Free design cell"),
            ("solid", "Fixed solid  (ρ = 1)"),
            ("void", "Fixed void  (ρ = 0)"),
            ("masked", "Masked out"),
        ]
        ys = [1.28, 0.38, -0.52, -1.42]
        for y, (kind, label) in zip(ys, rows_legend):
            legend.add(swatch(kind, 1.95, y))
            legend.add(M(label, 21, INK, BOLD).move_to([2.95, y, 0], aligned_edge=LEFT))

        self.add(head, panel, grid, legend)


# ---------------------------------------------------------------------------
# 6. Boundary conditions, loads, and benchmark problems
# ---------------------------------------------------------------------------


def _draw_hatches_x(edge_x, y0, y1, side=-1, n=5):
    g = VGroup(Line([edge_x, y0, 0], [edge_x, y1, 0], color=INK, stroke_width=5))
    for yy in np.linspace(y0 + 0.08, y1 - 0.08, n):
        g.add(Line([edge_x, yy, 0], [edge_x + side * 0.19, yy - 0.13, 0], color=INK, stroke_width=2.3))
    return g


def _draw_hatches_y(edge_y, x0, x1, n=5):
    g = VGroup(Line([x0, edge_y, 0], [x1, edge_y, 0], color=INK, stroke_width=5))
    for xx in np.linspace(x0 + 0.08, x1 - 0.08, n):
        g.add(Line([xx, edge_y, 0], [xx - 0.13, edge_y + 0.18, 0], color=INK, stroke_width=2.3))
    return g


def _mesh_rect(center, width, height, cols=8, rows=3):
    g = VGroup(
        Rectangle(
            width=width,
            height=height,
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.2,
        ).move_to([center[0], center[1], 0])
    )
    for i in range(1, cols):
        x = center[0] - width / 2 + i * width / cols
        g.add(Line([x, center[1] - height / 2, 0], [x, center[1] + height / 2, 0], color="#D5DCE6", stroke_width=1.0))
    for j in range(1, rows):
        y = center[1] - height / 2 + j * height / rows
        g.add(
            Line([center[0] - width / 2, y, 0], [center[0] + width / 2, y, 0], color="#D5DCE6", stroke_width=1.0)
        )
    return g


def _benchmark_panel(xc, title, content):
    yc = -0.35
    g = VGroup()
    g.add(rounded_panel([xc, yc, 0], 6.35, 4.55))
    g.add(T(title, 23, INK, BOLD).move_to([xc, 1.48, 0]))
    content.scale(1.4)
    content.shift([xc, yc + 0.05, 0])
    g.add(content)
    return g


def _cantilever_schematic():
    c = VGroup()
    dom_y = -0.08
    c.add(_mesh_rect([0, dom_y], 3.4, 1.15))
    c.add(_draw_hatches_x(-1.7, dom_y - 0.575, dom_y + 0.575, side=-1))
    c.add(arrow([1.7, 0.44, 0], [1.7, dom_y, 0], color=ORANGE, stroke_width=5, tip_length=0.16))
    c.add(Dot([1.7, dom_y, 0], radius=0.05, color=ORANGE))
    c.add(T("F", 20, ORANGE, BOLD).move_to([1.92, 0.24, 0]))
    return c


def _halfmbb_schematic():
    c = VGroup()
    dom_y = -0.08
    c.add(_mesh_rect([0, dom_y], 3.4, 1.15))
    c.add(Line([-1.7, dom_y - 0.575, 0], [-1.7, dom_y + 0.575, 0], color=BLUE, stroke_width=5))
    for yy in np.linspace(dom_y - 0.42, dom_y + 0.42, 4):
        c.add(Line([-1.7, yy, 0], [-1.92, yy, 0], color=BLUE, stroke_width=2.2))
        c.add(Circle(radius=0.06, color=BLUE, fill_opacity=0, stroke_width=1.9).move_to([-1.76, yy, 0]))
    c.add(Circle(radius=0.075, color=BLUE, fill_opacity=0, stroke_width=2.1).move_to([1.7, dom_y - 0.575, 0]))
    c.add(Line([1.50, dom_y - 0.73, 0], [1.90, dom_y - 0.73, 0], color=BLUE, stroke_width=2.5))
    for xx in np.linspace(1.57, 1.83, 3):
        c.add(Line([xx, dom_y - 0.73, 0], [xx - 0.09, dom_y - 0.89, 0], color=BLUE, stroke_width=1.9))
    c.add(arrow([-1.7, 0.86, 0], [-1.7, 0.51, 0], color=ORANGE, stroke_width=4.8, tip_length=0.15))
    c.add(T("F", 19, ORANGE, BOLD).move_to([-1.39, 0.70, 0]))
    return c


class BenchmarksCantileverMBB(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Point-load cantilever and HalfMBB")
        p1 = _benchmark_panel(-3.48, "Point-load cantilever", _cantilever_schematic())
        p2 = _benchmark_panel(3.48, "HalfMBB", _halfmbb_schematic())
        self.add(head, p1, p2)


def _lbeam_schematic():
    c = VGroup()
    dom_y = -0.08
    x0, x1, xm = -1.7, 1.7, 0.0
    yb, ym, yt = dom_y - 0.575, dom_y, dom_y + 0.575
    c.add(
        Polygon(
            [x0, yb, 0],
            [x1, yb, 0],
            [x1, ym, 0],
            [xm, ym, 0],
            [xm, yt, 0],
            [x0, yt, 0],
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.4,
        )
    )
    c.add(Line([x0, yt, 0], [xm, yt, 0], color=INK, stroke_width=5))
    for xx in np.linspace(x0 + 0.1, xm - 0.1, 4):
        c.add(Line([xx, yt, 0], [xx - 0.13, yt + 0.18, 0], color=INK, stroke_width=2.3))
    load_y = (yb + ym) / 2
    c.add(arrow([x1, ym + 0.32, 0], [x1, load_y + 0.04, 0], color=ORANGE, stroke_width=5, tip_length=0.16))
    c.add(Dot([x1, load_y, 0], radius=0.05, color=ORANGE))
    c.add(T("F", 20, ORANGE, BOLD).move_to([x1 + 0.23, ym + 0.24, 0]))
    return c


def _tiebeam_schematic():
    c = VGroup()
    beam_w, beam_h = 3.4, 0.44
    beam_cy = -0.14
    c.add(
        Rectangle(
            width=beam_w,
            height=beam_h,
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.2,
        ).move_to([0, beam_cy, 0])
    )
    block_x = 1.52
    block_w = 0.20
    block_h = 0.52
    block_bottom = beam_cy + beam_h / 2
    c.add(
        Rectangle(
            width=block_w,
            height=block_h,
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.2,
        ).move_to([block_x, block_bottom + block_h / 2, 0])
    )
    c.add(_draw_hatches_x(-beam_w / 2, beam_cy - beam_h / 2, beam_cy + beam_h / 2, side=-1, n=4))
    for yy in np.linspace(beam_cy - 0.14, beam_cy + 0.14, 3):
        c.add(arrow([beam_w / 2, yy, 0], [beam_w / 2 + 0.28, yy, 0], color=ORANGE, stroke_width=3.0, tip_length=0.10))
    for xx in [block_x - 0.05, block_x + 0.05]:
        c.add(
            arrow(
                [xx, beam_cy - beam_h / 2, 0],
                [xx, beam_cy - beam_h / 2 - 0.27, 0],
                color=BLUE,
                stroke_width=3.2,
                tip_length=0.09,
            )
        )
    return c


class BenchmarksLBeamTieBeam(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("L-beam and tie-beam")
        p3 = _benchmark_panel(-3.48, "L-beam", _lbeam_schematic())
        p4 = _benchmark_panel(3.48, "Tie-beam", _tiebeam_schematic())
        self.add(head, p3, p4)


# ---------------------------------------------------------------------------
# Computed SIMP run: a cantilever evolving from uniform gray to a truss
# ---------------------------------------------------------------------------


def density_image(x, scale=8):
    """RGB image of a density array (row 0 = top), light = void, dark = solid."""
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


class CantileverEvolution(Scene):
    def construct(self):
        import simp88

        self.camera.background_color = BG
        snaps, comps = simp88.simp(90, 30, volfrac=0.5, penal=3.0, rmin=1.5,
                                   maxit=120, record_every=1)
        n_it = len(comps)
        self.add(header("A computed SIMP run",
                        "Cantilever, 90×30 elements, 50% material, p = 3, density filter"))
        width = 8.4
        img_center = np.array([0, 0.95, 0])

        def img_for(k):
            im = density_image(snaps[k][1])
            im.set_width(width).move_to(img_center)
            return im

        im = img_for(0)
        frame = Rectangle(width=width, height=width / 3, color=AXIS, stroke_width=2).move_to(img_center)
        # clamp hatches and load arrow
        left = img_center[0] - width / 2
        hatch = VGroup(*[Line([left, img_center[1] - width / 6 + i * width / 3 / 6, 0],
                              [left - 0.22, img_center[1] - width / 6 + i * width / 3 / 6 - 0.18, 0],
                              color=INK, stroke_width=2) for i in range(1, 7)])
        right = img_center[0] + width / 2
        arrow = Arrow([right + 0.35, img_center[1] + 0.9, 0], [right + 0.35, img_center[1] + 0.02, 0],
                      color=ROSE, buff=0, stroke_width=5, max_tip_length_to_length_ratio=0.25)
        fl = M("F", 22, ROSE).next_to(arrow, RIGHT, buff=0.1)

        c0 = comps[0]
        ymax = float(np.ceil(c0 / 100.0) * 100)
        c2p, axes = make_plot_axes(origin=(-4.2, -3.25), width=8.4, height=1.55,
                                   xlim=(0, n_it), ylim=(0, ymax),
                                   xticks=[0, n_it // 2, n_it], yticks=[0, ymax],
                                   x_label="iteration", y_label="c",
                                   x_label_buff=0.42, y_label_buff=0.55)
        it_label = T(f"iteration 1   compliance {comps[0]:.0f}", 20, MUTED).move_to([0, -1.2, 0])
        self.add(im, frame, hatch, arrow, fl, axes, it_label)
        self.wait(1.0)

        curve = VMobject(color=BLUE, stroke_width=4)
        pts = [c2p(1, comps[0])]
        curve.set_points_as_corners([pts[0], pts[0]])
        self.add(curve)
        for k in range(1, len(snaps)):
            it = snaps[k][0]
            new = img_for(k)
            self.remove(im)
            im = new
            self.add(im)
            self.bring_to_front(frame)
            pts = [c2p(i + 1, comps[i]) for i in range(it)]
            curve.set_points_as_corners(pts if len(pts) > 1 else pts * 2)
            new_label = T(f"iteration {it}   compliance {comps[it - 1]:.0f}", 20, MUTED).move_to(it_label)
            self.remove(it_label)
            it_label = new_label
            self.add(it_label)
            self.wait(1 / 15 if it < 40 else 1 / 30)
        self.wait(4.0)


class TwoSpringNonconvexity(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalization makes the even split the worst design",
                        "Two parallel springs k<sub>i</sub> = ρ<sub>i</sub><sup>p</sup>, unit force, ρ<sub>1</sub> + ρ<sub>2</sub> = 1"))
        c2p, axes = make_plot_axes(origin=(-4.6, -2.9), width=7.6, height=4.6,
                                   xlim=(0, 1), ylim=(0, 4.5),
                                   xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 1, 2, 3, 4],
                                   x_label="ρ<sub>1</sub>  (ρ<sub>2</sub> = 1 − ρ<sub>1</sub>)",
                                   y_label="compliance c")
        self.add(axes)
        rows = []
        for p, col in [(1, TEAL), (2, BLUE), (3, ROSE)]:
            f = lambda r, p=p: 1.0 / (r ** p + (1 - r) ** p)
            self.add(plot_curve(c2p, f, (0.0, 1.0), col))
            rows.append((f"p = {p}", col))
        self.add(legend_block([legend_row(lab, col) for lab, col in rows], center=[4.0, 1.4, 0]))
        notes = VGroup(
            M("p = 1: every split is equally good", 19, TEAL),
            M("p = 3: the binary designs win;", 19, ROSE),
            M("two competing local minima", 19, ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.4, -0.6, 0])
        self.add(notes)
        for r in (0.0, 1.0):
            self.add(Dot(c2p(r, 1.0), color=ROSE, radius=0.08))
