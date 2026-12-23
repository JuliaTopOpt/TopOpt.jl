"""Static Manim figures for Chapter 12, "Heat Conduction"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Steady heat conduction: boundary conditions and equation
# ---------------------------------------------------------------------------


class HeatBoundaryProblem(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Steady heat conduction is scalar diffusion",
            "boundary flux, volumetric source, and a prescribed-temperature sink",
        )

        lpanel = rounded_panel([-3.45, -0.35, 0], 6.25, 4.55)
        rpanel = rounded_panel([3.45, -0.35, 0], 6.25, 4.55)
        ltitle = T("Boundary conditions", 20, INK, BOLD).move_to([-3.45, 1.55, 0])
        rtitle = T("Equation and discretization", 20, INK, BOLD).move_to([3.45, 1.55, 0])

        xL, xR = -5.25, -1.65
        yB, yT = -1.35, 0.45
        bands = VGroup()
        n_bands = 7
        for i in range(n_bands):
            t = i / (n_bands - 1)
            col = interpolate_color(ManimColor("#FFF7ED"), ManimColor("#EFF6FF"), t)
            y0 = yT - (i + 1) * (yT - yB) / n_bands
            bands.add(
                Rectangle(
                    width=xR - xL,
                    height=(yT - yB) / n_bands + 0.01,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([(xL + xR) / 2, y0 + (yT - yB) / (2 * n_bands), 0])
            )
        domain = Rectangle(
            width=xR - xL,
            height=yT - yB,
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.4,
        ).move_to([(xL + xR) / 2, (yT + yB) / 2, 0])

        flux = VGroup()
        for xx in np.linspace(xL + 0.35, xR - 0.35, 5):
            flux.add(arrow([xx, yT + 0.32, 0], [xx, yT + 0.04, 0], color=ORANGE, stroke_width=3.4, tip_length=0.11))
        flux_lab = M("flux  q<sub>N</sub>", 17, ORANGE, BOLD).move_to([-3.45, 1.02, 0])

        sink = VGroup(Line([xL, yB, 0], [xR, yB, 0], color=BLUE, stroke_width=5.0))
        for xx in np.linspace(xL + 0.15, xR - 0.15, 8):
            sink.add(Line([xx, yB, 0], [xx - 0.13, yB - 0.17, 0], color=BLUE, stroke_width=2.0))
        sink_lab = M("T = T<sub>D</sub>  (sink)", 17, BLUE, BOLD).move_to([-3.45, -1.82, 0])

        side_l = DashedLine([xL, yB, 0], [xL, yT, 0], color=AXIS, stroke_width=3.0, dash_length=0.10)
        side_r = DashedLine([xR, yB, 0], [xR, yT, 0], color=AXIS, stroke_width=3.0, dash_length=0.10)
        ins_l = T("insulated", 14.5, MUTED).move_to([xL - 0.32, (yT + yB) / 2, 0]).rotate(PI / 2)
        ins_r = T("insulated", 14.5, MUTED).move_to([xR + 0.32, (yT + yB) / 2, 0]).rotate(PI / 2)

        src_c = Circle(radius=0.22, fill_color="#FEF3C7", fill_opacity=1, stroke_color=ORANGE, stroke_width=2.2).move_to(
            [-4.15, -0.15, 0]
        )
        src_q = T("q", 19, ORANGE, BOLD).move_to([-4.15, -0.15, 0])
        src_lab = M("source q(x)", 16.5, INK, BOLD).move_to([-3.50, -0.60, 0])

        # Right panel: two equations only.
        lbl1 = T("strong form", 16, MUTED).move_to([3.45, 1.17, 0])
        box1 = rounded_panel([3.45, 0.60, 0], 5.30, 0.72, fill=PANEL, stroke=PANEL_STROKE, radius=0.14)
        eq1 = M("−∇·(k ∇T) = q", 28, INK, BOLD).move_to([3.45, 0.60, 0])
        lbl2 = T("finite-element form", 16, MUTED).move_to([3.45, -0.12, 0])
        box2 = rounded_panel([3.45, -0.80, 0], 5.30, 0.72, fill="#FFF7ED", stroke=AMBER_STROKE, radius=0.14)
        eq2 = M("K(ρ) T = Q", 28, INK, BOLD).move_to([3.45, -0.80, 0])
        note = T("one scalar temperature DOF per node", 16.5, MUTED).move_to([3.45, -1.62, 0])

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            rtitle,
            bands,
            domain,
            flux,
            flux_lab,
            sink,
            sink_lab,
            side_l,
            side_r,
            ins_l,
            ins_r,
            src_c,
            src_q,
            src_lab,
            lbl1,
            box1,
            eq1,
            lbl2,
            box2,
            eq2,
            note,
        )


# ---------------------------------------------------------------------------
# 2. Thermal compliance and the Dirichlet lift
# ---------------------------------------------------------------------------


class ThermalComplianceLift(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Thermal compliance is external work, not full energy",
            "with nonzero prescribed temperatures, Q<sup>T</sup>T and T<sup>T</sup>K T differ",
        )

        panel = rounded_panel([0, -0.35, 0], 11.8, 4.55)

        # Heated bar: hot Dirichlet data on the left, cold sink on the right.
        xL, xR = -4.6, 4.6
        yC = 0.55
        hbar = 0.50
        nseg = 10
        segs = VGroup()
        for i in range(nseg):
            t = (i + 0.5) / nseg
            col = interpolate_color(ManimColor("#FED7AA"), ManimColor("#BFDBFE"), t)
            segs.add(
                Rectangle(
                    width=(xR - xL) / nseg,
                    height=hbar,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([xL + (i + 0.5) * (xR - xL) / nseg, yC, 0])
            )
        bar_outline = Rectangle(
            width=xR - xL, height=hbar, fill_opacity=0, stroke_color=INK, stroke_width=2.4
        ).move_to([(xL + xR) / 2, yC, 0])
        left_hot = Line([xL, yC - hbar / 2, 0], [xL, yC + hbar / 2, 0], color=ORANGE, stroke_width=5.5)
        right_cold = Line([xR, yC - hbar / 2, 0], [xR, yC + hbar / 2, 0], color=BLUE, stroke_width=5.5)
        hot_lab = M("T<sub>D</sub> = 100", 16, ORANGE, BOLD).move_to([-4.0, 1.20, 0])
        cold_lab = M("T<sub>D</sub> = 0", 16, BLUE, BOLD).move_to([4.0, 1.20, 0])
        flux_arrs = VGroup()
        for xx in np.linspace(-1.7, 1.7, 3):
            flux_arrs.add(arrow([xx, 1.24, 0], [xx, yC + hbar / 2 + 0.08, 0], color=ORANGE, stroke_width=3.0, tip_length=0.11))
        flux_lab = M("source / flux  Q", 16, ORANGE, BOLD).move_to([0, 1.62, 0])
        flow = arrow([-3.9, yC, 0], [3.9, yC, 0], color=INK, stroke_width=2.4, tip_length=0.11)

        divider = Line([-5.4, -0.05, 0], [5.4, -0.05, 0], color=GRID, stroke_width=1.4)

        # Energy comparison bars.
        e_title = T("Energy accounting (illustrative)", 16, INK, BOLD).move_to([-3.2, -0.48, 0])
        x0 = -2.80
        row_a_lab = M("J<sub>T</sub> = Q<sup>T</sup>T", 19, BLUE, BOLD).move_to([-5.15, -1.10, 0], aligned_edge=LEFT)
        row_a_bar = Rectangle(
            width=2.20, height=0.40, fill_color=BLUE, fill_opacity=0.85, stroke_width=0
        ).move_to([x0 + 2.20 / 2, -1.10, 0])
        row_a_note = T("external work", 15.5, MUTED).move_to([-0.42, -1.10, 0], aligned_edge=LEFT)

        row_b_lab = M("T<sup>T</sup>K T", 19, ROSE, BOLD).move_to([-5.15, -1.75, 0], aligned_edge=LEFT)
        row_b_bar = Rectangle(
            width=3.90, height=0.40, fill_color=ROSE, fill_opacity=0.80, stroke_width=0
        ).move_to([x0 + 3.90 / 2, -1.75, 0])
        row_b_note = M("includes the Dirichlet lift", 15.5, MUTED).move_to([1.25, -1.75, 0], aligned_edge=LEFT)

        axis_line = Line([x0, -0.72, 0], [x0, -2.02, 0], color=AXIS, stroke_width=1.5)
        self.add(
            head,
            panel,
            segs,
            bar_outline,
            left_hot,
            right_cold,
            hot_lab,
            cold_lab,
            flux_arrs,
            flux_lab,
            flow,
            divider,
            e_title,
            axis_line,
            row_a_lab,
            row_a_bar,
            row_a_note,
            row_b_lab,
            row_b_bar,
            row_b_note,
        )


# ---------------------------------------------------------------------------
# 3. The heat-tree and heat-sink benchmarks
# ---------------------------------------------------------------------------


def _pattern_grid(rows):
    return np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in rows])


def _pattern_cells(arr, center, spacing, cell):
    rows, cols = arr.shape
    cx, cy = center
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            col = interpolate_color(ManimColor("#EDF2F7"), ManimColor("#1E293B"), arr[r, c])
            sq = Square(
                side_length=cell,
                fill_color=col,
                fill_opacity=1,
                stroke_color="#FFFFFF",
                stroke_width=1.0,
            )
            sq.move_to([cx + (c - (cols - 1) / 2) * spacing, cy + ((rows - 1) / 2 - r) * spacing, 0])
            g.add(sq)
    return g


class HeatBenchmarks(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Two heat-conduction benchmarks")

        tree = _pattern_grid(
            [
                ".##..#..##.",
                "..#..#..#..",
                "..#..#..#..",
                "..##.#.##..",
                "...#####...",
                ".....#.....",
                ".....#.....",
            ]
        )
        sink_field = _pattern_grid(
            [
                "..#.#.#.#..",
                "..#.#.#.#..",
                "..#.#.#.#..",
                "..#.#.#.#..",
                "###########",
                "...........",
                "...........",
            ]
        )

        rows, cols = tree.shape
        spacing, cell = 0.36, 0.30
        cy = -0.50
        half_w = (cols - 1) * spacing / 2 + cell / 2
        half_h = (rows - 1) * spacing / 2 + cell / 2
        yB, yT = cy - half_h, cy + half_h

        # Left: heat tree.
        xl = -3.45
        lp = rounded_panel([xl, -0.10, 0], 6.25, 4.90)
        lt = T("Heat tree", 22, INK, BOLD).move_to([xl, 1.78, 0])
        xL, xR = xl - half_w, xl + half_w
        domain_l = Line([xL, yT, 0], [xR, yT, 0], color=INK, stroke_width=2.0)
        top_flux_l = VGroup()
        for xx in np.linspace(xL + 0.30, xR - 0.30, 5):
            top_flux_l.add(
                arrow([xx, yT + 0.30, 0], [xx, yT + 0.04, 0], color=ORANGE, stroke_width=3.0, tip_length=0.10)
            )
        top_flux_lab = M("flux  q<sub>N</sub>", 17, ORANGE, BOLD).move_to([xl, 1.28, 0])
        sink_l = VGroup(Line([xL, yB, 0], [xR, yB, 0], color=BLUE, stroke_width=5.0))
        for xx in np.linspace(xL + 0.12, xR - 0.12, 10):
            sink_l.add(Line([xx, yB, 0], [xx - 0.11, yB - 0.15, 0], color=BLUE, stroke_width=1.8))
        sink_lab = M("T = 0 sink", 17, BLUE, BOLD).move_to([xl, -2.10, 0])
        side_l = DashedLine([xL, yB, 0], [xL, yT, 0], color=AXIS, stroke_width=2.8, dash_length=0.09)
        side_r = DashedLine([xR, yB, 0], [xR, yT, 0], color=AXIS, stroke_width=2.8, dash_length=0.09)

        # Right: heat sink with a hot left boundary.
        xr = 3.45
        rp = rounded_panel([xr, -0.10, 0], 6.25, 4.90)
        rt = T("Heat sink", 22, INK, BOLD).move_to([xr, 1.78, 0])
        xL2, xR2 = xr - half_w, xr + half_w
        domain_r = Line([xL2, yT, 0], [xR2, yT, 0], color=INK, stroke_width=2.0)
        top_flux_r = VGroup()
        for xx in np.linspace(xL2 + 0.35, xR2 - 0.35, 5):
            top_flux_r.add(
                arrow([xx, yT + 0.30, 0], [xx, yT + 0.04, 0], color=ORANGE, stroke_width=3.0, tip_length=0.10)
            )
        top_flux_r_lab = M("flux 100", 17, ORANGE, BOLD).move_to([xr, 1.28, 0])
        hot_left = Line([xL2, yB, 0], [xL2, yT, 0], color=ORANGE, stroke_width=5.0)
        cold_right = Line([xR2, yB, 0], [xR2, yT, 0], color=BLUE, stroke_width=5.0)
        hot_lab = M("T<sub>D</sub> = 100", 16, ORANGE, BOLD).move_to([xL2 - 0.34, cy, 0]).rotate(PI / 2)
        cold_lab = M("T<sub>D</sub> = 0", 16, BLUE, BOLD).move_to([xR2 + 0.34, cy, 0]).rotate(PI / 2)
        bottom_ins = DashedLine([xL2, yB, 0], [xR2, yB, 0], color=AXIS, stroke_width=2.8, dash_length=0.09)
        rs_note = T("insulated bottom", 16, MUTED).move_to([xr, -2.10, 0])

        self.add(
            head,
            lp,
            rp,
            lt,
            _pattern_cells(tree, (xl, cy), spacing, cell),
            domain_l,
            top_flux_l,
            top_flux_lab,
            sink_l,
            sink_lab,
            side_l,
            side_r,
            rt,
            _pattern_cells(sink_field, (xr, cy), spacing, cell),
            domain_r,
            top_flux_r,
            top_flux_r_lab,
            hot_left,
            cold_right,
            hot_lab,
            cold_lab,
            bottom_ins,
            rs_note,
        )


# ---------------------------------------------------------------------------
# 4. Design-dependent convection
# ---------------------------------------------------------------------------


class DesignDependentConvection(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Fixed versus design-dependent convection",
            "changing the wetted surface adds a boundary sensitivity term",
        )

        lpanel = rounded_panel([-3.45, -0.35, 0], 6.25, 4.55)
        rpanel = rounded_panel([3.45, -0.35, 0], 6.25, 4.55)
        ltitle = T("Fixed boundary", 21, INK, BOLD).move_to([-3.45, 1.52, 0])
        lsub = M("h and T<sub>∞</sub> on a fixed surface Γ<sub>c</sub>", 15.5, MUTED).move_to([-3.45, 1.15, 0])

        # Left: solid block with a fixed wetted right face.
        bx, by, bw, bh = -4.05, -0.65, 3.00, 1.65
        block = Rectangle(
            width=bw, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_color=INK, stroke_width=2.2
        ).move_to([bx, by, 0])
        face_x = bx + bw / 2
        wetted = Line([face_x, by - bh / 2, 0], [face_x, by + bh / 2, 0], color=TEAL, stroke_width=5.5)
        gamma_lab = M("Γ<sub>c</sub>", 18, TEAL, BOLD).move_to([face_x + 0.26, by + bh / 2 + 0.18, 0])
        fluid = VGroup()
        for yy in np.linspace(by - bh / 2 + 0.20, by + bh / 2 - 0.20, 4):
            fluid.add(
                arrow([face_x + 0.55, yy, 0], [face_x + 0.08, yy, 0], color=TEAL, stroke_width=2.6, tip_length=0.09)
            )
        fluid_lab = M("fluid  T<sub>∞</sub>,  h", 16, TEAL, BOLD).move_to([-1.30, by, 0])
        heat_arr = arrow([bx - 0.85, by, 0], [bx + 0.78, by, 0], color=ORANGE, stroke_width=3.4, tip_length=0.12)
        heat_lab = T("heat", 15.5, ORANGE, BOLD).move_to([bx, by - 0.38, 0])

        # Right: design A with fin, design B after removing it.
        rtitle = T("Design-dependent boundary", 21, INK, BOLD).move_to([3.45, 1.52, 0])
        rsub = M("removing material changes Γ<sub>c</sub>", 15.5, MUTED).move_to([3.45, 1.15, 0])

        ay = -0.65
        axL, axR, bh = 0.78, 2.20, 0.95
        fin_w, fin_h = 0.42, 0.56
        fin_x2 = axR + fin_w
        fin_y_top, fin_y_bot = ay + fin_h / 2, ay - fin_h / 2

        ablock = Rectangle(
            width=axR - axL, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([(axL + axR) / 2, ay, 0])
        afin = Rectangle(
            width=fin_w, height=fin_h, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([axR + fin_w / 2, ay, 0])
        a_outline = Polygon(
            [axL, ay - bh / 2, 0],
            [axR, ay - bh / 2, 0],
            [axR, fin_y_bot, 0],
            [fin_x2, fin_y_bot, 0],
            [fin_x2, fin_y_top, 0],
            [axR, fin_y_top, 0],
            [axR, ay + bh / 2, 0],
            [axL, ay + bh / 2, 0],
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.2,
        )
        a_wetted = VGroup(
            Line([axR, ay - bh / 2, 0], [axR, fin_y_bot, 0], color=TEAL, stroke_width=5.0),
            Line([axR, fin_y_bot, 0], [fin_x2, fin_y_bot, 0], color=TEAL, stroke_width=5.0),
            Line([fin_x2, fin_y_bot, 0], [fin_x2, fin_y_top, 0], color=TEAL, stroke_width=5.0),
            Line([fin_x2, fin_y_top, 0], [axR, fin_y_top, 0], color=TEAL, stroke_width=5.0),
            Line([axR, fin_y_top, 0], [axR, ay + bh / 2, 0], color=TEAL, stroke_width=5.0),
        )
        a_lab = T("with fin", 15.5, MUTED).move_to([(axL + fin_x2) / 2, -1.38, 0])

        bxL, bxR = 4.18, 5.60
        bblock = Rectangle(
            width=bxR - bxL, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([(bxL + bxR) / 2, ay, 0])
        b_outline = Rectangle(
            width=bxR - bxL,
            height=bh,
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([(bxL + bxR) / 2, ay, 0])
        b_face = Line([bxR, ay - bh / 2, 0], [bxR, ay + bh / 2, 0], color=TEAL, stroke_width=5.0)
        removed_fin = DashedVMobject(
            Rectangle(width=fin_w, height=fin_h, fill_opacity=0, stroke_color=ROSE, stroke_width=2.2).move_to(
                [bxR + fin_w / 2, ay, 0]
            ),
            num_dashes=14,
            dashed_ratio=0.55,
            color=ROSE,
        )
        b_lab = T("fin removed", 15.5, MUTED).move_to([(bxL + bxR) / 2, -1.38, 0])
        move_arrow = arrow([2.78, ay, 0], [3.98, ay, 0], color=MUTED, stroke_width=3.0, tip_length=0.12)

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            lsub,
            block,
            wetted,
            gamma_lab,
            fluid,
            fluid_lab,
            heat_arr,
            heat_lab,
            rtitle,
            rsub,
            ablock,
            afin,
            a_outline,
            a_wetted,
            a_lab,
            bblock,
            b_outline,
            b_face,
            removed_fin,
            b_lab,
            move_arrow,
        )
