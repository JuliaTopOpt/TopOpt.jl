"""Manim figures for the nonlinear mechanics chapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


class ComplianceVsCompliantMechanism(Scene):
    """Contrast stiffness-driven compliance with output-displacement maximization."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Classical compliance versus a compliant mechanism",
            "Same equilibrium solver; the objective asks for different structural behavior",
        )

        # Panels.
        left_c = np.array([-3.55, -0.35, 0.0])
        right_c = np.array([3.55, -0.35, 0.0])
        panels = VGroup(
            rounded_panel([left_c[0], left_c[1], 0], 6.30, 4.85),
            rounded_panel([right_c[0], right_c[1], 0], 6.30, 4.85),
        )
        lt = T("Classical compliance", 24, BLUE, BOLD).move_to([left_c[0], 1.62, 0])
        ls = M("minimize the total work  f<sup>T</sup>u", 18, MUTED).move_to(
            [left_c[0], 1.15, 0]
        )
        rt = T("Compliant mechanism", 24, ORANGE, BOLD).move_to([right_c[0], 1.62, 0])
        rs = M("maximize selected output displacement  u<sub>out</sub>", 18, MUTED)
        if rs.width > 5.75:
            rs.scale_to_fit_width(5.75)
        rs.move_to([right_c[0], 1.15, 0])

        # ------------------------------------------------------------------
        # Left panel: stiff cantilever subject to tip load.
        # ------------------------------------------------------------------
        wall_x = -6.05
        beam_y0 = -0.82
        beam_x0, beam_x1 = wall_x, -2.10
        beam_len = beam_x1 - beam_x0
        wall = Line(
            [wall_x, beam_y0 - 0.72, 0],
            [wall_x, beam_y0 + 0.72, 0],
            color=INK,
            stroke_width=5,
        )
        hatches = VGroup()
        for yy in np.linspace(beam_y0 - 0.60, beam_y0 + 0.60, 6):
            hatches.add(
                Line(
                    [wall_x, yy, 0],
                    [wall_x - 0.20, yy - 0.14, 0],
                    color=MUTED,
                    stroke_width=2.0,
                )
            )

        def cantilever_polygon(tip_drop):
            def profile(s):
                v = -tip_drop * 0.5 * (3 * s**2 - s**3)
                height = 0.56 - 0.20 * s
                x = beam_x0 + beam_len * s
                return x, beam_y0 + v, height

            ss = np.linspace(0, 1, 80)
            top = []
            bot = []
            for s in ss:
                x, yc, h = profile(s)
                top.append([x, yc + h / 2, 0])
                bot.append([x, yc - h / 2, 0])
            pts = top + bot[::-1]
            return Polygon(
                *pts,
                fill_color="#DBEAFE",
                fill_opacity=1,
                stroke_color=BLUE,
                stroke_width=2.4,
            )

        beam_undeformed = cantilever_polygon(0.0)
        beam_deformed = cantilever_polygon(0.16)
        tip_drop = 0.16
        ghost = DashedVMobject(
            beam_undeformed.copy().set_fill(opacity=0).set_stroke(AXIS, 1.6),
            num_dashes=45,
            dashed_ratio=0.55,
        )
        load_arrow_l = arrow(
            [beam_x1 - 0.05, beam_y0 + 1.02, 0],
            [beam_x1 - 0.05, beam_y0 + 0.36, 0],
            color=ORANGE,
            stroke_width=5.0,
            tip_length=0.17,
        )
        load_lab_l = M("f", 19, ORANGE, BOLD).next_to(load_arrow_l, LEFT, buff=0.12)
        tip_arrow_l = arrow(
            [beam_x1 + 0.32, beam_y0, 0],
            [beam_x1 + 0.32, beam_y0 - tip_drop, 0],
            color=BLUE,
            stroke_width=3.8,
            tip_length=0.13,
        )
        tip_lab_l = M("small u<sub>tip</sub>", 15, BLUE, BOLD).next_to(
            tip_arrow_l, RIGHT, buff=0.14
        )
        eq_l = M("c = f<sup>T</sup>u = u<sup>T</sup>K u", 25, INK, BOLD).move_to(
            [left_c[0], -1.85, 0]
        )
        desc_l = T("minimize c  →  maximize stiffness", 18, BLUE, BOLD).move_to(
            [left_c[0], -2.32, 0]
        )

        # ------------------------------------------------------------------
        # Right panel: compliant flexure lever / displacement inverter.
        # Input load at the left end is downward; the output tip moves up.
        # ------------------------------------------------------------------
        px, py = 3.45, -0.55
        pivot = np.array([px, py, 0.0])
        half_len = 1.72
        lever_h = 0.30
        angle = 0.18

        def lever_group(theta):
            bar = RoundedRectangle(
                width=2 * half_len,
                height=lever_h,
                corner_radius=0.12,
                fill_color="#FFEDD5",
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px, py, 0])
            pad_l = Circle(
                radius=0.12,
                fill_color=BG,
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px - half_len, py, 0])
            pad_r = Circle(
                radius=0.12,
                fill_color=BG,
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px + half_len, py, 0])
            g = VGroup(bar, pad_l, pad_r)
            if theta != 0:
                g.rotate(theta, about_point=pivot)
            return g

        lever0 = lever_group(0.0)
        lever1 = lever_group(angle)
        reference = DashedLine(
            [px - half_len, py, 0],
            [px + half_len, py, 0],
            color=AXIS,
            stroke_width=1.8,
            dash_length=0.09,
            dashed_ratio=0.55,
        )
        support_top_y = -1.30
        ground = Rectangle(
            width=1.10,
            height=0.24,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.0,
        ).move_to([px, support_top_y - 0.12, 0])
        ground_hatches = VGroup()
        for xx in np.linspace(px - 0.45, px + 0.45, 5):
            ground_hatches.add(
                Line(
                    [xx, support_top_y - 0.24, 0],
                    [xx - 0.14, support_top_y - 0.40, 0],
                    color=MUTED,
                    stroke_width=1.8,
                )
            )

        theta_tracker = ValueTracker(0.0)

        def flexure_neck():
            theta = theta_tracker.get_value()
            offset = np.array([0.0, -lever_h / 2 + 0.03, 0.0])
            rotated = np.array(
                [
                    offset[0] * np.cos(theta) - offset[1] * np.sin(theta),
                    offset[0] * np.sin(theta) + offset[1] * np.cos(theta),
                    0.0,
                ]
            )
            top = pivot + rotated
            bottom = np.array([px, support_top_y + 0.02, 0.0])
            bend = theta / angle
            return CubicBezier(
                bottom,
                bottom + np.array([0.16 * bend, 0.32, 0.0]),
                top + np.array([-0.10 * bend, -0.30, 0.0]),
                top,
                color=ORANGE,
                stroke_width=13,
            )

        neck = always_redraw(flexure_neck)
        flexure_lab = T("elastic flexure", 13, MUTED).move_to([px + 0.88, -1.02, 0])

        load_arrow_r = arrow(
            [px - half_len, py + 0.86, 0],
            [px - half_len, py + 0.24, 0],
            color=ORANGE,
            stroke_width=5.0,
            tip_length=0.17,
        )
        load_lab_r = M("input f", 16, ORANGE, BOLD).next_to(load_arrow_r, LEFT, buff=0.12)
        output_arrow_r = arrow(
            [px + half_len + 0.28, py, 0],
            [px + half_len + 0.28, py + half_len * np.sin(angle), 0],
            color=GREEN,
            stroke_width=4.0,
            tip_length=0.14,
        )
        output_lab_r = M("output u<sub>out</sub>", 15, GREEN, BOLD).next_to(
            output_arrow_r, UP, buff=0.12
        )
        input_motion_arrow = arrow(
            [px - half_len - 0.28, py, 0],
            [px - half_len - 0.28, py - half_len * np.sin(angle), 0],
            color=ORANGE,
            stroke_width=3.2,
            tip_length=0.11,
        )
        eq_r = M("J = −u<sub>out</sub>", 27, INK, BOLD).move_to([right_c[0], -1.86, 0])
        desc_r = T("minimize J  ⇔  maximize output motion", 18, ORANGE, BOLD).move_to(
            [right_c[0], -2.32, 0]
        )

        # Footer.
        footer = M(
            "ComplianceFun: total work f<sup>T</sup>u     OutputDisplacementFun: selected displacement u<sub>out</sub>",
            16,
            MUTED,
        )
        if footer.width > 12.6:
            footer.scale_to_fit_width(12.6)
        footer.move_to([0, -3.34, 0])

        # ------------------------------------------------------------------
        # Sequence.
        # ------------------------------------------------------------------
        self.play(FadeIn(head), FadeIn(panels), FadeIn(lt), FadeIn(ls), run_time=0.7)
        self.play(
            Create(wall),
            FadeIn(hatches),
            Create(beam_undeformed),
            GrowArrow(load_arrow_l),
            FadeIn(load_lab_l),
            run_time=0.8,
        )
        self.play(
            Transform(beam_undeformed, beam_deformed),
            FadeIn(ghost),
            load_arrow_l.animate.shift(DOWN * 0.11),
            load_lab_l.animate.shift(DOWN * 0.11),
            run_time=1.2,
        )
        self.play(GrowArrow(tip_arrow_l), FadeIn(tip_lab_l), FadeIn(eq_l), FadeIn(desc_l), run_time=0.6)
        self.wait(0.5)

        self.play(FadeIn(rt), FadeIn(rs), run_time=0.5)
        self.play(
            FadeIn(ground),
            FadeIn(ground_hatches),
            FadeIn(neck),
            FadeIn(flexure_lab),
            Create(reference),
            Create(lever0),
            GrowArrow(load_arrow_r),
            FadeIn(load_lab_r),
            run_time=0.8,
        )
        self.play(
            Transform(lever0, lever1),
            theta_tracker.animate.set_value(angle),
            load_arrow_r.animate.shift(DOWN * half_len * np.sin(angle)),
            load_lab_r.animate.shift(DOWN * half_len * np.sin(angle)),
            run_time=1.4,
        )
        self.play(
            GrowArrow(output_arrow_r),
            GrowArrow(input_motion_arrow),
            FadeIn(output_lab_r),
            FadeIn(eq_r),
            FadeIn(desc_r),
            run_time=0.7,
        )
        self.play(FadeIn(footer), run_time=0.4)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# "From linear to nonlinear FEA": figures computed with TopOpt.jl
# (data in julia_out/, written by nl_data.jl)
# ---------------------------------------------------------------------------
import json  # noqa: E402

DATA = Path(__file__).resolve().parent / "julia_out"


def _load(name):
    return json.loads((DATA / name).read_text())


def _polyline(points, color, width=4.0, dashed=False):
    pts = [np.array([p[0], p[1], 0.0]) for p in points]
    m = VMobject(color=color, stroke_width=width).set_points_as_corners(pts)
    if dashed:
        return DashedVMobject(m, num_dashes=max(12, len(pts) // 2), dashed_ratio=0.55)
    return m


def _mesh_outline(nodes, cells, u, scale, origin, color, fill=None, width=1.0, opacity=1.0):
    g = VGroup()
    for c in cells:
        pts = [
            np.array([origin[0] + scale * (nodes[n - 1][0] + u[n - 1][0]),
                      origin[1] + scale * (nodes[n - 1][1] + u[n - 1][1]), 0.0])
            for n in c
        ]
        poly = Polygon(*pts, stroke_color=color, stroke_width=width, stroke_opacity=opacity)
        if fill is not None:
            poly.set_fill(fill, opacity=0.85)
        g.add(poly)
    return g


class NLConfigurations(Scene):
    """Reference and deformed configurations, F, and its polar decomposition."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two configurations: where the body was, and where it is",
            r"The deformation gradient $F$ maps a small fibre $dX$ of the reference body to $dx = F\,dX$",
        )
        th = np.deg2rad(32)
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        Um = np.array([[1.45, 0.18], [0.18, 0.8]])
        Fm = Rm @ Um

        def mapped(p, M_, c0, s=1.0):
            q = M_ @ np.asarray(p)
            return np.array([c0[0] + s * q[0], c0[1] + s * q[1], 0.0])

        # left panel: Ω0 -> Ω
        left = rounded_panel([-3.45, -0.55], 6.7, 5.7)
        X0 = np.array([-5.6, -1.9])
        x0 = np.array([-2.6, -1.4])
        n = 4
        s = 0.42
        grid_ref, grid_def = VGroup(), VGroup()
        for i in range(n + 1):
            for M_, c0, g, col in ((np.eye(2), X0, grid_ref, AXIS), (Fm, x0, grid_def, BLUE)):
                g.add(Line(mapped([0, i * s], M_, c0), mapped([n * s, i * s], M_, c0), color=col, stroke_width=2))
                g.add(Line(mapped([i * s, 0], M_, c0), mapped([i * s, n * s], M_, c0), color=col, stroke_width=2))
        body_ref = Polygon(*[mapped(p, np.eye(2), X0) for p in ([0, 0], [n * s, 0], [n * s, n * s], [0, n * s])],
                           fill_color=PANEL_STROKE, fill_opacity=0.6, stroke_color=AXIS, stroke_width=3)
        body_def = Polygon(*[mapped(p, Fm, x0) for p in ([0, 0], [n * s, 0], [n * s, n * s], [0, n * s])],
                           fill_color="#DBEAFE", fill_opacity=0.7, stroke_color=BLUE, stroke_width=3)
        p0 = np.array([1 * s, 1 * s])
        dX = np.array([1.6 * s, 0.0])
        a_ref = Arrow(mapped(p0, np.eye(2), X0), mapped(p0 + dX, np.eye(2), X0), buff=0, color=ORANGE,
                      stroke_width=5, max_tip_length_to_length_ratio=0.3)
        a_def = Arrow(mapped(p0, Fm, x0), mapped(p0 + dX, Fm, x0), buff=0, color=ORANGE,
                      stroke_width=5, max_tip_length_to_length_ratio=0.3)
        l_ref = M("Ω<sub>0</sub>: reference, coordinates X", 18, MUTED).next_to([-6.6, -2.6, 0], RIGHT, buff=0)
        l_def = M("Ω: deformed, x = X + u(X)", 18, BLUE).next_to([-0.3, 1.75, 0], LEFT, buff=0)
        t_dX = M(r"$dX$", 18, ORANGE).next_to(a_ref, DOWN, buff=0.06)
        t_dx = M(r"$dx = F\,dX$", 18, ORANGE).move_to([-0.95, -1.15, 0])
        curve = CurvedArrow(mapped([n * s, n * s], np.eye(2), X0) + np.array([0.1, 0.2, 0]),
                            mapped([0, n * s], Fm, x0) + np.array([-0.15, 0.1, 0]),
                            angle=-PI / 3, color=AXIS, stroke_width=3)
        t_map = M("motion", 17, MUTED).next_to(curve, UP, buff=0.05)

        # right panel: polar decomposition F = R U
        right = rounded_panel([3.55, -0.55], 6.7, 5.7)
        rt = M(r"$F = RU$: stretch, then rotate", 22, INK, BOLD).move_to([3.55, 1.85, 0])
        c1, c2, c3 = np.array([1.25, -0.6]), np.array([3.6, -0.6]), np.array([5.95, -0.6])
        q = 0.42

        def square(M_, c, col, fill):
            pts = [np.array([-1, -1]), np.array([1, -1]), np.array([1, 1]), np.array([-1, 1])]
            return Polygon(*[np.array([c[0], c[1], 0]) + np.append(q * (M_ @ p), 0) for p in pts],
                           stroke_color=col, stroke_width=3, fill_color=fill, fill_opacity=0.7)

        sq = square(np.eye(2), c1, AXIS, PANEL_STROKE)
        su = square(Um, c2, TEAL, "#CCFBF1")
        sf = square(Fm, c3, BLUE, "#DBEAFE")
        a1 = Arrow([c1[0] + 0.55, c1[1], 0], [c2[0] - 0.8, c2[1], 0], buff=0, color=AXIS, stroke_width=3)
        a2 = Arrow([c2[0] + 0.8, c2[1], 0], [c3[0] - 0.75, c3[1], 0], buff=0, color=AXIS, stroke_width=3)
        lu = M("U: stretch\n(symmetric)", 17, TEAL).move_to([c2[0], -1.75, 0])
        lr = M("R: rigid rotation\n(no strain)", 17, BLUE).move_to([c3[0], -1.75, 0])
        lq = M("unit square", 17, MUTED).move_to([c1[0], -1.75, 0])
        eqs = VGroup(
            M("F = ∂x/∂X = I + ∇<sub>X</sub>u", 19),
            M("C = F<sup>T</sup>F = U<sup>2</sup>   (R drops out)", 19),
            M("E = ½(C − I): Green–Lagrange strain", 19),
            M(r"$J = \det F > 0$: volume ratio", 19),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.55, 0.85, 0])
        eqs.shift(UP * 0.0)
        note = M("A strain measure must ignore R; ½(∇u + ∇u<sup>T</sup>) does not", 17, ROSE).move_to([3.55, -2.75, 0])
        self.add(head, left, right, body_ref, grid_ref, body_def, grid_def, a_ref, a_def, l_ref, l_def,
                 t_dX, t_dx, curve, t_map, rt, sq, su, sf, a1, a2, lu, lr, lq, eqs, note)


class NLRotation(Scene):
    """Linear vs Green strain of a stretched block under a rigid rotation (TopOpt.jl stresses)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("rotation.json")
        head = header(
            "A rigid rotation must not create strain",
            "A block stretched by 10%, then rotated rigidly by θ (stresses from TopOpt.jl's St. Venant–Kirchhoff model)",
        )
        left = rounded_panel([-4.4, -0.55], 4.9, 5.7)
        cen = np.array([-4.4, -0.9])
        g = VGroup()
        for th, col, op in ((0, AXIS, 1.0), (45, PURPLE, 1.0), (90, ORANGE, 1.0)):
            t = np.deg2rad(th)
            R2 = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            pts = [R2 @ np.array([1.1 * x, y]) for x, y in ((0, 0), (1.5, 0), (1.5, 0.6), (0, 0.6))]
            g.add(Polygon(*[np.array([cen[0] - 0.9 + p[0], cen[1] - 0.6 + p[1], 0]) for p in pts],
                          stroke_color=col, stroke_width=3, fill_color=col, fill_opacity=0.15))
        labs = VGroup(M("θ = 0°", 17, AXIS), M("θ = 45°", 17, PURPLE), M("θ = 90°", 17, ORANGE)).arrange(
            RIGHT, buff=0.35).move_to([-4.4, 1.6, 0])
        expl = VGroup(
            M("Same stretch, same stress state:", 17, INK),
            M("only the orientation differs.", 17, INK),
        ).arrange(DOWN, buff=0.06).move_to([-4.4, -2.75, 0])

        right = rounded_panel([2.45, -0.55], 8.9, 5.7)
        c2p, ax = make_plot_axes(
            (-0.85, -2.5), 7.0, 4.15, (0, 90), (-1.05, 0.25),
            [0, 15, 30, 45, 60, 75, 90], [-1, -0.75, -0.5, -0.25, 0, 0.25],
            x_label="rotation θ (degrees)", y_label="strain component 11", y_label_buff=0.8,
        )
        th = np.rad2deg(np.array(d["theta"]))
        lin = _polyline([c2p(a, b)[:2] for a, b in zip(th, d["eps_lin"])], ORANGE, 4.5)
        grn = _polyline([c2p(a, b)[:2] for a, b in zip(th, d["E_green"])], BLUE, 4.5)
        zero = dashed_segment(c2p, 0, 0, 90, 0)
        leg = legend_block([
            legend_row("Green–Lagrange E<sub>11</sub> = 0.105 for every θ", BLUE),
            legend_row("linear ε<sub>11</sub> = ½(∇u + ∇u<sup>T</sup>)<sub>11</sub>: 0.10 → −1.0", ORANGE),
        ], (2.75, -2.05))
        sig = M("stress: S<sub>11</sub> = 0.141 for every θ;  linear σ<sub>11</sub> from 0.135 to −1.92", 17, MUTED)
        sig.move_to([2.45, 2.05, 0])
        self.add(head, left, g, labs, expl, right, ax, zero, lin, grn, leg, sig)


class NLCantilever(Scene):
    """Linear vs geometrically nonlinear cantilever, computed with TopOpt.jl."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("cantilever.json")
        head = header(
            "Large deflection: the linear answer is wrong in size and in shape",
            f"Plane-stress cantilever {d['L']:g} × {d['h']:g}, 40 × 8 elements, tip load, computed with TopOpt.jl",
        )
        left = rounded_panel([-3.35, -0.55], 7.1, 5.7)
        s = 0.5
        org = (-6.45, 0.75)
        nodes, cells = d["nodes"], d["cells"]
        zero = [[0.0, 0.0]] * len(nodes)
        und = _mesh_outline(nodes, cells, zero, s, org, AXIS, fill=None, width=0.6, opacity=0.6)
        nl = _mesh_outline(nodes, cells, d["u_nl"], s, org, BLUE, fill="#BFDBFE", width=0.6)
        ln = _mesh_outline(nodes, cells, d["u_lin"], s, org, ORANGE, fill=None, width=0.8)
        wall = Line([org[0], org[1] - 0.25, 0], [org[0], org[1] + d["h"] * s + 0.25, 0], color=INK, stroke_width=5)
        leg = legend_block([
            legend_row("undeformed", AXIS),
            legend_row("nonlinear (St. Venant–Kirchhoff)", BLUE),
            legend_row("linear (points move straight down)", ORANGE),
            M(f"nonlinear tip also moves inward by {abs(d['tip_x_nl']):.2f}", 16, MUTED),
        ], (0, 0))
        leg.scale_to_fit_width(3.9)
        leg.shift(np.array([-6.7, -3.25, 0]) - leg.get_corner(DL))
        note = VGroup()

        right = rounded_panel([3.75, -0.55], 6.3, 5.7)
        loads = np.array(d["load"]) * d["Fmax"] * 1000
        ymax = 7
        c2p, ax = make_plot_axes(
            (1.35, -2.55), 4.9, 4.2, (0, 12.5), (0, ymax),
            [0, 3, 6, 9, 12], [0, 1, 2, 3, 4, 5, 6, 7],
            x_label="tip load (× 10<sup>−3</sup>)", y_label="tip deflection",
        )
        pts_nl = [(0, 0)] + list(zip(loads, d["tip_nl"]))
        pts_lin = [(0, 0)] + list(zip(loads, d["tip_lin"]))
        cnl = _polyline([c2p(a, b)[:2] for a, b in pts_nl], BLUE, 4.5)
        clin = _polyline([c2p(a, b)[:2] for a, b in pts_lin], ORANGE, 4.5, dashed=True)
        dots = VGroup(*[Dot(c2p(a, b), radius=0.045, color=BLUE) for a, b in pts_nl[1:]])
        t1 = M(f"{d['tip_lin'][-1]:.2f}", 17, ORANGE).next_to(c2p(loads[-1], d["tip_lin"][-1]), LEFT, buff=0.1)
        t2 = M(f"{d['tip_nl'][-1]:.2f}", 17, BLUE).next_to(c2p(loads[-1], d["tip_nl"][-1]), DOWN, buff=0.12)
        lab = M("the beam stiffens as it rotates:\npart of the load becomes tension", 16, MUTED).move_to(c2p(8.6, 1.3))
        self.add(head, left, und, ln, nl, wall, leg, note, right, ax, clin, cnl, dots, t1, t2, lab)


class NLMaterialModels(Scene):
    """Uniaxial-strain response of TopOpt.jl's hyperelastic models."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("uniaxial.json")
        head = header(
            "Hyperelastic models agree at small strain and differ at large strain",
            "Nominal stress P<sub>11</sub> for uniaxial strain F = diag(λ, 1, 1), same E = 1, ν = 0.3 (computed with TopOpt.jl)",
        )
        panel = rounded_panel([0, -0.55], 13.4, 5.75)
        c2p, ax = make_plot_axes(
            (-5.6, -2.65), 7.7, 4.55, (0.3, 2.0), (-3.0, 4.2),
            [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0], [-3, -2, -1, 0, 1, 2, 3, 4],
            x_label="stretch λ  (λ &lt; 1: compression)", y_label="P<sub>11</sub>",
        )
        lam = np.array(d["stretch"])
        series = [
            ("linear", "linear elasticity, σ = C ε", AXIS, True),
            ("St. Venant–Kirchhoff", "St. Venant–Kirchhoff", ORANGE, False),
            ("neo-Hookean", "neo-Hookean", BLUE, False),
            ("Mooney–Rivlin", "Mooney–Rivlin", TEAL, False),
        ]
        curves, rows = VGroup(), []
        for key, label, col, dash in series:
            y = np.clip(np.array(d[key]), -3.0, 4.2)
            curves.add(_polyline([c2p(a, b)[:2] for a, b in zip(lam, y)], col, 4.2, dashed=dash))
            rows.append(legend_row(label, col, dashed=dash))
        zero = dashed_segment(c2p, 0.3, 0, 2.0, 0)
        one = dashed_segment(c2p, 1.0, -3.0, 1.0, 4.2)
        svk = np.array(d["St. Venant–Kirchhoff"])
        i = int(np.argmin(svk))
        pk = Dot(c2p(lam[i], svk[i]), radius=0.07, color=ORANGE)
        legend = legend_block(rows, (4.6, 1.45))
        notes = VGroup(
            M("St. Venant–Kirchhoff <b>softens</b>", 17, ORANGE),
            M("in compression: its stress peaks", 17, ORANGE),
            M(f"at λ = {lam[i]:.2f} ({svk[i]:.2f}), then returns", 17, ORANGE),
            M("to 0 as λ → 0, so a strongly", 17, ORANGE),
            M("compressed element can collapse.", 17, ORANGE),
            M("neo-Hookean and Mooney–Rivlin", 17, BLUE),
            M("resist J → 0 with growing stress.", 17, BLUE),
            M("Near λ = 1 all four share one slope.", 17, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        if notes.width > 4.1:
            notes.scale_to_fit_width(4.1)
        notes.move_to([4.55, -1.35, 0])
        self.add(head, panel, ax, zero, one, curves, pk, legend, notes)


class NLTrussPath(Scene):
    """Equilibrium path of the shallow two-bar truss with TopOpt.jl: limit point and snap-through."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("truss.json")
        h, a = d["h"], d["a"]
        head = header(
            "The equilibrium path of a shallow two-bar truss",
            "Load factor λ against apex deflection v (TopOpt.jl residual and tangent; dots: TopOpt.jl load stepping)",
        )
        # truss drawings
        left = rounded_panel([-4.7, -0.55], 4.3, 5.7)
        s = 1.75
        base = np.array([-4.7, 0.35])

        def truss(v, col, op=1.0, dashed=False):
            apex = base + np.array([0, s * (h - v)])
            pts = [base + np.array([-s * a, 0]), apex, base + np.array([s * a, 0])]
            m = _polyline(pts, col, 4.5, dashed=dashed)
            m.set_stroke(opacity=op)
            return VGroup(m, Dot(np.append(apex, 0), radius=0.06, color=col))

        v_lim = d["v_limit"]
        tr = VGroup(truss(0, AXIS), truss(v_lim, PURPLE), truss(2.16 * h, ROSE, dashed=True))
        sup = VGroup(*[Triangle(fill_color=INK, fill_opacity=1, stroke_width=0).scale(0.12).move_to(
            np.append(base + np.array([sx * s * a, -0.12]), 0)) for sx in (-1, 1)])
        load = Arrow(np.append(base + np.array([0, s * h + 0.75]), 0), np.append(base + np.array([0, s * h + 0.1]), 0),
                     buff=0, color=INK, stroke_width=4)
        tl = VGroup(
            legend_row("start", AXIS),
            legend_row("limit point, v = 0.42 h", PURPLE),
            legend_row("after snap-through, v = 2.16 h", ROSE, dashed=True),
        )
        tl = legend_block(list(tl), (-4.7, -1.75))
        geo = M(f"half-span 1, rise h = {h:g}, E A = 1", 16, MUTED).move_to([-4.7, 1.85, 0])

        right = rounded_panel([2.25, -0.55], 9.3, 5.7)
        v = np.array(d["v"]) / h
        lam = np.array(d["lambda"])
        lmax = 1.5
        c2p, ax = make_plot_axes(
            (-1.7, -2.6), 7.6, 4.45, (0, 2.4), (-1.1, lmax),
            [0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], [-1, -0.5, 0, 0.5, 1, 1.5],
            x_label="apex deflection v / h", y_label="load factor λ",
        )
        keep = lam <= lmax
        path = _polyline([c2p(x, y)[:2] for x, y in zip(v[keep], lam[keep])], BLUE, 4.5)
        zero = dashed_segment(c2p, 0, 0, 2.4, 0)
        lim = Dot(c2p(v_lim / h, d["lambda_limit"]), radius=0.08, color=PURPLE)
        tlim = M(f"limit point, λ = {d['lambda_limit']:.3f}:\nK<sub>T</sub> is singular", 17, PURPLE)
        tlim.move_to(c2p(0.42, 1.28))
        steps = [st for st in d["stepping"] if st["ok"]]
        dots = VGroup(*[Dot(c2p(st["v"] / h, st["lambda"]), radius=0.06, color=INK) for st in steps])
        snap = DashedLine(c2p(v_lim / h, d["lambda_limit"]), c2p(2.16, d["lambda_limit"]), color=ROSE,
                          stroke_width=3, dash_length=0.1).add_tip(tip_length=0.16, tip_width=0.16)
        tsnap = M("load control: no nearby equilibrium,\nthe truss snaps through", 17, ROSE).move_to(c2p(1.55, 1.22))
        tunst = M("unstable branch (dλ/dv &lt; 0):\nonly displacement or\narc-length control reach it", 15, MUTED)
        tunst.move_to(c2p(0.56, -0.62))
        self.add(head, left, tr, sup, load, tl, geo, right, ax, zero, path, dots, lim, tlim, snap, tsnap, tunst)


class NLNewton(Scene):
    """Newton's method on the truss residual at a fixed load (TopOpt.jl residual and tangent)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("truss.json")
        h = d["h"]
        fy = d["P0"]
        head = header(
            "Newton's method: follow the tangent to its zero",
            f"Two-bar truss at λ = {d['lambda_newton']:.3f} (0.6 × limit load): residual R(v) = f<sub>int</sub>(v) − λ f<sub>ext</sub>, computed with TopOpt.jl",
        )
        panel = rounded_panel([-1.6, -0.55], 10.2, 5.75)
        v = np.array(d["v"]) / h
        r = np.array(d["res_at_lambdaN"]) * 1000
        sel = v <= 0.25
        c2p, ax = make_plot_axes(
            (-5.6, -2.65), 8.3, 4.55, (0, 0.25), (-3.0, 6.5),
            [0, 0.05, 0.1, 0.15, 0.2, 0.25], [-2, 0, 2, 4, 6],
            x_label="apex deflection v / h", y_label="residual R (× 10<sup>−3</sup>)",
        )
        curve = _polyline([c2p(x, y)[:2] for x, y in zip(v[sel], r[sel])], BLUE, 4.5)
        zero = dashed_segment(c2p, 0, 0, 0.25, 0)
        nv = np.array(d["newton_v"]) / h
        nr = np.array(d["newton_r"]) * 1000  # same residual component as the curve
        side = rounded_panel([5.25, -0.55], 3.5, 5.75)
        tt = T("|R| per iteration", 20, INK, BOLD).move_to([5.25, 1.85, 0])
        key = M(f"<span foreground='{BLUE}'>blue: residual R(v)</span>\n<span foreground='{ORANGE}'>● R at the iterate</span>\n"
                f"<span foreground='{ORANGE}'>— tangent step</span>\n● next iterate (tangent hits 0)", 15, INK)
        key.next_to(c2p(0.165, 6.2), DR, buff=0)
        self.add(head, panel, ax, zero, curve, side, tt, key)
        self.wait(0.5)
        rows = VGroup()
        for k in range(len(nv) - 1):
            p = c2p(nv[k], 0)
            q = c2p(nv[k], nr[k])
            vert = DashedLine(p, q, color=MUTED, stroke_width=2.5, dash_length=0.07)
            dot = Dot(q, radius=0.07, color=ORANGE)
            tang = Line(q, c2p(nv[k + 1], 0), color=ORANGE, stroke_width=3.5)
            new = Dot(c2p(nv[k + 1], 0), radius=0.06, color=INK)
            # fixed table slots, so earlier rows never move
            row = M(f"k = {k}:  {abs(d['newton_r'][k]):.1e}", 18, INK)
            row.move_to([4.0, 1.25 - 0.45 * k, 0], aligned_edge=LEFT)
            rows.add(row)
            # one region at a time: residual on the curve, its value in the table, then the Newton step
            self.play(Create(vert), FadeIn(dot), run_time=0.5)
            self.play(FadeIn(row), run_time=0.4)
            self.play(Create(tang), FadeIn(new), run_time=0.6)
            self.wait(0.3)
        last = M(f"k = {len(nv) - 1}:  {abs(d['newton_r'][len(nv) - 1]):.1e}", 18, GREEN)
        last.move_to([4.0, 1.25 - 0.45 * (len(nv) - 1), 0], aligned_edge=LEFT)
        rows.add(last)
        quad = M("correct digits roughly\ndouble each step:\nquadratic convergence", 17, GREEN)
        quad.move_to([5.25, -2.55, 0])
        sol = M(f"v* = {nv[-1]:.3f} h", 18, INK).next_to(c2p(nv[-1], 0), UP + RIGHT, buff=0.15)
        self.play(FadeIn(sol), run_time=0.6)
        self.play(FadeIn(last), FadeIn(quad), run_time=0.8)
        self.wait(2.5)


class NLSolveLoop(Scene):
    """The nested loops of a nonlinear solve in TopOpt.jl."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "What a nonlinear solve does",
            "Load steps outside, Newton iterations inside, an element loop inside each iteration",
        )
        outer = RoundedRectangle(width=13.4, height=5.85, corner_radius=0.2, stroke_color=PURPLE, stroke_width=2.5,
                                 fill_color=PANEL, fill_opacity=1).move_to([0, -0.6, 0])
        to = M("<b>load steps</b>  λ = Δλ, 2Δλ, …, 1   (the previous solution is the next initial guess)", 18, PURPLE)
        to.move_to([0, 1.95, 0])
        inner = RoundedRectangle(width=9.4, height=4.55, corner_radius=0.18, stroke_color=BLUE, stroke_width=2.5,
                                 fill_color=BG, fill_opacity=1).move_to([-1.75, -0.95, 0])
        ti = M("<b>Newton iterations</b> at fixed λ", 18, BLUE).move_to([-1.75, 1.05, 0])
        b1 = step_box("element loop", "F → P, ∂P/∂F at each\nquadrature point\n→ r<sub>e</sub>, K<sub>e</sub>", color=TEAL,
                      width=2.7, height=1.85).move_to([-4.85, -0.65, 0])
        b2 = step_box("assemble", "R = Σ r<sub>e</sub> − λ f<sub>ext</sub>\nK<sub>T</sub> = Σ K<sub>e</sub>", color=BLUE,
                      width=2.6, height=1.85).move_to([-1.75, -0.65, 0])
        b3 = step_box("solve", "K<sub>T</sub> Δu = −R\nu ← u + α Δu\n(line search on |R|)", color=BLUE,
                      width=2.7, height=1.85).move_to([1.35, -0.65, 0])
        dec = step_box("|R| small?", None, color=GREEN, width=2.2, height=0.85).move_to([1.35, -2.55, 0])
        a1 = flow_arrow(b1[0].get_right(), b2[0].get_left())
        a2 = flow_arrow(b2[0].get_right(), b3[0].get_left())
        a3 = flow_arrow(b3[0].get_bottom(), dec[0].get_top())
        back = elbow_arrow([dec[0].get_left(), [-4.85, -2.55, 0], b1[0].get_bottom()], label="no: iterate",
                           label_at=0)
        ok = step_box("accept step", "store u, λ;\nnext λ", color=GREEN, width=2.4, height=1.3).move_to([4.9, -0.65, 0])
        fail = step_box("step failed", "roll back,\nhalve Δλ", color=ROSE, width=2.4, height=1.3).move_to([4.9, -2.55, 0])
        a4 = VGroup(
            elbow_arrow([dec[0].get_right() + np.array([0, 0.15, 0]), [3.4, -2.4, 0], [3.4, -0.65, 0],
                         ok[0].get_left()], color=GREEN),
            M("yes", 17, GREEN).move_to([3.68, -1.45, 0]),
        )
        a5 = flow_arrow(dec[0].get_right() + np.array([0, -0.15, 0]), fail[0].get_left(), color=ROSE,
                        label="diverged", label_side=DOWN, label_color=ROSE)
        note = M("TopOpt.jl: <tt>NonlinearFEASolver(problem; model, load_steps, newton_tol)</tt>; "
                 "accepted steps are in <tt>solver.history</tt>", 16, MUTED).move_to([0, -3.75, 0])
        if note.width > 13.2:
            note.scale_to_fit_width(13.2)
        self.add(head, outer, to, inner, ti, b1, b2, b3, dec, a1, a2, a3, back, ok, fail, a4, a5, note)


class NLWeakForm(Scene):
    """The virtual-work equation on the reference body: nonlinear in u, linear in v."""

    def construct(self):
        self.camera.background_color = BG
        head = header("The weak form of a nonlinear problem",
                      TL(r"The same test-function argument, made on the reference body $\Omega_0$", 20, MUTED))
        # reference body with a test field
        x0, y0, Lb, Hb = -6.4, -0.2, 3.4, 0.9
        ref = Rectangle(width=Lb, height=Hb, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE,
                        stroke_width=2.5).move_to([x0 + Lb / 2, y0, 0])
        wall = VGroup(Line([x0, y0 - 0.75, 0], [x0, y0 + 0.75, 0], color=INK, stroke_width=3))
        for k in range(10):
            yy = y0 - 0.75 + k * 0.165
            wall.add(Line([x0, yy, 0], [x0 - 0.16, yy - 0.13, 0], color=INK, stroke_width=1.6))
        vs = VGroup()
        for i in range(1, 6):
            for j in (-1, 0, 1):
                X = np.array([x0 + i * Lb / 5, y0 + j * Hb / 2.6, 0])
                s = (i / 5) ** 1.5
                vs.add(Arrow(X, X + np.array([0.12 * s * j, 0.62 * s, 0]), buff=0, color=PURPLE, stroke_width=3,
                             max_tip_length_to_length_ratio=0.3))
        zero = VGroup(*[Dot([x0, y0 + j * Hb / 2.6, 0], radius=0.05, color=ROSE) for j in (-1, 0, 1)])
        tref = TL(r"reference body $\Omega_0$", 18, BLUE).move_to([x0 + Lb / 2, y0 - 1.05, 0])
        tv = TL(r"test field $v$: $v=0$ on $\Gamma_D$", 17, PURPLE).move_to([x0 + Lb / 2, y0 + 1.35, 0])
        # deformed body
        t = np.linspace(0, 1, 40)
        cx, cy = -1.6, 0.35
        R = 3.2
        th = t * 0.85
        top = [[cx + (R + Hb / 2) * np.sin(a) - 0.0, cy - (R + Hb / 2) * (1 - np.cos(a)) + Hb / 2 - Hb / 2, 0] for a in th]
        mid_curve = lambda a, off: np.array([cx + (R - off) * np.sin(a), cy - R + (R - off) * np.cos(a), 0])
        upper = [mid_curve(a, -Hb / 2) for a in th]
        lower = [mid_curve(a, Hb / 2) for a in th[::-1]]
        defo = Polygon(*upper, *lower, fill_color="#FFEDD5", fill_opacity=1, stroke_color=ORANGE, stroke_width=2.5)
        wall2 = wall.copy().move_to([cx - 0.08, cy, 0])
        tdef = TL(r"deformed body $\Omega$, $x=X+u(X)$", 17, ORANGE).move_to([cx + 1.2, cy - 2.6 + 0.6, 0])
        mapar = arrow([x0 + Lb + 0.3, y0 - 0.1, 0], [cx - 0.4, y0 - 0.1, 0], color=AXIS, stroke_width=3)
        mlab = VGroup(TL(r"$F=I+\nabla_Xu$", 16, MUTED),
                      TL(r"red dots: $\Gamma_D$", 16, ROSE)).arrange(DOWN, buff=0.08).move_to([(x0 + Lb + 0.3 + cx - 0.4) / 2, y0 - 0.82, 0])
        eq = TX(r"G(u;v)=\int_{\Omega_0}P\bigl(F(u)\bigr):\nabla_X v\,d\Omega_0-\ell_0(v)=0", 22).move_to([-2.6, -2.95, 0])
        # right: two facts
        def card(center, title, lines, color):
            r = RoundedRectangle(width=4.6, height=1.9, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                 stroke_color=color, stroke_width=2.6).move_to(center)
            body = VGroup(TL(rf"\textbf{{{title}}}", 18, color),
                          *[TL(s, 16) for s in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            if body.width > 4.3:
                body.scale_to_fit_width(4.3)
            return VGroup(r, body.move_to(r))
        c1 = card([4.5, 1.15, 0], "nonlinear in $u$, linear in $v$",
                  [r"$P(F(u))$ carries the nonlinearity", r"testing with each $N_i$ is enough:",
                   r"$R_i(u)=G(u_h;N_i)=0$"], BLUE)
        c2 = card([4.5, -1.1, 0], "linearize in $u$, keep $v$",
                  [r"$DG(u;v)[\Delta u]=\int\nabla_Xv:\mathbb{A}:\nabla_X\Delta u$",
                   r"$\mathbb{A}=\partial P/\partial F$; with $v=N_i$, $\Delta u=N_j$:",
                   r"$K_{T,ij}$, the tangent Newton solves with"], TEAL)
        self.add(head, ref, wall, vs, zero, tref, tv, defo, wall2, tdef, mapar, mlab, eq, c1, c2)
