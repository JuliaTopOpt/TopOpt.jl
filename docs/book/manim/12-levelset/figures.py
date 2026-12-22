"""Manim figures for Chapter 8, "Level-Set Method: Foundations and Structural Model"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def closed_curve(points, color, stroke_width=4.0):
    pts = list(points) + [points[0]]
    curve = VMobject().set_points_smoothly(pts)
    curve.set_stroke(color=color, width=stroke_width)
    return curve


# ---------------------------------------------------------------------------
# 1. Two level-set formulations at a glance (animation)
# ---------------------------------------------------------------------------


class LevelSetMethodsOverview(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Two level-set formulations share one structural model")
        self.play(FadeIn(head), run_time=0.6)

        def ellipse_visual(center, width=3.3, height=1.75, stroke=INK):
            return Ellipse(
                width=width,
                height=height,
                fill_color="#DBEAFE",
                fill_opacity=1,
                stroke_color=stroke,
                stroke_width=4.0,
            ).move_to([center[0], center[1], 0])

        # --- Boundary evolution -------------------------------------------------
        heading_blue = T("Boundary evolution (Hamilton–Jacobi)", 30, BLUE, BOLD).move_to([0, 1.95, 0])

        act1 = VGroup()
        act1.add(heading_blue.copy())
        act1.add(ellipse_visual((-3.8, -0.30)))
        act1.add(M("Ω", 28, BLUE, BOLD).move_to([-3.8, -0.30, 0]))
        act1.add(M("Signed-distance field φ", 26, INK, BOLD).move_to([2.1, 0.55, 0]))
        act1.add(M("sharp zero contour Γ", 23, MUTED).move_to([2.1, -0.15, 0]))
        act1.add(M("cut-cell area fractions α<sub>e</sub>", 22, MUTED).move_to([2.1, -0.80, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(1.9)

        act2 = VGroup()
        act2.add(heading_blue.copy())
        act2.add(ellipse_visual((-3.8, -0.30)))
        center = np.array([-3.8, -0.30, 0.0])
        a_ell, b_ell = 1.65, 0.875
        for th in np.linspace(0, 2 * np.pi, 9, endpoint=False):
            p = center + np.array([a_ell * np.cos(th), b_ell * np.sin(th), 0])
            n = np.array([np.cos(th) / a_ell, np.sin(th) / b_ell, 0.0])
            n = n / np.linalg.norm(n)
            act2.add(arrow(p, p + n * 0.40, color=ORANGE, stroke_width=3.2, tip_length=0.12))
        act2.add(M("V<sub>n</sub> ν", 22, ORANGE, BOLD).move_to([-1.25, -0.15, 0]))
        act2.add(M("Shape sensitivity", 26, INK, BOLD).move_to([2.1, 0.45, 0]))
        act2.add(M("→  normal velocity V<sub>n</sub>", 26, INK, BOLD).move_to([2.1, -0.30, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.45)
        self.wait(1.9)

        act3 = VGroup()
        act3.add(heading_blue.copy())
        act3.add(M("∂φ/∂t  −  V<sub>n</sub> |∇φ|  =  0", 40, INK, BOLD).move_to([0, 0.45, 0]))
        act3.add(T("Transport φ, then reinitialize", 27, MUTED).move_to([0, -0.55, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.45)
        self.wait(2.1)

        # --- Nodal map ----------------------------------------------------------
        heading_amber = M("Nodal map (SignedDistanceDensityMap)", 30, AMBER, BOLD).move_to([0, 1.95, 0])

        rows, cols = 3, 5
        spacing = 0.62
        cell_size = 0.54
        grid_c = np.array([-3.9, -0.25, 0.0])

        def node_phi(x, y):
            return 1.0 - ((x - grid_c[0]) / 1.05) ** 2 - ((y - grid_c[1]) / 0.62) ** 2

        act4 = VGroup()
        act4.add(heading_amber.copy())
        lattice = VGroup()
        for i in range(cols + 1):
            x = grid_c[0] + (i - cols / 2) * spacing
            lattice.add(
                Line(
                    [x, grid_c[1] - rows * spacing / 2, 0],
                    [x, grid_c[1] + rows * spacing / 2, 0],
                    color=GRID,
                    stroke_width=1.1,
                )
            )
        for j in range(rows + 1):
            y = grid_c[1] + (j - rows / 2) * spacing
            lattice.add(
                Line(
                    [grid_c[0] - cols * spacing / 2, y, 0],
                    [grid_c[0] + cols * spacing / 2, y, 0],
                    color=GRID,
                    stroke_width=1.1,
                )
            )
        act4.add(lattice)
        for j in range(rows + 1):
            for i in range(cols + 1):
                x = grid_c[0] + (i - cols / 2) * spacing
                y = grid_c[1] + (j - rows / 2) * spacing
                if node_phi(x, y) > 0:
                    dot = Dot([x, y, 0], radius=0.075, color=BLUE).set_stroke(BG, width=1.2)
                else:
                    dot = Dot([x, y, 0], radius=0.075, color=BG).set_stroke(ORANGE, width=2.2)
                act4.add(dot)
        act4.add(M("Nodal values φ<sub>a</sub>", 26, INK, BOLD).move_to([2.1, 0.45, 0]))
        act4.add(T("are the design variables", 24, MUTED).move_to([2.1, -0.25, 0]))
        self.play(FadeOut(act3), run_time=0.35)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.45)
        self.wait(1.9)

        smooth = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                cx = grid_c[0] + (c - (cols - 1) / 2) * spacing
                cy = grid_c[1] + ((rows - 1) / 2 - r) * spacing
                phi = node_phi(cx, cy)
                smooth[r, c] = 0.5 * (1 + np.tanh(phi / 0.28))
        act5 = VGroup()
        act5.add(heading_amber.copy())
        act5.add(cell_squares(smooth, [grid_c[0], grid_c[1]], cell_size, spacing, stroke_width=1.0))
        zero = Ellipse(width=2 * 1.05, height=2 * 0.62, fill_opacity=0, stroke_color=INK, stroke_width=2.4).move_to(
            [grid_c[0], grid_c[1], 0]
        )
        act5.add(DashedVMobject(zero, num_dashes=26, dashed_ratio=0.55, color=INK))
        act5.add(M("Smooth Heaviside map", 26, INK, BOLD).move_to([2.1, 0.55, 0]))
        act5.add(M("α<sub>e</sub> = Σ<sub>q</sub> w<sub>q</sub> H<sub>b</sub>(φ<sub>h</sub>(x<sub>q</sub>))", 25, AMBER, BOLD).move_to([2.1, -0.15, 0]))
        act5.add(T("bandwidth b sets the diffuse interface", 21, MUTED).move_to([2.1, -0.80, 0]))
        self.play(FadeOut(act4), run_time=0.35)
        self.play(FadeIn(act5, shift=UP * 0.05), run_time=0.45)
        self.wait(1.9)

        act6 = VGroup()
        act6.add(heading_amber.copy())
        act6.add(M("MMA updates nodal values φ", 34, INK, BOLD).move_to([0, 0.45, 0]))
        act6.add(M("gradient via the chain rule   A<sup>T</sup> g<sub>α</sub>", 28, MUTED).move_to([0, -0.40, 0]))
        self.play(FadeOut(act5), run_time=0.35)
        self.play(FadeIn(act6, shift=UP * 0.05), run_time=0.45)
        self.wait(2.1)

        # --- Final comparison ---------------------------------------------------
        act7 = VGroup()
        left_bg = rounded_panel([-3.45, 0.15, 0], 6.1, 3.7, fill="#EFF6FF", stroke="#BFDBFE", radius=0.18)
        right_bg = rounded_panel([3.45, 0.15, 0], 6.1, 3.7, fill=AMBER_BG, stroke=AMBER_STROKE, radius=0.18)
        left = VGroup(
            T("Boundary evolution", 27, BLUE, BOLD),
            M("sharp zero contour Γ", 22, INK),
            M("shape sensitivity → V<sub>n</sub>", 22, INK),
            T("Hamilton–Jacobi transport", 22, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        left.move_to([-3.45, 0.15, 0])
        right = VGroup(
            T("Nodal map", 27, AMBER, BOLD),
            M("nodal variables φ<sub>a</sub>", 22, INK),
            T("smooth Heaviside map", 22, INK),
            T("MMA with chain rule", 22, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        right.move_to([3.45, 0.15, 0])
        summary = T("Same FEA, objectives, and adjoint machinery", 23, MUTED).move_to([0, -2.45, 0])
        act7.add(left_bg, right_bg, left, right, summary)
        self.play(FadeOut(act6), run_time=0.35)
        self.play(FadeIn(act7, shift=UP * 0.05), run_time=0.45)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 2. Signed-distance level set
# ---------------------------------------------------------------------------


class SignedDistanceField(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Signed-distance level set represents geometry implicitly")

        cx, cy = -2.0, -0.15
        half_w, half_h, corner_r = 2.15, 1.23, 0.36
        hole_x, hole_y, hole_r = cx + 0.72, cy, 0.52

        def box_inside(px, py):
            qx = abs(px - cx) - (half_w - corner_r)
            qy = abs(py - cy) - (half_h - corner_r)
            outside = np.hypot(max(qx, 0.0), max(qy, 0.0))
            inside_part = min(max(qx, qy), 0.0)
            d = outside + inside_part - corner_r
            return -d

        def phi(px, py):
            hole_dist = np.hypot(px - hole_x, py - hole_y)
            return min(box_inside(px, py), hole_dist - hole_r)

        def sdf_color(val):
            t = min(1.0, abs(val) / 0.75)
            if val >= 0:
                return interpolate_color(ManimColor("#F8FAFC"), ManimColor("#3B82F6"), t)
            return interpolate_color(ManimColor("#F8FAFC"), ManimColor("#F59E0B"), t)

        cols, rows = 28, 14
        cell = 0.23
        spacing = 0.25
        gcx, gcy = cx, cy
        field = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                px = gcx + (c - (cols - 1) / 2) * spacing
                py = gcy + ((rows - 1) / 2 - r) * spacing
                field[r, c] = phi(px, py)
        grid = cell_squares(field, [gcx, gcy], cell, spacing, color_func=sdf_color, stroke_width=0.0)

        outer = RoundedRectangle(
            width=2 * half_w,
            height=2 * half_h,
            corner_radius=corner_r,
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=4.0,
        ).move_to([cx, cy, 0])
        hole = Circle(radius=hole_r, fill_opacity=0, stroke_color=INK, stroke_width=4.0).move_to([hole_x, hole_y, 0])

        card = rounded_panel([4.3, -0.15, 0], 4.7, 3.7)
        ctitle = T("Implicit geometry", 23, INK, BOLD).move_to([4.3, 1.20, 0])

        def swatch(color, line=False):
            if line:
                return Line([-0.20, 0, 0], [0.20, 0, 0], color=color, stroke_width=4)
            return Square(side_length=0.30, fill_color=color, fill_opacity=1, stroke_width=0).move_to(ORIGIN)

        rows_card = VGroup()
        r1 = VGroup(swatch("#3B82F6"), M("φ &gt; 0 : solid", 20, INK)).arrange(RIGHT, buff=0.15)
        r2 = VGroup(swatch("#F59E0B"), M("φ &lt; 0 : void", 20, INK)).arrange(RIGHT, buff=0.15)
        r3 = VGroup(swatch(INK, line=True), M("φ = 0 : boundary Γ", 20, INK)).arrange(RIGHT, buff=0.15)
        rows_card.add(r1, r2, r3)
        rows_card.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        rows_card.move_to([2.55, 0.35, 0], aligned_edge=LEFT)

        divider = Line([2.15, -0.42, 0], [6.45, -0.42, 0], color=GRID, stroke_width=1.5)
        prop = M("|∇φ| = 1", 30, INK, BOLD).move_to([4.3, -1.20, 0])

        self.add(head, grid, outer, hole, card, ctitle, rows_card, divider, prop)


# ---------------------------------------------------------------------------
# 3. Normal versus tangential boundary motion
# ---------------------------------------------------------------------------


class NormalVelocityTransport(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Normal motion moves Γ; tangential motion does not")

        panels = VGroup(
            rounded_panel([-3.45, -0.45, 0], 6.2, 4.7, radius=0.18),
            rounded_panel([3.45, -0.45, 0], 6.2, 4.7, radius=0.18),
        )

        def radius(theta):
            return 1.0 + 0.10 * np.cos(2 * theta) + 0.05 * np.sin(3 * theta)

        def curve_points(cx, cy, scale=1.0, thetas=None):
            if thetas is None:
                thetas = np.linspace(0, 2 * np.pi, 90, endpoint=False)
            return [
                np.array([cx + scale * radius(t) * np.cos(t), cy + scale * radius(t) * np.sin(t), 0])
                for t in thetas
            ]

        def normal_at(theta):
            eps = 1e-4
            p0 = np.array([radius(theta) * np.cos(theta), radius(theta) * np.sin(theta)])
            p1 = np.array(
                [radius(theta + eps) * np.cos(theta + eps), radius(theta + eps) * np.sin(theta + eps)]
            )
            tangent = p1 - p0
            tangent = tangent / np.linalg.norm(tangent)
            return np.array([tangent[1], -tangent[0]]), tangent

        # Left: normal motion expands the shape.
        xl, yl = -3.45, -0.55
        t_norm = T("Normal motion", 25, INK, BOLD).move_to([xl, 1.42, 0])
        init_pts = curve_points(xl, yl, 0.92)
        moved_pts = [
            np.array([p[0] + 0.16 * normal_at(th)[0][0], p[1] + 0.16 * normal_at(th)[0][1], 0])
            for p, th in zip(init_pts, np.linspace(0, 2 * np.pi, 90, endpoint=False))
        ]
        moved_curve = closed_curve(moved_pts, BLUE, 4.2)
        initial_curve = DashedVMobject(
            closed_curve(init_pts, MUTED, 2.6), num_dashes=46, dashed_ratio=0.55, color=MUTED
        )
        normals = VGroup()
        for th in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            p = np.array([xl + 0.92 * radius(th) * np.cos(th), yl + 0.92 * radius(th) * np.sin(th), 0])
            n, _ = normal_at(th)
            end = p + np.array([n[0], n[1], 0]) * 0.34
            normals.add(arrow(p, end, color=ORANGE, stroke_width=3.0, tip_length=0.11))
        omega_l = M("Ω", 27, BLUE, BOLD).move_to([xl, yl, 0])
        normal_label = M("V<sub>n</sub> ν", 22, ORANGE, BOLD).move_to([-1.20, -0.25, 0])
        left_cap = T("region Ω changes", 20, BLUE, BOLD).move_to([xl, -2.35, 0])

        # Right: tangential motion leaves the shape unchanged.
        xr, yr = 3.45, -0.55
        t_tan = T("Tangential motion", 25, INK, BOLD).move_to([xr, 1.42, 0])
        base_pts = curve_points(xr, yr, 0.98)
        base_curve = closed_curve(base_pts, INK, 4.2)
        tangents = VGroup()
        for th in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            _, tang = normal_at(th)
            p = np.array([xr + 0.98 * radius(th) * np.cos(th), yr + 0.98 * radius(th) * np.sin(th), 0])
            end = p + np.array([tang[0], tang[1], 0]) * 0.32
            tangents.add(arrow(p, end, color=TEAL, stroke_width=3.0, tip_length=0.11))
        omega_r = M("Ω", 27, INK, BOLD).move_to([xr, yr, 0])
        tan_label = M("V<sub>t</sub> τ", 22, TEAL, BOLD).move_to([1.25, -0.25, 0])
        right_cap = T("same boundary, same Ω", 20, TEAL, BOLD).move_to([xr, -2.35, 0])

        self.add(
            head,
            panels,
            t_norm,
            initial_curve,
            moved_curve,
            normals,
            omega_l,
            normal_label,
            left_cap,
            t_tan,
            base_curve,
            tangents,
            omega_r,
            tan_label,
            right_cap,
        )


# ---------------------------------------------------------------------------
# 4. Cut-cell area fraction and smooth Heaviside
# ---------------------------------------------------------------------------


class CutCellHeaviside(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Cut cells and the smooth Heaviside map")

        panels = VGroup(
            rounded_panel([-3.45, -0.25, 0], 6.2, 4.75, radius=0.18),
            rounded_panel([3.45, -0.25, 0], 6.2, 4.75, radius=0.18),
        )
        ltitle = T("Sharp cut cell", 24, INK, BOLD).move_to([-3.45, 1.65, 0])

        ccx, ccy, side = -3.55, -0.35, 2.3
        half = side / 2
        TL = np.array([ccx - half, ccy + half, 0])
        TR = np.array([ccx + half, ccy + half, 0])
        BR = np.array([ccx + half, ccy - half, 0])
        BL = np.array([ccx - half, ccy - half, 0])
        vals = {"TL": 0.8, "TR": 0.3, "BR": -0.6, "BL": -0.9}

        t_right = vals["TR"] / (vals["TR"] - vals["BR"])
        t_left = vals["TL"] / (vals["TL"] - vals["BL"])
        R = TR + (BR - TR) * t_right
        L = TL + (BL - TL) * t_left
        R[2] = 0
        L[2] = 0

        cell_bg = Polygon(TL, TR, BR, BL, fill_color="#FEF3C7", fill_opacity=1, stroke_color=INK, stroke_width=2.6)
        solid_poly = Polygon(TL, TR, R, L, fill_color="#BFDBFE", fill_opacity=1, stroke_width=0)
        zero_line = Line(L, R, color=ROSE, stroke_width=4.2)
        corners = VGroup(
            Dot(TL, radius=0.065, color=BLUE),
            Dot(TR, radius=0.065, color=BLUE),
            Dot(BR, radius=0.065, color=AMBER),
            Dot(BL, radius=0.065, color=AMBER),
        )
        corner_labels = VGroup(
            M("+0.8", 21, BLUE, BOLD).move_to([TL[0] - 0.22, TL[1] + 0.30, 0]),
            M("+0.3", 21, BLUE, BOLD).move_to([TR[0] + 0.22, TR[1] + 0.30, 0]),
            M("−0.6", 21, AMBER, BOLD).move_to([BR[0] + 0.24, BR[1] - 0.30, 0]),
            M("−0.9", 21, AMBER, BOLD).move_to([BL[0] - 0.24, BL[1] - 0.30, 0]),
        )
        gamma = M("Γ : φ<sub>h</sub> = 0", 20, ROSE, BOLD).next_to(R, RIGHT, buff=0.16)

        poly_pts = [TL, TR, R, L]
        shoelace = 0.5 * abs(
            sum(
                poly_pts[i][0] * poly_pts[(i + 1) % 4][1] - poly_pts[(i + 1) % 4][0] * poly_pts[i][1]
                for i in range(4)
            )
        )
        alpha = shoelace / (side**2)
        alpha_label = M(f"solid area fraction  α<sub>e</sub> ≈ {alpha:.2f}", 21, BLUE, BOLD).move_to(
            [-3.45, -2.30, 0]
        )

        # Right: sharp step and smooth Heaviside curves.
        rtitle = T("Smooth Heaviside map", 24, INK, BOLD).move_to([3.45, 1.48, 0])
        c2p, axes = make_plot_axes(
            origin=(1.30, -1.75),
            width=4.45,
            height=2.65,
            xlim=(-1, 1),
            ylim=(0, 1),
            xticks=[-1, 0, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["−1", "0", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="signed-distance value  t",
            y_label="indicator",
            label_font=18,
            tick_font=15,
            x_label_buff=0.48,
            y_label_buff=0.80,
        )
        step_l = Line(c2p(-1, 0), c2p(0, 0), color=INK, stroke_width=3.4)
        step_v = DashedLine(c2p(0, 0), c2p(0, 1), color=INK, stroke_width=2.4, dash_length=0.06)
        step_r = Line(c2p(0, 1), c2p(1, 1), color=INK, stroke_width=3.4)
        hb = lambda t, b: 0.5 * (1 + np.tanh(t / b))
        hb_big = plot_curve(c2p, lambda t: hb(t, 0.38), (-1, 1), TEAL, stroke_width=4.0)
        hb_small = plot_curve(c2p, lambda t: hb(t, 0.13), (-1, 1), ROSE, stroke_width=4.0)
        legend = legend_block(
            [
                legend_row(T("sharp step", 16, INK), INK, sample_width=0.34),
                legend_row(M("H<sub>b</sub>, b = 0.38", 16, INK), TEAL, sample_width=0.34),
                legend_row(M("H<sub>b</sub>, b = 0.13", 16, INK), ROSE, sample_width=0.34),
            ],
            center=c2p(-0.52, 0.74),
            buff=0.08,
        )

        self.add(
            head,
            panels,
            ltitle,
            cell_bg,
            solid_poly,
            zero_line,
            corners,
            corner_labels,
            gamma,
            alpha_label,
            rtitle,
            axes,
            step_l,
            step_v,
            step_r,
            hb_big,
            hb_small,
            legend,
        )


# ---------------------------------------------------------------------------
# 5. Shape derivative on a moving boundary
# ---------------------------------------------------------------------------


class ShapeDerivative(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Shape derivative turns sensitivity into boundary velocity")

        lpanel = rounded_panel([-3.45, -0.25, 0], 6.2, 4.7, radius=0.18)
        cx, cy = -3.45, -0.35
        a, b = 1.70, 0.95

        def ell(theta, da=0.0, db=0.0):
            return np.array([cx + (a + da) * np.cos(theta), cy + (b + db) * np.sin(theta), 0])

        def normal(theta, da=0.0, db=0.0):
            n = np.array([np.cos(theta) / (a + da), np.sin(theta) / (b + db)])
            n = n / np.linalg.norm(n)
            return n

        thetas = np.linspace(0, 2 * np.pi, 90, endpoint=False)
        base = [ell(t) for t in thetas]
        shape = Polygon(*base, fill_color="#DBEAFE", fill_opacity=1, stroke_color=INK, stroke_width=4.0)
        perturbed = []
        for t in thetas:
            n = normal(t)
            delta = 0.15 * np.cos(t)
            perturbed.append(ell(t) + np.array([n[0] * delta, n[1] * delta, 0]))
        pert_curve = closed_curve(perturbed, ORANGE, 3.0)
        pert_dashed = DashedVMobject(pert_curve, num_dashes=46, dashed_ratio=0.55, color=ORANGE)

        vel_arrows = VGroup()
        for th in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            vn = np.cos(th)
            if abs(vn) < 0.12:
                continue
            p = ell(th)
            n = normal(th)
            length = 0.35 * abs(vn)
            vec = np.array([n[0], n[1], 0]) * (length * np.sign(vn))
            vel_arrows.add(arrow(p, p + vec, color=ORANGE, stroke_width=3.2, tip_length=0.11))

        omega = M("Ω", 30, BLUE, BOLD).move_to([cx - 0.10, cy, 0])
        gamma_lab = M("Γ", 23, INK, BOLD).move_to([cx - 1.40, cy + 1.00, 0])
        gamma_t = M("Γ<sub>t</sub>", 22, ORANGE, BOLD).move_to([cx + a + 0.55, cy + b * 0.95, 0])
        vel_lab = M("V<sub>n</sub> ν", 22, ORANGE, BOLD).move_to([cx + 1.15, cy - 1.30, 0])

        rpanel = rounded_panel([3.45, -0.25, 0], 6.0, 4.2, radius=0.18)
        rtitle = T("Hadamard shape derivative", 24, INK, BOLD).move_to([3.45, 1.30, 0])
        formula = M("dJ/dt = ∫<sub>Γ</sub> g(x) V<sub>n</sub>(x) ds", 31, INK, BOLD).move_to([3.45, 0.30, 0])
        desc = T("g: local density sensitivity", 22, MUTED).move_to([3.45, -0.55, 0])

        self.add(
            head,
            lpanel,
            rpanel,
            shape,
            pert_dashed,
            vel_arrows,
            omega,
            gamma_lab,
            gamma_t,
            vel_lab,
            rtitle,
            formula,
            desc,
        )
