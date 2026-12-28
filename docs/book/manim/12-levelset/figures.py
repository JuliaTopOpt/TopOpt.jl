"""Manim figures for Chapter 17, "Level-Set Method: Foundations and Structural Model"."""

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
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.0)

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
        self.wait(4.0)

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
        act2.add(M(r"$V_n\,\mathbf{n}$", 22, ORANGE, BOLD).move_to([-1.25, -0.15, 0]))
        act2.add(M("Shape sensitivity", 26, INK, BOLD).move_to([2.1, 0.45, 0]))
        act2.add(M("→  normal velocity V<sub>n</sub>", 26, INK, BOLD).move_to([2.1, -0.30, 0]))
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(4.0)

        act3 = VGroup()
        act3.add(heading_blue.copy())
        act3.add(M("∂φ/∂t  −  V<sub>n</sub> |∇φ|  =  0", 40, INK, BOLD).move_to([0, 0.65, 0]))
        act3.add(M("equivalently  ∂φ/∂t + v |∇φ| = 0  with inward speed v = −V<sub>n</sub>", 24, MUTED).move_to([0, -0.2, 0]))
        act3.add(T("Transport φ, then reinitialize", 27, MUTED).move_to([0, -0.95, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(6.5)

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
        self.play(FadeOut(act3), run_time=0.5)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.8)
        self.wait(4.0)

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
        act5.add(T("interface width b sets the diffuse interface", 21, MUTED).move_to([2.1, -0.80, 0]))
        self.play(FadeOut(act4), run_time=0.5)
        self.play(FadeIn(act5, shift=UP * 0.05), run_time=0.8)
        self.wait(5.5)

        act6 = VGroup()
        act6.add(heading_amber.copy())
        act6.add(M("MMA updates nodal values φ", 34, INK, BOLD).move_to([0, 0.45, 0]))
        act6.add(M("gradient via the chain rule   A<sup>T</sup> g<sub>α</sub>", 28, MUTED).move_to([0, -0.40, 0]))
        self.play(FadeOut(act5), run_time=0.5)
        self.play(FadeIn(act6, shift=UP * 0.05), run_time=0.8)
        self.wait(4.5)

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
        self.play(FadeOut(act6), run_time=0.5)
        self.play(FadeIn(act7, shift=UP * 0.05), run_time=0.8)
        self.wait(8.0)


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
        prop = VGroup(M("|∇φ| = 1", 30, INK, BOLD), M("darker = farther from Γ", 18, MUTED)).arrange(DOWN, buff=0.15).move_to([4.3, -1.25, 0])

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
        normal_label = M(r"$V_n\,\mathbf{n}$", 22, ORANGE, BOLD).move_to([-1.20, -0.25, 0])
        left_cap = T("region Ω changes (dashed: before)", 20, BLUE, BOLD).move_to([xl, -2.35, 0])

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
        head = header("Cut cells and the smooth Heaviside map", "Left: numbers at the corners are the nodal values of φ; Γ is where the bilinear φ_h is zero")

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
        vel_lab = M(r"$V_n\,\mathbf{n}$", 22, ORANGE, BOLD).move_to([cx + 1.15, cy - 1.30, 0])

        rpanel = rounded_panel([3.45, -0.25, 0], 6.2, 4.7, radius=0.18)
        rtitle = T("Hadamard shape derivative", 24, INK, BOLD).move_to([3.45, 1.45, 0])
        formula = M(r"$\dfrac{dJ}{dt} = \int_\Gamma g(x)\,V_n(x)\,ds$", 31, INK, BOLD).move_to([3.45, 0.30, 0])
        desc = VGroup(M(r"$g$: shape gradient on $\Gamma$", 20, MUTED),
                      M(r"for compliance $g = \lambda - \varepsilon : C : \varepsilon$", 20, MUTED),
                      M(r"descent $V_n=-\tau g$ gives", 20, MUTED),
                      M(r"$dJ/dt=-\tau\int_\Gamma g^2\,ds\le0$", 20, MUTED)
                      ).arrange(DOWN, buff=0.14).move_to([3.45, -1.3, 0])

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


# ---------------------------------------------------------------------------
# Why |grad phi| appears in the transport equation, and the volume sliver
# ---------------------------------------------------------------------------


class LevelSetShift(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Moving a boundary by raising the level-set function",
            "Raising φ by δ moves the zero crossing by δ/|φ′|; an outward boundary move adds a thin sliver of area",
        )
        left_panel = rounded_panel([-3.52, -0.5, 0], 6.65, 4.85)
        right_panel = rounded_panel([3.52, -0.5, 0], 6.65, 4.85)

        ltitle = T("1D profile, raised by δ = 0.2", 19, INK, BOLD).move_to([-3.52, 1.55, 0])
        c2p, axes = make_plot_axes(
            origin=(-5.92, -1.95), width=4.6, height=3.0,
            xlim=(0, 2), ylim=(-1, 2.2), xticks=[0, 0.5, 1, 1.5, 2], yticks=[-1, 0, 1],
            x_label=None, y_label="φ(x)", label_font=16, tick_font=13, y_label_buff=0.5,
        )
        axes.add(M("x", 16, INK).next_to(c2p(2, -1), RIGHT, buff=0.15))
        zero = DashedLine(c2p(0, 0), c2p(2, 0), color=AXIS, stroke_width=1.6, dash_length=0.06)
        g = VGroup()
        for s, col, lab in [(2.0, BLUE, "steep, |φ′| = 2"), (0.5, ORANGE, "flat, |φ′| = 0.5")]:
            f0 = lambda x, s=s: -s * (x - 0.8)
            f1 = lambda x, s=s: -s * (x - 0.8) + 0.2
            g.add(plot_curve(c2p, lambda x, f=f0: max(-1, min(1, f(x))), (0, 2), col, stroke_width=3.6))
            g.add(plot_curve(c2p, lambda x, f=f1: max(-1, min(1, f(x))), (0, 2), col, stroke_width=3.6, dashed=True))
            x0, x1 = 0.8, 0.8 + 0.2 / s
            g.add(Dot(c2p(x0, 0), color=col, radius=0.06), Dot(c2p(x1, 0), color=col, radius=0.06))
            yy = -0.12 if s > 1 else -0.26
            g.add(Arrow(c2p(x0, yy), c2p(x1, yy), buff=0, color=col, stroke_width=3, tip_length=0.12, max_tip_length_to_length_ratio=0.6))
        labs = VGroup(
            T("steep (|φ′| = 2): crossing moves 0.1", 13.5, BLUE, BOLD),
            T("flat (|φ′| = 0.5): crossing moves 0.4", 13.5, ORANGE, BOLD),
            T("a signed distance (|φ′| = 1, not drawn) moves exactly δ", 13.5, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c2p(1.12, 1.82))
        note_l = T("solid where φ > 0, void where φ < 0;   dashed: φ + δ", 16, MUTED).move_to([-3.52, -2.72, 0])

        rtitle = T("Volume change of an outward move", 19, INK, BOLD).move_to([3.52, 1.55, 0])
        cx, cy = 3.2, -0.6
        def blob(scale):
            pts = []
            for t in np.linspace(0, 2 * np.pi, 121):
                r = (1.25 + 0.18 * np.cos(3 * t)) * scale
                pts.append([cx + r * np.cos(t), cy + 0.85 * r * np.sin(t), 0])
            return pts
        inner = Polygon(*blob(1.0), color=INK, stroke_width=3, fill_color="#1E293B", fill_opacity=0.85)
        outer = Polygon(*blob(1.16), color=GREEN, stroke_width=3, fill_color=GREEN_BG, fill_opacity=1)
        arrows = VGroup()
        for t in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            r0 = 1.25 + 0.18 * np.cos(3 * t)
            p0 = np.array([cx + r0 * np.cos(t), cy + 0.85 * r0 * np.sin(t), 0])
            p1 = np.array([cx + 1.16 * r0 * np.cos(t), cy + 0.85 * 1.16 * r0 * np.sin(t), 0])
            arrows.add(Arrow(p0, p1 + 0.12 * (p1 - p0) / np.linalg.norm(p1 - p0), buff=0, color=GREEN, stroke_width=3, max_tip_length_to_length_ratio=0.5))
        olab = T("Ω (φ > 0)", 15, BG, BOLD).move_to([cx, cy, 0])
        slab = VGroup(M("new material,", 14, GREEN, BOLD), M("thickness V<sub>n</sub> Δt", 14, GREEN, BOLD)).arrange(DOWN, buff=0.06).move_to([5.65, 0.95, 0])
        formula = M("ΔVol ≈ Δt ∫<sub>Γ</sub> V<sub>n</sub> ds", 17, INK, BOLD).move_to([3.52, -2.3, 0])
        self.add(head, left_panel, right_panel, ltitle, axes, zero, g, labs, note_l,
                 rtitle, outer, inner, arrows, olab, slab, formula)


# ---------------------------------------------------------------------------
# Shared helpers for the computed figures below
# ---------------------------------------------------------------------------

import lsgeom as LG  # noqa: E402

RGB_SOLID = np.array([0xDB, 0xEA, 0xFE], float)
RGB_VOID = np.array([0xFE, 0xF3, 0xC7], float)



def drive(scene, tracker, target, run_time, rate=smooth, fps=30):
    """Animate a ValueTracker frame by frame, refreshing every updater before each frame.

    Group-with-updater mobjects replace their submobjects each frame; Scene.play
    would only redraw the submobjects present when the animation started, so
    those groups are stepped explicitly instead.
    """
    v0 = tracker.get_value()
    n = max(1, int(round(run_time * fps)))
    for k in range(1, n + 1):
        tracker.set_value(v0 + (target - v0) * rate(k / n))
        scene.update_mobjects(0)
        scene.wait(1 / fps)

def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[k:k + 2], 16) for k in (0, 2, 4)], float)


def cmap_image(field, lo, hi, colors, scale=1, nearest=False):
    """RGB ImageMobject of a 2-D field (row 0 = bottom) with a piecewise-linear colormap."""
    f = np.clip((np.asarray(field, float) - lo) / (hi - lo), 0, 1)[::-1]
    cs = np.array([hex_rgb(c) for c in colors])
    t = f * (len(cs) - 1)
    k = np.minimum(t.astype(int), len(cs) - 2)
    w = (t - k)[..., None]
    rgb = cs[k] * (1 - w) + cs[k + 1] * w
    if scale > 1:
        rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    im = ImageMobject(rgb.astype(np.uint8))
    if nearest:
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return im


def seg_group(segs, to_scene, color=ROSE, width=3.5):
    g = VGroup()
    for a, b in segs:
        if np.hypot(b[0] - a[0], b[1] - a[1]) < 1e-9:
            continue
        g.add(Line(to_scene(a), to_scene(b), color=color, stroke_width=width))
    return g


def colorbar(center, width, height, lo_lab, hi_lab, colors, title=None, size=13):
    n = 64
    f = np.linspace(0, 1, n)[None, :].repeat(4, 0)
    im = cmap_image(f[::-1], 0, 1, colors)
    im.stretch_to_fit_width(width).stretch_to_fit_height(height).move_to([center[0], center[1], 0])
    g = Group(im, Rectangle(width=width, height=height, stroke_color=AXIS, stroke_width=1).move_to(im))
    g.add(T(lo_lab, size, MUTED).next_to(im, LEFT, buff=0.08))
    g.add(T(hi_lab, size, MUTED).next_to(im, RIGHT, buff=0.08))
    if title:
        g.add(M(title, size, INK).next_to(im, UP, buff=0.06))
    return g


# ---------------------------------------------------------------------------
# The level-set surface cut by the plane z = 0 (animation, computed)
# ---------------------------------------------------------------------------


class LevelSetSurface(Scene):
    """z = phi(x, y) = f(x, y) - c as a shaded surface over the domain; the plane
    z = 0 cuts it along Gamma. Raising the surface (lowering c) merges the two
    islands and lowering it splits them; the contour is recomputed by marching
    squares and the number of solid components by connected-component labelling."""

    def construct(self):
        from scipy import ndimage

        self.camera.background_color = BG
        head = header(
            "A level set is a surface cut by the plane z = 0",
            "Moving the surface up or down moves Γ; islands merge or split with no remeshing",
        )
        nx, ny = 31, 21
        xs = np.linspace(-3.0, 3.0, nx)
        ys = np.linspace(-2.0, 2.0, ny)
        X, Y = np.meshgrid(xs, ys)
        F = np.exp(-((X - 1.15) ** 2 + (Y + 0.15) ** 2) / 0.9) + np.exp(-((X + 1.15) ** 2 + (Y - 0.15) ** 2) / 0.9)
        zs = 2.4
        az, el = np.radians(-35), np.radians(33)
        ox, oy, sc = -2.6, -0.55, 0.92

        def proj(x, y, z):
            xr = np.cos(az) * x - np.sin(az) * y
            yr = np.sin(az) * x + np.cos(az) * y
            return np.array([ox + sc * xr, oy + sc * (yr * np.sin(el) + z * np.cos(el)), 0.0]), -yr * np.cos(el) + z * np.sin(el)

        c_tr = ValueTracker(0.75)
        light = np.array([-0.4, -0.5, 0.75])
        light /= np.linalg.norm(light)

        def surface():
            c = c_tr.get_value()
            Z = zs * (F - c)
            quads = []
            for j in range(ny - 1):
                for i in range(nx - 1):
                    corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    P3 = np.array([[xs[a], ys[b], Z[b, a]] for a, b in corners])
                    n = np.cross(P3[1] - P3[0], P3[3] - P3[0])
                    n /= np.linalg.norm(n)
                    shade = 0.55 + 0.45 * abs(float(n @ light))
                    for side in (1, -1):
                        poly = []
                        for m in range(4):
                            p, q = P3[m], P3[(m + 1) % 4]
                            if side * p[2] >= 0:
                                poly.append(p)
                            if (p[2] > 0) != (q[2] > 0):
                                t = p[2] / (p[2] - q[2])
                                poly.append(p + t * (q - p))
                        if len(poly) < 3:
                            continue
                        pts, depth = zip(*[proj(*pp) for pp in poly])
                        base = hex_rgb("#3B82F6") if side > 0 else hex_rgb("#F59E0B")
                        rgb = np.clip(base * shade + 255 * (1 - shade) * 0.35, 0, 255)
                        col = ManimColor(rgb / 255)
                        quads.append((np.mean(depth), side > 0, Polygon(*pts, stroke_width=0.5, stroke_color=col,
                                                                         fill_color=col, fill_opacity=1.0)))
            below = sorted([q for q in quads if not q[1]], key=lambda q: q[0])
            above = sorted([q for q in quads if q[1]], key=lambda q: q[0])
            plane = Polygon(*[proj(x, y, 0)[0] for x, y in [(-3, -2), (3, -2), (3, 2), (-3, 2)]],
                            fill_color="#94A3B8", fill_opacity=0.35, stroke_color=AXIS, stroke_width=1.5)
            segs = LG.contour_segments(Z, xs, ys)
            cont = VGroup(*[Line(proj(a[0], a[1], 0)[0], proj(b[0], b[1], 0)[0], color=ROSE, stroke_width=4.5)
                            for a, b in segs])
            return VGroup(*[q[2] for q in below], plane, cont, *[q[2] for q in above])

        surf = always_redraw(surface)

        # top view and readout on the right
        panel = rounded_panel([4.35, -0.75, 0], 4.6, 5.5)
        ptitle = T("Top view: Ω = {φ > 0}", 18, INK, BOLD).move_to([4.35, 1.55, 0])
        tv_c, tv_s = np.array([4.35, -0.25, 0.0]), 0.66

        def to_tv(p):
            return tv_c + np.array([p[0] * tv_s, p[1] * tv_s, 0])

        def topview():
            c = c_tr.get_value()
            Z = zs * (F - c)
            fine = 91
            xf, yf = np.linspace(-3, 3, fine), np.linspace(-2, 2, int(fine * 2 / 3))
            Xf, Yf = np.meshgrid(xf, yf)
            Ff = np.exp(-((Xf - 1.15) ** 2 + (Yf + 0.15) ** 2) / 0.9) + np.exp(-((Xf + 1.15) ** 2 + (Yf - 0.15) ** 2) / 0.9)
            Zf = Ff - c
            ncomp = ndimage.label(Zf > 0)[1]
            frame = Rectangle(width=6 * tv_s, height=4 * tv_s, stroke_color=AXIS, stroke_width=1.5,
                              fill_color="#FEF3C7", fill_opacity=1).move_to(tv_c)
            segs = LG.contour_segments(Zf, xf, yf)
            # fill solid by drawing the contour region with an image
            im = cmap_image((Zf > 0).astype(float), 0, 1, ["#FEF3C7", "#BFDBFE"])
            im.stretch_to_fit_width(6 * tv_s).stretch_to_fit_height(4 * tv_s).move_to(tv_c)
            cont = seg_group(segs, to_tv, ROSE, 3.0)
            lab = T(f"c = {c:.2f}    components: {ncomp}", 17, INK, BOLD).move_to([4.35, -2.05, 0])
            return Group(frame, im, cont, lab)

        tv = Group(*topview().submobjects)

        def tv_update(m):
            m.remove(*m.submobjects)
            m.add(*topview().submobjects)

        tv.add_updater(tv_update)
        eq = M("z = φ(x, y) = f(x, y) − c", 19, INK, BOLD).move_to([-2.55, 2.25, 0])
        leg = VGroup(
            legend_row("φ &gt; 0 (solid, above the plane)", "#3B82F6"),
            legend_row("φ &lt; 0 (void, below the plane)", "#F59E0B"),
            legend_row("Γ = {φ = 0}", ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.35, -2.85, 0])
        leg.scale(0.85)
        note = T("Γ (red) is where the surface crosses the grey plane", 15, MUTED).move_to([-2.6, 1.85, 0])
        self.add(head, panel, ptitle, eq, note)
        self.add(surf, tv, leg)
        self.wait(3.5)
        drive(self, c_tr, 0.42, 3.0)
        self.wait(1.5)
        drive(self, c_tr, 0.95, 3.0)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# Why reinitialization is needed (computed)
# ---------------------------------------------------------------------------


def reinit_experiment(steps=24, dt=0.5):
    nx, ny = 81, 51
    xs, ys = np.arange(nx, dtype=float), np.arange(ny, dtype=float)
    X, Y = np.meshgrid(xs, ys)
    phi0 = 12 - np.hypot(X - 40, Y - 25)
    Vn = 0.15 + 0.85 * (0.5 + 0.5 * np.sin(2 * np.pi * (X - 40) / 50 + 0.6)) * (0.6 + 0.4 * np.cos(2 * np.pi * Y / 50))
    phi = phi0.copy()
    for _ in range(steps):
        v = -Vn
        phi = phi - dt * v * LG.godunov_grad(phi, 1.0, v)
    phir = LG.reinitialize(phi, xs, ys)
    return xs, ys, phi0, phi, phir, Vn


class ReinitDrift(Scene):
    def construct(self):
        self.camera.background_color = BG
        xs, ys, phi0, phi, phir, Vn = reinit_experiment()
        head = header(
            "Transport distorts |∇φ|; reinitialization restores it",
            "Outward motion with a speed that varies in space, 24 upwind steps at CFL 0.5, then exact redistancing",
        )
        cols = ["#C2410C", "#FDBA74", "#F8FAFC", "#93C5FD", "#1D4ED8"]
        W, H = 4.3, 4.3 * 50 / 80
        centers = [-4.75, 0.0, 4.75]
        titles = ["start: signed distance", "after transport", "after reinitialization"]
        fields = [phi0, phi, phir]
        g = Group()
        stats = []
        for cx, ttl, f in zip(centers, titles, fields):
            G = LG.central_grad_norm(f, 1.0)
            band = np.abs(f) < 6
            stats.append((G[band].min(), G[band].max()))
            im = cmap_image(G, 0.5, 1.5, cols)
            im.stretch_to_fit_width(W).stretch_to_fit_height(H).move_to([cx, 0.25, 0])
            ox, oy = cx - W / 2, 0.25 - H / 2
            to_s = lambda p, ox=ox, oy=oy: np.array([ox + p[0] / 80 * W, oy + p[1] / 50 * H, 0])
            lines = VGroup()
            for c in range(-8, 9, 2):
                segs = LG.contour_segments(f - c, xs, ys)
                lines.add(seg_group(segs, to_s, ROSE if c == 0 else INK, 3.2 if c == 0 else 1.0))
            frame = Rectangle(width=W, height=H, stroke_color=AXIS, stroke_width=1.2).move_to(im)
            g.add(im, lines, frame, T(ttl, 18, INK, BOLD).move_to([cx, 0.25 + H / 2 + 0.3, 0]))
        for cx, (lo, hi) in zip(centers, stats):
            g.add(M(f"|∇φ| in the band |φ| &lt; 6:  {lo:.2f} – {hi:.2f}", 15, INK).move_to([cx, 0.25 - H / 2 - 0.3, 0]))
        # zero-contour displacement caused by reinitialization
        s1 = LG.contour_segments(phi, xs, ys)
        mids = np.array([(np.array(a) + np.array(b)) / 2 for a, b in s1])
        d = LG.dist_to_segments(mids[:, 0], mids[:, 1], LG.contour_segments(phir, xs, ys))
        self.shift_max = float(d.max())
        notes = VGroup(
            M("Black lines: level sets φ = −8, −6, …, 8 (spacing 2).  Red: Γ = {φ = 0}.", 15, MUTED),
            M("Transport bunches the level sets where the speed drops along the normal and spreads them where it rises.", 15, MUTED),
            M(f"Redistancing restores |∇φ| ≈ 1 and moves Γ by at most {d.max():.3f} cells.", 15, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([0, -2.45, 0])
        cb = colorbar((0, -3.62), 3.2, 0.18, "0.5", "1.5", cols, title="|∇φ|")
        self.add(head, g, notes, cb)


# ---------------------------------------------------------------------------
# The Dirac delta as a shrinking bump (animation, computed)
# ---------------------------------------------------------------------------


def dHb(t, b):
    return 0.5 / b / np.cosh(np.clip(t / b, -40, 40)) ** 2


class DeltaBump(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "H′_b is a bump of unit area that narrows to δ as b → 0",
            "Integrals against H′_b(φ) collapse onto the zero level set: a volume integral becomes a boundary integral",
        )
        b_tr = ValueTracker(0.6)
        lp = rounded_panel([-3.55, -0.55, 0], 6.75, 5.6)
        rp = rounded_panel([3.55, -0.55, 0], 6.75, 5.6)
        lt = M("1D: H′<sub>b</sub>(t) = sech²(t/b) / (2b)", 19, INK, BOLD).move_to([-3.55, 1.9, 0])
        rt = M("2D: H′<sub>b</sub>(φ) for the disk φ = R − |x|, R = 1", 19, INK, BOLD).move_to([3.55, 1.9, 0])
        c2p, axes = make_plot_axes(origin=(-6.3, -1.75), width=5.4, height=3.1, xlim=(-2, 2), ylim=(0, 10.5),
                                   xticks=[-2, -1, 0, 1, 2], yticks=[0, 5, 10], x_label="t", label_font=16,
                                   tick_font=13, x_label_buff=0.42)
        psi = lambda t: 1 + 0.45 * np.sin(1.7 * t) + 0.25 * t ** 2
        psi_curve = plot_curve(c2p, psi, (-2, 2), TEAL, stroke_width=3, dashed=True, num_dashes=40)
        tq = np.linspace(-6, 6, 48001)

        def left():
            b = b_tr.get_value()
            # peak 1/(2b) = 10 at the final b = 0.05: the axis reaches it, so the bump is never clipped
            f = lambda t: dHb(t, b)
            curve = plot_curve(c2p, f, (-2, 2), ROSE, stroke_width=4)
            ts = np.linspace(-2, 2, 801)
            area_poly = Polygon(*([c2p(-2, 0)] + [c2p(t, f(t)) for t in ts] + [c2p(2, 0)]),
                                stroke_width=0, fill_color=ROSE, fill_opacity=0.18)
            dt = tq[1] - tq[0]
            area = float(dHb(tq, b).sum() * dt)
            integ = float((dHb(tq, b) * psi(tq)).sum() * dt)
            txt = VGroup(
                M(f"b = {b:.3f}", 17, INK, BOLD),
                M(f"area ∫ H′<sub>b</sub> dt = {area:.3f}", 16, ROSE),
                M(f"∫ H′<sub>b</sub>(t) ψ(t) dt = {integ:.4f}   →   ψ(0) = 1", 16, TEAL),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([-3.0, -2.75, 0])
            return VGroup(area_poly, curve, txt)

        lft = always_redraw(left)
        psi_lab = M("ψ(t) (dashed)", 15, TEAL).move_to(c2p(1.35, 3.0))

        n = 401
        xs = np.linspace(-1.6, 1.6, n)
        X, Y = np.meshgrid(xs, xs)
        phi = 1.0 - np.hypot(X, Y)
        dA = (xs[1] - xs[0]) ** 2
        S = 3.2

        def right():
            b = b_tr.get_value()
            D = dHb(phi, b)
            im = cmap_image(D / D.max(), 0, 1, ["#F8FAFC", "#FDA4AF", "#BE123C"])
            im.stretch_to_fit_width(S).stretch_to_fit_height(S).move_to([3.55, -0.1, 0])
            val = float(D.sum() * dA)
            txt = VGroup(
                M(f"∫ H′<sub>b</sub>(φ) dA = {val:.3f}", 17, ROSE, BOLD),
                M(f"perimeter 2πR = {2 * np.pi:.3f}", 16, INK),
            ).arrange(DOWN, buff=0.08).move_to([3.55, -2.5, 0])
            return Group(im, Rectangle(width=S, height=S, stroke_color=AXIS, stroke_width=1.2).move_to(im), txt)

        rgt = right()

        def rupd(m):
            m.remove(*m.submobjects)
            m.add(*right().submobjects)

        rgt.add_updater(rupd)
        cap = T("colour scaled to the maximum of H′_b in each frame", 13, MUTED).move_to([3.55, -3.12, 0])
        self.add(head, lp, rp, lt, rt, axes, psi_curve, psi_lab, lft, rgt, cap)
        self.wait(4.0)
        drive(self, b_tr, 0.05, 6.0)
        self.wait(4.5)


# ---------------------------------------------------------------------------
# Constant-speed front propagation: corners and merging (animation, computed)
# ---------------------------------------------------------------------------


def sdf_box(X, Y, a):
    """Signed distance, positive inside, of the square |x|, |y| <= a."""
    qx, qy = np.abs(X) - a, np.abs(Y) - a
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return -(outside + inside)


class FrontPropagation(Scene):
    def construct(self):
        from scipy import ndimage

        self.camera.background_color = BG
        head = header(
            "Moving a boundary at constant normal speed",
            "Γ(t) = {φ = −V_n t} for a signed distance φ: the exact (viscosity) solution of φ_t = V_n |∇φ|",
        )
        n = 161
        xs = np.linspace(-2.0, 2.0, n)
        X, Y = np.meshgrid(xs, xs)
        sq = sdf_box(X, Y, 0.9)
        # radius 0.5 + V_n t <= 1.1 at the end: the merged front stays inside the [-2, 2] box
        disks = np.maximum(0.5 - np.hypot(X - 0.75, Y), 0.5 - np.hypot(X + 0.75, Y))
        cases = [("square, outward", sq, +1), ("square, inward", sq, -1), ("two disks, outward", disks, +1)]
        centers = [-4.6, 0.0, 4.6]
        S = 3.7
        t_tr = ValueTracker(0.0)
        statics = VGroup()
        panels = VGroup()
        for (ttl, f, sgn), cx in zip(cases, centers):
            panels.add(rounded_panel([cx, -0.45, 0], 4.3, 5.6))
            panels.add(T(ttl, 19, INK, BOLD).move_to([cx, 2.05, 0]))
            to_s = lambda p, cx=cx: np.array([cx + p[0] / 4 * S, -0.15 + p[1] / 4 * S, 0])
            segs0 = LG.contour_segments(f, xs, xs)
            statics.add(seg_group(segs0, to_s, MUTED, 1.6))

        def moving():
            t = t_tr.get_value()
            g = Group()
            for (ttl, f, sgn), cx in zip(cases, centers):
                level = f + sgn * t  # region {f > -sgn t}
                to_s = lambda p, cx=cx: np.array([cx + p[0] / 4 * S, -0.15 + p[1] / 4 * S, 0])
                im = cmap_image((level > 0).astype(float), 0, 1, ["#FFFFFF", "#BFDBFE"])
                im.stretch_to_fit_width(S).stretch_to_fit_height(S).move_to([cx, -0.15, 0])
                g.add(im)
                g.add(seg_group(LG.contour_segments(level, xs, xs), to_s, ROSE, 3.5))
                ncomp = ndimage.label(level > 0)[1]
                g.add(T(f"components: {ncomp}", 15, MUTED).move_to([cx, -2.5, 0]))
            g.add(M(f"V<sub>n</sub> t = {t:.2f}", 19, INK, BOLD).move_to([-2.2, -3.65, 0]))
            g.add(M("grey: starting boundary,  red: front at time t", 15, MUTED).move_to([2.6, -3.65, 0]))
            return g

        mv = moving()

        def upd(m):
            m.remove(*m.submobjects)
            m.add(*moving().submobjects)

        mv.add_updater(upd)
        notes = VGroup(
            T("outward: corners round off", 15, BLUE),
            T("inward: corners stay sharp", 15, BLUE),
            T("the fronts merge; φ needs no surgery", 15, BLUE),
        )
        for nt, cx in zip(notes, centers):
            nt.move_to([cx, -2.88, 0])
        self.add(head, panels, mv, statics, notes)
        self.wait(4.0)
        drive(self, t_tr, 0.6, 5.0, rate=linear)
        self.wait(4.5)


# ---------------------------------------------------------------------------
# Compliance shape gradient on a real boundary (computed)
# ---------------------------------------------------------------------------

HOLES9 = [(8, 4), (16, 4), (24, 4), (12, 8), (20, 8), (28, 8), (8, 12), (16, 12), (24, 12)]


def cantilever_holes_field(nx=40, ny=20, r=2.0, holes=HOLES9):
    xs, ys = np.arange(nx + 1, dtype=float), np.arange(ny + 1, dtype=float)
    X, Y = np.meshgrid(xs, ys)
    dh = np.min([np.hypot(X - cx, Y - cy) - r for cx, cy in holes], axis=0)
    return xs, ys, dh


class StrainEnergyBoundary(Scene):
    def construct(self):
        self.camera.background_color = BG
        xs, ys, dh = cantilever_holes_field()
        alpha = LG.area_fractions_ms(dh)
        # TopOpt.jl solve: PointLoadCantilever (unit load), E = α (linear, x_min = 1e-3); the
        # element energies u_eᵀK_e⁰u_e come from TopOpt.jl's adjoint (topopt_eval.jl "compliance")
        from topopt_simp import compliance, penalty_spec
        ny, nx = alpha.shape
        C, CE = compliance([alpha[::-1].ravel(order="F")], nx, ny, [penalty_spec("power", 1.0)], emin=1e-3)
        comp = float(C[0, 0])
        energy = np.asarray(CE[0, 0], float).reshape((ny, nx), order="F")[::-1]  # row 0 = bottom
        head = header(
            "The compliance shape gradient lives on the boundary",
            "Strain-energy density ε:C₀:ε sampled on Γ (colour) and the resulting normal velocity V<sub>n</sub> = τ(ε:C₀:ε − λ)",
        )
        W = 9.4
        sc = W / 40
        ox, oy = -W / 2 - 0.5, -2.45
        to_s = lambda p: np.array([ox + p[0] * sc, oy + p[1] * sc, 0])
        im = cmap_image(alpha, 0, 1, ["#FFFFFF", "#CBD5E1"], scale=8, nearest=True)
        im.stretch_to_fit_width(W).stretch_to_fit_height(W / 2).move_to(to_s((20, 10)))
        segs = LG.contour_segments(dh, xs, ys)
        mids = np.array([(np.array(a) + np.array(b)) / 2 for a, b in segs])
        lens = np.array([np.linalg.norm(np.array(a) - np.array(b)) for a, b in segs])
        ei = np.clip(mids.astype(int), [0, 0], [39, 19])
        G = energy[ei[:, 1], ei[:, 0]]  # eps:C0:eps of the cell (unit cells)
        lg = np.log10(np.maximum(G, 1e-6))
        lo, hi = np.percentile(lg, 2), np.percentile(lg, 98)
        cols = ["#1E3A8A", "#60A5FA", "#FDE68A", "#F97316", "#B91C1C"]
        cs = np.array([hex_rgb(c) for c in cols])

        def col_of(v):
            t = np.clip((v - lo) / (hi - lo), 0, 1) * (len(cs) - 1)
            k = min(int(t), len(cs) - 2)
            return ManimColor((cs[k] * (1 - (t - k)) + cs[k + 1] * (t - k)) / 255)

        bnd = VGroup(*[Line(to_s(a), to_s(b), color=col_of(v), stroke_width=6) for (a, b), v in zip(segs, lg)])
        lam = float((G * lens).sum() / lens.sum())  # area-preserving multiplier
        Vn = G - lam
        arrows = VGroup()
        vmax = np.abs(Vn).max()
        for k in range(0, len(segs), 2):
            m = mids[k]
            cx, cy = min(HOLES9, key=lambda c: np.hypot(m[0] - c[0], m[1] - c[1]))
            nout = -(m - np.array([cx, cy])) / np.linalg.norm(m - np.array([cx, cy]))  # solid -> hole
            L = 1.5 * np.sign(Vn[k]) * np.sqrt(abs(Vn[k]) / vmax)
            if abs(L) < 0.25:
                continue
            p0, p1 = to_s(m), to_s(m + L * nout)
            arrows.add(Arrow(p0, p1, buff=0, color=INK, stroke_width=2.2, tip_length=0.09,
                             max_tip_length_to_length_ratio=0.5))
        frame = Rectangle(width=W, height=W / 2, stroke_color=AXIS, stroke_width=1.2).move_to(im)
        support = VGroup(*[Line(to_s((0, y)), to_s((-0.8, y - 0.8)), color=MUTED, stroke_width=1.5) for y in range(1, 21, 2)])
        load = Arrow(to_s((40, 10)) + np.array([0.25, 0, 0]), to_s((40, 7.2)) + np.array([0.25, 0, 0]), buff=0, color=ROSE,
                     stroke_width=4, tip_length=0.14)
        cb_r = Group(cmap_image(np.linspace(0, 1, 64)[:, None].repeat(4, 1), 0, 1, cols)
                     .stretch_to_fit_width(0.22).stretch_to_fit_height(2.6).move_to([6.25, -0.15, 0]))
        cb_r.add(Rectangle(width=0.22, height=2.6, stroke_color=AXIS, stroke_width=1).move_to([6.25, -0.15, 0]))
        cb_r.add(T(f"{10 ** hi:.2g}", 12, MUTED).move_to([6.25, 1.32, 0]))
        cb_r.add(T(f"{10 ** lo:.2g}", 12, MUTED).move_to([6.25, -1.62, 0]))
        cb_r.add(M("ε:C₀:ε", 14, INK).move_to([6.25, 1.65, 0]))
        cb_r.add(T("(log scale)", 11, MUTED).move_to([6.25, -1.9, 0]))
        notes = VGroup(
            M("Arrows: V<sub>n</sub> = τ(ε:C₀:ε − λ), with λ the length-weighted mean so that ∫<sub>Γ</sub> V<sub>n</sub> ds = 0 (area kept fixed).", 15, INK),
            M("High strain energy (red) pushes the boundary into the hole (add material); low energy (blue) pulls it back (remove material).", 15, MUTED),
            M(f"40 × 20 plane-stress cantilever, nine holes of radius 2, area fractions by marching squares; compliance {comp:.3f}.", 14, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([0, -3.15, 0])
        self.add(head, im, frame, bnd, arrows, support, load, T("load", 16, ROSE).next_to(load, DOWN, buff=0.08), cb_r, notes)


class LevelSetMethodsOverviewStatic(Scene):
    """Side-by-side static summary: the two formulations as three-step pipelines."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two level-set formulations share one structural model",
            "Same φ, same FEA and adjoint; they differ in what the optimizer moves",
        )

        def column(cx, title, color, fill, stroke, visual, steps):
            bg = rounded_panel([cx, 0.25, 0], 6.55, 4.75, fill=fill, stroke=stroke)
            ttl = T(title, 28, color, BOLD).move_to([cx, 2.25, 0])
            visual.move_to([cx, 1.05, 0])
            rows = VGroup()
            for i, (lead, rest) in enumerate(steps):
                num = T(str(i + 1), 22, BG, BOLD)
                badge = VGroup(Circle(radius=0.2, fill_color=color, fill_opacity=1, stroke_width=0), num)
                num.move_to(badge[0])
                txt = M(f"<b>{lead}</b>  {rest}", 21, INK)
                rows.add(VGroup(badge, txt).arrange(RIGHT, buff=0.22))
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([cx, -1.12, 0])
            return VGroup(bg, ttl, visual, rows)

        # left visual: ellipse with outward normal-velocity arrows
        center = np.array([0.0, 0.0, 0.0])
        a_ell, b_ell = 1.15, 0.6
        ell = Ellipse(width=2 * a_ell, height=2 * b_ell, fill_color="#DBEAFE", fill_opacity=1,
                      stroke_color=INK, stroke_width=4.0)
        arrows = VGroup()
        for th in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            p_ = center + np.array([a_ell * np.cos(th), b_ell * np.sin(th), 0])
            n = np.array([np.cos(th) / a_ell, np.sin(th) / b_ell, 0.0])
            n /= np.linalg.norm(n)
            arrows.add(arrow(p_, p_ + n * 0.42, color=ORANGE, stroke_width=3.4, tip_length=0.13))
        vn = M("V<sub>n</sub>", 24, ORANGE, BOLD).next_to(arrows, RIGHT, buff=0.12)
        inside = M("φ &gt; 0", 22, BLUE, BOLD).move_to(ell)
        th_g = np.deg2rad(162)
        p_g = np.array([a_ell * np.cos(th_g), b_ell * np.sin(th_g), 0])
        gam = M("Γ", 26, INK, BOLD).move_to(p_g + np.array([-0.38, 0.22, 0]))
        left_vis = VGroup(ell, arrows, vn, gam, inside)

        # right visual: nodal values -> smoothed element densities
        rows_, cols_, sp = 3, 5, 0.42
        def node_phi(x, y):
            return 1.0 - (x / 0.95) ** 2 - (y / 0.55) ** 2
        nodes = VGroup()
        for j in range(rows_ + 1):
            for i in range(cols_ + 1):
                x = (i - cols_ / 2) * sp
                y = (j - rows_ / 2) * sp
                if node_phi(x, y) > 0:
                    nodes.add(Dot([x, y, 0], radius=0.07, color=BLUE).set_stroke(BG, width=1.2))
                else:
                    nodes.add(Dot([x, y, 0], radius=0.07, color=BG).set_stroke(ORANGE, width=2.2))
        smooth = np.zeros((rows_, cols_))
        for r in range(rows_):
            for c in range(cols_):
                x = (c - (cols_ - 1) / 2) * sp
                y = ((rows_ - 1) / 2 - r) * sp
                smooth[r, c] = 0.5 * (1 + np.tanh(node_phi(x, y) / 0.28))
        cells = cell_squares(smooth, [0, 0], sp * 0.92, sp, stroke_width=1.0)
        grid_l = VGroup(cells.copy().set_opacity(0.0), nodes).move_to([-1.35, 0, 0])
        grid_r = cells.move_to([1.35, 0, 0])
        mid = arrow([-0.2, 0, 0], [0.2, 0, 0], color=AMBER, stroke_width=4, tip_length=0.14)
        cap_l = M("nodal φ<sub>a</sub> (● &gt; 0, ○ &lt; 0)", 20, MUTED).next_to(grid_l, DOWN, buff=0.12)
        cap_r = M("densities α<sub>e</sub>", 20, MUTED).next_to(grid_r, DOWN, buff=0.12)
        right_vis = VGroup(grid_l, mid, grid_r, cap_l, cap_r)

        left = column(
            -3.45, "Boundary evolution", BLUE, "#EFF6FF", "#BFDBFE", left_vis,
            [("represent", "signed distance φ, sharp Γ"),
             ("sensitivity", "shape derivative → V<sub>n</sub> on Γ"),
             ("update", "∂φ/∂t − V<sub>n</sub>|∇φ| = 0, reinitialize")],
        )
        right = column(
            3.45, "Nodal map", AMBER, AMBER_BG, AMBER_STROKE, right_vis,
            [("represent", "nodal values φ<sub>a</sub> are variables"),
             ("sensitivity", "chain rule from α<sub>e</sub> back to φ<sub>a</sub>"),
             ("update", "any optimizer (MMA, Ipopt, …)")],
        )
        shared = rounded_panel([0, -2.85, 0], 13.45, 0.72)
        shared_t = M("<b>Shared:</b>  cut-cell or smoothed densities → FEA → objectives and adjoint", 22, MUTED).move_to(shared)
        self.add(head, left, right, shared, shared_t)
