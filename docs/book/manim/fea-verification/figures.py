"""Static Manim figures for the FEA physics variants and verification chapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Shared framework across elasticity, heat conduction, and trusses
# ---------------------------------------------------------------------------


class SharedFramework(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three element types share one framework",
            "Elasticity, heat conduction, and trusses share one assembly and linear-solve framework",
        )

        centers = [-4.65, 0.0, 4.65]
        panels = VGroup(*[rounded_panel([xc, -0.32, 0], 4.15, 4.25) for xc in centers])

        # --- Panel 1: linear elasticity ---
        xc = centers[0]
        t1 = T("Linear elasticity", 21, INK, BOLD).move_to([xc, 1.28, 0])
        s1 = T("2 DOFs per node: 8×8 element matrix", 16, MUTED).move_to([xc, 0.88, 0])
        s1.scale_to_fit_width(min(s1.width, 3.8))  # stay inside the 4.15-wide card
        qx, qy = xc, -0.55
        qside = 2.00
        half = qside / 2
        quad_pts = [
            np.array([qx - half, qy - half, 0]),
            np.array([qx + half, qy - half, 0]),
            np.array([qx + half, qy + half, 0]),
            np.array([qx - half, qy + half, 0]),
        ]
        quad = Square(
            side_length=qside,
            fill_color="#EFF6FF",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.4,
        ).move_to([qx, qy, 0])
        cross = VGroup(
            Line([qx - half, qy, 0], [qx + half, qy, 0], color=GRID, stroke_width=1.2),
            Line([qx, qy - half, 0], [qx, qy + half, 0], color=GRID, stroke_width=1.2),
        )
        qnodes = VGroup(*[Dot(p, radius=0.065, color=INK) for p in quad_pts])
        u_arrows = VGroup()
        disp = [
            np.array([-0.22, -0.27, 0]),
            np.array([0.32, -0.12, 0]),
            np.array([0.27, 0.25, 0]),
            np.array([-0.15, 0.22, 0]),
        ]
        for p, d in zip(quad_pts, disp):
            u_arrows.add(arrow(p, p + d, color=ORANGE, stroke_width=3.4, tip_length=0.12))
        u_lab = M("u<sub>a</sub>", 18, ORANGE, BOLD).move_to([qx + 1.22, qy - 0.68, 0])

        # --- Panel 2: heat conduction ---
        xc = centers[1]
        t2 = T("Heat conduction", 21, INK, BOLD).move_to([xc, 1.28, 0])
        s2 = T("1 DOF per node: 4×4 element matrix", 16, MUTED).move_to([xc, 0.88, 0])
        s2.scale_to_fit_width(min(s2.width, 3.8))  # stay inside the 4.15-wide card
        rows, cols = 4, 6
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fea"))
        from fea_data import heat_field
        Tn = heat_field(cols, rows, sink_nodes=2)            # nodal T, shape (cols+1, rows+1); sink: 2 lower-left nodes
        Te = 0.25 * (Tn[:-1, :-1] + Tn[1:, :-1] + Tn[1:, 1:] + Tn[:-1, 1:])   # element means, (cols, rows)
        field = (Te.T[::-1] / Te.max())                       # rows top-to-bottom

        def temp_color(val):
            stops = [ManimColor("#FFF7BC"), ManimColor("#FDAE61"), ManimColor("#D7301F"), ManimColor("#5B1A6B")]
            v = float(np.clip(val, 0, 1)) * 3
            k = min(int(v), 2)
            return interpolate_color(stops[k], stops[k + 1], v - k)

        cell_size = 0.42
        spacing = 0.47
        grid_y = -0.55
        tgrid = cell_squares(
            field,
            [xc, grid_y],
            cell_size,
            spacing,
            color_func=temp_color,
            stroke_color=BG,
            stroke_width=0.8,
        )
        t_border = Rectangle(
            width=cols * spacing,
            height=rows * spacing,
            stroke_color=INK,
            stroke_width=2.2,
            fill_opacity=0,
        ).move_to([xc, grid_y, 0])
        tnodes = VGroup()
        for r in range(rows + 1):
            for c in range(cols + 1):
                px = xc + (c - cols / 2) * spacing
                py = grid_y + (rows / 2 - r) * spacing
                tnodes.add(Dot([px, py, 0], radius=0.032, color=INK))
        T_label = VGroup(
            M("T = 0", 14, BLUE, BOLD).move_to([xc - cols * spacing / 2 - 0.35, grid_y - rows * spacing / 2 + 0.24, 0]),
            VGroup(M("unit heat source; element-mean T", 12.5, MUTED), M(f"from 0 to {Te.max():.1f} (dark), computed", 12.5, MUTED))
            .arrange(DOWN, buff=0.05).move_to([xc, grid_y - rows * spacing / 2 - 0.42, 0]),
        )
        T_label.add(Line([xc - cols * spacing / 2, grid_y - rows * spacing / 2, 0], [xc - cols * spacing / 2, grid_y - rows * spacing / 2 + spacing, 0],
                         color=BLUE, stroke_width=6))

        # --- Panel 3: truss bar ---
        xc = centers[2]
        t3 = T("Truss bar", 21, INK, BOLD).move_to([xc, 1.28, 0])
        s3 = T("2 nodes × 2 DOFs: 4×4 element matrix", 16, MUTED).move_to([xc, 0.88, 0])
        s3.scale_to_fit_width(min(s3.width, 3.8))  # stay inside the 4.15-wide card
        p1 = np.array([xc - 1.60, -1.05, 0.0])
        p2 = np.array([xc + 1.35, 0.25, 0.0])
        rvec = p2 - p1
        L = np.linalg.norm(rvec[:2])
        r_hat = rvec / L
        perp = np.array([-r_hat[1], r_hat[0], 0.0])
        bar = Line(p1, p2, color=INK, stroke_width=6.0)
        nodes = VGroup(Dot(p1, radius=0.080, color=INK), Dot(p2, radius=0.080, color=INK))
        truss_u_arrows = VGroup(
            arrow(p1, p1 + np.array([0.40, -0.20, 0]), color=ORANGE, stroke_width=3.4, tip_length=0.12),
            arrow(p2, p2 + np.array([0.31, 0.33, 0]), color=ORANGE, stroke_width=3.4, tip_length=0.12),
        )
        u1_lab = M("u<sub>1</sub>", 18, ORANGE, BOLD).move_to(p1 + np.array([-0.02, -0.42, 0]))
        u2_lab = M("u<sub>2</sub>", 18, ORANGE, BOLD).move_to(p2 + np.array([0.36, -0.02, 0]))
        r_start = (p1 + p2) / 2 + perp * 0.30
        r_arrow = arrow(r_start, r_start + r_hat * 0.72, color=BLUE, stroke_width=3.6, tip_length=0.13)
        r_lab = M("r", 19, BLUE, BOLD).next_to(r_arrow, perp * 0.20, buff=0.05)

        self.add(
            head,
            panels,
            t1,
            s1,
            quad,
            cross,
            qnodes,
            u_arrows,
            u_lab,
            t2,
            s2,
            tgrid,
            t_border,
            tnodes,
            T_label,
            t3,
            s3,
            bar,
            nodes,
            truss_u_arrows,
            u1_lab,
            u2_lab,
            r_arrow,
            r_lab,
        )


# ---------------------------------------------------------------------------
# 2. Verification: patch test and mesh convergence
# ---------------------------------------------------------------------------


class VerificationChecks(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two FEA verification checks",
            "Patch test for element exactness; mesh refinement for convergence rates",
        )

        lpanel = rounded_panel([-3.45, -0.25, 0], 6.2, 4.55)
        rpanel = rounded_panel([3.45, -0.25, 0], 6.2, 4.55)

        # --- Left panel: patch test ---
        ltitle = T("Patch test", 22, INK, BOLD).move_to([-3.45, 1.50, 0])
        lsub = M("linear displacement field u(x) = A x + b", 17, MUTED).move_to([-3.45, 1.10, 0])

        cx, cy = -3.45, -0.48
        s = 0.98
        A = np.array([[0.16, 0.10], [0.04, -0.08]])
        b = np.array([0.05, -0.08])
        orig_nodes = {}
        def_nodes = {}
        for iy in range(3):
            for ix in range(3):
                X = np.array([(ix - 1) * s, (iy - 1) * s])
                p0 = np.array([cx + X[0], cy + X[1], 0.0])
                u = A @ X + b
                p1 = np.array([cx + X[0] + u[0], cy + X[1] + u[1], 0.0])
                orig_nodes[(ix, iy)] = p0
                def_nodes[(ix, iy)] = p1

        orig_grid = VGroup()
        for iy in range(3):
            orig_grid.add(
                DashedLine(
                    orig_nodes[(0, iy)],
                    orig_nodes[(2, iy)],
                    color="#94A3B8",
                    stroke_width=1.8,
                    dash_length=0.07,
                    dashed_ratio=0.55,
                )
            )
        for ix in range(3):
            orig_grid.add(
                DashedLine(
                    orig_nodes[(ix, 0)],
                    orig_nodes[(ix, 2)],
                    color="#94A3B8",
                    stroke_width=1.8,
                    dash_length=0.07,
                    dashed_ratio=0.55,
                )
            )

        cells = VGroup()
        for iy in range(2):
            for ix in range(2):
                quad = Polygon(
                    def_nodes[(ix, iy)],
                    def_nodes[(ix + 1, iy)],
                    def_nodes[(ix + 1, iy + 1)],
                    def_nodes[(ix, iy + 1)],
                    fill_color="#EFF6FF",
                    fill_opacity=0.80,
                    stroke_color=INK,
                    stroke_width=2.0,
                )
                cells.add(quad)

        boundary_dots = VGroup()
        for ix in range(3):
            for iy in range(3):
                if ix in (0, 2) or iy in (0, 2):
                    boundary_dots.add(
                        Dot(def_nodes[(ix, iy)], radius=0.060, color=BLUE).set_stroke(BG, width=1.0)
                    )
        interior_dot = Dot(def_nodes[(1, 1)], radius=0.090, color=ORANGE).set_stroke(BG, width=1.2)

        leg_blue = VGroup(
            Dot(radius=0.055, color=BLUE),
            T("prescribed boundary", 15, MUTED),
        ).arrange(RIGHT, buff=0.10)
        leg_orange = VGroup(
            Dot(radius=0.065, color=ORANGE),
            T("interior unknown", 15, MUTED),
        ).arrange(RIGHT, buff=0.10)
        legend = VGroup(leg_blue, leg_orange).arrange(RIGHT, buff=0.55).move_to([-3.45, -1.85, 0])

        # --- Right panel: convergence under mesh refinement ---
        rtitle = T("Mesh convergence", 22, INK, BOLD).move_to([3.45, 1.50, 0])
        rsub = T("illustrative convergence for linear elements", 17, MUTED).move_to([3.45, 1.10, 0])

        c2p, axes = make_plot_axes(
            origin=(1.50, -1.62),
            width=4.10,
            height=2.38,
            xlim=(0, 4),
            ylim=(-4.0, 0.1),
            xticks=[0, 1, 2, 3, 4],
            yticks=[-4, -3, -2, -1, 0],
            ytick_labels=["−4", "−3", "−2", "−1", "0"],
            x_label="refinement level ℓ  (h = h<sub>0</sub> 2<sup>−ℓ</sup>)",
            y_label="log₁₀ error",
            label_font=17,
            tick_font=15,
            x_label_buff=0.46,
            y_label_buff=0.72,
        )
        levels = np.array([0, 1, 2, 3, 4], dtype=float)
        log_l2 = np.log10(0.06) - 2 * np.log10(2) * levels
        log_h1 = np.log10(0.50) - np.log10(2) * levels
        l2_fun = lambda x: np.log10(0.06) - 2 * np.log10(2) * x
        h1_fun = lambda x: np.log10(0.50) - np.log10(2) * x
        l2_curve = plot_curve(c2p, l2_fun, (0, 4), TEAL, stroke_width=4.2)
        h1_curve = plot_curve(c2p, h1_fun, (0, 4), PURPLE, stroke_width=4.2)
        l2_dots = VGroup(*[Dot(c2p(x, y), radius=0.060, color=TEAL) for x, y in zip(levels, log_l2)])
        h1_dots = VGroup(*[Dot(c2p(x, y), radius=0.060, color=PURPLE) for x, y in zip(levels, log_h1)])

        leg_l2 = legend_row(M("L² error  (order 2)", 16, INK), TEAL, sample_width=0.38)
        leg_h1 = legend_row(M("H¹ error  (order 1)", 16, INK), PURPLE, sample_width=0.38)
        rlegend = legend_block([leg_l2, leg_h1], center=c2p(1.34, -3.30), buff=0.10)

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            lsub,
            orig_grid,
            cells,
            boundary_dots,
            interior_dot,
            legend,
            rtitle,
            rsub,
            axes,
            l2_curve,
            h1_curve,
            l2_dots,
            h1_dots,
            rlegend,
        )


# ---------------------------------------------------------------------------
# Review follow-up figures (computed with verif_data.py).
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verif_data import GP1, GP2, PATCH_E, PATCH_X, column_eigs, mms, patch_test  # noqa: E402


class VerificationComputed(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Two FEA verification checks, computed",
                        "Left: patch test on a distorted 2×2 patch. Right: manufactured-solution errors for Q4 heat conduction"))
        # patch
        org, sc = np.array([-5.6, -1.75, 0]), 3.2
        P = lambda p: org + sc * np.array([p[0], p[1], 0])
        for e in PATCH_E:
            self.add(Polygon(*[P(PATCH_X[i]) for i in e], color=INK, stroke_width=2.5, fill_color="#EFF6FF", fill_opacity=1))
        for k, p in enumerate(PATCH_X):
            self.add(Dot(P(p), radius=0.07, color=ROSE if k == 4 else INK))
        inl = M("interior node (0.55, 0.45)", 14, ROSE).next_to(P(PATCH_X[4]), DR, buff=0.06)
        self.add(VGroup(BackgroundRectangle(inl, color=BG, fill_opacity=0.9, buff=0.04), inl).set_z_index(5))
        self.add(M("boundary nodes: u = (0.01x + 0.002y, −0.003y)", 15, MUTED).move_to(P((0.5, 1.0)) + np.array([0, 0.3, 0])))
        rows = [("correct Q4, 2×2 Gauss", patch_test(GP2), TEAL),
                ("correct Q4, 1×1 Gauss", patch_test(GP1), TEAL),
                ("bug: Jacobian of the undistorted square", patch_test(GP2, True), ROSE)]
        ex = rows[0][1][1]
        lines = [M(f"exact u at the interior node: ({ex[0]:.5f}, {ex[1]:.5f})", 15, INK, BOLD)]
        for lab, (ui, exv), col in rows:
            err = np.abs(ui - exv).max()
            lines.append(M(f"{lab}: error {err:.0e}" + ("  ✓" if err < 1e-12 else "  ✗"), 15, col))
        self.add(VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-3.6, -2.85, 0]))
        # MMS
        ns = [8, 16, 32, 64]
        errs = [mms(n) for n in ns]
        sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        c2p, ax = make_plot_axes((1.2, -1.9), 4.8, 3.9, (-1.9, -0.8), (-4.2, 0), [np.log10(1 / n) for n in ns], [-4, -3, -2, -1, 0],
                                 [f"1/{n}" for n in ns], [f"10{str(v).translate(sup)}" for v in (-4, -3, -2, -1, 0)],
                                 x_label="mesh size h", y_label="error")
        self.add(ax)
        for idx, col, lab in ((0, BLUE, "L²"), (1, ORANGE, "H¹")):
            pts = [c2p(np.log10(1 / n), np.log10(e[idx])) for n, e in zip(ns, errs)]
            self.add(VMobject(color=col, stroke_width=3).set_points_as_corners(pts), *[Dot(p, radius=0.06, color=col) for p in pts])
            r = np.log2(errs[-2][idx] / errs[-1][idx])
            rl = M(f"{lab}: rate {r:.2f}", 16, col)
            if idx == 0:  # below the L² line, clear of the x-axis
                rl.next_to(pts[-2], DR, buff=0.1)
            else:  # below the start of the H¹ line
                rl.next_to(pts[-1], RIGHT, buff=0.15).shift(DOWN * 0.24)
            self.add(rl)
        self.add(M("T* = sin πx sin πy, observed rate log₂(e<sub>h</sub>/e<sub>h/2</sub>)", 14, MUTED).move_to([3.6, -3.1, 0]))


class HeatBVP(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The heat-conduction boundary-value problem",
                        "Same structure as elasticity: a field, a flux law, sources, and two kinds of boundary"))
        w, h = 5.6, 3.4
        c = np.array([-2.4, -0.4, 0])
        x0, y0 = c[0] - w / 2, c[1] - h / 2
        self.add(Rectangle(width=w, height=h, color=INK, stroke_width=3, fill_color="#FFF7ED", fill_opacity=1).move_to(c))
        # fixed-temperature sink on the right edge
        self.add(Line([x0 + w, y0, 0], [x0 + w, y0 + h, 0], color=BLUE, stroke_width=8))
        for yy in np.linspace(y0 + 0.2, y0 + h - 0.2, 7):
            self.add(Line([x0 + w, yy, 0], [x0 + w + 0.25, yy - 0.15, 0], color=BLUE, stroke_width=2))
        self.add(M("T = T̄ (heat sink, Dirichlet)", 16, BLUE).move_to([x0 + w + 0.2, y0 + h + 0.3, 0]))
        # insulated top/bottom
        for yy in (y0, y0 + h):
            self.add(DashedLine([x0, yy, 0], [x0 + w, yy, 0], color=MUTED, stroke_width=5, dash_length=0.12))
        self.add(M("insulated: q<sub>N</sub> = 0", 15, MUTED).move_to([c[0] - 0.6, y0 - 0.3, 0]))
        # inflow flux on the left edge
        for yy in np.linspace(y0 + 0.5, y0 + h - 0.5, 4):
            self.add(arrow([x0 - 0.75, yy, 0], [x0 - 0.05, yy, 0], ORANGE, 3.5, 0.13))
        self.add(M("inward flux q<sub>N</sub> &gt; 0", 15, ORANGE).move_to([x0 - 0.2, y0 + h + 0.3, 0]))
        # source and internal flux
        self.add(Circle(radius=0.32, color=ROSE, fill_color=ROSE, fill_opacity=0.25).move_to(c + np.array([-0.8, 0.3, 0])),
                 M("q", 18, ROSE).move_to(c + np.array([-0.8, 0.3, 0])))
        for dy in (-0.9, 0.0, 0.9):
            self.add(arrow(c + np.array([0.3, dy, 0]), c + np.array([1.9, dy * 0.8, 0]), RED_D if False else PURPLE, 3, 0.13))
        self.add(M("heat flux −k∇T (hot → cold)", 15, PURPLE).move_to(c + np.array([1.1, -1.35, 0])))
        pc = np.array([4.5, -0.4, 0])
        self.add(rounded_panel(pc, 4.4, 4.0))
        self.add(VGroup(M("<b>Strong form</b>", 19),
                        M("−∇·(k∇T) = q   in Ω", 18, INK),
                        M("T = T̄   on Γ<sub>D</sub>", 18, BLUE),
                        M("k∇T·n = q<sub>N</sub>   on Γ<sub>N</sub>", 18, ORANGE),
                        M("q: volumetric source (theory only;", 14, MUTED),
                        M("TopOpt.jl takes heatflux and cload)", 14, MUTED)).arrange(DOWN, buff=0.16).move_to(pc))


class TrussElement(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The 2D truss element", "Only the axial extension Δ = r·(u₂ − u₁) stores energy"))
        th = np.radians(30)
        r = np.array([np.cos(th), np.sin(th), 0])
        n1 = np.array([-5.6, -1.9, 0]); L = 4.2
        n2 = n1 + L * r
        self.add(Line(n1, n2, color=INK, stroke_width=10), Dot(n1, radius=0.12, color=INK), Dot(n2, radius=0.12, color=INK))
        self.add(M("1", 18, INK).next_to(n1, DOWN, buff=0.15), M("2", 18, INK).next_to(n2, UP, buff=0.15))
        self.add(DashedLine(n1, n1 + np.array([1.6, 0, 0]), color=MUTED, stroke_width=2), Arc(radius=1.0, start_angle=0, angle=th, arc_center=n1, color=MUTED),
                 M("θ", 18, MUTED).move_to(n1 + np.array([1.25, 0.3, 0])))
        self.add(arrow(n1 + 0.5 * L * r, n1 + 0.5 * L * r + 0.9 * r, TEAL, 4, 0.15), M("r", 18, TEAL).move_to(n1 + 0.5 * L * r + 0.6 * r + np.array([-0.15, 0.3, 0])))
        u1 = np.array([-0.25, 0.6, 0]); u2 = np.array([0.95, -0.15, 0])
        self.add(arrow(n1, n1 + u1, ORANGE, 4, 0.15), M("u₁", 17, ORANGE).next_to(n1 + u1, UP, buff=0.05))
        self.add(arrow(n2, n2 + u2, ORANGE, 4, 0.15), M("u₂", 17, ORANGE).next_to(n2 + u2, RIGHT, buff=0.05))
        d1, d2 = n1 + u1, n2 + u2
        self.add(DashedLine(d1, d2, color=ORANGE, stroke_width=3))
        dlt = np.dot((u2 - u1)[:2], r[:2])
        self.add(M(f"Δ = r·(u₂ − u₁) = {dlt:.3f}", 17, INK).move_to([-3.3, 1.75, 0]))
        self.add(M("(the part of the relative motion along the bar)", 14, MUTED).move_to([-3.3, 1.4, 0]))
        pc = np.array([3.7, -0.4, 0])
        self.add(rounded_panel(pc, 5.6, 4.6))
        self.add(VGroup(
            M(r"$K_e = \frac{EA}{L}\,a\,a^{\mathsf T},\quad a = (-r;\ r)$", 18, INK),
            M(r"$c = \cos\theta,\ s = \sin\theta$", 16, MUTED),
            M(r"$K_e = \dfrac{EA}{L}\begin{bmatrix} c^2 & cs & -c^2 & -cs \\ cs & s^2 & -cs & -s^2 \\ "
              r"-c^2 & -cs & c^2 & cs \\ -cs & -s^2 & cs & s^2 \end{bmatrix}$", 18, INK),
            M(r"energy $\tfrac12 \frac{EA}{L}\Delta^2$: rank one", 16, TEAL),
        ).arrange(DOWN, buff=0.13).move_to(pc))


class BarModes(Scene):
    """The four motions of a single 2D bar: three store no energy, the stretch does."""

    def construct(self):
        self.camera.background_color = BG
        th = np.radians(25)
        r = np.array([np.cos(th), np.sin(th)])
        nvec = np.array([-r[1], r[0]])
        L = 1.0
        X = np.array([[0, 0], L * r])
        Ke = np.outer(np.r_[-r, r], np.r_[-r, r])
        modes = [("translation along x", np.array([1, 0, 1, 0.0])),
                 ("translation along y", np.array([0, 1, 0, 1.0])),
                 ("rotation (transverse motion)", np.r_[-0.5 * nvec, 0.5 * nvec]),
                 ("axial stretch", np.r_[-0.5 * r, 0.5 * r])]
        self.add(header("Four motions of one bar, one of them stores energy",
                        "Energy ½uᵀK<sub>e</sub>u for each motion (EA/L = 1), computed"))
        org, sc = np.array([-4.6, -1.4, 0]), 3.6
        tr = ValueTracker(0.0)
        cur = {"k": 0}

        def bar():
            u = 0.35 * np.sin(tr.get_value()) * modes[cur["k"]][1]
            P = X + u.reshape(2, 2)
            p1, p2 = [org + sc * np.array([*p, 0]) for p in P]
            return VGroup(Line(p1, p2, color=BLUE, stroke_width=10), Dot(p1, radius=0.1, color=INK), Dot(p2, radius=0.1, color=INK))

        self.add(DashedLine(org, org + sc * np.array([*X[1], 0]), color=GRID, stroke_width=3), always_redraw(bar))
        pc = np.array([3.9, -0.3, 0])
        self.add(rounded_panel(pc, 5.2, 4.4))
        rows = VGroup(*[M(f"{lab}: ½uᵀK<sub>e</sub>u = {0.5 * u @ Ke @ u:.3f}", 15, TEAL if 0.5 * u @ Ke @ u > 1e-12 else MUTED)
                        for lab, u in modes]).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        hi = SurroundingRectangle(rows[0], color=ORANGE, buff=0.06)
        grp = VGroup(rows, M("Three zero-energy motions: K<sub>e</sub> has rank 1.", 15, INK),
                     M("A truss is stable only when the bars are", 15, INK),
                     M("arranged (triangles) so that every nodal", 15, INK),
                     M("motion stretches at least one bar.", 15, INK)).arrange(DOWN, buff=0.16).move_to(pc)
        self.add(grp)
        hi = SurroundingRectangle(rows[0], color=ORANGE, buff=0.06)
        self.add(hi)
        for k in range(4):
            cur["k"] = k
            self.play(Transform(hi, SurroundingRectangle(rows[k], color=ORANGE, buff=0.06)), run_time=0.8)
            tr.set_value(0)
            self.play(tr.animate.set_value(2 * np.pi), run_time=2.2, rate_func=linear)
            self.wait(0.8)
        # end stretched, so the final frame (the poster) shows the one motion that stores energy
        self.play(tr.animate.set_value(np.pi / 2), run_time=0.6)
        self.wait(3.5)  # the panel has about 50 words


class EulerColumn(Scene):
    """Load factor rises; the smallest eigenvalue of K + c K_sigma reaches zero at the Euler load (computed)."""

    def construct(self):
        self.camera.background_color = BG
        cs = np.linspace(0, 9.86, 60)
        res, lam, free, nel = column_eigs(cs)
        lam0 = res[0][0]
        self.add(header("Buckling: the tangent stiffness loses positive definiteness",
                        f"Pinned column, EI = L = 1, {nel} beam elements: λ<sub>cr</sub> = {lam:.4f} (Euler: π² = {np.pi ** 2:.4f})"))
        c2p, ax = make_plot_axes((0.6, -2.4), 5.6, 4.0, (0, 10.5), (-0.05, 1.05), [0, 2, 4, 6, 8, 10], [0, 0.5, 1],
                                 x_label="load factor c", y_label="smallest eigenvalue (relative)")
        self.add(ax, DashedLine(c2p(lam, -0.05), c2p(lam, 1.05), color=ROSE, stroke_width=2),
                 M("λ<sub>cr</sub>", 16, ROSE).move_to(c2p(lam, 1.05) + np.array([0.35, 0.05, 0])))
        tr = ValueTracker(0)
        z = np.linspace(0, 1, nel + 1)
        base = np.array([-4.0, -2.6, 0]); H = 3.7

        def col_shape():
            k = int(tr.get_value())
            c, (w, v) = cs[k], res[k]
            wfull = np.zeros(2 * (nel + 1)); wfull[free] = v
            disp = wfull[0::2]
            # an eigenvector is defined only up to sign; the solver's sign is arbitrary and can flip
            # from one load step to the next, so fix it: the column always bulges to the right
            disp = disp / (disp[np.argmax(np.abs(disp))] + 1e-12)
            amp = 0.9 * (c / lam) ** 3
            pts = [base + np.array([amp * d, H * zz, 0]) for zz, d in zip(z, disp)]
            g = VGroup(VMobject(color=BLUE, stroke_width=9).set_points_smoothly(pts))
            g.add(arrow(base + np.array([0, H + 0.9, 0]), base + np.array([0, H + 0.08, 0]), ORANGE, 3 + 3 * c / lam, 0.18))
            g.add(M(f"c = {c:.2f}", 17, ORANGE).move_to(base + np.array([0.9, H + 0.55, 0])))
            return g

        tr2 = ValueTracker(0)  # the plot follows after the column has been loaded

        def plot_dot():
            k = int(tr2.get_value())
            return Dot(c2p(cs[k], res[k][0] / lam0), radius=0.08, color=BLUE)

        self.add(Triangle(color=INK, fill_opacity=1).scale(0.15).move_to(base + np.array([0, -0.15, 0])),
                 Triangle(color=INK, fill_opacity=1).scale(0.15).rotate(PI).move_to(base + np.array([0, H + 0.15 - 0.3, 0]) + np.array([0, 0.3, 0])))
        curve = VMobject(color=BLUE, stroke_width=3).set_points_as_corners([c2p(c, w / lam0) for c, (w, _) in zip(cs, res)])
        self.add(always_redraw(col_shape), always_redraw(plot_dot))
        # one region at a time: load the column (left), then trace its smallest eigenvalue (right)
        self.play(tr.animate.set_value(len(cs) - 1), run_time=4, rate_func=linear)
        self.play(Create(curve), tr2.animate.set_value(len(cs) - 1), run_time=4, rate_func=linear)
        self.add(M("At c = λ<sub>cr</sub> a sideways shape costs no energy:", 16, INK).move_to([3.4, 2.35, 0]))
        self.add(M("K + cK<sub>σ</sub> is singular and the column buckles.", 16, INK).move_to([3.4, 2.02, 0]))
        self.wait(7.0)
