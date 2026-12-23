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
        s1 = T("vector field: 2 DOFs per node", 16, MUTED).move_to([xc, 0.88, 0])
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
        s2 = T("scalar field: 1 DOF per node", 16, MUTED).move_to([xc, 0.88, 0])
        rows, cols = 4, 6
        field = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                field[r, c] = 1.0 - c / (cols - 1)

        def temp_color(val):
            return interpolate_color(ManimColor("#FB923C"), ManimColor("#93C5FD"), float(val))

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
        T_label = M("T<sub>a</sub>", 18, INK, BOLD).move_to([xc - cols * spacing / 2 - 0.32, grid_y + 0.38, 0])

        # --- Panel 3: truss bar ---
        xc = centers[2]
        t3 = T("Truss bar", 21, INK, BOLD).move_to([xc, 1.28, 0])
        s3 = T("two nodes, axial extension only", 16, MUTED).move_to([xc, 0.88, 0])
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
