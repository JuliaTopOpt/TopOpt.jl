"""Static Manim figures for the linear solvers chapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Sparsity of K and fill-in of its Cholesky factor L
# ---------------------------------------------------------------------------


class SparseCholesky(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Sparse Cholesky fills in the lower factor",
            "Elimination creates new nonzeros in L beyond the sparsity pattern of K",
        )

        n = 8
        ndof = n * n
        K = np.zeros((ndof, ndof))
        for r in range(n):
            for c in range(n):
                i = r * n + c
                K[i, i] = 4.0
                for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        K[i, rr * n + cc] = -1.0
        L = np.linalg.cholesky(K)
        idx_K = np.argwhere(np.abs(K) > 1e-10)
        idx_L = np.argwhere(np.abs(np.tril(L)) > 1e-10)
        nnz_K = int(np.count_nonzero(np.abs(K) > 1e-10))
        fill_in_L = sum(1 for i, j in idx_L if abs(K[i, j]) <= 1e-10)

        lpanel = rounded_panel([-3.35, -0.30, 0], 6.2, 4.75)
        rpanel = rounded_panel([3.35, -0.30, 0], 6.2, 4.75)

        def spy_matrix(center, entries, color_fn, side=2.70):
            g = VGroup()
            cell_px = side / ndof
            for i, j in entries:
                sq = Rectangle(
                    width=cell_px * 0.94,
                    height=cell_px * 0.94,
                    fill_color=color_fn(i, j),
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to(
                    [
                        center[0] - side / 2 + (j + 0.5) * cell_px,
                        center[1] + side / 2 - (i + 0.5) * cell_px,
                        0,
                    ]
                )
                g.add(sq)
            g.add(
                Rectangle(
                    width=side,
                    height=side,
                    stroke_color=INK,
                    stroke_width=2.0,
                    fill_opacity=0,
                ).move_to(center)
            )
            return g

        ltitle = T("Stiffness matrix K", 22, INK, BOLD).move_to([-3.35, 1.72, 0])
        lsub = M(f"64 × 64 · {nnz_K} nonzeros", 17, MUTED).move_to([-3.35, 1.32, 0])
        k_spy = spy_matrix([-3.35, -0.28, 0], idx_K, lambda i, j: BLUE if i == j else "#60A5FA")

        rtitle = T("Cholesky factor L", 22, INK, BOLD).move_to([3.35, 1.72, 0])
        rsub = M(f"lower triangle · {len(idx_L)} nonzeros, {fill_in_L} fill-in", 17, MUTED).move_to(
            [3.35, 1.32, 0]
        )

        def l_color(i, j):
            return PURPLE if abs(K[i, j]) > 1e-10 else "#C4B5FD"

        l_spy = spy_matrix([3.35, -0.28, 0], idx_L, l_color)

        def swatch(color):
            return Square(side_length=0.20, fill_color=color, fill_opacity=1, stroke_width=0)

        leg1 = VGroup(swatch(PURPLE), T("already in K", 15.5, INK)).arrange(RIGHT, buff=0.12)
        leg2 = VGroup(swatch("#C4B5FD"), T("new fill-in", 15.5, INK)).arrange(RIGHT, buff=0.12)
        leg1.move_to([3.35, -1.98, 0])
        leg2.move_to([3.35, -2.32, 0])

        self.add(head, lpanel, rpanel, ltitle, lsub, k_spy, rtitle, rsub, l_spy, leg1, leg2)


# ---------------------------------------------------------------------------
# 2. Conjugate-gradient geometry on a 2-D quadratic
# ---------------------------------------------------------------------------


class ConjugateGradientGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Conjugate gradient versus steepest descent",
            "Quadratic with κ ≈ 2.6; CG uses K-orthogonal search directions",
        )

        K = np.array([[3.0, 1.0], [1.0, 2.0]])
        ustar = np.array([0.75, 0.55])
        f = K @ ustar
        u0 = np.array([-0.15, 1.05])

        def sd_path(u_start, steps=8):
            pts = [u_start.copy()]
            u = u_start.copy()
            r = f - K @ u
            for _ in range(steps):
                Kr = K @ r
                alpha = (r @ r) / (r @ Kr)
                u = u + alpha * r
                r = f - K @ u
                pts.append(u.copy())
                if np.linalg.norm(r) < 1e-11:
                    break
            return np.array(pts)

        def cg_path(u_start, steps=4):
            pts = [u_start.copy()]
            u = u_start.copy()
            r = f - K @ u
            p = r.copy()
            rr = r @ r
            for _ in range(steps):
                Kp = K @ p
                alpha = rr / (p @ Kp)
                u = u + alpha * p
                r = r - alpha * Kp
                rr_new = r @ r
                if np.sqrt(rr_new) < 1e-11:
                    pts.append(u.copy())
                    break
                beta = rr_new / rr
                p = r + beta * p
                rr = rr_new
                pts.append(u.copy())
            return np.array(pts)

        sd = sd_path(u0)
        cg = cg_path(u0)

        panel = rounded_panel([0, -0.30, 0], 12.2, 4.75)

        c2p, axes = make_plot_axes(
            origin=(-4.95, -1.85),
            width=4.45,
            height=3.15,
            xlim=(-0.4, 1.6),
            ylim=(-0.2, 1.4),
            xticks=[0.0, 0.5, 1.0, 1.5],
            yticks=[0.0, 0.5, 1.0],
            xtick_labels=["0", "0.5", "1", "1.5"],
            ytick_labels=["0", "0.5", "1"],
            x_label="u<sub>1</sub>",
            y_label="u<sub>2</sub>",
            label_font=18,
            tick_font=14,
            x_label_buff=0.46,
            y_label_buff=0.78,
        )

        Lchol = np.linalg.cholesky(K)
        LinvT = np.linalg.inv(Lchol).T
        contours = VGroup()
        for level in [0.04, 0.12, 0.25, 0.42]:
            contour = ParametricFunction(
                lambda t, level=level: c2p(
                    *(
                        LinvT @ (np.sqrt(2 * level) * np.array([np.cos(t), np.sin(t)]))
                        + ustar
                    )
                ),
                t_range=[0, 2 * np.pi],
                color="#CBD5E1",
                stroke_width=2.2,
            )
            contours.add(contour)

        opt_dot = Dot(c2p(*ustar), color=ROSE, radius=0.085).set_stroke(BG, width=1.2)
        opt_label = M("u*", 19, ROSE, BOLD).next_to(opt_dot, DR, buff=0.08)

        sd_pts = [c2p(*p) for p in sd]
        sd_curve = VMobject().set_points_as_corners(sd_pts).set_stroke(color=ORANGE, width=3.8)
        sd_dash = DashedVMobject(sd_curve, num_dashes=34, dashed_ratio=0.55, color=ORANGE)
        sd_dots = VGroup(*[Dot(p, radius=0.050, color=ORANGE) for p in sd_pts[1:-1]])

        cg_pts = [c2p(*p) for p in cg]
        cg_curve = VMobject().set_points_as_corners(cg_pts).set_stroke(color=BLUE, width=4.8)
        cg_dots = VGroup(*[Dot(p, radius=0.060, color=BLUE) for p in cg_pts[1:]])

        start_dot = Dot(c2p(*u0), color=INK, radius=0.080).set_stroke(BG, width=1.2)
        start_label = M("u<sub>0</sub>", 19, INK, BOLD).next_to(start_dot, UR, buff=0.07)

        leg_sd = legend_row(M("Steepest descent", 21, INK), ORANGE, dashed=True, sample_width=0.55)
        leg_cg = legend_row(M("Conjugate gradient", 21, INK), BLUE, sample_width=0.55)
        legend = legend_block([leg_sd, leg_cg], center=[3.55, -0.25], buff=0.32)

        self.add(
            head,
            panel,
            axes,
            contours,
            cg_curve,
            cg_dots,
            sd_dash,
            sd_dots,
            opt_dot,
            opt_label,
            start_dot,
            start_label,
            legend,
        )


# ---------------------------------------------------------------------------
# 3. Preconditioning clusters the spectrum
# ---------------------------------------------------------------------------


class PreconditioningSpectrum(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Preconditioning clusters the spectrum",
            "Illustrative eigenvalues of K and P<sup>−1</sup>K on a log scale",
        )

        panel = rounded_panel([0, -0.25, 0], 12.2, 4.45)

        axis_y = -0.78
        x_left, x_right = -5.35, 5.35
        log_min, log_max = -4.0, 2.0

        def x_of_log(val):
            return x_left + (val - log_min) / (log_max - log_min) * (x_right - x_left)

        axis = Line([x_left, axis_y, 0], [x_right, axis_y, 0], color=AXIS, stroke_width=2.4)
        ticks = VGroup()
        for val, label in [
            (-4.0, "10⁻⁴"),
            (-2.0, "10⁻²"),
            (0.0, "1"),
            (2.0, "10²"),
        ]:
            x = x_of_log(val)
            ticks.add(Line([x, axis_y, 0], [x, axis_y - 0.10, 0], color=AXIS, stroke_width=2.0))
            ticks.add(T(label, 18, MUTED).move_to([x, axis_y - 0.36, 0]))
        axis_label = T("eigenvalue magnitude (log scale)", 19, INK).move_to([0, axis_y - 1.04, 0])

        rng = np.random.default_rng(3)
        logK = np.linspace(-3.4, 1.4, 13)
        logP = np.linspace(-0.45, 0.55, 11) + rng.normal(0, 0.045, 11)

        k_dots = VGroup(
            *[
                Dot([x_of_log(val), 0.92, 0], radius=0.080, color=ORANGE).set_stroke(BG, width=0.9)
                for val in logK
            ]
        )
        p_dots = VGroup(
            *[
                Dot([x_of_log(val), 0.02, 0], radius=0.080, color=BLUE).set_stroke(BG, width=0.9)
                for val in logP
            ]
        )

        k_label = M("K: wide spread (large κ)", 21, ORANGE, BOLD).move_to([0, 1.42, 0])
        p_label = M(
            "P<sup>−1</sup>K: clustered near 1 (small κ<sub>P</sub>)",
            21,
            BLUE,
            BOLD,
        ).move_to([x_of_log(0.0), 0.54, 0])

        self.add(
            head,
            panel,
            axis,
            ticks,
            axis_label,
            k_dots,
            p_dots,
            k_label,
            p_label,
        )
