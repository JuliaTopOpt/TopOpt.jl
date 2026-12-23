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
    """Computed SD and CG iterates on a 2x2 SPD system with kappa = 30, in original and K^(1/2) coordinates."""

    def construct(self):
        self.camera.background_color = BG
        ang = np.deg2rad(30)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        lam = np.array([1.0, 30.0])
        K = R @ np.diag(lam) @ R.T
        ustar = np.array([0.0, 0.0])
        b = K @ ustar
        u0 = R @ np.array([-1.6, 0.11])
        # steepest descent with exact line search
        sd = [u0]
        u = u0.copy()
        for _ in range(30):
            r = b - K @ u
            a = r @ r / (r @ K @ r)
            u = u + a * r
            sd.append(u)
        # conjugate gradient
        cg = [u0]
        u = u0.copy()
        r = b - K @ u
        p = r.copy()
        for _ in range(2):
            a = r @ r / (p @ K @ p)
            u = u + a * p
            rn = r - a * K @ p
            p = rn + (rn @ rn) / (r @ r) * p
            r = rn
            cg.append(u)
        Kh = R @ np.diag(np.sqrt(lam)) @ R.T
        head = header(
            "Conjugate gradient versus steepest descent",
            "Computed on a 2 × 2 SPD system with κ = 30; right: the same iterates in coordinates y = K<sup>1/2</sup>(u − u*)",
        )
        out = VGroup()
        for cx, title in [(-3.55, "Original coordinates u"), (3.55, "Stretched coordinates y: contours are circles")]:
            out.add(rounded_panel([cx, -0.45, 0], 6.75, 4.9))
            out.add(T(title, 17, INK, BOLD).move_to([cx, 1.65, 0]))
        sL, oL = 1.65, np.array([-3.55, -0.75, 0])
        pL = lambda v: oL + sL * np.array([v[0], v[1], 0])
        sR, oR = 1.05, np.array([3.55, -0.75, 0])
        pR = lambda v: oR + sR * np.array([*(Kh @ (v - ustar)), 0])
        f = lambda v: 0.5 * (v - ustar) @ K @ (v - ustar)
        for k in [0, 3, 8]:
            lev = f(sd[k])
            ax1, ax2 = np.sqrt(2 * lev / lam[0]), np.sqrt(2 * lev / lam[1])
            e = Ellipse(width=2 * sL * ax1, height=2 * sL * ax2, color=GRID, stroke_width=2).rotate(ang).move_to(pL(ustar))
            out.add(e)
            out.add(Circle(radius=sR * np.sqrt(2 * lev), color=GRID, stroke_width=2).move_to(pR(ustar)))
        for pm, pts_sd, pts_cg in [(pL, sd, cg), (pR, sd, cg)]:
            out.add(VMobject(color=ORANGE, stroke_width=2.6).set_points_as_corners([pm(v) for v in pts_sd[:31]]))
            out.add(VGroup(*[Dot(pm(v), radius=0.03, color=ORANGE) for v in pts_sd[1:10]]))
            out.add(VMobject(color=BLUE, stroke_width=4.5).set_points_as_corners([pm(v) for v in pts_cg]))
            out.add(VGroup(*[Dot(pm(v), radius=0.06, color=BLUE) for v in pts_cg]))
            out.add(Dot(pm(u0), radius=0.07, color=INK), Dot(pm(ustar), radius=0.08, color=ROSE))
        out.add(T("u₀", 15, INK, BOLD).next_to(pL(u0), UP, buff=0.08), T("u*", 15, ROSE, BOLD).next_to(pL(ustar), DR, buff=0.06))
        out.add(T("CG steps are K-conjugate: d₁ᵀ K d₀ = 0", 14, BLUE).move_to([-3.55, -2.55, 0]))
        out.add(T("…and plain orthogonal after stretching", 14, BLUE).move_to([3.55, -2.55, 0]))
        leg = VGroup(legend_row(f"steepest descent: error {100 * np.sqrt(f(sd[10]) / f(u0)):.0f}% after 10 steps", ORANGE, font_size=14),
                     legend_row("conjugate gradient: exact in 2 steps", BLUE, font_size=14)).arrange(RIGHT, buff=0.6).move_to([0, -3.25, 0])
        self.add(head, out, leg)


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
