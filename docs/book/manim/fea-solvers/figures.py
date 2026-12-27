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


# ---------------------------------------------------------------------------
# Review follow-up figures. Data: solver_data.py (TopOpt.jl stiffness matrices and
# designs, SciPy solver experiments).
# ---------------------------------------------------------------------------
import json  # noqa: E402

from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load_data():
    return json.loads((Path(__file__).resolve().parent / "solver_data.json").read_text())


def _field_image(arr, colors, width):
    """arr: (rows, cols) of integer class ids or floats in [0,1] mapped by `colors` callable."""
    rows, cols = arr.shape
    img = np.zeros((rows, cols, 3), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            img[i, j] = (np.array(ManimColor(colors(arr[i, j])).to_rgb()) * 255).astype(np.uint8)
    im = ImageMobject(np.kron(img, np.ones((6, 6, 1), dtype=np.uint8)))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.width = width
    return im


class RoundingDisconnects(Scene):
    """A computed gray design whose 0/1 rounding cuts the load path."""

    def construct(self):
        self.camera.background_color = BG
        import scipy.sparse.linalg as spla
        from topopt_simp import grayness, simp
        from solver_data import cantilever_K

        nelx, nely = 60, 30
        snaps, comps = simp(nelx, nely, volfrac=0.15, penal=2.0, rmin=3.0, maxit=80, record_every=80)
        x = snaps[-1][1]
        K, F = cantilever_K(nelx, nely, x, 1e-9, p=2.0)
        c_gray = F @ spla.spsolve(K, F)
        b = (x > 0.5)
        lab, n = ndimage.label(b)
        supp = set(lab[:, 0][b[:, 0]].tolist())
        load = lab[nely // 2, nelx - 1]
        cr = {}
        for xmin in (1e-3, 1e-9):
            K, F = cantilever_K(nelx, nely, b.astype(float), xmin, p=2.0)
            cr[xmin] = F @ spla.spsolve(K, F)
        cls = np.where(~b, 0, np.where(lab == load, 2, np.where(np.isin(lab, list(supp)), 1, 3)))
        self.add(header("Rounding can cut the load path",
                        f"Computed 60×30 cantilever (V = 0.15, p = 2, r<sub>min</sub> = 3), {100 * grayness(x):.0f}% gray"))
        w = 5.4
        im1 = _field_image(x, density_color, w).move_to([-3.3, 0.55, 0])
        im2 = _field_image(cls, lambda k: ["#F8FAFC", BLUE, ORANGE, "#94A3B8"][int(k)], w).move_to([3.3, 0.55, 0])
        self.add(im1, im2)
        for c in (-3.3, 3.3):
            self.add(Rectangle(width=w, height=w / 2, color=GRID, stroke_width=1.5).move_to([c, 0.55, 0]))
            for yy in np.linspace(0.55 - w / 4, 0.55 + w / 4, 7):
                self.add(Line([c - w / 2, yy, 0], [c - w / 2 - 0.18, yy - 0.12, 0], color=INK, stroke_width=2))
            tip = np.array([c + w / 2, 0.55, 0])
            self.add(arrow(tip + np.array([0, 0.55, 0]), tip, ROSE, 3.5, 0.13))
        self.add(M(f"continuous design: c = {c_gray:.0f}", 19, INK).move_to([-3.3, -1.1, 0]))
        self.add(M("rounded at 0.5: the loaded piece is an island", 19, INK).move_to([3.3, -1.1, 0]))
        self.add(legend_block([legend_row("connected to the support", BLUE, font_size=15),
                               legend_row("piece carrying the load: an island", ORANGE, font_size=15)], (3.3, -1.65)))
        self.add(VGroup(
            M("<b>simulate(problem, x; round=true, hard=true)</b>: void has zero stiffness, so the island can move freely.", 16, ROSE),
            M("Cholesky fails (\"not positive definite\") and the returned compliance is NaN.", 16, ROSE),
            M(f"With a soft floor instead (hard=false): c = {cr[1e-3]:,.0f} for x<sub>min</sub> = 10⁻³, "
              f"{cr[1e-9]:.1e} for x<sub>min</sub> = 10⁻⁹: the number only measures the floor.", 16, INK),
        ).arrange(DOWN, buff=0.12).move_to([0, -2.85, 0]))


def _tridiag(n):
    return 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)


class SmoothError(Scene):
    """Weighted Jacobi on tridiag(-1,2,-1): oscillatory modes die, smooth modes survive (computed)."""

    def construct(self):
        self.camera.background_color = BG
        n = 63
        A = _tridiag(n)
        xs = np.arange(1, n + 1) / (n + 1)
        w = 2 / 3
        S = np.eye(n) - w * A / 2          # weighted-Jacobi error propagation
        self.add(header("Jacobi smooths the error but cannot remove it",
                        "1D Laplacian, n = 63; error after weighted Jacobi sweeps (ω = 2/3), computed"))
        modes = [(2, BLUE), (8, TEAL), (48, ORANGE)]
        c2p, ax = make_plot_axes((-5.8, 0.2), 5.3, 2.0, (0, 1), (-1.1, 1.1), [0, 0.5, 1], [-1, 0, 1], x_label="x",
                                 y_label="eigenvector", x_label_buff=0.58, y_label_buff=0.6)
        self.add(ax)
        for j, col in modes:
            v = np.sin(j * np.pi * xs)
            self.add(VMobject(color=col, stroke_width=2.5 if j < 40 else 1.6).set_points_as_corners([c2p(a, b) for a, b in zip(xs, v)]))
        self.add(legend_block([legend_row(rf"$\sin(j\pi x)$, $j={j}$: $\times{abs(1 - w * 2 * np.sin(j * np.pi / (2 * (n + 1))) ** 2):.3f}$ per sweep",
                                          col, font_size=16) for j, col in modes], (-3.5, -1.3)))
        # random error before/after sweeps
        rng = np.random.default_rng(3)
        e0 = 0.5 * np.sin(2 * np.pi * xs) + 0.35 * rng.standard_normal(n)
        c2q, ax2 = make_plot_axes((1.2, -2.6), 5.4, 4.4, (0, 1), (-1.6, 1.6), [0, 0.5, 1], [-1, 0, 1], x_label="x",
                                  y_label="error", x_label_buff=0.58)
        self.add(ax2)
        e = e0.copy()
        out = []
        for k in range(21):
            if k in (0, 3, 20):
                out.append((k, e.copy()))
            e = S @ e
        for (k, ek), col in zip(out, (GRID, PURPLE, BLUE)):
            self.add(VMobject(color=col if k else MUTED, stroke_width=2.5 if k else 1.8)
                     .set_points_as_corners([c2q(a, b) for a, b in zip(xs, ek)]))
        self.add(legend_block([legend_row("initial random error", MUTED, font_size=15),
                               legend_row("after 3 sweeps: the noise is gone", PURPLE, font_size=15),
                               legend_row("after 20 sweeps: smooth part barely changed", BLUE, font_size=15)], (3.8, 2.25)))
        self.add(VGroup(M("Smooth error is what a <b>coarse grid</b> represents well,", 17, INK),
                        M("so multigrid removes it there (next figure).", 17, INK)).arrange(DOWN, buff=0.1).move_to([-3.2, -2.6, 0]))


class VCycle(Scene):
    """Two-grid V-cycle on the 1D Laplacian, every step computed."""

    def construct(self):
        self.camera.background_color = BG
        n = 63
        A = _tridiag(n)
        nc = 31
        Rm = np.zeros((nc, n))
        for i in range(nc):
            Rm[i, 2 * i:2 * i + 3] = [0.25, 0.5, 0.25]   # full weighting
        Pm = 2 * Rm.T                                     # linear interpolation
        Ac = Rm @ A @ Pm
        xs = np.arange(1, n + 1) / (n + 1)
        xc = xs[1::2]
        w = 2 / 3
        S = np.eye(n) - w * A / 2
        rng = np.random.default_rng(3)
        e = 0.5 * np.sin(2 * np.pi * xs) + 0.3 * np.sin(5 * np.pi * xs) + 0.3 * rng.standard_normal(n)
        e *= 1.4 / np.abs(e).max()   # keep the start inside the plot; every step is linear, so the ratios do not change
        en = lambda v: np.sqrt(v @ A @ v)
        e0n = en(e)
        self.add(header("One two-grid V-cycle on the error", "1D Laplacian, 63 fine points, 31 coarse points (computed)"))
        c2p, ax = make_plot_axes((-6.0, -2.3), 7.6, 4.4, (0, 1), (-1.5, 1.5), [0, 0.5, 1], [-1, 0, 1], x_label="x",
                                 y_label="error e", x_label_buff=0.58)
        self.add(ax)
        curve = VMobject(color=BLUE, stroke_width=3).set_points_as_corners([c2p(a, b) for a, b in zip(xs, e)])
        self.add(curve)
        pc = np.array([4.4, -0.1, 0])
        self.add(rounded_panel(pc, 4.4, 4.6))
        status = VGroup(M("start: random error", 18, INK), M(f"‖e‖<sub>K</sub> / ‖e₀‖<sub>K</sub> = 1.000", 17, MUTED)).arrange(DOWN, buff=0.2).move_to(pc)
        self.add(status)

        def step(label, new_e, extra=None, coarse=None):
            nonlocal status, curve
            new_curve = VMobject(color=BLUE, stroke_width=3).set_points_as_corners([c2p(a, b) for a, b in zip(xs, new_e)])
            lines = [M(label[0], 18, INK, BOLD)] + [M(t, 16, INK) for t in label[1:]] + \
                    [M(f"‖e‖<sub>K</sub> / ‖e₀‖<sub>K</sub> = {en(new_e) / e0n:.3f}", 17, MUTED)]
            new_status = VGroup(*lines).arrange(DOWN, buff=0.16).move_to(pc)
            anims = [Transform(curve, new_curve), FadeOut(status), FadeIn(new_status)]
            self.play(*anims, run_time=1.2)
            status = new_status
            self.wait(3.6)  # read the step before the next one replaces it

        self.wait(2.5)  # show the starting error before the first smoothing step
        e1 = e.copy()
        for _ in range(3):
            e1 = S @ e1
        step(["1. pre-smooth", "3 Jacobi sweeps on the fine grid", "remove the jagged part"], e1)
        r = A @ e1                      # residual of the error equation (r = A e)
        rc = Rm @ r
        ec = np.linalg.solve(Ac, rc)
        dots = VGroup(*[Dot(c2p(a, b), radius=0.05, color=ORANGE) for a, b in zip(xc, ec)])
        lab = M("coarse-grid correction (orange dots)", 16, ORANGE).move_to(c2p(0.5, 1.35))
        self.play(FadeIn(dots), FadeIn(lab), FadeOut(status),
                  FadeIn(new := VGroup(M("2. restrict and solve coarse", 18, INK, BOLD),
                                       M("residual → 31 points;", 16, INK),
                                       M("the smooth error is solved there", 16, INK),
                                       M("exactly, on half as many points", 16, INK)).arrange(DOWN, buff=0.16).move_to(pc)),
                  run_time=1.2)
        status = new
        self.wait(4.8)
        e2 = e1 - Pm @ ec
        self.play(FadeOut(dots), FadeOut(lab), run_time=0.4)
        step(["3. prolong and correct", "interpolate the correction to", "the fine grid and subtract it"], e2)
        e3 = e2.copy()
        for _ in range(3):
            e3 = S @ e3
        step(["4. post-smooth", "3 more Jacobi sweeps clean up", "interpolation wiggles"], e3)
        e4 = e.copy()
        for _ in range(26):
            e4 = S @ e4
        self.play(FadeOut(status), FadeIn(fin := VGroup(
            M("One V-cycle", 18, INK, BOLD),
            M(f"error reduced to {en(e3) / e0n:.3f} of the start", 16, INK),
            M(f"26 Jacobi sweeps instead: {en(e4) / e0n:.3f}", 16, MUTED),
            M("Recursing on the coarse solve gives", 16, INK),
            M("multigrid: O(n) work per cycle,", 16, INK),
            M("mesh-independent convergence.", 16, INK)).arrange(DOWN, buff=0.14).move_to(pc)), run_time=1)
        self.wait(9.5)


class VCycleStatic(Scene):
    """The steps of VCycle side by side: one small plot of the error per step."""

    def construct(self):
        self.camera.background_color = BG
        n = 63
        A = _tridiag(n)
        nc = 31
        Rm = np.zeros((nc, n))
        for i in range(nc):
            Rm[i, 2 * i:2 * i + 3] = [0.25, 0.5, 0.25]   # full weighting
        Pm = 2 * Rm.T                                     # linear interpolation
        Ac = Rm @ A @ Pm
        xs = np.arange(1, n + 1) / (n + 1)
        xc = xs[1::2]
        S = np.eye(n) - (2 / 3) * A / 2
        rng = np.random.default_rng(3)
        e = 0.5 * np.sin(2 * np.pi * xs) + 0.3 * np.sin(5 * np.pi * xs) + 0.3 * rng.standard_normal(n)
        e *= 1.4 / np.abs(e).max()
        en = lambda v: np.sqrt(v @ A @ v)
        e0n = en(e)
        e1 = e.copy()
        for _ in range(3):
            e1 = S @ e1
        ec = np.linalg.solve(Ac, Rm @ (A @ e1))
        e2 = e1 - Pm @ ec
        e3 = e2.copy()
        for _ in range(3):
            e3 = S @ e3
        e4 = e.copy()
        for _ in range(26):
            e4 = S @ e4

        W, H = 4.6, 3.3

        def plot(cx, cy, title, sub, err, dots=None):
            g = Group(rounded_panel([cx, cy], W, H))
            c2p, ax = make_plot_axes((cx - W / 2 + 0.55, cy - H / 2 + 0.45), W - 0.85, H - 1.45, (0, 1), (-1.5, 1.5),
                                     [0, 1], [-1, 0, 1], tick_font=17)
            g.add(ax, VMobject(color=BLUE, stroke_width=3).set_points_as_corners([c2p(a, b) for a, b in zip(xs, err)]))
            g.add(M("<i>x</i>", 18, MUTED).next_to(c2p(1, -1.5), RIGHT, buff=0.08))   # position along the bar
            if dots is not None:
                g.add(*[Dot(c2p(a, b), radius=0.045, color=ORANGE) for a, b in zip(xc, dots)])
            g.add(T(title, 21, INK, BOLD).move_to([cx, cy + H / 2 - 0.3, 0]),
                  M(sub, 18, ORANGE if dots is not None else MUTED).move_to([cx, cy + H / 2 - 0.66, 0]))
            return g

        ratio = lambda v: f"‖e‖<sub>K</sub> / ‖e₀‖<sub>K</sub> = {en(v) / e0n:.3f}"
        dx, dy = W + 0.3, H + 0.3
        panels = Group(
            plot(-dx, dy / 2, "start: random error", ratio(e), e),
            plot(0, dy / 2, "1 · pre-smooth (3 sweeps)", ratio(e1), e1),
            plot(dx, dy / 2, "2 · restrict and solve coarse", "coarse correction on 31 points", e1, ec),
            plot(-dx, -dy / 2, "3 · prolong and correct", ratio(e2), e2),
            plot(0, -dy / 2, "4 · post-smooth (3 sweeps)", ratio(e3), e3),
        )
        box = Group(rounded_panel([dx, -dy / 2], W, H, fill=GREEN_BG, stroke=GREEN_STROKE))
        box.add(VGroup(
            M("One V-cycle", 22, INK, BOLD),
            M(f"error → {en(e3) / e0n:.3f} of the start", 19, INK),
            M(f"26 Jacobi sweeps: {en(e4) / e0n:.3f}", 19, MUTED),
            M("Recursing on the coarse solve", 19, INK),
            M("gives multigrid: O(n) work per", 19, INK),
            M("cycle, mesh-independent rate.", 19, INK)).arrange(DOWN, buff=0.13).move_to([dx, -dy / 2, 0]))
        head = header("One two-grid V-cycle on the error", "1D Laplacian, 63 fine points, 31 coarse points (computed)")
        grid = Group(panels, box)
        head.next_to(grid, UP, buff=0.3)
        allg = Group(head, grid)
        allg.scale(min(config.frame_width / (allg.width + 0.4), config.frame_height / (allg.height + 0.4))).move_to(ORIGIN)
        self.add(allg)


class ChebyshevPolynomials(Scene):
    """Scaled Chebyshev polynomials q_k on [alpha, beta] and a clustered spectrum."""

    def construct(self):
        self.camera.background_color = BG
        a, b = 1.0, 10.0
        self.add(header("The CG error polynomial picture",
                        "Scaled Chebyshev polynomials q<sub>k</sub>(λ) with q<sub>k</sub>(0) = 1, on [α, β] = [1, 10] (κ = 10)"))
        c2p, ax = make_plot_axes((-6.0, -2.3), 7.8, 4.5, (0, 10.5), (-1.05, 1.05), [0, 1, 2, 4, 6, 8, 10], [-1, -0.5, 0, 0.5, 1],
                                 x_label="eigenvalue λ", y_label="error factor")
        self.add(ax)
        self.add(Rectangle(width=c2p(b, 0)[0] - c2p(a, 0)[0], height=4.5, stroke_width=0, fill_color=BLUE, fill_opacity=0.06)
                 .move_to([(c2p(a, 0)[0] + c2p(b, 0)[0]) / 2, -2.3 + 2.25, 0]))
        self.add(dashed_segment(c2p, 0, 0, 10.5, 0))
        self.add(TL(r"shaded: the eigenvalues of $A$ lie in $[1,10]$", 16, BLUE).move_to(c2p(5.5, -0.85)))
        cols = [GRID, PURPLE, TEAL, ORANGE, BLUE]
        lam = np.linspace(0, 10.5, 400)
        rows = []
        for k, col in zip(range(1, 6), cols):
            Tk = lambda z: np.cos(k * np.arccos(np.clip(z, -1, 1))) if np.all(np.abs(z) <= 1) else np.cosh(k * np.arccosh(np.abs(z))) * np.sign(z) ** k
            def q(l):
                z = (2 * l - (a + b)) / (b - a)
                num = np.array([Tk(np.array([zz])).item() for zz in np.atleast_1d(z)])
                return num / Tk(np.array([-(a + b) / (b - a)])).item()
            vals = q(lam)
            keep = vals > -0.6
            pts = [c2p(x, max(-1.05, min(1.05, y))) for x, y in zip(lam, vals)]
            self.add(VMobject(color=col, stroke_width=3).set_points_as_corners(pts))
            mx = np.abs(q(np.linspace(a, b, 400))).max()
            rows.append(legend_row(f"k = {k}: max |q<sub>k</sub>| = {mx:.3f}", col, font_size=15))
        pc = np.array([4.75, -0.1, 0])
        self.add(rounded_panel(pc, 3.9, 4.5))
        self.add(VGroup(legend_block(rows, (0, 0)),
                        M("After k CG steps every error", 15, INK), M("component is multiplied by", 15, INK),
                        M("q<sub>k</sub>(λ<sub>i</sub>). The bound 2γ<sup>k</sup> with", 15, INK),
                        M(f"γ = (√κ−1)/(√κ+1) = {(np.sqrt(10) - 1) / (np.sqrt(10) + 1):.3f}", 15, INK),
                        M("is the max over [1, 10].", 15, INK),
                        M("A clustered spectrum needs", 15, MUTED), M("a root near each cluster only.", 15, MUTED))
                 .arrange(DOWN, buff=0.1).move_to(pc))


class KrylovSubspace(Scene):
    """CG iterates live in growing Krylov subspaces (3x3 example, computed)."""

    def construct(self):
        self.camera.background_color = BG
        K = np.diag([1.0, 4.0, 10.0])
        f = np.ones(3)
        us = np.linalg.solve(K, f)
        # CG from u0 = 0
        u = np.zeros(3); r = f.copy(); p = r.copy(); its = [u.copy()]
        for _ in range(3):
            a = r @ r / (p @ K @ p); u = u + a * p; rn = r - a * K @ p
            p = rn + (rn @ rn) / (r @ r) * p; r = rn; its.append(u.copy())
        r0, Kr0 = f, K @ f
        self.add(header("CG searches growing Krylov subspaces",
                        "K = diag(1, 4, 10), f = (1, 1, 1), u₀ = 0: u₁ ∈ span{r₀}, u₂ ∈ span{r₀, Kr₀}, u₃ = u*"))
        nrm = np.cross(r0, Kr0); nrm /= np.linalg.norm(nrm)
        d = nrm + 0.9 * np.array([0.3, 0.2, 1.0]); d /= np.linalg.norm(d)   # view: plane seen obliquely
        up = np.array([0, 0, 1.0]) - d[2] * d; up /= np.linalg.norm(up)
        right = np.cross(up, d)
        P = np.stack([right, up])
        org, sc = np.array([-3.4, -0.7, 0]), 3.4

        def pt(v):
            q = P @ v
            return org + sc * np.array([q[0], q[1], 0])

        for e, lab in zip(np.eye(3), ("x₁", "x₂", "x₃")):
            pass
        # plane span{r0, Kr0}
        a1 = r0 / np.linalg.norm(r0)
        b1 = Kr0 - (Kr0 @ a1) * a1; b1 /= np.linalg.norm(b1)
        s = 1.0
        corners = [pt(s * (i * a1 + j * b1)) for i, j in ((-0.15, -0.5), (1.3, -0.5), (1.3, 0.35), (-0.15, 0.35))]
        self.add(Polygon(*corners, stroke_color=TEAL, stroke_width=1.5, fill_color=TEAL, fill_opacity=0.12))
        self.add(M("span{r₀, Kr₀}", 16, TEAL).move_to(corners[2] + np.array([0.3, 0.2, 0])))
        self.add(DashedLine(pt(-0.15 * a1), pt(1.3 * a1), color=PURPLE, stroke_width=2))
        self.add(M("span{r₀}", 16, PURPLE).next_to(pt(1.3 * a1), RIGHT, buff=0.1))
        self.add(arrow(pt(0 * r0), pt(0.5 * r0), INK, 3.5, 0.14), M("r₀ = f (scaled)", 15, INK).next_to(pt(0.5 * r0), DR, buff=0.08))
        self.add(arrow(pt(0 * r0), pt(0.06 * Kr0), ORANGE, 3.5, 0.14), M("Kr₀ (scaled)", 15, ORANGE).next_to(pt(0.06 * Kr0), LEFT, buff=0.12).shift(UP * 0.16))
        cols = [INK, PURPLE, TEAL, ROSE]
        for k, (v, col) in enumerate(zip(its, cols)):
            self.add(Dot(pt(v), radius=0.08, color=col),
                     M(f"u{['₀', '₁', '₂', '₃'][k]}", 17, col).next_to(pt(v), [UL, DOWN, RIGHT, RIGHT][k], buff=0.1))
        self.add(VGroup(M("u₃ = u* lies off the plane:", 14, ROSE),
                        M("it needs the third direction K²r₀", 14, ROSE)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
                 .next_to(pt(us), DOWN, buff=0.2))
        Pi = lambda v: 0.5 * v @ K @ v - f @ v
        pc = np.array([4.4, -0.3, 0])
        self.add(rounded_panel(pc, 4.4, 4.6))
        self.add(VGroup(
            M("<b>Energy Π at each iterate</b>", 18),
            *[M(f"Π(u{['₀', '₁', '₂', '₃'][k]}) = {Pi(v):+.4f}", 17, cols[k]) for k, v in enumerate(its)],
            M("u<sub>k</sub> minimizes Π over", 14, MUTED),
            M("u₀ + span{r₀, …, K<sup>k−1</sup>r₀}.", 14, MUTED),
            M("The subspaces grow by one dimension", 14, MUTED),
            M("per step, so CG finishes in n = 3 steps.", 14, MUTED),
        ).arrange(DOWN, buff=0.14).move_to(pc))
        err = np.linalg.norm(its[3] - us)
        assert err < 1e-10, err


def _log_axes(origin, w, h, xr, yr, xlabel, ylabel, xstep=1, ystep=1):
    """Log-log axes: xr, yr are (lo, hi) decades."""
    xt = list(range(xr[0], xr[1] + 1, xstep))
    yt = list(range(yr[0], yr[1] + 1, ystep))
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return make_plot_axes(origin, w, h, xr, yr, xt, yt, [f"10{str(v).translate(sup)}" for v in xt],
                          [f"10{str(v).translate(sup)}" for v in yt], x_label=xlabel, y_label=ylabel)


class SolverScaling(Scene):
    """Measured storage and time of dense inverse, sparse factorization and CG (scalar Laplacian)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load_data()["scaling"]
        self.add(header("Why not just invert K? Measured storage and time",
                        "Scalar Laplacian on 2D and 3D grids, SciPy, one thread, best of 3 runs"))
        c2p, ax = _log_axes((-5.6, -1.9), 4.9, 3.8, (1, 6), (2, 10), "number of unknowns n", "stored numbers")
        self.add(ax, T("Storage", 20, INK, BOLD).move_to([-3.15, 2.2, 0]))
        c2q, ax2 = _log_axes((1.3, -1.9), 4.9, 3.8, (1, 6), (-5, 2), "number of unknowns n", "seconds")
        self.add(ax2, T("Time", 20, INK, BOLD).move_to([3.75, 2.2, 0]))

        def line(c2, pts, col, dashed=False):
            pts = [c2(np.log10(x), np.log10(y)) for x, y in pts if y and y > 0]
            m = VMobject(color=col, stroke_width=3).set_points_as_corners(pts)
            g = VGroup(DashedVMobject(m, num_dashes=24) if dashed else m)
            for p in pts:
                g.add(Dot(p, radius=0.045, color=col))
            return g

        for key, dash in (("2d", False), ("3d", True)):
            rows = d[key]
            self.add(line(c2p, [(r["n"], r["dense"]) for r in rows if r["n"] <= 1e6], ROSE, dash))
            self.add(line(c2p, [(r["n"], r["nnzL"]) for r in rows], PURPLE, dash))
            self.add(line(c2p, [(r["n"], r["cg_mem"]) for r in rows], TEAL, dash))
            self.add(line(c2q, [(r["n"], r["t_dense"]) for r in rows if r["t_dense"]], ROSE, dash))
            self.add(line(c2q, [(r["n"], r["t_lu"]) for r in rows], PURPLE, dash))
            self.add(line(c2q, [(r["n"], r["t_cg"]) for r in rows], TEAL, dash))
        self.add(VGroup(legend_row("dense inverse (n² numbers)", ROSE, font_size=13),
                        legend_row("sparse factor (fill-in)", PURPLE, font_size=13),
                        legend_row("CG: matrix + 4 vectors", TEAL, font_size=13),
                        M("solid: 2D grid, dashed: 3D grid", 13, MUTED)).arrange(RIGHT, buff=0.35).move_to([0, -3.2, 0]))
        r2, r3 = d["2d"][-1], d["3d"][-1]
        self.add(M(f"Largest 3D case (n = {r3['n']:,}): factor {r3['nnzL'] / r3['nnzA']:.0f}× the nonzeros of K, "
                   f"dense inverse {r3['dense'] / r3['nnzA']:,.0f}×.", 15, MUTED).move_to([0, -3.65, 0]))


class FillInElimination(Scene):
    """Cholesky elimination column by column: natural order vs nested dissection (symbolic, computed)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load_data()["fill"]
        n = d["n"]
        N = n * n
        self.add(header("Where fill-in comes from: eliminating one column at a time",
                        f"{n}×{n} grid Laplacian ({N} unknowns); gray = nonzeros of K, purple = new nonzeros (fill) in L"))
        side = 4.6
        s = side / N
        centers = {"natural": np.array([-3.4, -0.4, 0]), "nd": np.array([3.4, -0.4, 0])}
        titles = {"natural": "row-by-row (natural) order", "nd": "nested-dissection order"}
        counters = {}
        fills = {}
        for key, c in centers.items():
            self.add(Square(side_length=side, color=GRID, stroke_width=1.5).move_to(c))
            x0, y0 = c[0] - side / 2, c[1] + side / 2
            for i, j in d[key]["orig"]:
                self.add(Square(side_length=s * 0.95, stroke_width=0, fill_color=MUTED, fill_opacity=0.55)
                         .move_to([x0 + (j + 0.5) * s, y0 - (i + 0.5) * s, 0]))
            for k in range(N):
                self.add(Square(side_length=s * 0.95, stroke_width=0, fill_color=INK, fill_opacity=0.8)
                         .move_to([x0 + (k + 0.5) * s, y0 - (k + 0.5) * s, 0]))
            self.add(T(titles[key], 19, INK, BOLD).move_to(c + np.array([0, side / 2 + 0.3, 0])))
            byk = {}
            for i, j, st in d[key]["fill"]:
                byk.setdefault(st, []).append((i, j))
            fills[key] = (byk, x0, y0)
            counters[key] = ValueTracker(0)
            ctr = counters[key]
            self.add(always_redraw(lambda c=c, ctr=ctr: M(f"fill so far: {int(ctr.get_value())}", 17, PURPLE)
                                   .move_to(c + np.array([0, -side / 2 - 0.3, 0]))))
        tot = {k: len(d[k]["fill"]) for k in centers}
        steps = list(range(N))
        chunk = 4
        self.wait(2.0)  # let the reader take in the two empty patterns first
        # one panel at a time: the whole natural-order elimination, then nested dissection
        for key in centers:
            byk, x0, y0 = fills[key]
            for k0 in range(0, N, chunk):
                new = VGroup(*[Square(side_length=s * 0.95, stroke_width=0, fill_color=PURPLE, fill_opacity=1)
                               .move_to([x0 + (j + 0.5) * s, y0 - (i + 0.5) * s, 0])
                               for kk in steps[k0:k0 + chunk] for i, j in byk.get(kk, [])])
                cnt = sum(len(byk.get(kk, [])) for kk in steps[:k0 + chunk])
                if len(new):
                    self.play(FadeIn(new), run_time=0.3)
                # the counter updates after the new fill has appeared
                self.play(counters[key].animate.set_value(cnt), run_time=0.15)
            self.wait(1.5)
        self.play(FadeIn(M(f"Same matrix, same solution. Natural order: {tot['natural']} fill entries; "
                           f"nested dissection: {tot['nd']} ({100 * (1 - tot['nd'] / tot['natural']):.0f}% fewer).",
                           17, INK).move_to([0, -3.35, 0])), run_time=0.8)
        self.wait(6.5)


class MeasuredSpectrum(Scene):
    """Eigenvalues of a computed SIMP stiffness matrix, unpreconditioned, Jacobi, IC(0)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load_data()["spectrum"]
        self.add(header("The spectrum of a real SIMP stiffness matrix",
                        "Computed 30×16 cantilever design (p = 3); all eigenvalues of K, D⁻¹ᐟ²KD⁻¹ᐟ² (Jacobi) and L⁻¹KL⁻ᵀ (IC(0))"))
        rows = [("1e-09", "x<sub>min</sub> = 10⁻⁹"), ("0.001", "x<sub>min</sub> = 10⁻³")]
        kinds = [("K", "no preconditioner", ROSE), ("jacobi", "Jacobi", ORANGE), ("ic0", "IC(0)", TEAL)]
        c2p, ax = make_plot_axes((-5.2, -2.35), 8.2, 4.75, (-11, 1), (0, 6), list(range(-10, 2, 2)), [],
                                 [f"10{str(v).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}" for v in range(-10, 2, 2)],
                                 [], x_label="eigenvalue (log scale)", y_label=" ")
        self.add(ax)
        rng = np.random.default_rng(0)
        y = 5.4
        for key, lab in rows:
            for kname, klab, col in kinds:
                lam = np.array(d[key][kname])
                lam = lam[lam > 0]
                kap = lam.max() / lam.min()
                ys = y + 0.18 * (rng.random(len(lam)) - 0.5)
                for v, yy in zip(lam, ys):
                    self.add(Dot(c2p(np.log10(v), yy), radius=0.028, color=col, fill_opacity=0.55))
                self.add(M(f"{klab}: κ = {kap:.1e}", 14, col).next_to(c2p(1, y), RIGHT, buff=0.15))
                y -= 0.75
            self.add(M(lab, 16, INK, BOLD).next_to(c2p(-11, y + 1.5), LEFT, buff=0.15))
            y -= 0.5
        self.add(M("Each dot is one eigenvalue (jittered vertically). Without preconditioning the void elements put "
                   "a cloud of tiny eigenvalues", 14, MUTED).move_to([0, -3.48, 0]))
        self.add(M("far below the solid ones; Jacobi rescales them back into the main band.", 14, MUTED).move_to([0, -3.75, 0]))


class ResidualVsEnergy(Scene):
    """CG history on a SIMP matrix: residual norm vs energy-norm error vs compliance error."""

    def construct(self):
        self.camera.background_color = BG
        d = _load_data()["resid"]
        h = np.array(d["hist"])
        it = np.arange(1, len(h) + 1)
        self.add(header("The residual is a poor guide to the error that matters",
                        f"Unpreconditioned CG on a computed 60×30 SIMP cantilever (x<sub>min</sub> = 10⁻⁶), relative to the start"))
        lo = int(np.floor(np.log10(max(h.min(), 1e-16))))
        c2p, ax = make_plot_axes((-5.8, -2.4), 8.0, 4.7, (0, len(h)), (lo, 0.5),
                                 [int(v) for v in np.linspace(0, len(h), 5)], list(range(lo, 1, 2)),
                                 None, [f"10{str(v).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}" for v in range(lo, 1, 2)],
                                 x_label="CG iteration", y_label="relative size")
        self.add(ax)
        for col_i, col in ((0, ROSE), (1, BLUE), (2, TEAL)):
            v = np.maximum(h[:, col_i], 10.0 ** lo)
            pts = [c2p(i, np.log10(y)) for i, y in zip(it[::max(1, len(h) // 400)], v[::max(1, len(h) // 400)])]
            self.add(VMobject(color=col, stroke_width=3).set_points_as_corners(pts))
        # first iteration where the residual is below 1e-3, and the other errors there
        k6 = int(np.argmax(h[:, 0] < 1e-3))
        kend = len(h) - 1
        self.add(DashedLine(c2p(k6, lo), c2p(k6, 0.3), color=MUTED, stroke_width=2))
        pc = np.array([4.8, -0.1, 0])
        self.add(rounded_panel(pc, 3.8, 4.6))
        self.add(VGroup(
            M(f"<b>Iteration {k6 + 1}</b> (dashed line)", 16),
            M(f"residual first below 10⁻³: {h[k6, 0]:.1e}", 14, ROSE),
            M(f"energy error: {h[k6, 1]:.1e}", 14, BLUE),
            M(f"<b>Iteration {kend + 1}</b>", 16),
            M(f"residual is back up: {h[kend, 0]:.1e}", 14, ROSE),
            M(f"energy error still falls: {h[kend, 1]:.1e}", 14, BLUE),
            M("CG minimizes the energy error,", 13, MUTED), M("so blue never rises; ‖r‖ = ‖Ke‖", 13, MUTED),
            M("weights the error by K twice", 13, MUTED), M("and jumps around.", 13, MUTED),
        ).arrange(DOWN, buff=0.12).move_to(pc))
        self.add(legend_block([legend_row("residual ‖r<sub>k</sub>‖ / ‖f‖", ROSE, font_size=15),
                               legend_row("energy-norm error", BLUE, font_size=15),
                               legend_row("compliance error |c<sub>k</sub> − c| / c", TEAL, font_size=15)], (-3.45, -1.4)))


class CGIterationsMesh(Scene):
    """Measured CG iterations vs mesh size for the cantilever, unpreconditioned and Jacobi."""

    def construct(self):
        self.camera.background_color = BG
        rows = _load_data()["iters"]
        self.add(header("Measured CG iterations as the mesh is refined",
                        "Cantilever 2N×N, relative residual 10⁻⁸, SciPy CG; solid design and a computed SIMP design (x<sub>min</sub> = 10⁻³)"))
        ns = [r["nely"] for r in rows]
        sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        c2p, ax = make_plot_axes((-5.6, -2.4), 7.6, 4.7, (np.log10(ns[0]) - 0.1, np.log10(ns[-1]) + 0.1), (1, 4),
                                 [np.log10(v) for v in ns], [1, 2, 3, 4], [str(v) for v in ns],
                                 [f"10{str(v).translate(sup)}" for v in range(1, 5)],
                                 x_label="N (elements across the depth)", y_label="iterations")
        self.add(ax)
        styles = [("none", "no preconditioner", ROSE), ("jacobi", "Jacobi", ORANGE)]
        for design, dashed in (("simp", False), ("solid", True)):
            for p, lab, col in styles:
                pts = [c2p(np.log10(r["nely"]), np.log10(r[f"{design}_{p}"])) for r in rows]
                m = VMobject(color=col, stroke_width=3).set_points_as_corners(pts)
                self.add(DashedVMobject(m, num_dashes=20) if dashed else m, *[Dot(q, radius=0.05, color=col) for q in pts])
        # reference slope 1: iterations proportional to N (sqrt(kappa) ~ 1/h)
        a, b = rows[0], rows[-1]
        y0 = np.log10(a["simp_jacobi"]) - 0.35
        self.add(DashedLine(c2p(np.log10(ns[0]), y0), c2p(np.log10(ns[-1]), y0 + np.log10(ns[-1] / ns[0])), color=MUTED, stroke_width=2),
                 M("reference slope 1: iterations ∝ N", 13, MUTED).next_to(c2p(np.log10(ns[0]), y0), DOWN, buff=0.15, aligned_edge=LEFT))
        pc = np.array([4.8, -0.1, 0])
        self.add(rounded_panel(pc, 3.8, 4.6))
        self.add(VGroup(
            legend_block([legend_row(lab, col, font_size=14) for _, lab, col in styles] +
                         [legend_row("solid line: SIMP design", MUTED, font_size=14),
                          legend_row("dashed: solid design", MUTED, dashed=True, font_size=14)], (0, 0)),
            M(f"N = {b['nely']}, SIMP design:", 14, INK),
            M(f"{b['simp_none']:,} iterations → {b['simp_jacobi']:,} with Jacobi", 14, INK),
            M(f"N = {b['nely']}, solid design:", 14, INK),
            M(f"{b['solid_none']:,} → {b['solid_jacobi']:,} (no gain)", 14, INK),
            M("Jacobi removes the void/solid", 13, MUTED), M("contrast; neither removes the", 13, MUTED),
            M("growth with N (needs multigrid).", 13, MUTED),
        ).arrange(DOWN, buff=0.12).move_to(pc))
