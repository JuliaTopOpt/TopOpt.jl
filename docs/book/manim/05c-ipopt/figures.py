"""Static Manim figures for Chapter 12, "Optimizers: Interior-Point Methods (Ipopt)"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def barrier_minimizer(mu, lo=1e-4, hi=0.999, iters=100):
    # Solve (x - 1) - mu/x + mu/(1 - x) = 0 on (0, 1), where the objective is
    # 0.5 (x - 1)^2 and the bounds are x >= 0 and x <= 1.
    def deriv(x):
        return (x - 1.0) - mu / x + mu / (1.0 - x)

    a, b = lo, hi
    for _ in range(iters):
        m = 0.5 * (a + b)
        if deriv(m) < 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


# ---------------------------------------------------------------------------
# 1. Log barrier and central path
# ---------------------------------------------------------------------------


class InteriorPointBarrier(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Log barrier keeps iterates strictly inside the bounds",
            "min ½(x − 1)² on 0 ≤ x ≤ 1 via the barrier objective ½(x − 1)² − μ log x − μ log(1 − x); every minimizer is interior",
        )

        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: barrier objective curves ----
        ltitle = T("Barrier objective", 21, INK, BOLD).move_to([-3.52, 1.55, 0])

        def phi(x, mu):
            return 0.5 * (x - 1.0) ** 2 - mu * np.log(x) - mu * np.log(1.0 - x)

        c2p_l, axes_l = make_plot_axes(
            origin=(-5.92, -1.95),
            width=4.60,
            height=3.00,
            xlim=(0, 1),
            ylim=(0, 1.05),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            x_label="design x with bounds 0 and 1",
            y_label="barrier objective",
            label_font=16.5,
            tick_font=14,
            x_label_buff=0.50,
            y_label_buff=0.70,
        )
        mus = [(0.1, TEAL), (0.03, PURPLE), (0.01, ROSE)]
        curves_l = VGroup()
        dots_l = VGroup()
        for mu, col in mus:
            curves_l.add(plot_curve(c2p_l, lambda x, mu=mu: phi(x, mu), (0.04, 0.96), col, stroke_width=4.0))
            xm = barrier_minimizer(mu)
            dots_l.add(Dot(c2p_l(xm, phi(xm, mu)), color=col, radius=0.07).set_stroke(BG, width=1.2))

        leg_l = legend_block(
            [
                legend_row(M("μ = 0.1", 15, INK), TEAL, sample_width=0.36),
                legend_row(M("μ = 0.03", 15, INK), PURPLE, sample_width=0.36),
                legend_row(M("μ = 0.01", 15, INK), ROSE, sample_width=0.36),
            ],
            center=c2p_l(0.75, 0.79),
            buff=0.09,
        )

        # ---- Right: central path ----
        rtitle = T("Central path", 21, INK, BOLD).move_to([3.52, 1.55, 0])

        c2p_r, axes_r = make_plot_axes(
            origin=(1.42, -1.95),
            width=4.55,
            height=3.00,
            xlim=(0.5, 1.03),
            ylim=(-3, 0),
            xticks=[0.5, 0.75, 1],
            yticks=[-3, -2, -1, 0],
            ytick_labels=["10⁻³", "10⁻²", "10⁻¹", "1"],
            x_label="barrier minimizer x<sub>μ</sub>",
            y_label="barrier parameter μ",
            label_font=16.5,
            tick_font=14,
            x_label_buff=0.50,
            y_label_buff=0.82,
        )
        path = ParametricFunction(
            lambda s: c2p_r(barrier_minimizer(10.0**s), s),
            t_range=[-3, 0],
            color=BLUE,
            stroke_width=4.4,
        )
        bound_line = DashedLine(
            c2p_r(1.0, -3),
            c2p_r(1.0, 0),
            color=MUTED,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        bound_lab = T("bound u = 1", 14.5, MUTED, BOLD).next_to(c2p_r(1.0, -0.10), LEFT, buff=0.14)
        path_dots = VGroup()
        for mu, col in mus:
            s = float(np.log10(mu))
            xm = barrier_minimizer(mu)
            path_dots.add(Dot(c2p_r(xm, s), color=col, radius=0.065).set_stroke(BG, width=1.1))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            axes_l,
            curves_l,
            dots_l,
            leg_l,
            rtitle,
            axes_r,
            path,
            bound_line,
            bound_lab,
            path_dots,
        )


# ---------------------------------------------------------------------------
# 2. Newton system reduction
# ---------------------------------------------------------------------------


class NewtonSystemReduction(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Reducing the primal-dual Newton system",
            "Eliminating the bound-multiplier steps yields a symmetric 2×2 saddle-point system",
        )

        def matrix_grid(center, entries, tile_w, tile_h, gap=0.08, font=15.0, row_fills=None, row_strokes=None):
            rows = len(entries)
            cols = len(entries[0])
            group = VGroup()
            for r in range(rows):
                for c in range(cols):
                    x = center[0] + (c - (cols - 1) / 2) * (tile_w + gap)
                    y = center[1] + ((rows - 1) / 2 - r) * (tile_h + gap)
                    fill = PANEL if row_fills is None else row_fills[r]
                    stroke = PANEL_STROKE if row_strokes is None else row_strokes[r]
                    tile = RoundedRectangle(
                        width=tile_w,
                        height=tile_h,
                        corner_radius=0.09,
                        fill_color=fill,
                        fill_opacity=1,
                        stroke_color=stroke,
                        stroke_width=1.5,
                    ).move_to([x, y, 0])
                    group.add(tile, M(entries[r][c], font, INK).move_to([x, y, 0]))
            return group

        # ---- Left 4x4 matrix ----
        l_entries = [
            ["W<sub>k</sub>+δ<sub>w</sub>I", "A<sub>k</sub><sup>T</sup>", "−I<sub>l</sub>", "+I<sub>u</sub>"],
            ["A<sub>k</sub>", "−δ<sub>c</sub>I", "0", "0"],
            ["Z<sub>l,k</sub>", "0", "X<sub>l,k</sub>", "0"],
            ["−Z<sub>u,k</sub>", "0", "0", "X<sub>u,k</sub>"],
        ]
        left_fills = ["#EFF6FF", "#EFF6FF", AMBER_BG, AMBER_BG]
        left_strokes = ["#BFDBFE", "#BFDBFE", AMBER_STROKE, AMBER_STROKE]
        lcenter = (-4.25, -0.45, 0)
        lgrid = matrix_grid(lcenter, l_entries, 1.26, 0.66, row_fills=left_fills, row_strokes=left_strokes, font=15)

        ltitle = T("4×4 Newton system", 20, INK, BOLD).move_to([-4.25, 1.63, 0])
        col_labels_l = VGroup()
        for c, lab in enumerate(
            ["d<sub>k</sub><sup>x</sup>", "d<sub>k</sub><sup>λ</sup>", "d<sub>k</sub><sup>z<sub>l</sub></sup>", "d<sub>k</sub><sup>z<sub>u</sub></sup>"]
        ):
            x = lcenter[0] + (c - 1.5) * 1.34
            col_labels_l.add(M(lab, 15.5, MUTED, BOLD).move_to([x, 1.25, 0]))

        # ---- Arrow ----
        elim_arrow = arrow([-1.45, -0.45, 0], [1.40, -0.45, 0], color=BLUE, stroke_width=4.2, tip_length=0.17)
        elim_top = M("eliminate d<sup>z</sup>", 18, BLUE, BOLD).next_to(elim_arrow, UP, buff=0.18)
        elim_bot = M("using X<sub>l,k</sub><sup>−1</sup>, X<sub>u,k</sub><sup>−1</sup>", 15.5, BLUE).next_to(
            elim_arrow, DOWN, buff=0.18
        )

        # ---- Right 2x2 matrix ----
        r_entries = [
            [r"$W_k+\delta_w I+\Sigma_k$", "A<sub>k</sub><sup>T</sup>"],
            ["A<sub>k</sub>", "−δ<sub>c</sub>I"],
        ]
        rcenter = (3.85, -0.45, 0)
        rgrid = matrix_grid(
            rcenter,
            r_entries,
            2.08,
            0.86,
            gap=0.10,
            row_fills=["#EFF6FF", "#EFF6FF"],
            row_strokes=["#BFDBFE", "#BFDBFE"],
            font=17,
        )
        rtitle = T("2×2 reduced system", 20, INK, BOLD).move_to([3.85, 1.63, 0])
        col_labels_r = VGroup()
        for c, lab in enumerate(["d<sub>k</sub><sup>x</sup>", "d<sub>k</sub><sup>λ</sup>"]):
            x = rcenter[0] + (c - 0.5) * 2.18
            col_labels_r.add(M(lab, 15.5, MUTED, BOLD).move_to([x, 1.05, 0]))

        sigma_note = M(
            r"$\Sigma_k = X_{l,k}^{-1}Z_{l,k} + X_{u,k}^{-1}Z_{u,k}$",
            17,
            INK,
            BOLD,
        ).move_to([3.85, -1.77, 0])
        key = VGroup(
            VGroup(RoundedRectangle(width=0.4, height=0.24, corner_radius=0.05, fill_color="#EFF6FF", fill_opacity=1, stroke_color="#BFDBFE"),
                   M("rows kept: stationarity and constraints", 15, INK)).arrange(RIGHT, buff=0.15),
            VGroup(RoundedRectangle(width=0.4, height=0.24, corner_radius=0.05, fill_color=AMBER_BG, fill_opacity=1, stroke_color=AMBER_STROKE),
                   M("complementarity rows: solved for d<sup>z</sup> and substituted", 15, INK)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.6, -2.75, 0])
        self.add(key)

        self.add(
            head,
            ltitle,
            col_labels_l,
            lgrid,
            elim_arrow,
            elim_top,
            elim_bot,
            rtitle,
            col_labels_r,
            rgrid,
            sigma_note,
        )


# ---------------------------------------------------------------------------
# 3. Filter line search
# ---------------------------------------------------------------------------


class FilterLineSearch(Scene):
    """Filter as a set of past (theta, phi) pairs: the forbidden region is a staircase."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The filter line search",
            "Past iterates (θ, φ) form a staircase; a trial point is accepted if no stored pair dominates it",
        )
        panel = rounded_panel([-1.4, -0.45, 0], 9.6, 4.9)
        c2p, ax = make_plot_axes(origin=(-5.4, -2.25), width=7.8, height=3.7, xlim=(0, 5), ylim=(0, 5),
                                 xticks=[0, 1, 2, 3, 4, 5], yticks=[0, 1, 2, 3, 4, 5],
                                 x_label="constraint violation θ = ‖c‖₁", y_label="barrier objective φ",
                                 label_font=16, tick_font=13, x_label_buff=0.45, y_label_buff=0.45)
        entries = [(0.8, 4.2), (1.6, 3.0), (2.7, 2.1), (4.0, 1.3)]
        g = 0.12  # margin shown schematically
        region = VGroup()
        for th, ph in entries:
            region.add(Polygon(c2p(th * (1 - g), ph - g), c2p(5, ph - g), c2p(5, 5), c2p(th * (1 - g), 5),
                               stroke_width=0, fill_color="#FCE7EF", fill_opacity=0.7))
        stair_pts = []
        for k, (th, ph) in enumerate(entries):
            x = th * (1 - g)
            y = ph - g
            stair_pts.append(c2p(x, 5) if k == 0 else c2p(x, entries[k - 1][1] - g))
            stair_pts.append(c2p(x, y))
        stair_pts.append(c2p(5, entries[-1][1] - g))
        stair = VMobject(color=ROSE, stroke_width=3).set_points_as_corners(stair_pts)
        dots = VGroup(*[Dot(c2p(th, ph), color=INK, radius=0.07) for th, ph in entries])
        acc = (2.0, 2.2)
        rej = (3.2, 2.6)
        trial = VGroup(
            Dot(c2p(*acc), color=GREEN, radius=0.09), T("accepted trial", 14, GREEN, BOLD).next_to(c2p(*acc), DL, buff=0.08),
            Dot(c2p(*rej), color=ROSE, radius=0.09), T("rejected: dominated", 14, ROSE, BOLD).next_to(c2p(*rej), UR, buff=0.08),
        )
        labs = VGroup(T("filter entries", 14, INK).next_to(c2p(*entries[0]), RIGHT, buff=0.12),
                      T("forbidden region", 15, ROSE).move_to(c2p(4.0, 4.4)))
        rp = rounded_panel([5.15, -0.45, 0], 3.3, 4.9)
        txt = VGroup(
            T("Each entry forbids the", 14, INK), T("points that are no better in", 14, INK), T("both θ and φ (up to small", 14, INK),
            T("margins γ_θ, γ_φ).", 14, INK), T("—", 14, PANEL), T("A step is accepted if it", 14, INK), T("lies below the staircase,", 14, INK),
            T("i.e. it reduces θ or φ", 14, INK), T("enough. Accepted points", 14, INK), T("may then be added,", 14, INK),
            T("pushing the staircase", 14, INK), T("down and left.", 14, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([5.15, -0.45, 0])
        self.add(head, panel, region, ax, stair, dots, trial, labs, rp, txt)


# ---------------------------------------------------------------------------
# 4. Smoothed complementarity and a 2-D central path
# ---------------------------------------------------------------------------

# LP: min -x1 - 0.6 x2  s.t. 0 <= x1 <= 1, 0 <= x2 <= 1, x1 + x2 <= 1.5
_LP_C = np.array([-1.0, -0.6])
_LP_A = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
_LP_B = np.array([0.0, 0.0, 1.0, 1.0, 1.5])


def _lp_newton(x, mu, steps=1):
    """Damped Newton steps on c.x - mu*sum(log(b - A x))."""
    for _ in range(steps):
        s = _LP_B - _LP_A @ x
        g = _LP_C + mu * _LP_A.T @ (1.0 / s)
        H = mu * _LP_A.T @ np.diag(1.0 / s**2) @ _LP_A
        d = -np.linalg.solve(H, g)
        # fraction to the boundary, tau = 0.99
        As = _LP_A @ d
        neg = As > 0
        amax = min(1.0, 0.99 * np.min(s[neg] / As[neg])) if np.any(neg) else 1.0
        x = x + amax * d
    return x


def lp_central_point(mu, x0=None):
    x = np.array([0.5, 0.5]) if x0 is None else x0.copy()
    return _lp_newton(x, mu, steps=60)


class ComplementarityCentralPath(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Smooth the corner, then follow the path to the optimum",
            "Left: (x − l) z = μ replaces the L-shaped complementarity set.  Right: barrier minimizers trace the central path",
        )
        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: hyperbolas ----
        ltitle = T("Smoothed complementarity", 21, INK, BOLD).move_to([-3.52, 1.55, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.92, -1.95), width=4.60, height=3.00,
            xlim=(0, 1.5), ylim=(0, 1.5),
            xticks=[0, 0.5, 1, 1.5], yticks=[0, 0.5, 1, 1.5],
            x_label="distance to bound x − l",
            y_label="bound multiplier z",
            label_font=16.5, tick_font=14, x_label_buff=0.50, y_label_buff=0.70,
        )
        Lset = VGroup(
            Line(c2p_l(0, 1.5), c2p_l(0, 0), color=INK, stroke_width=7),
            Line(c2p_l(0, 0), c2p_l(1.5, 0), color=INK, stroke_width=7),
        )
        hyps = VGroup()
        cols = [(0.3, TEAL), (0.1, PURPLE), (0.02, ROSE)]
        for mu, col in cols:
            lo = mu / 1.5
            hyps.add(plot_curve(c2p_l, lambda t, mu=mu: mu / t, (lo, 1.5), col, stroke_width=4.0))
        leg_l = legend_block(
            [
                legend_row(M("exact: x = l or z = 0", 15, INK), INK, sample_width=0.36),
                legend_row(M("(x − l) z = 0.3", 15, INK), TEAL, sample_width=0.36),
                legend_row(M("(x − l) z = 0.1", 15, INK), PURPLE, sample_width=0.36),
                legend_row(M("(x − l) z = 0.02", 15, INK), ROSE, sample_width=0.36),
            ],
            center=c2p_l(1.0, 1.12), buff=0.09,
        )
        note_l = T("a smooth curve: Newton can follow it,\nno guessing which bounds are active",
                   13.5, MUTED).move_to([-3.52, -3.0, 0])

        # ---- Right: 2-D central path ----
        rtitle = T("Central path of a small LP", 21, INK, BOLD).move_to([3.52, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.75, -1.95), width=3.10, height=3.10,
            xlim=(0, 1.0), ylim=(0, 1.0),
            xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
            x_label="x<sub>1</sub>", y_label="x<sub>2</sub>",
            label_font=16.5, tick_font=14, x_label_buff=0.45, y_label_buff=0.62,
        )
        poly = Polygon(c2p_r(0, 0), c2p_r(1, 0), c2p_r(1, 0.5), c2p_r(0.5, 1), c2p_r(0, 1),
                       color=BLUE, stroke_width=2.5, fill_color=BLUE, fill_opacity=0.10)
        mus = np.logspace(1, -3, 120)
        pts = []
        x = np.array([0.5, 0.5])
        for mu in mus:
            x = lp_central_point(mu, x)
            pts.append(c2p_r(*x))
        path = VMobject(color=BLUE, stroke_width=4.4).set_points_smoothly(pts)
        # path-following iterates: one damped Newton step per mu, mu *= 0.4
        it = VGroup()
        x = lp_central_point(1.0)
        mu = 1.0
        prev = None
        for _ in range(9):
            mu *= 0.4
            x = _lp_newton(x, mu, steps=1)
            p = c2p_r(*x)
            sq = Square(0.11, color=ORANGE, fill_color=ORANGE, fill_opacity=1, stroke_width=1).move_to(p)
            if prev is not None:
                it.add(Line(prev, p, color=ORANGE, stroke_width=2.2))
            it.add(sq)
            prev = p
        opt = Dot(c2p_r(1, 0.5), color=ROSE, radius=0.08).set_stroke(BG, width=1.2)
        opt_lab = T("optimal vertex", 14, ROSE, BOLD).next_to(opt, RIGHT, buff=0.12)
        ctr = Dot(c2p_r(*lp_central_point(10.0)), color=TEAL, radius=0.07)
        ctr_lab = T("analytic centre (μ large)", 13.5, TEAL).move_to(c2p_r(0.5, 0.27))
        cdir = arrow(c2p_r(0.66, 0.06), c2p_r(0.84, 0.17), color=MUTED, stroke_width=3)
        cdir_lab = T("decreasing cost", 13, MUTED).next_to(cdir.get_start(), LEFT, buff=0.08)
        leg_r = legend_block(
            [
                legend_row(M("central path", 13, INK), BLUE, sample_width=0.3),
                legend_row(M("Newton step per μ", 13, INK), ORANGE, sample_width=0.3),
            ],
            center=[5.5, 1.0, 0], buff=0.09,
        )
        note_r = T("min −x₁ − 0.6x₂ on the shaded polygon", 13.5, MUTED).move_to([3.52, -2.9, 0])

        self.add(head, left_panel, right_panel, ltitle, axes_l, Lset, hyps, leg_l, note_l,
                 rtitle, axes_r, poly, path, it, opt, opt_lab, ctr, ctr_lab, cdir, cdir_lab,
                 leg_r, note_r)


# ---------------------------------------------------------------------------
# 5. Computed examples: KKT inertia, filter run, Maratos effect
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import ipopt_data as ID  # noqa: E402
from plotkit import contour_lines  # noqa: E402


def _symlog(e, s=100.0):
    return np.sign(e) * np.log10(1.0 + np.abs(e) * s)


class KKTInertia(Scene):
    """Spy plot of a SAND KKT matrix and its eigenvalues before and after the delta_w correction."""

    def construct(self):
        self.camera.background_color = BG
        d = ID.sand_kkt(n=8, ysign=1.0)
        hist = ID.inertia_correction(d)
        K, nx, m = d["K"], d["nx"], d["m"]
        N = nx + m
        self.add(header("Inertia of the KKT matrix and the δ_w correction",
                        "SAND model of 8 springs in series (17 primal variables, 9 equality constraints); computed"))
        # left: spy plot
        size = 4.3; h = size / N; x0, y0 = -6.55, 1.65
        cells = VGroup()
        for i in range(N):
            for j in range(N):
                v = K[i, j]
                if abs(v) > 1e-12:
                    col = ORANGE if v > 0 else BLUE
                    op = 0.35 + 0.65 * min(1.0, np.log10(1 + abs(v) * 100) / 4.3)
                    cells.add(Square(h * 0.92, stroke_width=0, fill_color=col, fill_opacity=op).move_to([x0 + (j + 0.5) * h, y0 - (i + 0.5) * h, 0]))
        frame = Rectangle(width=size, height=size, stroke_color=AXIS, stroke_width=1.5).move_to([x0 + size / 2, y0 - size / 2, 0])
        lines = VGroup(Line([x0 + nx * h, y0, 0], [x0 + nx * h, y0 - size, 0], color=INK, stroke_width=1.6),
                       Line([x0, y0 - nx * h, 0], [x0 + size, y0 - nx * h, 0], color=INK, stroke_width=1.6))
        lab = VGroup(M(r"$W + \Sigma$", 15, INK, BOLD).move_to([x0 + nx * h / 2, y0 + 0.22, 0]), M("Jᵀ", 15, INK, BOLD).move_to([x0 + (nx + m / 2) * h, y0 + 0.22, 0]),
                     M("J", 15, INK, BOLD).move_to([x0 - 0.25, y0 - (nx + m / 2) * h, 0]), M("0", 15, MUTED).move_to([x0 + (nx + m / 2) * h, y0 - (nx + m / 2) * h, 0]))
        self.add(cells, frame, lines, lab)
        self.add(M("columns: ρ (8), u (8), slack (1) | constraints (9)", 16, MUTED).move_to([x0 + size / 2, y0 - size - 0.25, 0]))
        self.add(VGroup(legend_row("positive", ORANGE, font_size=16), legend_row("negative", BLUE, font_size=16),
                        M("darker = larger", 16, MUTED)).arrange(RIGHT, buff=0.3).move_to([x0 + size / 2, y0 - size - 0.62, 0]))
        # right: sorted eigenvalues before / after
        c2p, ax = make_plot_axes((-1.25, -2.45), 4.75, 4.0, (0, N + 1), (-2.2, 5.3), [1, 9, 17, 26], [_symlog(-1), 0, _symlog(1), _symlog(100)],
                                 ytick_labels=["−1", "0", "1", "100"], x_label="eigenvalue index (sorted)", y_label="eigenvalue",
                                 tick_font=14, label_font=16)
        self.add(ax, DashedLine(c2p(0, 0), c2p(N + 1, 0), color=AXIS, stroke_width=1.5))
        self.add(M("sorted eigenvalues (symmetric log scale)", 16, INK, BOLD).move_to(c2p(13.5, 6.1)))
        e0 = np.sort(hist[0][4]); e1 = np.sort(hist[-1][4])
        for k, (e, col) in enumerate(((e0, ROSE), (e1, GREEN))):
            for i, v in enumerate(e):
                self.add(Dot(c2p(i + 1 + (k - 0.5) * 0.3, _symlog(v)), radius=0.045, color=col))
        self.add(DashedLine(c2p(m + 0.5, -2.2), c2p(m + 0.5, 5.3), color=MUTED, stroke_width=1.2),
                 M("required: 9 negative | 17 positive", 16, MUTED).move_to(c2p(13.0, 5.25)))
        self.add(legend_block([legend_row(f"δ_w = 0: {hist[0][1]} positive, {hist[0][2]} negative", ROSE, font_size=16),
                               legend_row(f"δ_w = {hist[-1][0]:.2f}: {hist[-1][1]} positive, {hist[-1][2]} negative", GREEN, font_size=16)], (0, 0)).arrange(RIGHT, buff=0.5).move_to([1.4, -3.7, 0]))
        # far right: trial sequence
        tab = VGroup()
        hdr = (M("trial δ_w", 16, INK, BOLD), M("inertia (+, −, 0)", 16, INK, BOLD))
        tab.add(*hdr)
        for dl, p, q, z, _ in hist:
            ok = (p, q, z) == (nx, m, 0)
            col = GREEN if ok else INK
            tab.add(M(f"{dl:.4g}", 16, col), M(f"({p}, {q}, {z})" + (" ✓" if ok else ""), 16, col))
        tab.arrange_in_grid(cols=2, buff=(0.35, 0.1), col_alignments="ll")
        note = VGroup(M("y = +u: a wrong-sign multiplier,", 16, MUTED), M("so W is indefinite on the null", 16, MUTED),
                      M(f"space of J: {len(hist)} trials until the", 16, MUTED), M("inertia is (17, 9, 0)", 16, MUTED)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.05).next_to(tab, DOWN, buff=0.3, aligned_edge=LEFT)
        VGroup(tab, note).move_to([5.35, 0.3, 0])
        self.add(tab, note)


class FilterRun(Scene):
    """A computed filter run: iterates in x and the filter staircase in (theta, phi)."""

    def construct(self):
        self.camera.background_color = BG
        r = ID.filter_run()
        acc = r["accepted"]
        self.add(header("A filter run versus an ℓ₁ merit test",
                        "min (x₁−2)² + (x₂−1)²  s.t.  x₁² + x₂² = 1 from (0.2, 2.6); Newton–KKT steps, simplified filter (computed)"))
        # left: x space
        lim = ((-0.5, 4.2), (-0.3, 2.9))
        c2p, ax = make_plot_axes((-6.2, -2.45), 4.3, 3.6, lim[0], lim[1], [0, 1, 2, 3, 4], [0, 1, 2], x_label="x₁", y_label="x₂", tick_font=12, label_font=15, y_label_buff=0.45)
        fz = lambda X, Y: (X - 2) ** 2 + (Y - 1) ** 2
        self.add(ax, contour_lines(c2p, fz, lim[0], lim[1], [0.5, 1.5, 3, 5, 8], n=110))
        th = np.linspace(-0.3, np.pi * 0.95, 120)
        self.add(VMobject(stroke_color=INK, stroke_width=2.4).set_points_smoothly([c2p(np.cos(t), np.sin(t)) for t in th]))
        P = [a[2] for a in acc]
        self.add(VMobject(stroke_color=PURPLE, stroke_width=2.6).set_points_as_corners([c2p(*q) for q in P]))
        for k, q in enumerate(P[:6]):
            self.add(Dot(c2p(*q), radius=0.05, color=PURPLE))
            self.add(M(str(k) if k < 4 else "", 13, PURPLE).next_to(c2p(*q), UR if k in (0, 1, 2) else DL, buff=0.04))
        self.add(M("4, 5, …", 13, PURPLE).next_to(c2p(*P[4]), LEFT, buff=0.22))
        self.add(M("iterates (black: constraint circle, gray: contours of f)", 15, INK, BOLD).move_to([-4.05, 1.75, 0]))
        # right: (log theta, phi)
        lo, hi = -5, 2
        L = lambda t: np.log10(max(t, 10.0 ** lo))
        c2q, axq = make_plot_axes((-1.15, -2.45), 4.3, 3.6, (lo, hi), (0, 6.5), [-4, -2, 0, 2], [0, 2, 4, 6],
                                  xtick_labels=["10⁻⁴", "10⁻²", "1", "10²"], x_label="θ = |c(x)|  (log scale)", y_label="φ = f(x)", tick_font=12, label_font=15, y_label_buff=0.5)
        self.add(axq)
        pts = [(a[0], a[1]) for a in acc if a[0] > 10.0 ** lo]
        filt = [(t, p) for t, p in r["filter"] if t > 10.0 ** lo]
        # forbidden region: union of {theta >= th_j and phi >= ph_j}
        for t, p in filt:
            self.add(Polygon(c2q(L(t), p), c2q(hi, p), c2q(hi, 6.5), c2q(L(t), 6.5), stroke_width=0, fill_color="#FCE7EF", fill_opacity=0.55))
        # staircase boundary
        order = sorted(filt)
        stair = []; best = 6.5
        for t, p in order:
            if p < best:
                stair += [c2q(L(t), best), c2q(L(t), p)]; best = p
        stair.append(c2q(hi, best))
        self.add(VMobject(stroke_color=ROSE, stroke_width=2.6).set_points_as_corners(stair))
        for k, (t, p) in enumerate(pts):
            self.add(Dot(c2q(L(t), p), radius=0.055, color=PURPLE))
            if k < 6:
                self.add(M(str(k), 13, PURPLE).next_to(c2q(L(t), p), UL if k not in (0, 1) else RIGHT, buff=0.06))
        # merit level set through iterate 0: phi + nu*theta = const
        nu = 2.0
        m0 = acc[0][1] + nu * acc[0][0]
        ts = np.logspace(lo, np.log10(m0 / nu), 120)
        curve = [(np.log10(t), m0 - nu * t) for t in ts if 0 <= m0 - nu * t <= 6.5]
        self.add(DashedVMobject(VMobject().set_points_as_corners([c2q(a, b) for a, b in curve]), num_dashes=40).set_stroke(TEAL, 2.4))
        self.add(M("final filter (shaded)", 13, ROSE).move_to(c2q(-1.8, 3.0)))
        self.add(M("ℓ₁ merit level", 13, TEAL).move_to(c2q(-1.55, 6.15)), M("through iterate 0 (ν = 2)", 13, TEAL).move_to(c2q(-1.55, 5.7)))
        # notes
        m1 = acc[1][1] + nu * acc[1][0]
        notes = VGroup(M(f"Step 0→1: θ rises {acc[0][0]:.1f} → {acc[1][0]:.1f},", 14, INK),
                       M(f"φ falls {acc[0][1]:.2f} → {acc[1][1]:.2f}.", 14, INK),
                       M("The filter accepts it (φ improves);", 14, INK),
                       M(f"the ℓ₁ merit {m0:.1f} → {m1:.1f} would", 14, INK),
                       M("reject the full step.", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([5.4, 0.55, 0])
        notes2 = VGroup(M(f"θ then falls to {acc[6][0]:.0e} by", 14, INK),
                       M("iterate 6, with every full step", 14, INK),
                       M("accepted (t = 1).", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(notes, DOWN, buff=0.35, aligned_edge=LEFT)
        notes3 = VGroup(M("Shading: the filter after the run.", 14, MUTED),
                        M("Iterate 1 lies inside it only", 14, MUTED),
                        M("because 2–5 were added later.", 14, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(notes2, DOWN, buff=0.35, aligned_edge=LEFT)
        self.add(notes, notes2, notes3)


class MaratosSOC(Scene):
    """Nocedal-Wright example of the Maratos effect and the second-order correction."""

    def construct(self):
        self.camera.background_color = BG
        r = ID.maratos(0.3)
        self.add(header("The Maratos effect and the second-order correction",
                        "min 2(x₁² + x₂² − 1) − x₁  s.t.  x₁² + x₂² = 1, x* = (1, 0); full SQP step from θ = 0.3 rad (computed)"))
        lim = ((0.55, 1.25), (-0.12, 0.45))
        c2p, ax = make_plot_axes((-5.95, -2.5), 5.75, 5.05, lim[0], lim[1], [0.6, 0.8, 1.0, 1.2], [0, 0.2, 0.4], x_label="x₁", y_label="x₂", tick_font=12, label_font=15, y_label_buff=0.5)
        f = lambda X, Y: 2 * (X ** 2 + Y ** 2 - 1) - X
        self.add(ax, contour_lines(c2p, f, lim[0], lim[1], [-1.0, -0.95, -0.9, -0.8, -0.6, -0.4], n=120))
        th = np.linspace(-0.12, 0.46, 120)
        self.add(VMobject(stroke_color=INK, stroke_width=2.6).set_points_smoothly([c2p(np.cos(t), np.sin(t)) for t in th]))
        x, xp, xs = r["x"], r["xp"], r["xs"]
        self.add(Arrow(c2p(*x), c2p(*xp), buff=0.05, color=ROSE, stroke_width=4, max_tip_length_to_length_ratio=0.08))
        self.add(Arrow(c2p(*xp), c2p(*xs), buff=0.03, color=GREEN, stroke_width=4, max_tip_length_to_length_ratio=0.3))
        self.add(Dot(c2p(*x), radius=0.07, color=INK), M(r"$x_k$", 15, INK).next_to(c2p(*x), UR, buff=0.06))
        self.add(Dot(c2p(*xp), radius=0.07, color=ROSE), M(r"$x_k + p$", 15, ROSE).next_to(c2p(*xp), RIGHT, buff=0.1))
        self.add(Dot(c2p(*xs), radius=0.07, color=GREEN), M(r"$x_k + p + \hat p$", 15, GREEN).next_to(c2p(*xs), DR, buff=0.08))
        self.add(Dot(c2p(1, 0), radius=0.05, color=PURPLE), M(r"$x^*$", 15, PURPLE).next_to(c2p(1, 0), DL, buff=0.06))
        self.add(M("grey: contours of f;  black: constraint circle", 13, MUTED).move_to([-3.3, -3.45, 0]))
        # table
        heads = ["point", r"$\|x - x^*\|$", "$f$", "$c$", r"$f + 2|c|$"]
        names = ["$x_k$", "$x_k + p$", "with SOC"]
        cols = [INK, ROSE, GREEN]
        xs_col = [0.0, 1.35, 2.45, 3.45, 4.55]  # left edges of the columns
        r["c"] = (abs(r["c"][0]),) + tuple(r["c"][1:])

        def table_row(cells, color, weight=None):
            g = VGroup()
            for x0, cell in zip(xs_col, cells):
                m = M(cell, 14, color, weight) if weight else M(cell, 14, color)
                g.add(m.move_to([x0, 0, 0], aligned_edge=LEFT))
            return g

        rows = [table_row(heads, INK, BOLD)]
        for i in range(3):
            rows.append(table_row([names[i], f"{r['dist'][i]:.4f}", f"{r['f'][i]:+.4f}",
                                   f"{r['c'][i]:+.4f}", f"{r['merit'][i]:+.4f}"], cols[i]))
        tab = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.75, 1.0, 0])
        notes = VGroup(M(r"The full step $p$ cuts the distance to $x^*$", 14, INK),
                       M(f"from {r['dist'][0]:.3f} to {r['dist'][1]:.3f}, yet it increases both $f$", 14, INK),
                       M(r"and $|c|$, so any $\ell_1$ merit test rejects it and", 14, INK),
                       M("the line search shortens a good step.", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(tab, DOWN, buff=0.4, aligned_edge=LEFT)
        notes2 = VGroup(M(r"The second-order correction $\hat p =$", 14, INK),
                       M(r"$-A^{\mathsf T}(AA^{\mathsf T})^{-1} c(x_k + p)$ pulls the trial point", 14, INK),
                       M(f"back to the circle ($|c| = {r['c'][2]:.4f}$); the merit", 14, INK),
                       M("now decreases and the step is accepted.", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(notes, DOWN, buff=0.3, aligned_edge=LEFT)
        self.add(tab, notes, notes2)
