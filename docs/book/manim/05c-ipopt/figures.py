"""Static Manim figures for Chapter 5c, "Optimizers: Interior-Point Methods (Ipopt)"."""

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
            "Every barrier minimizer is interior; decreasing μ moves the central path toward the active bound",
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
            y_label_buff=0.78,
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
        lcenter = (-4.35, -0.45, 0)
        lgrid = matrix_grid(lcenter, l_entries, 1.18, 0.66, row_fills=left_fills, row_strokes=left_strokes, font=15)

        ltitle = T("4×4 Newton system", 20, INK, BOLD).move_to([-4.35, 1.63, 0])
        col_labels_l = VGroup()
        for c, lab in enumerate(
            ["d<sub>k</sub><sup>x</sup>", "d<sub>k</sub><sup>λ</sup>", "d<sub>k</sub><sup>z<sub>l</sub></sup>", "d<sub>k</sub><sup>z<sub>u</sub></sup>"]
        ):
            x = lcenter[0] + (c - 1.5) * 1.26
            col_labels_l.add(M(lab, 15.5, MUTED, BOLD).move_to([x, 1.25, 0]))

        # ---- Arrow ----
        elim_arrow = arrow([-1.62, -0.45, 0], [1.40, -0.45, 0], color=BLUE, stroke_width=4.2, tip_length=0.17)
        elim_top = M("eliminate d<sup>z</sup>", 18, BLUE, BOLD).next_to(elim_arrow, UP, buff=0.18)
        elim_bot = M("using X<sub>l,k</sub><sup>−1</sup>, X<sub>u,k</sub><sup>−1</sup>", 15.5, BLUE).next_to(
            elim_arrow, DOWN, buff=0.18
        )

        # ---- Right 2x2 matrix ----
        r_entries = [
            ["W<sub>k</sub>+δ<sub>w</sub>I+Σ<sub>k</sub>", "A<sub>k</sub><sup>T</sup>"],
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
            "Σ<sub>k</sub> = X<sub>l,k</sub><sup>−1</sup>Z<sub>l,k</sub> + X<sub>u,k</sub><sup>−1</sup>Z<sub>u,k</sub>",
            17,
            INK,
            BOLD,
        ).move_to([3.85, -1.77, 0])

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
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The filter line search rejects insufficient progress",
            "Trial points inside the shaded region are rejected; accepted points make progress in θ or φ",
        )

        panel = rounded_panel([0, -0.35, 0], 11.3, 5.25)
        c2p, axes = make_plot_axes(
            origin=(-4.35, -2.25),
            width=8.70,
            height=4.05,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            x_label="constraint violation  θ = ||c||₁",
            y_label="barrier objective  φ<sub>μ</sub>",
            label_font=18.5,
            tick_font=15.5,
            x_label_buff=0.52,
            y_label_buff=0.88,
        )
        theta_k, phi_k = 0.68, 0.72
        gamma_theta, gamma_phi = 0.25, 0.50
        theta_bound = (1 - gamma_theta) * theta_k
        phi_bound = phi_k - gamma_phi * theta_k  # 0.38

        bl = c2p(theta_bound, phi_bound)
        tr = c2p(1.0, 1.0)
        filter_rect = Rectangle(
            width=tr[0] - bl[0],
            height=tr[1] - bl[1],
            fill_color=ROSE,
            fill_opacity=0.13,
            stroke_width=0,
        ).move_to([(bl[0] + tr[0]) / 2, (bl[1] + tr[1]) / 2, 0])
        vline = DashedLine(
            c2p(theta_bound, phi_bound),
            c2p(theta_bound, 1.0),
            color=ROSE,
            stroke_width=2.6,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        hline = DashedLine(
            c2p(theta_bound, phi_bound),
            c2p(1.0, phi_bound),
            color=ROSE,
            stroke_width=2.6,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        filter_lab = M("filter region  ℱ<sub>k</sub>", 18.5, ROSE, BOLD).move_to(c2p(0.78, 0.91))
        vlab = M("(1−γ<sub>θ</sub>)θ<sub>k</sub>", 16.5, ROSE, BOLD).next_to(
            c2p(theta_bound, 0.88), LEFT, buff=0.09
        )
        hlab = M("φ<sub>k</sub> − γ<sub>φ</sub>θ<sub>k</sub>", 16.5, ROSE, BOLD).move_to(c2p(0.68, 0.32))

        current = Dot(c2p(theta_k, phi_k), radius=0.085, color=INK).set_stroke(BG, width=1.2)
        current_lab = M("current x<sub>k</sub>", 17, INK, BOLD).next_to(c2p(theta_k, phi_k), UP, buff=0.13)

        accepted_a = Dot(c2p(0.27, 0.58), radius=0.08, color=GREEN).set_stroke(BG, width=1.1)
        accepted_b = Dot(c2p(0.78, 0.23), radius=0.08, color=GREEN).set_stroke(BG, width=1.1)
        acc_lab_a = M("lower θ", 18, GREEN, BOLD).next_to(c2p(0.27, 0.58), DOWN, buff=0.13)
        acc_lab_b = M("lower φ", 18, GREEN, BOLD).next_to(c2p(0.78, 0.23), DOWN, buff=0.13)

        def cross_mark(pos, color=ROSE, d=0.09):
            return VGroup(
                Line(pos + np.array([-d, -d, 0]), pos + np.array([d, d, 0]), color=color, stroke_width=4.0),
                Line(pos + np.array([-d, d, 0]), pos + np.array([d, -d, 0]), color=color, stroke_width=4.0),
            )

        rejected = cross_mark(c2p(0.84, 0.56))
        rej_lab = M("rejected", 17.5, ROSE, BOLD).next_to(c2p(0.84, 0.56), DOWN, buff=0.14)

        self.add(
            head,
            panel,
            axes,
            filter_rect,
            vline,
            hline,
            filter_lab,
            vlab,
            hlab,
            current,
            current_lab,
            accepted_a,
            accepted_b,
            acc_lab_a,
            acc_lab_b,
            rejected,
            rej_lab,
        )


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
        note_l = T("a smooth curve: Newton can follow it, no guessing which bounds are active",
                   13.5, MUTED).move_to([-3.52, -2.75, 0])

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
        ctr_lab = T("analytic centre (μ large)", 13.5, TEAL).move_to(c2p_r(0.37, 0.28))
        cdir = arrow(c2p_r(0.66, 0.06), c2p_r(0.84, 0.17), color=MUTED, stroke_width=3)
        cdir_lab = T("decreasing cost", 13, MUTED).next_to(cdir.get_start(), LEFT, buff=0.08)
        leg_r = legend_block(
            [
                legend_row(M("central path", 13, INK), BLUE, sample_width=0.3),
                legend_row(M("1 Newton step per μ", 13, INK), ORANGE, sample_width=0.3),
            ],
            center=[5.88, 1.0, 0], buff=0.09,
        )
        note_r = T("min −x₁ − 0.6x₂ on the shaded polygon", 13.5, MUTED).move_to([3.52, -2.75, 0])

        self.add(head, left_panel, right_panel, ltitle, axes_l, Lset, hyps, leg_l, note_l,
                 rtitle, axes_r, poly, path, it, opt, opt_lab, ctr, ctr_lab, cdir, cdir_lab,
                 leg_r, note_r)
