"""Static Manim figures for Chapter 14, "Optimizers: Augmented Lagrangian and SDP Barriers"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Pure penalty versus augmented Lagrangian on a convex example
# ---------------------------------------------------------------------------


class PenaltyVsAugLag(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The dual view: multiplier updates remove penalty bias",
            "A pure penalty violates x = 1 at finite r; the multiplier update reaches the KKT point",
        )

        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: smoothed dual function ----
        ltitle = T("Smoothed dual function", 20, INK, BOLD).move_to([-3.52, 1.62, 0])

        c2p_l, axes_l = make_plot_axes(
            origin=(-5.82, -1.95),
            width=4.55,
            height=3.10,
            xlim=(-0.2, 2.0),
            ylim=(-0.4, 0.62),
            xticks=[0, 0.5, 1, 1.5, 2],
            yticks=[0, 0.25, 0.5],
            ytick_labels=["0", "0.25", "0.5"],
            x_label="multiplier μ",
            y_label="smoothed dual function",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )

        def dual(mu, c):
            return 0.5 - (1.0 - mu) ** 2 / (2.0 * (1.0 + c))

        colours = {1: TEAL, 3: PURPLE, 10: ORANGE}
        curves = VGroup()
        for c in (1, 3, 10):
            curves.add(plot_curve(c2p_l, lambda mu, c=c: dual(mu, c), (-0.2, 2.0), colours[c], stroke_width=4.0))

        max_line = dashed_segment(c2p_l, 1.0, -0.4, 1.0, 0.5, color=GRID)
        max_dot = Dot(c2p_l(1.0, 0.5), radius=0.075, color=INK).set_stroke(BG, width=1.2)
        max_lab = M("μ* = 1", 15, INK, BOLD).move_to(c2p_l(1.16, 0.565))

        leg = legend_block(
            [
                legend_row(M("r = 1", 15, INK), TEAL, sample_width=0.34),
                legend_row(M("r = 3", 15, INK), PURPLE, sample_width=0.34),
                legend_row(M("r = 10", 15, INK), ORANGE, sample_width=0.34),
            ],
            center=c2p_l(0.52, 0.045),
            buff=0.06,
        )

        # ---- Right: pure penalty violation ----
        rtitle = T("Pure penalty violation", 20, INK, BOLD).move_to([3.52, 1.62, 0])

        c2p_r, axes_r = make_plot_axes(
            origin=(1.22, -1.95),
            width=4.55,
            height=3.10,
            xlim=(0, 20),
            ylim=(0, 0.55),
            xticks=[0, 5, 10, 15, 20],
            yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
            ytick_labels=["0", "0.1", "0.2", "0.3", "0.4", "0.5"],
            x_label="penalty parameter r",
            y_label="violation h(x<sub>r</sub>)",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )
        viol_curve = plot_curve(c2p_r, lambda c: 1.0 / (1.0 + c), (0.82, 20.0), PURPLE, stroke_width=4.0)
        dots_r = VGroup()
        for c in (1, 5, 20):
            dots_r.add(Dot(c2p_r(c, 1.0 / (1.0 + c)), color=PURPLE, radius=0.07).set_stroke(BG, width=1.1))
        curve_lab = T("pure penalty", 14.5, PURPLE, BOLD).move_to(c2p_r(7.2, 0.25))
        al_dot = Line(c2p_r(0.0, 0.0), c2p_r(20.0, 0.0), color=GREEN, stroke_width=6)
        al_txt = VGroup(M("augmented Lagrangian, μ = μ* = 1:", 14.5, GREEN, BOLD), M("h = 0 for every r", 14.5, GREEN, BOLD)).arrange(DOWN, buff=0.06).move_to(c2p_r(13.5, 0.32))
        al_txt.add(arrow(c2p_r(13.5, 0.25), c2p_r(13.5, 0.015), color=GREEN, stroke_width=3))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            axes_l,
            curves,
            max_line,
            max_dot,
            max_lab,
            leg,
            rtitle,
            axes_r,
            viol_curve,
            dots_r,
            curve_lab,
            al_txt,
            al_dot,
        )


# ---------------------------------------------------------------------------
# 2. Rockafellar's inequality penalty
# ---------------------------------------------------------------------------


class RockafellarPenalty(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Rockafellar's inequality penalty is smooth at the switch",
            "Slack elimination gives a C¹ penalty that is flat while the multiplier stays inactive",
        )

        lam, c = 0.8, 2.0
        g_switch = -lam / c

        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: PHR penalty versus naive positive part ----
        ltitle = M("Penalty terms on  g ≤ 0", 20, INK, BOLD).move_to([-3.52, 1.62, 0])

        c2p_l, axes_l = make_plot_axes(
            origin=(-5.82, -1.95),
            width=4.55,
            height=3.10,
            xlim=(-1.5, 0.8),
            ylim=(-0.24, 1.30),
            xticks=[-1.5, -1.0, -0.5, 0, 0.5],
            yticks=[-0.2, 0, 0.4, 0.8, 1.2],
            ytick_labels=["−0.2", "0", "0.4", "0.8", "1.2"],
            x_label="constraint value g(x)   (feasible g ≤ 0)",
            y_label="penalty contribution",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )

        infeasible_l = Polygon(
            c2p_l(0, -0.24),
            c2p_l(0.8, -0.24),
            c2p_l(0.8, 1.30),
            c2p_l(0, 1.30),
            fill_color=ROSE,
            fill_opacity=0.06,
            stroke_width=0,
        )

        def phr(g):
            return (-lam**2 / (2 * c)) if g <= g_switch else (lam * g + 0.5 * c * g**2)

        def naive(g):
            return 0.0 if g <= 0 else 0.5 * c * g**2

        phr_curve = plot_curve(c2p_l, phr, (-1.5, 0.75), TEAL, stroke_width=4.0)
        naive_curve = plot_curve(c2p_l, naive, (-1.5, 0.75), ORANGE, stroke_width=3.4, dashed=True)
        switch_v = dashed_segment(c2p_l, g_switch, -0.24, g_switch, 0.55, color=MUTED)
        switch_dot = Dot(c2p_l(g_switch, -lam**2 / (2 * c)), color=TEAL, radius=0.065).set_stroke(BG, width=1.1)
        switch_lab = VGroup(M("switch at", 14, MUTED, BOLD), M("g = −λ/r = −0.4", 14, MUTED, BOLD)).arrange(DOWN, buff=0.05).move_to(c2p_l(-0.62, 0.70))

        leg_l = legend_block(
            [
                legend_row(M("PHR penalty", 14, INK), TEAL, sample_width=0.34),
                legend_row(M("naive positive part", 14, INK), ORANGE, dashed=True, sample_width=0.34),
            ],
            center=c2p_l(-0.82, 1.02),
            buff=0.09,
        )
        infeas_lab = T("infeasible", 14, ROSE, BOLD).move_to(c2p_l(0.3, 1.15))

        # ---- Right: projected multiplier update ----
        rtitle = T("Projected multiplier update", 20, INK, BOLD).move_to([3.52, 1.62, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.22, -1.95),
            width=4.55,
            height=3.10,
            xlim=(-1.5, 0.8),
            ylim=(0, 2.5),
            xticks=[-1.5, -1.0, -0.5, 0, 0.5],
            yticks=[0, 0.5, 1.0, 1.5, 2.0, 2.5],
            ytick_labels=["0", "0.5", "1.0", "1.5", "2.0", "2.5"],
            x_label="constraint value g(x)   (feasible g ≤ 0)",
            y_label="updated multiplier λ⁺",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )
        infeasible_r = Polygon(
            c2p_r(0, 0),
            c2p_r(0.8, 0),
            c2p_r(0.8, 2.5),
            c2p_r(0, 2.5),
            fill_color=ROSE,
            fill_opacity=0.06,
            stroke_width=0,
        )

        def upd(g):
            return max(0.0, lam + c * g)

        upd_curve = plot_curve(c2p_r, upd, (-1.5, 0.75), BLUE, stroke_width=4.0)
        switch_v_r = dashed_segment(c2p_r, g_switch, 0, g_switch, 1.7, color=MUTED)
        zero_dot = Dot(c2p_r(g_switch, 0), color=BLUE, radius=0.065).set_stroke(BG, width=1.1)
        active_dot = Dot(c2p_r(0, lam), color=BLUE, radius=0.07).set_stroke(BG, width=1.1)
        active_lab = VGroup(M("switch", 14, MUTED, BOLD), M("g = −λ/r", 14, MUTED, BOLD)).arrange(DOWN, buff=0.04).next_to(c2p_r(g_switch, 1.7), UP, buff=0.08)
        self.add(M("g = 0: λ⁺ = λ = 0.8", 13, BLUE).next_to(c2p_r(0, lam), RIGHT, buff=0.14).shift(DOWN * 0.18).set_z_index(10))
        zero_lab = VGroup(M("λ⁺ = 0", 14, MUTED, BOLD), M("for g ≤ −λ/r", 14, MUTED, BOLD)).arrange(DOWN, buff=0.06).move_to(c2p_r(-1.0, 0.5))
        infeas_lab_r = T("infeasible", 14, ROSE, BOLD).move_to(c2p_r(0.42, 0.35))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            axes_l,
            infeasible_l,
            phr_curve,
            naive_curve,
            switch_v,
            switch_dot,
            switch_lab,
            leg_l,
            infeas_lab,
            rtitle,
            axes_r,
            infeasible_r,
            upd_curve,
            switch_v_r,
            zero_dot,
            active_dot,
            active_lab,
            zero_lab,
            infeas_lab_r,
        )


# ---------------------------------------------------------------------------
# 3. Semidefinite log-det barrier
# ---------------------------------------------------------------------------


class SDPLogDetBarrier(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The log-det barrier keeps S(x) positive definite",
            "The barrier diverges to +∞ as the smallest eigenvalue of S(x) approaches zero",
        )

        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: barrier along one matrix family ----
        ltitle = T("Barrier along S(x) = diag(x, 2x)", 20, INK, BOLD).move_to([-3.52, 1.62, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.82, -1.95),
            width=4.55,
            height=3.10,
            xlim=(0, 1.5),
            ylim=(-0.8, 2.4),
            xticks=[0, 0.5, 1.0, 1.5],
            yticks=[-0.5, 0, 1, 2],
            ytick_labels=["−0.5", "0", "1", "2"],
            x_label="design coordinate x > 0",
            y_label="barrier value",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )
        mus = [(0.5, TEAL), (0.2, PURPLE), (0.05, ROSE)]
        curves_l = VGroup()
        for mu, col in mus:
            curves_l.add(
                plot_curve(
                    c2p_l,
                    lambda x, mu=mu: -mu * (np.log(2.0) + 2.0 * np.log(x)),
                    (0.07, 1.4),
                    col,
                    stroke_width=4.0,
                )
            )
        leg_l = legend_block(
            [
                legend_row(M("τ = 0.5", 14.5, INK), TEAL, sample_width=0.34),
                legend_row(M("τ = 0.2", 14.5, INK), PURPLE, sample_width=0.34),
                legend_row(M("τ = 0.05", 14.5, INK), ROSE, sample_width=0.34),
            ],
            center=c2p_l(1.13, 1.62),
            buff=0.08,
        )

        # ---- Right: eigenvalue plane and barrier level sets ----
        rtitle = T("Eigenvalue plane and barrier level sets", 20, INK, BOLD).move_to([3.52, 1.62, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.22, -1.95),
            width=4.55,
            height=3.05,
            xlim=(0, 2.5),
            ylim=(0, 2.5),
            xticks=[0, 1, 2],
            yticks=[0, 1, 2],
            x_label="eigenvalue λ<sub>1</sub>",
            y_label="eigenvalue λ<sub>2</sub>",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.78,
        )
        contours = VGroup()
        for prod, col in [(1.0, "#93C5FD"), (np.exp(-1.0), BLUE), (np.exp(-2.0), "#1D4ED8")]:
            contours.add(
                plot_curve(
                    c2p_r,
                    lambda x, prod=prod: prod / x,
                    (prod / 2.5, 2.5),
                    col,
                    stroke_width=3.0,
                )
            )
        contour_lab = M("level sets of −log det S", 14.5, BLUE, BOLD).move_to(c2p_r(1.50, 1.82))
        for prod, val, col in [(1.0, "0", "#93C5FD"), (np.exp(-1.0), "1", BLUE), (np.exp(-2.0), "2", "#1D4ED8")]:
            self.add(M(val, 14, col, BOLD).next_to(c2p_r(np.sqrt(prod / 4), 2 * np.sqrt(prod)), RIGHT, buff=0.08).set_z_index(10))
        growth_arrow = arrow(
            [c2p_r(1.55, 1.50)[0], c2p_r(1.55, 1.50)[1], 0],
            [c2p_r(0.68, 0.68)[0], c2p_r(0.68, 0.68)[1], 0],
            color=ROSE,
            stroke_width=3.8,
            tip_length=0.14,
        )
        growth_lab = M("barrier → +∞", 14.5, ROSE, BOLD).move_to(c2p_r(1.30, 2.22))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            axes_l,
            curves_l,
            leg_l,
            rtitle,
            axes_r,
            contours,
            contour_lab,
            growth_arrow,
            growth_lab,
        )


# ---------------------------------------------------------------------------
# 4. Shifted-target view of the augmented Lagrangian
# ---------------------------------------------------------------------------


class ShiftedTarget(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The multiplier shifts the penalty's target",
            "min ½(x − 2)² subject to x = 1. Left, r = 1: each update μ ← μ + r h moves the minimizer onto the constraint",
        )
        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)
        r = 1.0

        def L(x, mu):
            h = x - 1.0
            return 0.5 * (x - 2.0) ** 2 + mu * h + 0.5 * r * h**2

        ltitle = T("Inner objective, outer iterations k = 0…3", 20, INK, BOLD).move_to([-3.52, 1.55, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.92, -1.95), width=4.60, height=3.00,
            xlim=(0.5, 2.0), ylim=(0, 1.5),
            xticks=[0.5, 1, 1.5, 2], yticks=[0, 0.5, 1, 1.5],
            x_label="design x", y_label="L<sub>r</sub>(x, μ<sub>k</sub>)",
            label_font=16.5, tick_font=14, x_label_buff=0.50, y_label_buff=0.62,
        )
        feas = DashedLine(c2p_l(1, 0), c2p_l(1, 1.5), color=MUTED, stroke_width=2.2, dash_length=0.07)
        feas_lab = T("constraint x = 1", 13.5, MUTED, BOLD).next_to(c2p_l(1, 1.45), RIGHT, buff=0.08)
        cols = [TEAL, PURPLE, ORANGE, ROSE]
        mus = [0.0, 0.5, 0.75, 0.875]
        curves = VGroup(); dots = VGroup(); rows = []
        for mu, col in zip(mus, cols):
            curves.add(plot_curve(c2p_l, lambda x, mu=mu: L(x, mu), (0.5, 2.0), col, stroke_width=3.6))
            xm = (2 + r - mu) / (1 + r)
            dots.add(Dot(c2p_l(xm, L(xm, mu)), color=col, radius=0.07).set_stroke(BG, width=1.1))
            rows.append(T(f"k={len(rows)}", 13, col, BOLD).next_to(dots[-1], DOWN, buff=0.08))
        leg_l = VGroup(*rows)
        for k in range(4):  # the minimizers cluster; label each curve at its right end instead
            leg_l[k].next_to(c2p_l(2.0, L(2.0, mus[k])), RIGHT, buff=0.1)
        note_l = T("μ = 0, 0.5, 0.75, 0.875  →\nminimizer x = 1.5, 1.25, 1.125, 1.0625", 13.5, MUTED).move_to([-3.52, -3.0, 0])

        rtitle = T("Constraint violation", 20, INK, BOLD).move_to([3.52, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.42, -1.95), width=4.55, height=3.00,
            xlim=(0, 6), ylim=(-11, 0),
            xticks=[0, 2, 4, 6], yticks=[-8, -6, -4, -2, 0],
            ytick_labels=["10⁻⁸", "10⁻⁶", "10⁻⁴", "10⁻²", "1"],
            x_label="outer iteration k", y_label="violation h(x<sub>k</sub>)",
            label_font=16.5, tick_font=14, x_label_buff=0.50, y_label_buff=0.78,
        )
        def al_hist(rr):
            mu = 0.0; out = []
            for k in range(7):
                x = (2 + rr - mu) / (1 + rr); h = x - 1; out.append(h); mu += rr * h
            return out
        al = al_hist(1.0)
        al10 = al_hist(10.0)
        # pure penalty with r_k = 10^k
        pen = [1.0 / (1.0 + 10.0**k) for k in range(7)]
        def poly(vals, col):
            pts = [c2p_r(k, np.log10(v)) for k, v in enumerate(vals) if np.log10(v) >= -8]
            g = VGroup(VMobject(color=col, stroke_width=3.6).set_points_as_corners(pts))
            for p in pts:
                g.add(Dot(p, color=col, radius=0.06))
            return g
        al_g = poly(al, GREEN)
        pen_g = poly(pen, ORANGE)
        al10_g = poly(al10, BLUE)
        leg_r = legend_block(
            [
                legend_row(M("aug. Lagrangian, r = 1 fixed", 14, INK), GREEN, sample_width=0.32),
                legend_row(M("aug. Lagrangian, r = 10 fixed", 14, INK), BLUE, sample_width=0.32),
                legend_row(M("pure penalty, r = 10<sup>k</sup>", 14, INK), ORANGE, sample_width=0.32),
            ],
            center=c2p_r(2.8, -9.0), buff=0.06,
        )
        note_r = T("AL with fixed r = 10 reaches 10⁻⁶ by k = 5; the penalty\nneeds r = 10⁶ for that (conditioning ∝ r)", 13.5, MUTED).move_to([3.52, -3.0, 0])

        self.add(head, left_panel, right_panel, ltitle, axes_l, feas, feas_lab, curves, dots, leg_l, note_l,
                 rtitle, axes_r, al_g, al10_g, pen_g, leg_r, note_r)


class PenaltyConditioning(Scene):
    """Quadratic penalty versus augmented Lagrangian: minimizer drift and Hessian conditioning (computed)."""

    def construct(self):
        from scipy.optimize import minimize
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
        import opt_data as OD
        from plotkit import field_image
        self.camera.background_color = BG
        xs_, lam_ = OD.solution()
        self.add(header("Penalty versus augmented Lagrangian near x*",
                        "min (x₁ − 1.8)² + 2(x₂ − 1.6)² s.t. g = x₁² + x₂² − 2 ≤ 0; merit functions near x* (computed)"))
        H0 = np.diag([2.0, 4.0])

        def pen(r):
            fun = lambda x: OD.f(x) + 0.5 * r * max(OD.g(x), 0) ** 2
            jac = lambda x: OD.df(x) + r * max(OD.g(x), 0) * OD.dg(x)
            def hes(x):
                gg = max(OD.g(x), 0); a = OD.dg(x)
                return H0 + r * (np.outer(a, a) + 2 * gg * np.eye(2)) if gg > 0 else H0
            return fun, jac, hes

        def al(r, lam):
            fun = lambda x: OD.f(x) + (max(lam + r * OD.g(x), 0) ** 2 - lam ** 2) / (2 * r)
            jac = lambda x: OD.df(x) + max(lam + r * OD.g(x), 0) * OD.dg(x)
            def hes(x):
                m = max(lam + r * OD.g(x), 0); a = OD.dg(x)
                return H0 + 2 * m * np.eye(2) + r * np.outer(a, a) if m > 0 else H0
            return fun, jac, hes

        cases = [("penalty, r = 1", pen(1.0)), ("penalty, r = 10", pen(10.0)), ("penalty, r = 1000", pen(1000.0)),
                 (f"aug. Lagrangian, r = 2, λ = {lam_:.3f}", al(2.0, lam_))]
        lo = np.array([0.45, 0.65]); w = 0.9
        n = 140
        X1, X2 = np.meshgrid(np.linspace(lo[0], lo[0] + w, n), np.linspace(lo[1], lo[1] + w, n))
        size = 3.0
        for i, (title, (fun, jac, hes)) in enumerate(cases):
            res = minimize(fun, xs_, jac=jac, method="BFGS", options=dict(gtol=1e-12))
            xm = res.x
            ev = np.linalg.eigvalsh(hes(xm)); kappa = ev.max() / ev.min()
            Z = np.array([[fun(np.array([a, b])) for a, b in zip(r1, r2)] for r1, r2 in zip(X1, X2)])
            Z = np.log10(Z - Z.min() + 1e-3)[::-1]
            cx = -5.25 + 3.5 * i; cy = 0.25
            self.add(field_image(Z, size, (cx, cy), cmap="seq", vmin=-3, vmax=np.log10(2.0), scale=2))
            def to_pt(p, cx=cx, cy=cy):
                return np.array([cx - size / 2 + (p[0] - lo[0]) / w * size, cy - size / 2 + (p[1] - lo[1]) / w * size, 0])
            th = np.linspace(0, np.pi / 2, 400)
            arc = [np.array([np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t)]) for t in th]
            arc = [p for p in arc if lo[0] <= p[0] <= lo[0] + w and lo[1] <= p[1] <= lo[1] + w]
            self.add(VMobject(stroke_color=ORANGE, stroke_width=2.2).set_points_as_corners([to_pt(p) for p in arc]))
            self.add(Dot(to_pt(xs_), radius=0.07, color=BG).set_stroke(INK, 2), Dot(to_pt(xm), radius=0.05, color=ROSE))
            self.add(M(title, 16, INK, BOLD).move_to([cx, cy + size / 2 + 0.25, 0]))
            self.add(M(f"g(x_r) = {OD.g(xm):.1e}", 15, INK).move_to([cx, cy - size / 2 - 0.25, 0]))
            self.add(M(f"cond(∇²) = {kappa:.0f}", 15, INK).move_to([cx, cy - size / 2 - 0.55, 0]))
        self.add(legend_block([legend_row("constraint boundary g = 0", ORANGE)], (-3.0, -2.45)))
        self.add(VGroup(M("each panel: x₁ ∈ [0.45, 1.35], x₂ ∈ [0.65, 1.55];  white ring: x*;  red dot: merit minimizer x_r", 15, MUTED), M("shading: log₁₀(merit − min), light = low", 15, MUTED)).arrange(DOWN, buff=0.06).move_to([0, -2.95, 0]))
        self.add(M("The penalty minimizer approaches x* only as r → ∞, and the Hessian's condition number grows like r; the AL hits x* at r = 2.", 16, INK).move_to([0, -3.5, 0]))


# ---------------------------------------------------------------------------
# Static substitute for a lambda/r slider, and the penalty-vs-AL animation
# ---------------------------------------------------------------------------


def _phr(g, lam, r):
    return (np.maximum(lam + r * g, 0.0) ** 2 - lam ** 2) / (2 * r)


class PHRFamily(Scene):
    """Small multiples of the PHR term: the switch g = -lambda/r moves with lambda and r."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("How λ and r move the switch of the PHR penalty",
                        "ψ(g; λ, r) = ([λ + r g]₊² − λ²)/(2r); the flat part ends at g = −λ/r (computed)"))
        cases = [("vary λ at r = 2", [(0.0, 2.0), (0.4, 2.0), (0.8, 2.0), (1.2, 2.0)], -5.9),
                 ("vary r at λ = 0.8", [(0.8, 1.0), (0.8, 2.0), (0.8, 4.0)], 1.0)]
        cols = [MUTED, BLUE, TEAL, PURPLE]
        for title, pars, ox in cases:
            c2p, ax = make_plot_axes((ox, -1.95), 5.0, 3.35, (-1.5, 0.6), (-0.45, 0.9), [-1.5, -1.0, -0.5, 0, 0.5], [-0.4, 0, 0.4, 0.8],
                                     ytick_labels=["−0.4", "0", "0.4", "0.8"], x_label="g(x)", y_label="ψ", tick_font=12, label_font=15)
            self.add(ax, Polygon(c2p(0, -0.45), c2p(0.6, -0.45), c2p(0.6, 0.9), c2p(0, 0.9), fill_color=ROSE, fill_opacity=0.06, stroke_width=0))
            self.add(M(title, 17, INK, BOLD).move_to([ox + 2.5, 1.75, 0]))
            rows = []
            for (lam, r), col in zip(pars, cols if len(pars) == 4 else cols[1:]):
                gs = np.linspace(-1.5, 0.6, 200)
                pts = [c2p(x, y) for x, y in zip(gs, _phr(gs, lam, r)) if y <= 0.9]
                self.add(VMobject(stroke_color=col, stroke_width=3.2).set_points_as_corners(pts))
                gsw = -lam / r
                self.add(Dot(c2p(gsw, -lam ** 2 / (2 * r)), radius=0.06, color=col))
                fl = -lam ** 2 / (2 * r)
                rows.append(legend_row(f"λ = {lam:g}, r = {r:g}: switch g = {gsw:.2f}, floor {fl:.2f}".replace("-0.00", "0").replace("-", "−"), col, font_size=13))
            self.add(legend_block(rows, (0, 0)).move_to([ox + 2.5, -3.35, 0]))
            self.add(M("infeasible", 13, ROSE).move_to(c2p(0.27, -0.33)))
        self.add(M("dots: switch points (−λ/r, −λ²/(2r))", 14, MUTED).move_to([0, 2.3, 0]))


class AugLagAnimation(Scene):
    """min 1/2 (x-2)^2 s.t. x = 1: pure penalty with r doubling vs AL at fixed r = 3."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalty versus augmented Lagrangian, step by step",
                        "min ½(x − 2)²  s.t.  h = x − 1 = 0, x* = 1, μ* = 1 (computed)"))
        K = 8
        r_al = 3.0
        pen = [(2.0 ** k, (2 + 2.0 ** k) / (1 + 2.0 ** k)) for k in range(K + 1)]
        al = []
        mu = 0.0
        for k in range(K + 1):
            x = (2 + r_al - mu) / (1 + r_al)
            al.append((mu, x))
            mu = mu + r_al * (x - 1)
        xl = (0.7, 2.2)
        panels = []
        for ox, title in ((-6.0, "quadratic penalty, r doubled each step"), (-1.55, "augmented Lagrangian, r = 3 fixed")):
            c2p, ax = make_plot_axes((ox, -1.6), 3.6, 3.0, xl, (0, 1.6), [1.0, 1.5, 2.0], [0, 0.5, 1.0, 1.5], x_label="x",
                                     y_label="inner objective − min" if ox < -3 else None, tick_font=12, label_font=14)
            self.add(ax, DashedLine(c2p(1, 0), c2p(1, 1.6), color=GREEN, stroke_width=2), M("x = 1", 13, GREEN).move_to(c2p(1, 1.72)),
                     M(title, 15, INK, BOLD).move_to([ox + 1.8, 2.05, 0]))
            panels.append(c2p)
        c2q, axq = make_plot_axes((3.3, -1.6), 3.35, 3.0, (0, K), (-6, 0), [0, 2, 4, 6, 8], [-6, -4, -2, 0],
                                  ytick_labels=["10⁻⁶", "10⁻⁴", "10⁻²", "1"], x_label="outer iteration k", y_label="|h(xₖ)|", tick_font=12, label_font=14,
                                  y_label_buff=0.95)
        self.add(axq, M("violation", 15, INK, BOLD).move_to([4.95, 2.05, 0]))

        def pen_fn(r):
            return lambda x: 0.5 * (x - 2) ** 2 + 0.5 * r * (x - 1) ** 2

        def al_fn(m):
            return lambda x: 0.5 * (x - 2) ** 2 + m * (x - 1) + 0.5 * r_al * (x - 1) ** 2

        def curve(c2p, fn, col):
            xs = np.linspace(*xl, 160)
            v = fn(xs) - fn(xs).min()
            pts = [c2p(a, b) for a, b in zip(xs, v) if b <= 1.6]
            return VMobject(stroke_color=col, stroke_width=3.4).set_points_smoothly(pts)

        def readout(k):
            r, xp = pen[k]
            m, xa = al[k]
            a = VGroup(M(f"k = {k}:  r = {r:g},  x = {xp:.4f}", 14, ORANGE), M(f"inner curvature 1 + r = {1 + r:g}", 14, ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([-4.2, -2.75, 0])
            b = VGroup(M(f"k = {k}:  μ = {m:.4f},  x = {xa:.5f}", 14, BLUE), M(f"inner curvature 1 + r = {1 + r_al:g}", 14, BLUE)).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([0.25, -2.75, 0])
            return VGroup(a, b)

        cp = curve(panels[0], pen_fn(pen[0][0]), ORANGE); ca = curve(panels[1], al_fn(al[0][0]), BLUE)
        dp = Dot(panels[0](pen[0][1], 0), radius=0.07, color=ORANGE); da = Dot(panels[1](al[0][1], 0), radius=0.07, color=BLUE)
        ro = readout(0)
        self.add(cp, ca, dp, da, ro)
        lv = lambda k, x: c2q(k, max(np.log10(abs(x - 1)), -6))
        self.add(Dot(lv(0, pen[0][1]), radius=0.05, color=ORANGE), Dot(lv(0, al[0][1]), radius=0.05, color=BLUE))
        self.add(legend_block([legend_row("penalty", ORANGE, font_size=14), legend_row("augmented Lagrangian", BLUE, font_size=14)], (0, 0)).move_to([4.95, -2.85, 0]))
        self.wait(2.5)
        for k in range(1, K + 1):
            ncp = curve(panels[0], pen_fn(pen[k][0]), ORANGE); nca = curve(panels[1], al_fn(al[k][0]), BLUE)
            nro = readout(k)
            # one panel at a time: penalty, then AL, then the violation plot
            self.play(Transform(cp, ncp), dp.animate.move_to(panels[0](pen[k][1], 0)), Transform(ro[0], nro[0]), run_time=0.8)
            self.play(Transform(ca, nca), da.animate.move_to(panels[1](al[k][1], 0)), Transform(ro[1], nro[1]), run_time=0.8)
            self.play(Create(Line(lv(k - 1, pen[k - 1][1]), lv(k, pen[k][1]), color=ORANGE, stroke_width=2.6)),
                      Create(Line(lv(k - 1, al[k - 1][1]), lv(k, al[k][1]), color=BLUE, stroke_width=2.6)), run_time=0.6)
            self.add(Dot(lv(k, pen[k][1]), radius=0.05, color=ORANGE), Dot(lv(k, al[k][1]), radius=0.05, color=BLUE))
            self.wait(1.2)
        self.play(FadeIn(M(f"after {K} steps: penalty |h| = {pen[K][1] - 1:.1e} with curvature {1 + pen[K][0]:g};  AL |h| = {al[K][1] - 1:.1e} with curvature {1 + r_al:g}", 15, INK, BOLD).move_to([0, -3.55, 0])), run_time=0.8)
        self.wait(7.5)
