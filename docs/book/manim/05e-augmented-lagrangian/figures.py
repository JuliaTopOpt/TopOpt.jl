"""Static Manim figures for Chapter 5e, "Optimizers: Augmented Lagrangian and SDP Barriers"."""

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
            origin=(-5.92, -1.95),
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
            origin=(1.12, -1.95),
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
            origin=(-5.92, -1.95),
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
        switch_lab = M("switch", 14, MUTED, BOLD).move_to(c2p_l(-0.28, 0.74))

        leg_l = legend_block(
            [
                legend_row(M("PHR penalty", 14, INK), TEAL, sample_width=0.34),
                legend_row(M("naive positive part", 14, INK), ORANGE, dashed=True, sample_width=0.34),
            ],
            center=c2p_l(-0.82, 1.02),
            buff=0.09,
        )
        infeas_lab = T("infeasible", 14, ROSE, BOLD).move_to(c2p_l(0.62, 1.20))

        # ---- Right: projected multiplier update ----
        rtitle = T("Projected multiplier update", 20, INK, BOLD).move_to([3.52, 1.62, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.12, -1.95),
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
        active_lab = M("g = 0", 14, INK, BOLD).move_to(c2p_r(-0.20, 1.04))
        infeas_lab_r = T("infeasible", 14, ROSE, BOLD).move_to(c2p_r(0.62, 1.35))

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
            origin=(-5.92, -1.95),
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
            origin=(1.12, -1.95),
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
        contour_lab = M("−log det S = 0, 1, 2", 14.5, BLUE, BOLD).move_to(c2p_r(1.50, 1.82))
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
        leg_l[0].next_to(dots[0], DOWN, buff=0.08)
        leg_l[2].next_to(dots[2], RIGHT, buff=0.06).shift(0.12 * DOWN)
        leg_l[3].next_to(dots[3], UP, buff=0.08)
        note_l = T("μ = 0, 0.5, 0.75, 0.875  →  minimizer x = 1.5, 1.25, 1.125, 1.0625", 13.5, MUTED).move_to([-3.52, -2.75, 0])

        rtitle = T("Constraint violation", 20, INK, BOLD).move_to([3.52, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.42, -1.95), width=4.55, height=3.00,
            xlim=(0, 6), ylim=(-8.5, 0),
            xticks=[0, 2, 4, 6], yticks=[-6, -4, -2, 0],
            ytick_labels=["10⁻⁶", "10⁻⁴", "10⁻²", "1"],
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
            pts = [c2p_r(k, np.log10(v)) for k, v in enumerate(vals) if np.log10(v) >= -6]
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
            center=c2p_r(2.6, -7.4), buff=0.06,
        )
        note_r = T("AL with r = 10 matches the penalty, which needs r = 10⁶ (conditioning ∝ r)", 13.5, MUTED).move_to([3.52, -2.75, 0])

        self.add(head, left_panel, right_panel, ltitle, axes_l, feas, feas_lab, curves, dots, leg_l, note_l,
                 rtitle, axes_r, al_g, al10_g, pen_g, leg_r, note_r)
