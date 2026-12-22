"""Static Manim figures for Chapter 10, "Optimizers: Gradient, SQP, and MMA"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Gradient descent versus Newton on an ill-conditioned quadratic
# ---------------------------------------------------------------------------


class GradientVsNewton(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Ill-conditioning slows gradient descent",
            "Gradient steps zigzag on a quadratic with κ = 20; Newton reaches the minimum in one step",
        )

        kappa = 20.0
        alpha = 2.0 / (1.0 + kappa)

        c2p, axes = make_plot_axes(
            origin=(-4.10, -2.55),
            width=8.20,
            height=4.40,
            xlim=(-2.85, 2.85),
            ylim=(-1.55, 1.55),
            xticks=[-2, 0, 2],
            yticks=[-1, 0, 1],
            xtick_labels=["−2", "0", "2"],
            ytick_labels=["−1", "0", "1"],
            x_label="x<sub>1</sub>",
            y_label="x<sub>2</sub>",
            label_font=19,
            tick_font=15,
            x_label_buff=0.46,
            y_label_buff=0.72,
        )

        zero_axes = VGroup(
            Line(c2p(-2.85, 0), c2p(2.85, 0), color=GRID, stroke_width=1.4),
            Line(c2p(0, -1.55), c2p(0, 1.55), color=GRID, stroke_width=1.4),
        )

        contours = VGroup()
        for level in [1.0, 2.25, 3.5]:
            rx = np.sqrt(2.0 * level)
            ry = np.sqrt(2.0 * level / kappa)
            contours.add(
                ParametricFunction(
                    lambda t, rx=rx, ry=ry: c2p(rx * np.cos(t), ry * np.sin(t)),
                    t_range=[0, 2 * np.pi],
                    color=AMBER_HL,
                    stroke_width=2.2,
                )
            )

        start = np.array([-2.45, 0.66])
        gd_pts = [start.copy()]
        p = start.copy()
        for _ in range(12):
            p = np.array([(1.0 - alpha) * p[0], (1.0 - kappa * alpha) * p[1]])
            gd_pts.append(p.copy())
        gd_line = VGroup()
        for a, b in zip(gd_pts[:-1], gd_pts[1:]):
            gd_line.add(Line(c2p(a[0], a[1]), c2p(b[0], b[1]), color=ORANGE, stroke_width=2.8))
        gd_dots = VGroup()
        for i, pt in enumerate(gd_pts):
            rad = 0.052 if i == 0 else 0.028
            gd_dots.add(Dot(c2p(pt[0], pt[1]), radius=rad, color=ORANGE))
        start_dot = Dot(c2p(start[0], start[1]), radius=0.065, color=INK).set_stroke(BG, width=1.2)
        start_lab = M("x<sub>0</sub>", 17, INK, BOLD).move_to(c2p(-2.62, 0.30))

        newton_arrow = arrow(c2p(start[0], start[1]), c2p(0, 0), color=BLUE, stroke_width=4.4, tip_length=0.17)
        min_dot = Dot(c2p(0, 0), radius=0.055, color=INK)
        newton_lab = M("Newton: one step", 18, BLUE, BOLD).move_to(c2p(-1.38, 1.02))
        gd_lab = M("gradient descent", 18, ORANGE, BOLD).move_to(c2p(-1.45, -0.82))

        self.add(
            head,
            axes,
            zero_axes,
            contours,
            gd_line,
            gd_dots,
            start_dot,
            start_lab,
            newton_arrow,
            min_dot,
            newton_lab,
            gd_lab,
        )


# ---------------------------------------------------------------------------
# 2. One SQP step: quadratic model with a linearized constraint
# ---------------------------------------------------------------------------


class SQPGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "SQP linearizes constraints and keeps a quadratic model",
            "At each iterate, solve a QP on the tangent constraints and repeat at the new iterate",
        )

        c2p, axes = make_plot_axes(
            origin=(-6.25, -2.15),
            width=4.30,
            height=4.30,
            xlim=(-2.0, 2.0),
            ylim=(-2.0, 2.0),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
            xtick_labels=["−1", "0", "1"],
            ytick_labels=["−1", "0", "1"],
            x_label="x<sub>1</sub>",
            y_label="x<sub>2</sub>",
            label_font=17,
            tick_font=13.5,
            x_label_buff=0.46,
            y_label_buff=0.66,
        )

        R = 1.5
        center_obj = np.array([0.55, 0.35])
        a_y = 1.2

        circle = ParametricFunction(
            lambda t: c2p(R * np.cos(t), R * np.sin(t)),
            t_range=[0, 2 * np.pi],
            color=BLUE,
            stroke_width=3.2,
        )
        circle_lab = M("h(x) = 0", 15, BLUE, BOLD).move_to(c2p(0.95, -1.78))

        contours = VGroup()
        for rad in [0.35, 0.75, 1.15]:
            contours.add(
                ParametricFunction(
                    lambda t, r=rad: c2p(
                        center_obj[0] + r * np.cos(t),
                        center_obj[1] + (r / np.sqrt(a_y)) * np.sin(t),
                    ),
                    t_range=[0, 2 * np.pi],
                    color=AMBER_HL,
                    stroke_width=2.1,
                )
            )
        contour_lab = M("f<sub>0</sub> contours", 14.5, AMBER, BOLD).move_to(c2p(-1.18, -1.68))

        xk = np.array([0.0, R])
        x1 = np.array([0.55, R])
        tangent = DashedVMobject(
            Line(c2p(-1.42, R), c2p(1.42, R), color=PURPLE, stroke_width=2.5),
            num_dashes=24,
            dashed_ratio=0.55,
            color=PURPLE,
        )
        tangent_lab = M("linearized h = 0", 14, PURPLE, BOLD).move_to(c2p(-0.98, 1.69))

        xk_pt = c2p(xk[0], xk[1])
        x1_pt = c2p(x1[0], x1[1])
        xk_dot = Dot(xk_pt, radius=0.07, color=INK).set_stroke(BG, width=1.2)
        x1_dot = Dot(x1_pt, radius=0.07, color=ORANGE).set_stroke(BG, width=1.2)
        xk_lab = M("x<sub>k</sub>", 15.5, INK, BOLD).move_to(c2p(-0.24, 1.30))
        x1_lab = M("x<sub>k</sub> + d", 15, INK, BOLD).move_to(c2p(0.92, 1.78))
        step_arrow = arrow(xk_pt, x1_pt, color=ORANGE, stroke_width=4.2, tip_length=0.13)
        step_lab = M("d", 16, ORANGE, BOLD).move_to(c2p(0.27, 1.65))

        # Right panel: only the QP subproblem.
        panel = rounded_panel([3.72, -0.35, 0], 6.30, 4.90)
        ptitle = T("Quadratic subproblem at xₖ", 21, INK, BOLD).move_to([3.72, 1.48, 0])
        qp_obj = M(
            "min<sub>d</sub>  ½ d<sup>T</sup>W<sub>k</sub>d + ∇f<sub>0</sub>(x<sub>k</sub>)<sup>T</sup>d",
            20,
            INK,
            BOLD,
        ).move_to([3.72, 0.55, 0])
        qp_con = M("s.t.   h(x<sub>k</sub>) + A<sub>k</sub>d = 0", 18, MUTED).move_to([3.72, -0.15, 0])
        update = M("x<sub>k+1</sub> = x<sub>k</sub> + d,  then relinearize", 18, BLUE, BOLD).move_to(
            [3.72, -1.18, 0]
        )

        self.add(
            head,
            axes,
            contours,
            circle,
            circle_lab,
            contour_lab,
            tangent,
            tangent_lab,
            xk_dot,
            x1_dot,
            step_arrow,
            xk_lab,
            x1_lab,
            step_lab,
            panel,
            ptitle,
            qp_obj,
            qp_con,
            update,
        )


# ---------------------------------------------------------------------------
# 3. MMA convex approximation, move limits, and the lift parameter
# ---------------------------------------------------------------------------


class MMAApproximation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "MMA builds a separable convex local model",
            "Matches value and slope at x<sup>k</sup>; convex, separable, with asymptotes L and U",
        )

        left_panel = rounded_panel([-3.55, -0.35, 0], 6.60, 4.90)
        right_panel = rounded_panel([3.55, -0.35, 0], 6.60, 4.90)

        ltitle = T("Asymptotes and move limits", 21, INK, BOLD).move_to([-3.55, 1.72, 0])
        lsub = M("f(x) = x<sup>2</sup>,  x<sup>k</sup> = 1,  σ = 1", 16, MUTED).move_to(
            [-3.55, 1.34, 0]
        )
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.65, -2.10),
            width=4.55,
            height=2.95,
            xlim=(-0.15, 2.15),
            ylim=(-1.0, 4.2),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1", "1.5", "2"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="x",
            y_label="value",
            label_font=16,
            tick_font=13,
            x_label_buff=0.43,
            y_label_buff=0.64,
        )

        move_band = Polygon(
            c2p_l(0.1, -1.0),
            c2p_l(1.9, -1.0),
            c2p_l(1.9, 4.2),
            c2p_l(0.1, 4.2),
            fill_color=BLUE,
            fill_opacity=0.055,
            stroke_width=0,
        )
        asymp_l = DashedVMobject(
            Line(c2p_l(0, -1.0), c2p_l(0, 4.2), color=MUTED, stroke_width=2.0),
            num_dashes=14,
            dashed_ratio=0.55,
            color=MUTED,
        )
        asymp_u = DashedVMobject(
            Line(c2p_l(2, -1.0), c2p_l(2, 4.2), color=MUTED, stroke_width=2.0),
            num_dashes=14,
            dashed_ratio=0.55,
            color=MUTED,
        )
        true_l = plot_curve(c2p_l, lambda x: x * x, (0, 1.96), BLUE, stroke_width=3.8)
        approx_l = plot_curve(c2p_l, lambda x: -1 + 2 / (2 - x), (0.04, 1.61), ORANGE, stroke_width=4.2)
        xk_l_dot = Dot(c2p_l(1.0, 1.0), radius=0.065, color=INK).set_stroke(BG, width=1.2)

        leg_l = legend_block(
            [
                legend_row(M("true f", 14.5, INK), BLUE, sample_width=0.34),
                legend_row(M("MMA model", 14.5, INK), ORANGE, sample_width=0.34),
                legend_row(M("asymptote", 14.5, INK), MUTED, dashed=True, sample_width=0.34),
            ],
            center=c2p_l(0.66, 3.20),
            buff=0.10,
        )

        rtitle = T("Lift raises the model", 21, INK, BOLD).move_to([3.55, 1.72, 0])
        rsub = M("ρ = 0 vs ρ = 0.5,  same σ = 1", 16, MUTED).move_to([3.55, 1.34, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.20, -2.10),
            width=4.55,
            height=2.95,
            xlim=(-0.15, 2.15),
            ylim=(-1.0, 4.2),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1", "1.5", "2"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="x",
            y_label="value",
            label_font=16,
            tick_font=13,
            x_label_buff=0.43,
            y_label_buff=0.64,
        )

        asymp_lr = DashedVMobject(
            Line(c2p_r(0, -1.0), c2p_r(0, 4.2), color=MUTED, stroke_width=2.0),
            num_dashes=14,
            dashed_ratio=0.55,
            color=MUTED,
        )
        asymp_ur = DashedVMobject(
            Line(c2p_r(2, -1.0), c2p_r(2, 4.2), color=MUTED, stroke_width=2.0),
            num_dashes=14,
            dashed_ratio=0.55,
            color=MUTED,
        )

        def lifted(x, rho=0.5):
            p = 2.0 + rho / 4.0
            q = rho / 4.0
            r = 1.0 - (p + q)
            return r + p / (2.0 - x) + q / x

        true_r = plot_curve(c2p_r, lambda x: x * x, (0, 1.96), BLUE, stroke_width=3.6)
        approx_r0 = plot_curve(c2p_r, lambda x: -1 + 2 / (2 - x), (0.04, 1.61), ORANGE, stroke_width=3.6)
        approx_rl = plot_curve(c2p_r, lifted, (0.030, 1.605), PURPLE, stroke_width=4.0)
        xk_r_dot = Dot(c2p_r(1.0, 1.0), radius=0.065, color=INK).set_stroke(BG, width=1.2)

        leg_r = legend_block(
            [
                legend_row(M("true f", 14.5, INK), BLUE, sample_width=0.34),
                legend_row(M("ρ = 0", 14.5, INK), ORANGE, sample_width=0.34),
                legend_row(M("ρ = 0.5", 14.5, INK), PURPLE, sample_width=0.34),
            ],
            center=c2p_r(0.66, 3.20),
            buff=0.10,
        )

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            lsub,
            rtitle,
            rsub,
            axes_l,
            axes_r,
            move_band,
            asymp_l,
            asymp_u,
            true_l,
            approx_l,
            xk_l_dot,
            leg_l,
            asymp_lr,
            asymp_ur,
            true_r,
            approx_r0,
            approx_rl,
            xk_r_dot,
            leg_r,
        )


# ---------------------------------------------------------------------------
# 4. Moving asymptote update rule
# ---------------------------------------------------------------------------


class MMAAsymptotes(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Asymptotes tighten on oscillation and relax on progress",
            "The half-width σ changes after iteration 2 according to the signs of consecutive steps",
        )

        left_panel = rounded_panel([-3.55, -0.35, 0], 6.60, 4.90)
        right_panel = rounded_panel([3.55, -0.35, 0], 6.60, 4.90)

        ltitle = T("Oscillating steps tighten", 21, INK, BOLD).move_to([-3.55, 1.72, 0])
        lsub = T("alternating step signs", 16, MUTED).move_to([-3.55, 1.34, 0])
        rtitle = T("Same-sign steps relax", 21, INK, BOLD).move_to([3.55, 1.72, 0])
        rsub = T("consistent progress", 16, MUTED).move_to([3.55, 1.34, 0])

        def axes_for(origin):
            return make_plot_axes(
                origin=origin,
                width=4.75,
                height=3.10,
                xlim=(0.4, 6.6),
                ylim=(0.0, 1.0),
                xticks=[1, 2, 3, 4, 5, 6],
                yticks=[0.0, 0.5, 1.0],
                xtick_labels=["1", "2", "3", "4", "5", "6"],
                ytick_labels=["0", "0.5", "1"],
                x_label="outer iteration k",
                y_label="coordinate x<sub>j</sub>",
                label_font=16,
                tick_font=13,
                x_label_buff=0.46,
                y_label_buff=0.80,
            )

        c2p_l, axes_l = axes_for((-5.85, -2.05))
        c2p_r, axes_r = axes_for((1.05, -2.05))

        def draw_band(c2p, ks, xs, sigmas, color):
            bars = VGroup()
            caps = VGroup()
            pts = VGroup()
            segs = VGroup()
            for k, x, sig in zip(ks, xs, sigmas):
                low = c2p(k, max(0.0, x - sig))
                high = c2p(k, min(1.0, x + sig))
                rect = Rectangle(
                    width=0.16,
                    height=high[1] - low[1],
                    fill_color=color,
                    fill_opacity=0.24,
                    stroke_width=0,
                ).move_to([low[0], (low[1] + high[1]) / 2, 0])
                bars.add(rect)
                caps.add(Line([low[0] - 0.11, low[1], 0], [low[0] + 0.11, low[1], 0], color=color, stroke_width=2.0))
                caps.add(
                    Line([high[0] - 0.11, high[1], 0], [high[0] + 0.11, high[1], 0], color=color, stroke_width=2.0)
                )
                pts.add(Dot(c2p(k, x), radius=0.052, color=color).set_stroke(BG, width=1.0))
            for k in range(ks[0], ks[-1]):
                segs.add(Line(c2p(k, xs[k - 1]), c2p(k + 1, xs[k]), color=color, stroke_width=2.8))
            return VGroup(bars, caps, segs, pts)

        ks = [1, 2, 3, 4, 5, 6]
        xs_left = [0.50, 0.78, 0.27, 0.63, 0.38, 0.52]
        sig_left = [0.22, 0.22, 0.154, 0.108, 0.0755, 0.053]
        left_art = draw_band(c2p_l, ks, xs_left, sig_left, ORANGE)
        left_tag = M("σ × 0.7", 18, ORANGE, BOLD).move_to(c2p_l(4.85, 0.86))

        xs_right = [0.15, 0.27, 0.38, 0.48, 0.57, 0.65]
        sig_right = [0.055, 0.055, 0.066, 0.079, 0.095, 0.114]
        right_art = draw_band(c2p_r, ks, xs_right, sig_right, BLUE)
        right_tag = M("σ × 1.2", 18, BLUE, BOLD).move_to(c2p_r(4.85, 0.86))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            lsub,
            rtitle,
            rsub,
            axes_l,
            axes_r,
            left_art,
            left_tag,
            right_art,
            right_tag,
        )
