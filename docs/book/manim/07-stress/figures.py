"""Static Manim figures for Chapter 10, "Stress Constraints"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Stress relaxation and the singular optimum
# ---------------------------------------------------------------------------


class StressRelaxation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Relaxation makes low-density elements feasible",
            "Both relaxations let ρ → 0 be feasible; the physical stress still needs a final check",
        )

        panels = VGroup(
            rounded_panel([-3.45, -0.35, 0], 6.25, 4.55),
            rounded_panel([3.45, -0.35, 0], 6.25, 4.55),
        )

        # Left: qp-relaxation, relaxed stress rho^q * sigma.
        ltitle = T("qp-relaxation, q = 0.5", 22, INK, BOLD).move_to([-3.45, 1.55, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.75, -2.05),
            width=4.70,
            height=2.85,
            xlim=(0, 1),
            ylim=(0, 1.75),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.5, 1, 1.5],
            x_label="density  ρ<sub>e</sub>",
            y_label="relaxed stress / σ<sub>lim</sub>",
            tick_font=14,
            label_font=17,
            x_label_buff=0.45,
            y_label_buff=0.70,
        )
        limit_l = dashed_segment(c2p_l, 0, 1.0, 1, 1.0, color=INK)
        limit_lab = T("limit", 16, INK, BOLD).move_to(c2p_l(0.87, 1.11))
        rho_star = (1.0 / 1.5) ** 2
        feas_l = Polygon(
            c2p_l(0, 0),
            c2p_l(rho_star, 0),
            c2p_l(rho_star, 1.0),
            c2p_l(0, 1.0),
            fill_color=GREEN,
            fill_opacity=0.10,
            stroke_width=0,
        )
        micro_l = Line(c2p_l(0, 1.5), c2p_l(1, 1.5), color=BLUE, stroke_width=3.8)
        relaxed_l = plot_curve(c2p_l, lambda r: 1.5 * np.sqrt(max(r, 0.0)), (0.0, 1.0), ORANGE, stroke_width=4.2)
        cross_l = Dot(c2p_l(rho_star, 1.0), radius=0.065, color=ORANGE)
        feas_lab = T("feasible", 16, GREEN, BOLD).move_to(c2p_l(0.20, 0.36))
        micro_lab = M("microscopic σ<sub>e</sub>", 16.5, BLUE, BOLD).move_to(c2p_l(0.30, 1.61))
        relaxed_lab = M("ρ<sub>e</sub><sup>q</sup>σ<sub>e</sub>", 17, ORANGE, BOLD).move_to(c2p_l(0.31, 1.27))

        # Right: epsilon-relaxation, allowed stress 1 + eps / rho.
        rtitle = T("ε-relaxation, ε = 0.06", 22, INK, BOLD).move_to([3.45, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.05, -2.05),
            width=4.70,
            height=2.85,
            xlim=(0, 1),
            ylim=(0, 2.0),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.5, 1, 1.5, 2],
            x_label="density  ρ<sub>e</sub>",
            y_label="allowed stress ratio",
            tick_font=14,
            label_font=17,
            x_label_buff=0.45,
            y_label_buff=0.70,
        )
        eps = 0.06
        allowed = lambda r: 1.0 + eps / r
        pts = [c2p_r(0, 0), c2p_r(0, 2.0)]
        for r in np.linspace(0.06, 1.0, 90):
            pts.append(c2p_r(r, allowed(r)))
        pts.append(c2p_r(1.0, 0))
        feas_r = Polygon(*pts, fill_color=GREEN, fill_opacity=0.10, stroke_width=0)
        limit_r = dashed_segment(c2p_r, 0, 1.0, 1, 1.0, color=INK)
        limit_lab_r = T("limit", 16, INK, BOLD).move_to(c2p_r(0.22, 1.11))
        curve_r = plot_curve(c2p_r, allowed, (0.06, 1.0), PURPLE, stroke_width=4.2)
        curve_lab = M("1 + ε/ρ<sub>e</sub>", 17, PURPLE, BOLD).move_to(c2p_r(0.60, 1.60))
        feas_lab_r = T("feasible", 16, GREEN, BOLD).move_to(c2p_r(0.68, 0.46))

        self.add(
            head,
            panels,
            ltitle,
            axes_l,
            feas_l,
            limit_l,
            limit_lab,
            micro_l,
            micro_lab,
            relaxed_l,
            relaxed_lab,
            cross_l,
            feas_lab,
            rtitle,
            axes_r,
            feas_r,
            limit_r,
            limit_lab_r,
            curve_r,
            curve_lab,
            feas_lab_r,
        )


# ---------------------------------------------------------------------------
# 2. Aggregation bounds on the peak stress
# ---------------------------------------------------------------------------


class StressAggregation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Smooth aggregates bracket the peak stress",
            "12 illustrative element stresses; p = 8 and γ = 10",
        )

        panel = rounded_panel([0, -0.35, 0], 11.8, 5.05)

        stresses = np.array([0.32, 0.44, 0.29, 0.56, 0.38, 0.48, 0.35, 0.61, 0.41, 0.52, 0.36, 0.45])
        N = len(stresses)
        p = 8.0
        gamma = 10.0
        sigma_lim = 0.60
        peak = float(stresses.max())
        lpn = float(np.sum(stresses**p) ** (1.0 / p))
        pmean = lpn / N ** (1.0 / p)
        g = stresses / sigma_lim - 1.0
        gmax = float(g.max())
        ks_g = gmax + float(np.log(np.sum(np.exp(gamma * (g - gmax)))) / gamma)
        ks_stress = sigma_lim * (1.0 + ks_g)

        c2p, axes = make_plot_axes(
            origin=(-4.80, -1.85),
            width=9.70,
            height=2.55,
            xlim=(0.4, N + 0.6),
            ylim=(0, 0.80),
            xticks=list(range(1, N + 1)),
            yticks=[0, 0.2, 0.4, 0.6, 0.8],
            x_label="element  e",
            y_label="stress  s<sub>e</sub>",
            tick_font=15,
            label_font=18,
            x_label_buff=0.44,
            y_label_buff=0.64,
        )
        bars = VGroup()
        for i, val in enumerate(stresses, start=1):
            top = c2p(i, val)
            bottom = c2p(i, 0)
            bar = Rectangle(
                width=0.42,
                height=top[1] - bottom[1],
                fill_color="#CBD5E1",
                fill_opacity=1,
                stroke_color="#94A3B8",
                stroke_width=1.0,
            ).move_to([top[0], (top[1] + bottom[1]) / 2, 0])
            bars.add(bar)
            if i == 8:
                bars.add(
                    Rectangle(
                        width=0.42,
                        height=top[1] - bottom[1],
                        fill_color=ORANGE,
                        fill_opacity=0.85,
                        stroke_width=0,
                    ).move_to(bar.get_center())
                )

        peak_line = dashed_segment(c2p, 0.4, peak, N + 0.6, peak, color=INK)
        pnorm_line = dashed_segment(c2p, 0.4, lpn, N + 0.6, lpn, color=ORANGE)
        pmean_line = dashed_segment(c2p, 0.4, pmean, N + 0.6, pmean, color=BLUE)
        ks_line = dashed_segment(c2p, 0.4, ks_stress, N + 0.6, ks_stress, color=TEAL)

        legend = VGroup(
            legend_row(M("true max", 17, INK), INK, dashed=True, sample_width=0.38),
            legend_row(M("p-norm", 17, INK), ORANGE, dashed=True, sample_width=0.38),
            legend_row(M("KS", 17, INK), TEAL, dashed=True, sample_width=0.38),
            legend_row(M("p-mean", 17, INK), BLUE, dashed=True, sample_width=0.38),
        ).arrange(RIGHT, buff=0.55).move_to([0, -2.64, 0])

        self.add(head, panel, axes, bars, peak_line, pnorm_line, pmean_line, ks_line, legend)


# ---------------------------------------------------------------------------
# 3. Two contributions to the p-norm stress sensitivity
# ---------------------------------------------------------------------------


class StressSensitivity(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The p-norm stress gradient has two parts",
            "an explicit density weight plus an adjoint term for the dependence on u",
        )

        left_bg = rounded_panel([-3.25, 0.0, 0], 5.65, 3.15, fill="#EFF6FF", stroke="#BFDBFE", radius=0.16)
        right_bg = rounded_panel([3.25, 0.0, 0], 5.65, 3.15, fill="#FFF7ED", stroke=AMBER_STROKE, radius=0.16)

        lt = M("Explicit density weight", 21, BLUE, BOLD).move_to([-3.25, 0.72, 0])
        l_eq = M(
            "∂J<sub>σ</sub>/∂ρ<sub>e</sub> |<sub>u</sub> = q J<sub>σ</sub><sup>1−p</sup> ρ<sub>e</sub><sup>qp−1</sup> s<sub>e</sub><sup>p</sup>",
            22,
            INK,
            BOLD,
        ).move_to([-3.25, -0.12, 0])

        rt = M("Adjoint displacement term", 21, AMBER, BOLD).move_to([3.25, 0.72, 0])
        r_eq1 = M("K λ<sub>σ</sub> = ∂J<sub>σ</sub>/∂u", 23, INK, BOLD).move_to([3.25, 0.18, 0])
        r_eq2 = M("− g′(ρ<sub>e</sub>) λ<sub>σ,e</sub><sup>T</sup> K<sub>e</sub><sup>0</sup> u<sub>e</sub>", 23, INK, BOLD).move_to(
            [3.25, -0.46, 0]
        )

        plus = T("+", 42, MUTED, BOLD).move_to([0, 0.05, 0])

        self.add(head, left_bg, right_bg, lt, l_eq, rt, r_eq1, r_eq2, plus)


# ---------------------------------------------------------------------------
# 4. Stress-limit calibration workflow (animation)
# ---------------------------------------------------------------------------


def _l_bracket(center, rounded=False, stress_spot=False, load=True):
    """Draw a small L-bracket sketch centered at `center`."""
    cx, cy = center
    xL, xR, xm = -2.0, 1.5, -0.45
    yB, yM, yT = -0.95, -0.10, 0.80
    r = 0.30
    pts = [(xL, yB), (xR, yB), (xR, yM)]
    if rounded:
        pts.append((xm + r, yM))
        for th in np.linspace(-PI / 2, -PI, 14):
            pts.append((xm + r + r * np.cos(th), yM + r + r * np.sin(th)))
        pts.append((xm, yT))
    else:
        pts.extend([(xm, yM), (xm, yT)])
    pts.append((xL, yT))
    pts = [np.array([cx + x, cy + y, 0]) for x, y in pts]
    plate = Polygon(*pts, fill_color="#EEF2F7", fill_opacity=1, stroke_color=MUTED, stroke_width=2.6)

    g = VGroup(plate)
    # fixed top edge of the left arm
    g.add(Line([cx + xL, cy + yT, 0], [cx + xm, cy + yT, 0], color=INK, stroke_width=5))
    for xx in np.linspace(xL + 0.12, xm - 0.12, 4):
        g.add(Line([cx + xx, cy + yT, 0], [cx + xx - 0.13, cy + yT + 0.17, 0], color=INK, stroke_width=2.2))
    if load:
        load_ys = np.linspace(yB + 0.18, yM - 0.12, 5)
        for yy in load_ys:
            g.add(Dot([cx + xR, cy + yy, 0], radius=0.045, color=ORANGE))
            g.add(
                Circle(radius=0.07, color=ORANGE, fill_opacity=0, stroke_width=1.5).move_to(
                    [cx + xR, cy + yy, 0]
                )
            )
        g.add(arrow([cx + xR + 0.34, cy + yM + 0.12, 0], [cx + xR + 0.34, cy + yB - 0.02, 0], color=ORANGE, stroke_width=3.8, tip_length=0.13))
        g.add(Line([cx + xR, cy + (yB + yM) / 2, 0], [cx + xR + 0.34, cy + (yB + yM) / 2, 0], color=ORANGE, stroke_width=2.0))
    if stress_spot:
        g.add(
            Circle(radius=0.32, color=ROSE, stroke_width=2.0, fill_color=ROSE, fill_opacity=0.12).move_to(
                [cx + xm, cy + yM, 0]
            )
        )
        g.add(Circle(radius=0.16, color=ROSE, stroke_width=2.6, fill_opacity=0).move_to([cx + xm, cy + yM, 0]))
    if rounded:
        # emphasize the rounded corner with a small orange marker
        g.add(
            Arc(radius=r, start_angle=PI, angle=PI / 2, color=ORANGE, stroke_width=4.0).move_arc_center_to(
                [cx + xm + r, cy + yM + r, 0]
            )
        )
    return g


class StressCalibration(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Calibrating and checking a stress limit",
            "set the limit from the all-solid stress field, then verify the microscopic stress",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: all-solid stress field.
        a1 = VGroup()
        a1.add(T("1 · Evaluate the all-solid stress field", 26, BLUE, BOLD).move_to([0, 2.02, 0]))
        a1.add(_l_bracket((-2.15, -0.45), rounded=False, stress_spot=True, load=True))
        a1.add(M("stress peak", 16, ROSE, BOLD).move_to([-1.75, 0.02, 0]))
        a1.add(
            VGroup(
                T("The all-solid stress field", 20, INK),
                T("peaks at the re-entrant corner.", 20, INK),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to([1.05, -0.15, 0], aligned_edge=LEFT)
        )
        self.play(FadeIn(a1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: choose the limit above the solid peak.
        a2 = VGroup()
        a2.add(T("2 · Set the stress limit from the solid peak", 26, BLUE, BOLD).move_to([0, 2.02, 0]))
        xp, xl = -1.65, 1.65
        axis_line = Line([-4.6, 0.05, 0], [4.6, 0.05, 0], color=AXIS, stroke_width=2.6)
        a2.add(axis_line)
        a2.add(Line([xp, -0.10, 0], [xp, 0.20, 0], color=INK, stroke_width=3.0))
        a2.add(Dot([xp, 0.05, 0], radius=0.075, color=INK))
        a2.add(Line([xl, -0.10, 0], [xl, 0.20, 0], color=ORANGE, stroke_width=3.4))
        a2.add(Dot([xl, 0.05, 0], radius=0.085, color=ORANGE))
        a2.add(T("all-solid peak", 18, INK, BOLD).move_to([xp, -0.55, 0]))
        a2.add(M("σ<sub>lim</sub>", 22, ORANGE, BOLD).move_to([xl, 0.62, 0]))
        a2.add(arrow([xp + 0.25, 0.05, 0], [xl - 0.25, 0.05, 0], color=ORANGE, stroke_width=3.2, tip_length=0.12))
        a2.add(T("choose the limit above the peak", 20, INK).move_to([0, 1.25, 0]))
        self.play(FadeOut(a1), run_time=0.35)
        self.play(FadeIn(a2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.2)

        # Act 3: optimize with relaxation and aggregation.
        a3 = VGroup()
        a3.add(T("3 · Optimize with relaxed, aggregated stress", 26, BLUE, BOLD).move_to([0, 2.02, 0]))
        a3.add(_l_bracket((-2.15, -0.45), rounded=True, stress_spot=False, load=True))
        a3.add(T("rounded corner", 16, ORANGE, BOLD).move_to([-1.55, 0.05, 0]))
        a3.add(
            VGroup(
                T("Relaxed stress and a smooth aggregate", 19, INK),
                T("drive the optimizer;", 19, INK),
                T("the re-entrant corner rounds.", 19, INK),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([1.05, -0.15, 0], aligned_edge=LEFT)
        )
        self.play(FadeOut(a2), run_time=0.35)
        self.play(FadeIn(a3, shift=UP * 0.05), run_time=0.45)
        self.wait(2.4)

        # Act 4: verify microscopic stress and connectivity.
        a4 = VGroup()
        a4.add(T("4 · Verify microscopic stress and connectivity", 26, BLUE, BOLD).move_to([0, 2.02, 0]))
        a4.add(_l_bracket((-2.15, -0.45), rounded=True, stress_spot=False, load=True))
        a4.add(
            VGroup(
                M("Re-evaluate σ<sub>vm</sub> on solid elements.", 19, INK),
                T("Check connectivity and the physical peak.", 19, INK),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to([1.05, -0.15, 0], aligned_edge=LEFT)
        )
        self.play(FadeOut(a3), run_time=0.35)
        self.play(FadeIn(a4, shift=UP * 0.05), run_time=0.45)
        self.wait(4.0)
