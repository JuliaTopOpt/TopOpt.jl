"""Static Manim figures for Chapter 22, "Stress Constraints"."""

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
            origin=(-5.62, -1.93),
            width=4.60,
            height=2.75,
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
        xmin_dot = Dot(c2p_l(0.0, 1.5 * np.sqrt(1e-3)), radius=0.06, color=ROSE)
        xmin_lab = M("x<sub>min</sub> = 10<sup>−3</sup>: ρ<sup>q</sup>σ = 0.03σ,\n"
                     "fine here, but σ grows\n~1/x<sub>min</sub> if all turns void",
                     12.5, ROSE).move_to(c2p_l(0.975, 0.42), aligned_edge=RIGHT)
        xmin_arrow = arrow(c2p_l(0.335, 0.1), c2p_l(0.025, 0.06), color=ROSE, stroke_width=2.5, tip_length=0.1)
        micro_lab = M("microscopic σ<sub>e</sub>", 16.5, BLUE, BOLD).move_to(c2p_l(0.30, 1.61))
        relaxed_lab = M("ρ<sub>e</sub><sup>q</sup>σ<sub>e</sub>", 17, ORANGE, BOLD).move_to(c2p_l(0.31, 1.27))

        # Right: epsilon-relaxation, allowed stress 1 + eps / rho.
        rtitle = T("ε-relaxation, ε = 0.06", 22, INK, BOLD).move_to([3.45, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.18, -1.93),
            width=4.60,
            height=2.75,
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
            xmin_dot,
            xmin_lab,
            xmin_arrow,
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
            "Smooth aggregates bracket the peak",
            "12 illustrative element stresses; the weights show which elements receive gradient",
        )
        stresses = np.array([0.32, 0.44, 0.29, 0.56, 0.38, 0.48, 0.35, 0.61, 0.41, 0.52, 0.36, 0.45])
        N = len(stresses)
        sigma_lim = 0.60
        peak = float(stresses.max())

        def pnorm(s, p):
            return float(np.sum(s ** p) ** (1.0 / p))

        def ks(s, gamma):
            g = s / sigma_lim - 1.0
            gm = g.max()
            return sigma_lim * (1.0 + gm + np.log(np.sum(np.exp(gamma * (g - gm)))) / gamma)

        def w_pnorm(s, p):
            w = s ** (p - 1)
            return w / w.sum()

        def w_ks(s, gamma):
            g = gamma * (s / sigma_lim - 1.0)
            w = np.exp(g - g.max())
            return w / w.sum()

        self.add(head, rounded_panel([-2.55, 0.55, 0], 8.7, 3.05), rounded_panel([-2.55, -2.35, 0], 8.7, 2.55),
                 rounded_panel([4.45, -0.85, 0], 4.75, 5.85))

        # --- top: stresses and aggregate values (p = 8, gamma = 10)
        c2p, axes = make_plot_axes(origin=(-6.05, -0.6), width=6.85, height=1.85, xlim=(0.4, N + 0.6), ylim=(0, 0.85),
                                   xticks=list(range(1, N + 1)), yticks=[0, 0.2, 0.4, 0.6, 0.8], x_label=None,
                                   y_label="stress s<sub>e</sub>", tick_font=13, label_font=15, y_label_buff=0.55)
        bars = VGroup()
        for i, val in enumerate(stresses, start=1):
            top, bot = c2p(i, val), c2p(i, 0)
            bars.add(Rectangle(width=0.36, height=top[1] - bot[1], fill_color=ORANGE if i == 8 else "#CBD5E1",
                               fill_opacity=1, stroke_color="#94A3B8", stroke_width=1.0)
                     .move_to([top[0], (top[1] + bot[1]) / 2, 0]))
        lpn, pmean, ksv = pnorm(stresses, 8), pnorm(stresses, 8) / N ** (1 / 8), ks(stresses, 10)
        lines = VGroup(
            dashed_segment(c2p, 0.4, peak, N + 0.6, peak, color=INK),
            dashed_segment(c2p, 0.4, lpn, N + 0.6, lpn, color=ORANGE),
            dashed_segment(c2p, 0.4, pmean, N + 0.6, pmean, color=BLUE),
            dashed_segment(c2p, 0.4, ksv, N + 0.6, ksv, color=TEAL),
        )
        leg = VGroup(
            legend_row(M(f"max: {peak:.2f}", 14, INK), INK, dashed=True, sample_width=0.3),
            legend_row(M(f"p-norm (p = 8): {lpn:.2f}", 14, INK), ORANGE, dashed=True, sample_width=0.3),
            legend_row(M(f"KS (γ = 10): {ksv:.2f}", 14, INK), TEAL, dashed=True, sample_width=0.3),
            legend_row(M(f"p-mean: {pmean:.2f}", 14, INK), BLUE, dashed=True, sample_width=0.3),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.4, 0.08), col_alignments="ll").move_to([-2.55, 1.68, 0])
        self.add(axes, bars, lines, leg)

        # --- bottom: gradient weights (share of the gradient per element)
        c2q, axq = make_plot_axes(origin=(-6.05, -3.25), width=6.85, height=1.4, xlim=(0.4, N + 0.6), ylim=(0, 1.0),
                                  xticks=list(range(1, N + 1)), yticks=[0, 0.5, 1.0], x_label=None,
                                  y_label="gradient share", tick_font=13, label_font=15, y_label_buff=0.55)
        self.add(axq)
        sets = [(w_pnorm(stresses, 8), ORANGE, -0.27), (w_pnorm(stresses, 32), "#9A3412", -0.09),
                (w_ks(stresses, 10), TEAL, 0.09), (w_ks(stresses, 60), "#115E59", 0.27)]
        for w, col, off in sets:
            for i, val in enumerate(w, start=1):
                top, bot = c2q(i + off, val), c2q(i + off, 0)
                if top[1] - bot[1] > 0.004:
                    self.add(Rectangle(width=0.15, height=top[1] - bot[1], fill_color=col, fill_opacity=0.9,
                                       stroke_width=0).move_to([top[0], (top[1] + bot[1]) / 2, 0]))
        self.add(VGroup(
            legend_row(M("p = 8", 13, INK), ORANGE, sample_width=0.25),
            legend_row(M("p = 32", 13, INK), "#9A3412", sample_width=0.25),
            legend_row(M("γ = 10", 13, INK), TEAL, sample_width=0.25),
            legend_row(M("γ = 60", 13, INK), "#115E59", sample_width=0.25),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.35, 0.06), col_alignments="ll").move_to([0.0, -1.47, 0]))
        self.add(M("larger p or γ: weight\nconcentrates on element 8", 12, MUTED).move_to([-4.6, -1.47, 0]))

        # --- right: overestimate of the upper bounds as N grows (all stresses equal)
        self.add(T("Upper bounds versus N", 18, INK, BOLD).move_to([4.45, 1.7, 0]))
        self.add(M("all N stresses equal to the max", 14, MUTED).move_to([4.45, 1.35, 0]))
        c2r, axr = make_plot_axes(origin=(2.75, -2.6), width=3.4, height=3.4, xlim=(1, 5), ylim=(1, 4),
                                  xticks=[1, 2, 3, 4, 5], xtick_labels=["10", "10²", "10³", "10⁴", "10⁵"],
                                  yticks=[1, 2, 3, 4], x_label="number of elements N",
                                  y_label="aggregate / max", tick_font=13, label_font=15, x_label_buff=0.45,
                                  y_label_buff=0.42)
        self.add(axr)
        for p_, col in [(8, ORANGE), (32, "#9A3412")]:
            self.add(plot_curve(c2r, lambda lg: 10 ** (lg / p_), (1, 5), col, stroke_width=3.5))
        for g_, col in [(10, TEAL)]:
            # KS of g = s/s_lim - 1 with s = s_lim: KS = log(N)/gamma, i.e. ratio 1 + log(N)/gamma
            self.add(plot_curve(c2r, lambda lg: 1 + lg * np.log(10) / g_, (1, 5), col, stroke_width=3.5))
        self.add(M("p-norm, p = 8:  N<sup>1/8</sup>", 13, ORANGE, BOLD).move_to(c2r(2.4, 3.55)))
        self.add(M("p = 32", 13, "#9A3412", BOLD).move_to(c2r(3.0, 1.45)))
        self.add(M("KS, γ = 10:\n1 + log(N)/γ", 13, TEAL, BOLD).move_to(c2r(4.3, 2.55)))
        self.add(M(f"N = 10⁴, p = 8: factor {1e4 ** (1 / 8):.1f}", 13, INK).move_to([4.45, -3.45, 0]))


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
        self.add(head)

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
        self.add(a1)
        self.wait(2.8)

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
        self.play(FadeOut(a1), FadeIn(a2, shift=UP * 0.05), run_time=0.6)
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
        self.play(FadeOut(a2), FadeIn(a3, shift=UP * 0.05), run_time=0.6)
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
        self.play(FadeOut(a3), FadeIn(a4, shift=UP * 0.05), run_time=0.6)
        self.wait(4.0)


# ===========================================================================
# Computed figures (TopOpt.jl data from lbracket_stress.jl and stress_fields.jl;
# the three-bar truss in stress_data.py is closed form). Shared helpers first.
# ===========================================================================

import stress_data as sd

def cached(name, fn):
    """The data are read from committed TopOpt.jl output; nothing to cache."""
    return fn()


def _fe(name):
    """TopOpt.jl finite-element results written by stress_fields.jl."""
    import json
    raw = json.loads((sd.JULIA_OUT / name).read_text())

    def arr(v):
        return np.array([[np.nan if x is None else x for x in r] for r in v], float) if v and isinstance(v[0], list) \
            else np.array([np.nan if x is None else x for x in v], float)

    return {k: (arr(v) if isinstance(v, list) else ({kk: arr(vv) for kk, vv in v.items()} if isinstance(v, dict) else v))
            for k, v in raw.items()}


def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def ramp(stops):
    """Piecewise-linear colormap from a list of hex colours; returns f(t)->RGB (0..255)."""
    cols = np.array([_hex_rgb(c) for c in stops])
    xs = np.linspace(0, 1, len(stops))

    def f(t):
        t = np.clip(np.asarray(t, float), 0, 1)
        return np.stack([np.interp(t, xs, cols[:, k]) for k in range(3)], axis=-1)

    return f


HEAT = ramp(["#FFFFFF", "#FDE68A", "#F59E0B", "#DC2626", "#7F1D1D"])
DIVERGE = ramp(["#1D4ED8", "#93C5FD", "#FFFFFF", "#FCA5A5", "#B91C1C"])
GRAYS = ramp(["#F8FAFC", "#1E293B"])


def field_img(a, cmap, width, scale=6, alpha=None):
    """Raster a 2-D array (row 0 at the top) through `cmap`; NaN cells are transparent."""
    a = np.asarray(a, float)
    rgb = cmap(np.nan_to_num(a))
    A = np.where(np.isnan(a), 0, 255.0) if alpha is None else alpha * 255.0
    rgba = np.concatenate([rgb, A[..., None]], axis=-1).astype(np.uint8)
    rgba = np.kron(rgba, np.ones((scale, scale, 1), dtype=np.uint8))
    img = ImageMobject(rgba)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.width = width
    return img


def colorbar(cmap, center, width, height, labels, title=None, size=14):
    n = 64
    a = np.linspace(0, 1, n)[None, :].repeat(4, axis=0)
    bar = field_img(a, cmap, width, scale=2).stretch_to_fit_height(height).move_to(center)
    g = Group(bar, SurroundingRectangle(bar, buff=0, color=GRID, stroke_width=1))
    for t, lab in labels:
        x = center[0] - width / 2 + t * width
        g.add(T(lab, size, MUTED).move_to([x, center[1] - height / 2 - 0.17, 0]))
    if title:
        g.add(M(title, size, INK).move_to([center[0], center[1] + height / 2 + 0.18, 0]))
    return g


# ---------------------------------------------------------------------------
# 5. The singular optimum of a three-bar truss and how relaxation reaches it
# ---------------------------------------------------------------------------


def three_bar_sketch(center, scale=0.55):
    cx, cy = center
    node = np.array([cx, cy, 0])
    sup = [np.array([cx - scale * 1.6, cy + scale * 1.6, 0]), np.array([cx, cy + scale * 1.6, 0]),
           np.array([cx + scale * 1.6, cy + scale * 1.6, 0])]
    g = VGroup()
    for s, col, w in zip(sup, [BLUE, ORANGE, BLUE], [5, 3, 5]):
        g.add(Line(node, s, color=col, stroke_width=w))
        g.add(Triangle(color=INK, fill_color=INK, fill_opacity=1).scale(0.07).rotate(PI).move_to(s + UP * 0.07))
    g.add(Line(sup[0] + UP * 0.15 + LEFT * 0.2, sup[2] + UP * 0.15 + RIGHT * 0.2, color=INK, stroke_width=2))
    g.add(Dot(node, radius=0.06, color=INK))
    g.add(arrow(node, node + DOWN * 0.6, color=ROSE, stroke_width=4, tip_length=0.14))
    g.add(T("P", 16, ROSE, BOLD).next_to(node + DOWN * 0.45, RIGHT, buff=0.08))
    g.add(M("A<sub>s</sub>", 15, BLUE, BOLD).move_to(node + np.array([-scale * 1.15, scale * 0.55, 0])))
    g.add(M("A<sub>s</sub>", 15, BLUE, BOLD).move_to(node + np.array([scale * 1.15, scale * 0.55, 0])))
    g.add(M("A<sub>m</sub>", 15, ORANGE, BOLD).move_to(node + np.array([0.22, scale * 1.0, 0])))
    return g


class _ThreeBarPlot:
    """Feasible set of the three-bar truss in the (A_s, A_m) plane."""

    AMAX_S, AMAX_M = 6.0, 5.0

    def __init__(self, origin, width, height):
        self.c2p, self.axes = make_plot_axes(
            origin=origin, width=width, height=height,
            xlim=(0, self.AMAX_S), ylim=(0, self.AMAX_M),
            xticks=[0, 1, 2, 3, 4, 5, 6], yticks=[0, 1, 2, 3, 4, 5],
            x_label="side-bar area  A<sub>s</sub>  (units P/σ<sub>lim</sub>)",
            y_label="middle-bar area  A<sub>m</sub>",
            tick_font=14, label_font=16, x_label_buff=0.5, y_label_buff=0.55,
        )
        self.origin, self.width, self.height = origin, width, height

    def region(self, eps=0.0, q=None, color="#16A34A", opacity=0.30, res=360):
        nx, ny = res, int(res * self.height / self.width)
        As = np.linspace(0, self.AMAX_S, nx)
        Am = np.linspace(self.AMAX_M, 0, ny)
        AS, AM = np.meshgrid(As, Am)
        feas = sd.three_bar_feasible(AS, AM, eps, q) & (AM > self.AMAX_M / ny * 0.6)
        rgb = np.broadcast_to(_hex_rgb(color), feas.shape + (3,))
        rgba = np.concatenate([rgb, (feas * opacity * 255)[..., None]], axis=-1).astype(np.uint8)
        img = ImageMobject(rgba)
        img.stretch_to_fit_width(self.width).stretch_to_fit_height(self.height)
        img.move_to(self.c2p(self.AMAX_S / 2, self.AMAX_M / 2))
        return img

    def spike(self, color="#16A34A"):
        a0, a1 = 1 / np.sqrt(2), 4 * np.sqrt(2)
        return Line(self.c2p(a0, 0), self.c2p(a1, 0), color=color, stroke_width=9)

    def volume_line(self, V, color=MUTED):
        # A_m + 2 sqrt2 A_s = V
        a_end = min(V / (2 * np.sqrt(2)), self.AMAX_S)
        return DashedLine(self.c2p(0, min(V, self.AMAX_M)) if V <= self.AMAX_M else
                          self.c2p((V - self.AMAX_M) / (2 * np.sqrt(2)), self.AMAX_M),
                          self.c2p(a_end, V - 2 * np.sqrt(2) * a_end),
                          color=color, stroke_width=1.8, dash_length=0.06)


class StressSingularOptimum(Scene):
    """Animation: the spike, then ε- and qp-relaxation fatten it."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("A singular optimum and how relaxation reaches it",
                        "three-bar truss, minimum volume; middle bar allowed only σ<sub>lim</sub>/4 (computed)"))
        plot = _ThreeBarPlot(origin=(-1.2, -2.55), width=6.6, height=4.6)
        sketch = three_bar_sketch((-4.6, 0.55))
        info = VGroup(
            M("volume  V = A<sub>m</sub> + 2√2 A<sub>s</sub>", 16, INK),
            M("middle bar exists ⇒ A<sub>m</sub> + A<sub>s</sub>/√2 ≥ 4", 16, ORANGE),
            M("A<sub>m</sub> = 0 ⇒ only A<sub>s</sub> ≥ 1/√2 needed", 16, BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([-4.55, -1.35, 0])
        self.add(plot.axes, sketch, info)
        for V in (2, 4, 8, 12):
            self.add(plot.volume_line(V))
        self.add(T("dashed: constant volume", 13, MUTED).move_to(plot.c2p(4.9, 4.75)))

        main = plot.region(0.0)
        spike = plot.spike()
        spike_l = M("spike A<sub>m</sub> = 0", 13, GREEN, BOLD).move_to(plot.c2p(5.0, 0.25))
        self.play(FadeIn(main), Create(spike), FadeIn(spike_l), run_time=1.2)
        reg = Dot(plot.c2p(0, 4), radius=0.08, color=ORANGE)
        reg_l = M("best regular design, V = 4", 15, ORANGE, BOLD).next_to(reg, RIGHT, buff=0.12)
        sing = Dot(plot.c2p(1 / np.sqrt(2), 0), radius=0.09, color=ROSE)
        sing_l = M("singular optimum, V = 2", 15, ROSE, BOLD).move_to(plot.c2p(2.3, 0.55))
        sing_l = VGroup(sing_l, Line(sing_l.get_corner(DL) + RIGHT * 0.05, plot.c2p(1 / np.sqrt(2), 0) + UR * 0.07,
                                     color=ROSE, stroke_width=1.6))
        self.play(FadeIn(reg), FadeIn(reg_l), run_time=0.8)
        self.play(FadeIn(sing), FadeIn(sing_l), run_time=0.8)
        note = M("The spike (A<sub>m</sub> = 0) touches the main region only at A<sub>s</sub> = 4√2:\n"
                 "a gradient method moving inside the green region never reaches V = 2.",
                 15, INK).move_to([0, -3.55, 0])
        self.play(FadeIn(note), run_time=0.8)
        self.wait(7.0)

        eps_t = ValueTracker(0.0)
        lab = always_redraw(lambda: M(f"ε-relaxation, ε = {eps_t.get_value():.2f}", 19, PURPLE, BOLD)
                            .move_to(plot.c2p(4.2, 3.4)))
        relaxed = always_redraw(lambda: plot.region(eps_t.get_value(), color="#7C3AED", opacity=0.30))

        def opt_dot():
            a_s, a_m, v = sd.three_bar_optimum(eps_t.get_value(), n=301)
            lbl = M(f"relaxed optimum V = {v:.2f}", 14, PURPLE).move_to(plot.c2p(4.2, 2.95))
            return VGroup(Dot(plot.c2p(a_s, a_m), radius=0.075, color=PURPLE), lbl,
                          DashedLine(lbl.get_corner(DL), plot.c2p(a_s, a_m), color=PURPLE, stroke_width=1.4, dash_length=0.06))

        od = always_redraw(opt_dot)
        note2 = M("ρ<sub>m</sub>(σ<sub>m</sub>/σ<sub>lim,m</sub> − 1) ≤ ε with ρ<sub>m</sub> = A<sub>m</sub>/6: "
                  "a thin middle bar may be over-stressed, so the spike fattens\n"
                  "into a band the optimizer can slide along; as ε → 0 its optimum returns to V = 2.",
                  15, INK).move_to([0, -3.55, 0])
        self.play(FadeOut(note), FadeIn(note2), FadeIn(relaxed), FadeIn(lab), FadeIn(od), run_time=1.0)
        self.wait(2.5)
        self.play(eps_t.animate.set_value(0.20), run_time=4.0, rate_func=linear)
        self.wait(1.0)
        self.play(eps_t.animate.set_value(0.01), run_time=3.5, rate_func=linear)
        self.wait(1.0)
        relaxed.clear_updaters(); lab.clear_updaters(); od.clear_updaters()
        qreg = plot.region(q=0.5, color="#0D9488", opacity=0.32)
        a_s, a_m, v = sd.three_bar_optimum(q=0.5)
        qlab = M("qp-relaxation, q = 0.5", 19, TEAL, BOLD).move_to(plot.c2p(4.2, 3.4))
        qlbl = M(f"relaxed optimum V = {v:.2f}", 14, TEAL).move_to(plot.c2p(4.2, 2.95))
        qdot = VGroup(Dot(plot.c2p(a_s, a_m), radius=0.075, color=TEAL), qlbl,
                      DashedLine(qlbl.get_corner(DL), plot.c2p(a_s, a_m), color=TEAL, stroke_width=1.4, dash_length=0.06))
        note3 = M("ρ<sub>m</sub><sup>q</sup>σ<sub>m</sub> ≤ σ<sub>lim,m</sub>: the relaxed stress vanishes with the area, "
                  "so the same corridor opens.\nBoth relaxations change the problem; "
                  "the final design must be checked with the true stress.", 15, INK).move_to([0, -3.55, 0])
        self.play(FadeOut(relaxed), FadeOut(lab), FadeOut(od), FadeOut(note2),
                  FadeIn(qreg), FadeIn(qlab), FadeIn(qdot), FadeIn(note3), run_time=0.8)
        self.wait(8.5)


# ---------------------------------------------------------------------------
# 6. The re-entrant corner peak grows under mesh refinement
# ---------------------------------------------------------------------------


def _corner_data():
    d = _fe("corner.json")
    return dict(tab=d["tab"], img80=d["images"]["80"])


def lshape_image(cent, val, n, size=1.0):
    img = np.full((n, n), np.nan)
    ix = np.floor(cent[:, 0] / size * n).astype(int)
    iy = np.floor(cent[:, 1] / size * n).astype(int)
    img[n - 1 - iy, ix] = val
    return img


class StressCornerConvergence(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("corner", _corner_data)
        tab = d["tab"]
        self.add(header("The stress at a re-entrant corner has no converged peak",
                        "solid L-bracket, plane strain, unit load spread over the arm end (computed with TopOpt.jl, Q4 elements)"))
        self.add(rounded_panel([-3.55, -0.45, 0], 6.4, 5.6), rounded_panel([3.45, -0.45, 0], 6.6, 5.6))
        self.add(T("von Mises stress, 80 × 80 mesh", 19, INK, BOLD).move_to([-3.55, 2.0, 0]))
        img = d["img80"]
        lo, hi = np.log10(0.1), np.log10(20.0)
        tnorm = lambda v: (np.log10(v) - lo) / (hi - lo)
        self.add(field_img(tnorm(np.maximum(img, 0.1)), HEAT, 4.0, scale=3).move_to([-3.55, -0.35, 0]))
        # annotate corner, support, load
        c2 = lambda x, y: np.array([-3.55 - 2.0 + 4.0 * x, -0.35 - 2.0 + 4.0 * y, 0])
        self.add(Line(c2(0, 1), c2(0.5, 1), color=INK, stroke_width=5))
        self.add(T("clamped", 14, MUTED).next_to(c2(0.5, 1), RIGHT, buff=0.12))
        self.add(arrow(c2(1.08, 0.33), c2(1.08, 0.17), color=ROSE, stroke_width=3.5, tip_length=0.12))
        self.add(T("load", 14, ROSE).next_to(c2(1.08, 0.17), DOWN, buff=0.08))
        self.add(Circle(radius=0.16, color=INK, stroke_width=2).move_to(c2(0.5, 0.5)))
        self.add(M("re-entrant\ncorner", 14, INK).move_to(c2(0.78, 0.72)))
        self.add(colorbar(HEAT, [-3.55, -2.75, 0], 3.2, 0.16,
                          [(tnorm(0.1), "0.1"), (tnorm(1), "1"), (1, "≥ 20")],
                          title="σ<sub>vm</sub> (log scale, unit load and size)"))

        self.add(T("Peak stress under refinement", 19, INK, BOLD).move_to([3.45, 2.0, 0]))
        lx = np.log10(1 / tab[:, 1])
        c2p, axes = make_plot_axes(origin=(1.05, -2.2), width=4.9, height=3.6,
                                   xlim=(1.2, 2.6), ylim=(1.1, 1.9),
                                   xticks=[np.log10(v) for v in (20, 40, 80, 160, 320)],
                                   xtick_labels=["20", "40", "80", "160", "320"],
                                   yticks=[np.log10(v) for v in (15, 20, 30, 50, 70)],
                                   ytick_labels=["15", "20", "30", "50", "70"],
                                   x_label="elements per side  n  (h = 1/n)", y_label="peak σ<sub>vm</sub>",
                                   tick_font=14, label_font=16, x_label_buff=0.5, y_label_buff=0.6)
        self.add(axes)
        pk = np.log10(tab[:, 2])
        aw = np.log10(tab[:, 3])
        self.add(VMobject(color=ROSE, stroke_width=4).set_points_as_corners([c2p(a, b) for a, b in zip(lx, pk)]))
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([c2p(a, b) for a, b in zip(lx, aw)]))
        for a, b, cc in [(a, b, ROSE) for a, b in zip(lx, pk)] + [(a, b, BLUE) for a, b in zip(lx, aw)]:
            self.add(Dot(c2p(a, b), radius=0.05, color=cc))
        # Williams slope reference through the first point
        s = 0.4555
        self.add(DashedLine(c2p(lx[0], pk[0] - 0.05), c2p(lx[-1], pk[0] - 0.05 + s * (lx[-1] - lx[0])),
                            color=MUTED, stroke_width=2, dash_length=0.06))
        slope = np.polyfit(lx[-3:], pk[-3:], 1)[0]
        self.add(M(f"corner peak: slope {slope:.2f}", 15, ROSE, BOLD).move_to(c2p(1.75, 1.83)))
        self.add(M("dashed: Williams singularity,\nslope 0.455", 13, MUTED).move_to(c2p(2.2, 1.40)))
        self.add(M(f"peak away from the singular points → {tab[-1, 3]:.1f}",
                   13, BLUE, BOLD).move_to(c2p(2.0, 1.18)))
        self.add(M(f"n = 20 → 320: corner peak {tab[0, 2]:.1f} → {tab[-1, 2]:.1f}", 15, INK)
                 .move_to([3.45, -3.0, 0]))


# ---------------------------------------------------------------------------
# 7. The von Mises criterion as an ellipse in principal-stress space
# ---------------------------------------------------------------------------


def _sci(v):
    m, e = f"{v:.0e}".split("e")
    return f"{m}·10<sup>{'−' if int(e) < 0 else ''}{abs(int(e))}</sup>"


class VonMisesEllipse(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The von Mises limit is an ellipse",
                        "plane stress in principal axes: σ<sub>1</sub>² − σ<sub>1</sub>σ<sub>2</sub> + σ<sub>2</sub>² ≤ σ<sub>lim</sub>²"))
        self.add(rounded_panel([-2.3, -0.45, 0], 7.6, 5.75), rounded_panel([4.25, -0.45, 0], 4.3, 5.75))
        c2p, axes = make_plot_axes(origin=(-4.75, -2.6), width=4.6, height=4.6, xlim=(-1.6, 1.6), ylim=(-1.6, 1.6),
                                   xticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5], yticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5],
                                   x_label="σ<sub>1</sub> / σ<sub>lim</sub>", y_label="σ<sub>2</sub> / σ<sub>lim</sub>",
                                   tick_font=12, label_font=15, x_label_buff=0.42, y_label_buff=0.55)
        self.add(axes)
        self.add(DashedLine(c2p(-1.6, 0), c2p(1.6, 0), color=GRID, stroke_width=1.5),
                 DashedLine(c2p(0, -1.6), c2p(0, 1.6), color=GRID, stroke_width=1.5))
        t = np.linspace(0, 2 * np.pi, 200)
        a, b = np.sqrt(2.0), np.sqrt(2.0 / 3.0)   # semi-axes along (1,1) and (1,-1)
        pts = [c2p((a * np.cos(tt) + b * np.sin(tt)) / np.sqrt(2), (a * np.cos(tt) - b * np.sin(tt)) / np.sqrt(2))
               for tt in t]
        ell = Polygon(*pts, color=BLUE, stroke_width=4, fill_color=BLUE, fill_opacity=0.10)
        self.add(ell)
        inside = interpolate_color(ManimColor(PANEL), ManimColor(BLUE), 0.10)   # panel seen through the ellipse fill

        def backed(m, bg=PANEL):
            # labels sit on an opaque backing so grid and axis lines never run through them
            m.add_background_rectangle(color=bg, opacity=1, buff=0.04)
            return m

        # principal axes of the quadratic form
        self.add(DashedLine(c2p(-1.05, -1.05), c2p(1.05, 1.05), color=PURPLE, stroke_width=2),
                 DashedLine(c2p(-0.6, 0.6), c2p(0.6, -0.6), color=PURPLE, stroke_width=2))
        self.add(backed(M("safe:\nσ<sub>vm</sub> &lt; σ<sub>lim</sub>", 15, BLUE, BOLD).move_to(c2p(-0.5, -0.2)), inside))
        self.add(backed(M("semi-axis √2", 13, PURPLE).move_to(c2p(0.3, 1.38))))
        self.add(backed(M("semi-axis √(2/3)", 13, PURPLE).move_to(c2p(-0.88, 1.2))))
        states = [((1, 0), "uniaxial", INK), ((1, 1), "equibiaxial", INK),
                  ((1 / np.sqrt(3), -1 / np.sqrt(3)), "pure shear", INK), ((0.5, 0.2), "safe", GREEN),
                  ((1.2, -0.3), "yields", ROSE)]
        # every label sits clear of the ellipse outline, the dashed axes and the other dots
        # left-edge anchors outside the ellipse (the "safe" label sits inside, centred)
        anchors = {"uniaxial": (1.1, 0.17), "equibiaxial": (1.1, 1.02), "pure shear": (0.66, -0.93),
                   "safe": (0.58, -0.2), "yields": (1.3, -0.45)}
        for (x, y), lab, col in states:
            vm = np.sqrt(x * x - x * y + y * y)
            self.add(Dot(c2p(x, y), radius=0.065, color=col))
            m = M(f"{lab}\nσ<sub>vm</sub> = {vm:.2f}", 11 if lab == "safe" else 12, col)
            if lab == "safe":
                m.move_to(c2p(*anchors[lab]))
            else:
                m.move_to(c2p(*anchors[lab]), aligned_edge=LEFT)
            self.add(backed(m, inside if lab == "safe" else PANEL))
        txt = VGroup(
            T("Why an ellipse", 18, INK, BOLD),
            M("σ<sub>vm</sub>² = σ<sup>T</sup>Vσ is a quadratic form.", 15, INK),
            M("In principal axes, V restricted to", 15, INK),
            M("(σ<sub>1</sub>, σ<sub>2</sub>) is [[1, −½], [−½, 1]] with", 15, INK),
            M("eigenvalues ½ along (1, 1) and", 15, INK),
            M("3/2 along (1, −1).", 15, INK),
            M("V is positive definite, so the safe", 15, INK),
            M("set is a convex ellipse: hydrostatic", 15, INK),
            M("(equal) stresses are tolerated most,", 15, INK),
            M("shear (opposite signs) the least.", 15, INK),
            M("The 3 × 3 plane-stress V adds the", 15, INK),
            M("shear term 3τ<sub>xy</sub>²; rotating to", 15, INK),
            M("principal axes removes it.", 15, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.25, -0.45, 0])
        self.add(txt)


# ---------------------------------------------------------------------------
# TopOpt.jl L-bracket run (julia_out/, produced by lbracket_stress.jl)
# ---------------------------------------------------------------------------


class StressLBracketJulia(Scene):
    """Compliance versus p-norm stress design at the same volume, and the
    history of the adaptive normalization."""

    def construct(self):
        from stress_data import JULIA_OUT, load_julia, to_grid
        self.camera.background_color = BG
        self.add(header("A stress-constrained L-bracket in TopOpt.jl, checked",
                        "50 × 50, SIMP exponent 3, r<sub>min</sub> = 2, qp q = 0.5, normalized p-mean (p = 8), adaptive c, MMA (computed)"))
        comp, stress = load_julia("compliance"), load_julia("stress")
        slim = comp["slim"]
        # one card holds both designs, so the shared colour bar below them stays inside it
        self.add(rounded_panel([-3.125, -0.45, 0], 7.3, 5.7))
        for k, (d, title) in enumerate([(comp, "compliance design"), (stress, "p-norm stress design")]):
            cx = -5.0 + 3.75 * k
            self.add(T(title, 15, INK, BOLD).move_to([cx, 1.95, 0]))
            r = d["micro"] / slim
            show = np.where(d["rho"] > 0.5, np.clip(r / 1.4, 0, 1), np.nan)
            dd = dict(d)
            dd["show"] = show
            img = field_img(to_grid(dd, "show"), HEAT, 3.2, scale=4).move_to([cx, 0.1, 0])
            self.add(SurroundingRectangle(img, buff=0, color=GRID, stroke_width=1), img)
            solid = d["rho"] > 0.5
            vol = float(np.mean(d["rho"]))
            self.add(VGroup(M(f"peak σ<sub>micro</sub>/σ<sub>lim</sub> on ρ &gt; 0.5: {r[solid].max():.2f}", 12, ROSE if r[solid].max() > 1 else GREEN, BOLD),
                            M(f"peak relaxed ρ<sup>q</sup>σ/σ<sub>lim</sub>: {(d['rel'] / slim).max():.2f}", 12, INK))
                     .arrange(DOWN, buff=0.08).move_to([cx, -2.05, 0]))
        self.add(colorbar(HEAT, [-3.1, -2.8, 0], 3.0, 0.14, [(0, "0"), (1 / 1.4, "1"), (1, "≥ 1.4")],
                          title="microscopic σ<sub>vm</sub> / σ<sub>lim</sub> (elements with ρ &gt; 0.5)", size=12))
        # history
        h = np.loadtxt(JULIA_OUT / "history.txt")
        self.add(rounded_panel([4.15, -0.45, 0], 5.0, 5.7))
        self.add(T("normalized p-mean run, 4 chunks", 15, INK, BOLD).move_to([4.15, 1.95, 0]))
        n = len(h)
        c2p, ax = make_plot_axes(origin=(2.2, -1.6), width=3.7, height=2.7, xlim=(0, n), ylim=(0, 2),
                                 xticks=[0, 100, 200], yticks=[0, 0.5, 1, 1.5, 2], x_label="function evaluation",
                                 tick_font=11, label_font=13, x_label_buff=0.38)
        self.add(ax)
        self.add(DashedLine(c2p(0, 1), c2p(n, 1), color=INK))
        for j in range(2, 5):
            i0 = int(np.argmax(h[:, 1] == j))
            self.add(DashedLine(c2p(i0, 0), c2p(i0, 2), color=GRID))
        self.add(VMobject(color=ROSE, stroke_width=2.5).set_points_as_corners([c2p(i, min(v, 2)) for i, v in enumerate(h[:, 4])]))
        self.add(VMobject(color=BLUE, stroke_width=2.5).set_points_as_corners([c2p(i, min(v, 2)) for i, v in enumerate(h[:, 3])]))
        self.add(legend_block([legend_row(M("true peak relaxed stress / σ<sub>lim</sub>", 11, INK), ROSE),
                               legend_row(M("constraint c·Ψ / σ<sub>lim</sub>", 11, INK), BLUE)], [4.15, 1.47, 0]))
        self.add(M("Ψ: p-mean of the stresses; c: scale that\nmatches it to the true peak, updated at the\ngrey lines; values above 2 drawn at 2", 11, MUTED).move_to([4.15, -2.8, 0]))


# ---------------------------------------------------------------------------
# 9. Microscopic versus homogenized stress in a porous cell (computed)
# ---------------------------------------------------------------------------


def _porous():
    return _fe("porous.json")


class PorousCellStress(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("porous", _porous)
        self.add(header("Why the microscopic stress does not vanish as ρ → 0",
                        "square cell with a square hole, plane stress, stretched by a fixed strain ε<sub>x</sub> (computed, 60 × 60 Q4)"))
        self.add(rounded_panel([-3.55, -0.45, 0], 6.4, 5.7), rounded_panel([3.3, -0.45, 0], 6.9, 5.7))
        self.add(M("hole side 0.8: ρ = 0.36", 17, INK, BOLD).move_to([-3.55, 1.95, 0]))
        f = d["field"] / 1.2
        img = field_img(f, HEAT, 3.3, scale=3).move_to([-3.55, -0.2, 0])
        self.add(SurroundingRectangle(img, buff=0, color=GRID, stroke_width=1), img)
        for s in (-1, 1):
            self.add(arrow([-3.55 + s * 1.75, -0.2, 0], [-3.55 + s * 2.35, -0.2, 0], color=BLUE, stroke_width=3.5, tip_length=0.14))
        self.add(M("ε<sub>x</sub>", 15, BLUE).move_to([-3.55 + 2.1, 0.1, 0]))
        self.add(colorbar(HEAT, [-3.55, -2.3, 0], 3.0, 0.14, [(0, "0"), (0.5 / 1.2, "0.5"), (1 / 1.2, "1")],
                          title="σ<sub>vm</sub> / (E<sub>0</sub>ε)", size=12))
        self.add(M("the struts along the load see the full strain\nand carry σ ≈ E<sub>0</sub>ε, whatever the hole size", 12, MUTED).move_to([-3.55, -2.98, 0]))
        rho = d["rho"]
        c2p, ax = make_plot_axes(origin=(0.68, -2.2), width=4.82, height=3.4, xlim=(0, 1), ylim=(0, 2.2),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1, 1.5, 2],
                                 x_label="relative density ρ", y_label="stress / (E<sub>0</sub>ε)",
                                 tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.55)
        self.add(ax)
        rows = [("max", ROSE, "peak strut stress σ<sub>micro</sub> (max)"),
                ("mean_vm", ORANGE, "mean stress in the solid"),
                ("Sigma", BLUE, "homogenized stress Σ<sub>x</sub>")]
        for key, col, _ in rows:
            v = d["max_vm"] if key == "max" else d[key]
            rr, vv = np.r_[1.0, rho], np.r_[1.0, v]
            o = np.argsort(rr)
            pts = [c2p(a, b) for a, b in zip(rr[o], vv[o])]
            self.add(VMobject(color=col, stroke_width=3.5).set_points_as_corners(pts))
            for p in pts:
                self.add(Dot(p, radius=0.04, color=col))
        self.add(legend_block([legend_row(M(lab, 12, INK), col) for _, col, lab in rows], [3.0, 1.55, 0]))
        self.add(M(f"at ρ = {rho[-1]:.2f}: Σ = {d['Sigma'][-1]:.3f}, peak σ<sub>micro</sub> = {d['max_vm'][-1]:.2f}",
                   12, INK).move_to([3.3, -3.0, 0]))


# ---------------------------------------------------------------------------
# 10. The gray transition layer along one grid line of the TopOpt.jl design
# ---------------------------------------------------------------------------


def _grayline():
    import stress_extras as se
    return se.gray_line()


class GrayLayerLine(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("grayline", _grayline)
        self.add(header("In the gray layer the relaxed stress hides the real one",
                        "TopOpt.jl p-norm stress design of the L-bracket, one row of elements (computed, q = 0.5)"))
        self.add(rounded_panel([-4.4, -0.45, 0], 4.5, 5.7), rounded_panel([2.45, -0.45, 0], 8.6, 5.7))
        self.add(T("density, sampled row", 16, INK, BOLD).move_to([-4.4, 1.95, 0]))
        img = field_img(d["img"], GRAYS, 3.6, scale=4).move_to([-4.4, -0.2, 0])
        self.add(SurroundingRectangle(img, buff=0, color=GRID, stroke_width=1), img)
        x0, x1, y = float(d["x"][0]), float(d["x"][-1]), float(d["y"])
        p = lambda cx, cy: np.array([-4.4 - 1.8 + 3.6 * cx / 50, -0.2 - 1.8 + 3.6 * cy / 50, 0])
        self.add(Line(p(x0 - 0.5, y), p(x1 + 0.5, y), color=ROSE, stroke_width=4))
        self.add(M("red: the row plotted on the right", 12, ROSE).move_to([-4.4, -2.45, 0]))
        x = d["x"]
        c2p, ax = make_plot_axes(origin=(-1.3, -1.95), width=7.2, height=3.2, xlim=(x0 - 0.5, x1 + 0.5), ylim=(0, 3),
                                 xticks=[float(v) for v in x[::3]], xtick_labels=[f"{v:.0f}" for v in x[::3]],
                                 yticks=[0, 1, 2, 3], x_label="element centre x along the row", tick_font=12, label_font=14,
                                 x_label_buff=0.42)
        self.add(ax)
        self.add(DashedLine(c2p(x0 - 0.5, 1), c2p(x1 + 0.5, 1), color=INK))
        self.add(M("σ<sub>lim</sub>", 13, INK).next_to(c2p(x1 + 0.5, 1), RIGHT, buff=0.08))
        gray = (d["rho"] > 0.2) & (d["rho"] < 0.8)
        for xv in x[gray]:
            self.add(Rectangle(width=c2p(1, 0)[0] - c2p(0, 0)[0], height=c2p(0, 3)[1] - c2p(0, 0)[1], stroke_width=0, fill_color=AMBER,
                               fill_opacity=0.15).move_to(c2p(xv, 1.5)))
        for key, col in (("rho", MUTED), ("micro", ROSE), ("rel", BLUE)):
            pts = [c2p(a, b) for a, b in zip(x, np.minimum(d[key], 3))]
            self.add(VMobject(color=col, stroke_width=3.5).set_points_as_corners(pts))
            for q in pts:
                self.add(Dot(q, radius=0.04, color=col))
        self.add(legend_block([legend_row(M("density ρ", 12, INK), MUTED),
                               legend_row(M("microscopic σ<sub>vm</sub> / σ<sub>lim</sub>", 12, INK), ROSE),
                               legend_row(M("relaxed ρ<sup>q</sup>σ<sub>vm</sub> / σ<sub>lim</sub> (what is constrained)", 12, INK), BLUE)],
                              [2.45, 1.62, 0]))
        k = int(np.argmax(np.where(gray, d["micro"], -1)))
        self.add(M(f"shaded: gray elements (0.2 &lt; ρ &lt; 0.8).\nAt x = {x[k]:.1f}, ρ = {d['rho'][k]:.2f}: relaxed {d['rel'][k]:.2f} σ<sub>lim</sub>, "
                   f"microscopic {d['micro'][k]:.2f} σ<sub>lim</sub>", 12, INK).move_to([2.45, -2.95, 0]))


# ---------------------------------------------------------------------------
# 11. The explicit and adjoint parts of the p-norm stress gradient as fields
# ---------------------------------------------------------------------------


def _sens():
    return _fe("sens.json")


class StressSensitivityFields(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("sensfields", _sens)
        self.add(header("The two parts of the p-norm stress gradient, as fields",
                        "dJ/dρ<sub>e</sub> for J = p-mean (p = 8) of ρ<sup>q</sup>σ<sub>vm</sub> on the TopOpt.jl stress design (computed, checked by finite differences)"))
        S = np.percentile(np.abs(d["tot"]), 99)
        titles = [("explicit term", "ex", "weight ρ<sup>q</sup> at fixed u: local"),
                  ("adjoint term", "ad", "through u: reaches far from the peak"),
                  ("total", "tot", "what the optimizer sees")]
        for k, (t, key, sub) in enumerate(titles):
            cx = -4.6 + 4.6 * k
            self.add(rounded_panel([cx, -0.3, 0], 4.4, 5.2))
            self.add(T(t, 16, INK, BOLD).move_to([cx, 1.95, 0]))
            img = lshape_image(d["cent"], 0.5 + 0.5 * np.clip(d[key] / S, -1, 1), 50, size=50.0)
            im = field_img(img, DIVERGE, 3.5, scale=4).move_to([cx, -0.05, 0])
            self.add(im)
            self.add(M(sub, 12, MUTED).move_to([cx, -2.1, 0]))
            self.add(M(f"max |·| = {np.abs(d[key]).max():.1e}", 12, INK).move_to([cx, -2.45, 0]))
        self.add(colorbar(DIVERGE, [0, -3.2, 0], 3.4, 0.14, [(0, "−" + _sci(S)), (0.5, "0"), (1, "+" + _sci(S))],
                          title=None, size=11))
        self.add(M("blue: adding material lowers the peak measure; red: raises it (clipped at the 99th percentile)", 12, INK)
                 .move_to([0, -3.72, 0]))


# ---------------------------------------------------------------------------
# 12. Calibrating and checking a stress limit, with computed fields
# ---------------------------------------------------------------------------


def _calib():
    cor = _fe("corner.json")
    ns = [20, 40, 80, 160]
    out = {f"img{n}": cor["images"][str(n)] for n in ns}
    out["ns"] = np.array(ns)
    out["peaks"] = np.array([np.nanmax(out[f"img{n}"]) for n in ns])
    st, co = sd.load_julia("stress"), sd.load_julia("compliance")
    out["rho"] = sd.to_grid(st, "rho")
    sm = st["micro"] / st["slim"]
    out["micro"] = sd.to_grid(dict(st, show=np.where(st["rho"] > 0.5, sm, np.nan)), "show")
    out["peak_micro"] = float(sm[st["rho"] > 0.5].max())
    out["peak_rel"] = float((st["rel"] / st["slim"]).max())
    out["peak_comp"] = float((co["micro"] / co["slim"])[co["rho"] > 0.5].max())
    sol = sd.load_julia("solid")
    out["solid_peak"] = float(sol["micro"].max())
    out["slim"] = float(st["slim"])
    return out


class StressCalibrationComputed(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("calib", _calib)
        self.add(header("Calibrating and checking a stress limit",
                        "computed with TopOpt.jl: solid L-bracket (acts 1–2), 50 × 50 stress design (acts 3–4)"))
        lo, hi = np.log10(0.1), np.log10(20.0)
        tn = lambda v: (np.log10(np.maximum(v, 0.1)) - lo) / (hi - lo)

        def stage(title):
            return T(title, 22, BLUE, BOLD).move_to([0, 2.05, 0])

        # Act 1: solid fields under refinement
        a1 = Group(stage("1 · The all-solid stress field and its corner peak"))
        a1.add(colorbar(HEAT, [-3.2, -3.05, 0], 3.0, 0.14, [(tn(0.1), "0.1"), (tn(1), "1"), (1, "≥ 20")],
                        title="σ<sub>vm</sub> (log scale)", size=12))
        self.add(a1)
        prev = None
        for n, pk in zip(d["ns"], d["peaks"]):
            g = Group(field_img(tn(d[f"img{int(n)}"]), HEAT, 3.8, scale=max(1, 320 // int(n))).move_to([-3.2, -0.45, 0]),
                      Circle(radius=0.16, color=INK, stroke_width=2).move_to([-3.2, -0.45, 0]),
                      M(f"{int(n)} × {int(n)} mesh", 20, INK, BOLD).move_to([2.2, 0.6, 0]),
                      M(f"corner peak σ<sub>vm</sub> = {pk:.1f}", 20, ROSE, BOLD).move_to([2.2, 0.0, 0]))
            if prev is None:
                self.play(FadeIn(g), run_time=0.8)
            else:
                self.play(FadeOut(prev), FadeIn(g), run_time=0.8)
            self.wait(1.8)
            prev = g
        note = M("The peak keeps growing as the mesh is refined:\nit is a property of the mesh, not of the structure.", 16, INK).move_to([2.2, -1.2, 0])
        self.play(FadeIn(note), run_time=0.8)
        self.wait(6.5)

        # Act 2: set the limit
        a2 = Group(stage("2 · Set the limit above the solid peak of the mesh you optimize on"))
        xa, xb = -4.5, 4.5
        sc = lambda v: xa + (xb - xa) * v / 1.5
        a2.add(Line([xa, 0, 0], [xb, 0, 0], color=AXIS, stroke_width=2.5))
        for v in (0, 0.5, 1.0, 1.5):
            a2.add(Line([sc(v), -0.08, 0], [sc(v), 0.08, 0], color=AXIS), T(f"{v:.1f}", 13, MUTED).move_to([sc(v), -0.35, 0]))
        a2.add(Dot([sc(d["solid_peak"]), 0, 0], radius=0.09, color=INK),
               M(f"solid peak on the 50 × 50 mesh: {d['solid_peak']:.3f}", 15, INK).move_to([sc(d["solid_peak"]), 0.55, 0]))
        a2.add(Dot([sc(d["slim"]), 0, 0], radius=0.09, color=ORANGE),
               M(f"σ<sub>lim</sub> = 1.75 × peak = {d['slim']:.3f}", 15, ORANGE, BOLD).move_to([sc(d["slim"]), -0.9, 0]))
        a2.add(M("stress (TopOpt.jl units: 50 × 50 L-bracket, unit load)", 13, MUTED).move_to([0, -1.6, 0]))
        self.play(FadeOut(a1), FadeOut(prev), FadeOut(note), FadeIn(a2), run_time=1.0)
        self.wait(7.0)

        # Act 3: optimize
        a3 = Group(stage("3 · Optimize with relaxed stress and a p-norm"))
        im = field_img(d["rho"], GRAYS, 3.8, scale=4).move_to([-3.2, -0.45, 0])
        a3.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im)
        a3.add(M(f"relaxed peak ρ<sup>q</sup>σ = {d['peak_rel']:.2f} σ<sub>lim</sub>", 20, GREEN, BOLD).move_to([2.2, 0.4, 0]),
               M("the constraint the optimizer saw is satisfied", 16, INK).move_to([2.2, -0.2, 0]))
        self.play(FadeOut(a2), FadeIn(a3), run_time=1.0)
        self.wait(6.0)

        # Act 4: verify
        a4 = Group(stage("4 · Verify the microscopic stress on the solid elements"))
        im = field_img(np.clip(d["micro"] / 1.4, 0, 1), HEAT, 3.8, scale=4).move_to([-3.2, -0.45, 0])
        a4.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im)
        a4.add(M(f"peak σ<sub>micro</sub> on ρ &gt; 0.5 = {d['peak_micro']:.2f} σ<sub>lim</sub>", 20, ROSE, BOLD).move_to([2.2, 0.6, 0]),
               M("the physical check fails", 17, ROSE).move_to([2.2, 0.05, 0]),
               M(f"(compliance design at the same volume: {d['peak_comp']:.2f} σ<sub>lim</sub>)", 15, INK).move_to([2.2, -0.5, 0]),
               colorbar(HEAT, [-3.2, -3.05, 0], 3.0, 0.14, [(0, "0"), (1 / 1.4, "1"), (1, "≥ 1.4")],
                        title="σ<sub>micro</sub> / σ<sub>lim</sub> on ρ &gt; 0.5", size=12))
        self.play(FadeOut(a3), FadeIn(a4), run_time=1.0)
        self.wait(8.0)


# ---------------------------------------------------------------------------
# The two gradient routes of the p-norm stress (replaces the old flowchart)
# ---------------------------------------------------------------------------


class StressGradientPaths(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two routes from the densities to the stress measure",
            "each route gives one term of ∂J<sub>σ</sub>/∂ρ<sub>e</sub>; S = Σ<sub>e</sub> (ρ<sub>e</sub><sup>q<sub>w</sub></sup> s<sub>e</sub>)<sup>p</sup>, q<sub>w</sub>: density weight exponent",
        )

        def box(text, center, width, fill=PANEL, stroke=PANEL_STROKE):
            panel = rounded_panel(center, width, 0.95, fill=fill, stroke=stroke, radius=0.14)
            label = M(text, 21, INK).move_to([center[0], center[1], 0])
            if label.width > width - 0.3:
                label.scale_to_fit_width(width - 0.3)
            return VGroup(panel, label)

        y_top, y_bot = 1.25, -1.05
        rho = box("densities ρ", [-5.75, 0.1], 2.1, fill=AMBER_BG, stroke=AMBER_STROKE)
        stiff = box("K = Σ g(ρ<sub>e</sub>) K<sub>e</sub><sup>0</sup>", [-2.75, y_top], 2.7)
        solve = box("solve K u = f", [0.15, y_top], 2.3)
        stress = box("stresses s<sub>e</sub>(u)", [2.95, y_top], 2.4)
        weight = box("weights ρ<sub>e</sub><sup>q<sub>w</sub></sup>", [0.15, y_bot], 2.5)
        out = box("J<sub>σ</sub> = S<sup>1/p</sup>", [5.85, 0.1], 2.0, fill=GREEN_BG, stroke=GREEN_STROKE)

        def fwd(a, b, sa=RIGHT, sb=LEFT):
            return arrow(a.get_edge_center(sa), b.get_edge_center(sb), color=INK, stroke_width=3.2, tip_length=0.15)

        arrows = VGroup(
            arrow(rho.get_corner(UR) + np.array([-0.3, 0, 0]), stiff.get_edge_center(LEFT), color=INK, stroke_width=3.2, tip_length=0.15),
            fwd(stiff, solve),
            fwd(solve, stress),
            arrow(stress.get_edge_center(RIGHT), out.get_corner(UL) + np.array([0.3, 0, 0]), color=INK, stroke_width=3.2, tip_length=0.15),
            arrow(rho.get_corner(DR) + np.array([-0.3, 0, 0]), weight.get_edge_center(LEFT), color=INK, stroke_width=3.2, tip_length=0.15),
            arrow(weight.get_edge_center(RIGHT), out.get_corner(DL) + np.array([0.3, 0, 0]), color=INK, stroke_width=3.2, tip_length=0.15),
        )

        # backward (gradient) paths, dashed, drawn beside each route
        back_top = DashedVMobject(
            CubicBezier([5.6, 0.75, 0], [5.0, 2.3, 0], [-4.6, 2.3, 0], [-5.55, 0.75, 0]),
            num_dashes=60, dashed_ratio=0.55,
        ).set_color(BLUE).set_stroke(width=3.2)
        back_top_tip = Triangle(fill_color=BLUE, fill_opacity=1, stroke_width=0).scale(0.09).rotate(PI).move_to([-5.55, 0.78, 0])
        back_bot = DashedVMobject(
            CubicBezier([5.6, -0.55, 0], [4.6, -1.95, 0], [-4.4, -1.95, 0], [-5.55, -0.55, 0]),
            num_dashes=50, dashed_ratio=0.55,
        ).set_color(ORANGE).set_stroke(width=3.2)
        back_bot_tip = Triangle(fill_color=ORANGE, fill_opacity=1, stroke_width=0).scale(0.09).move_to([-5.55, -0.58, 0])

        lab_top = M("through u: one adjoint solve K λ<sub>σ</sub> = ∂J<sub>σ</sub>/∂u", 19, BLUE).move_to([0.0, 2.32, 0])
        lab_bot = M("at fixed u: differentiate the weight", 19, ORANGE).move_to([0.0, -1.98, 0])

        p1 = rounded_panel([-3.35, -3.0], 6.3, 1.1, fill="#EFF6FF", stroke="#BFDBFE", radius=0.14)
        t1a = M("adjoint term", 19, BLUE, BOLD)
        t1b = M("− g′(ρ<sub>e</sub>) λ<sub>σ,e</sub><sup>T</sup> K<sub>e</sub><sup>0</sup> u<sub>e</sub>", 22, INK)
        g1 = VGroup(t1a, t1b).arrange(DOWN, buff=0.12).move_to(p1)
        p2 = rounded_panel([3.35, -3.0], 6.3, 1.1, fill=AMBER_BG, stroke=AMBER_STROKE, radius=0.14)
        t2a = M("explicit term", 19, ORANGE, BOLD)
        t2b = M("q<sub>w</sub> J<sub>σ</sub><sup>1−p</sup> ρ<sub>e</sub><sup>q<sub>w</sub>p−1</sup> s<sub>e</sub><sup>p</sup>", 22, INK)
        g2 = VGroup(t2a, t2b).arrange(DOWN, buff=0.12).move_to(p2)
        plus = T("+", 34, MUTED, BOLD).move_to([0, -3.0, 0])

        self.add(head, back_top, back_top_tip, back_bot, back_bot_tip, arrows,
                 rho, stiff, solve, stress, weight, out, lab_top, lab_bot, p1, g1, p2, g2, plus)


class StressCalibrationStatic(Scene):
    """The four acts of StressCalibrationComputed as one 2 × 2 diagram."""

    def construct(self):
        self.camera.background_color = BG
        d = cached("calib", _calib)
        lo, hi = np.log10(0.1), np.log10(20.0)
        tn = lambda v: (np.log10(np.maximum(v, 0.1)) - lo) / (hi - lo)
        W, H = 8.4, 5.6  # panel size

        def panel(title, cx, cy):
            return Group(rounded_panel([cx, cy], W, H), T(title, 24, BLUE, BOLD).move_to([cx, cy + H / 2 - 0.42, 0]))

        # 1: the solid peak grows under refinement
        p1 = panel("1 · The solid corner peak grows with the mesh", -W / 2 - 0.2, H / 2 + 0.2)
        cx, cy = p1[0].get_center()[:2]
        for k, (n, pk) in enumerate(zip(d["ns"], d["peaks"])):
            x = cx - W / 2 + 1.1 + k * 2.07
            img = field_img(tn(d[f"img{int(n)}"]), HEAT, 1.75, scale=max(1, 320 // int(n))).move_to([x, cy + 0.75, 0])
            p1.add(img, Circle(radius=0.1, color=INK, stroke_width=2).move_to(img),
                   M(f"{int(n)} × {int(n)}", 20, INK, BOLD).next_to(img, DOWN, buff=0.15),
                   M(f"peak {pk:.1f}", 20, ROSE, BOLD).next_to(img, DOWN, buff=0.55))
        p1.add(M("The peak is a property of the mesh,\nnot of the structure.", 20, INK).move_to([cx + 1.75, cy - 2.0, 0]),
               colorbar(HEAT, [cx - W / 2 + 1.9, cy - 2.35, 0], 2.6, 0.13,
                        [(tn(0.1), "0.1"), (tn(1), "1"), (1, "≥ 20")], title="σ<sub>vm</sub> (log scale)", size=16))

        # 2: set the limit
        p2 = panel("2 · Set the limit above the solid peak", W / 2 + 0.2, H / 2 + 0.2)
        cx, cy = p2[0].get_center()[:2]
        xa, xb = cx - 3.4, cx + 3.4
        sc = lambda v: xa + (xb - xa) * v / 1.5
        p2.add(Line([xa, cy, 0], [xb, cy, 0], color=AXIS, stroke_width=2.5))
        for v in (0, 0.5, 1.0, 1.5):
            p2.add(Line([sc(v), cy - 0.08, 0], [sc(v), cy + 0.08, 0], color=AXIS), T(f"{v:.1f}", 18, MUTED).move_to([sc(v), cy - 0.38, 0]))
        p2.add(Dot([sc(d["solid_peak"]), cy, 0], radius=0.1, color=INK),
               M(f"solid peak on the 50 × 50 mesh: {d['solid_peak']:.3f}", 20, INK).move_to([cx, cy + 0.85, 0]),
               Dot([sc(d["slim"]), cy, 0], radius=0.1, color=ORANGE),
               M(f"σ<sub>lim</sub> = 1.75 × peak = {d['slim']:.3f}", 21, ORANGE, BOLD).move_to([cx, cy - 1.05, 0]),
               M("stress in TopOpt.jl units (50 × 50 L-bracket, unit load)", 18, MUTED).move_to([cx, cy - 1.85, 0]))
        p2.add(DashedLine([sc(d["solid_peak"]), cy + 0.12, 0], [sc(d["solid_peak"]), cy + 0.6, 0], color=INK, stroke_width=1.5),
               DashedLine([sc(d["slim"]), cy - 0.12, 0], [sc(d["slim"]), cy - 0.8, 0], color=ORANGE, stroke_width=1.5))

        # 3: optimize with the relaxed stress
        p3 = panel("3 · Optimize with relaxed stress and a p-norm", -W / 2 - 0.2, -H / 2 - 0.2)
        cx, cy = p3[0].get_center()[:2]
        im = field_img(d["rho"], GRAYS, 3.3, scale=4).move_to([cx - 2.1, cy - 0.15, 0])
        p3.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im,
               M("optimized density ρ (dark = solid)", 18, MUTED).next_to(im, DOWN, buff=0.15),
               M(f"relaxed peak\nρ<sup>q</sup>σ = {d['peak_rel']:.2f} σ<sub>lim</sub>", 22, GREEN, BOLD).move_to([cx + 1.85, cy + 0.25, 0]),
               M("the constraint the\noptimizer saw holds", 20, INK).move_to([cx + 1.85, cy - 0.95, 0]))

        # 4: verify the microscopic stress
        p4 = panel("4 · Verify the microscopic stress", W / 2 + 0.2, -H / 2 - 0.2)
        cx, cy = p4[0].get_center()[:2]
        im = field_img(np.clip(d["micro"] / 1.4, 0, 1), HEAT, 3.3, scale=4).move_to([cx - 2.1, cy - 0.15, 0])
        p4.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im,
               M(f"peak σ<sub>micro</sub> on ρ &gt; 0.5\n= {d['peak_micro']:.2f} σ<sub>lim</sub>", 22, ROSE, BOLD).move_to([cx + 1.85, cy + 0.7, 0]),
               M("the physical check fails", 20, ROSE).move_to([cx + 1.85, cy - 0.2, 0]),
               M(f"compliance design at the\nsame volume: {d['peak_comp']:.2f} σ<sub>lim</sub>", 19, INK).move_to([cx + 1.85, cy - 1.0, 0]),
               colorbar(HEAT, [cx - 2.1, cy - 2.3, 0], 2.6, 0.13, [(0, "0"), (1 / 1.4, "1"), (1, "≥ 1.4")],
                        title="σ<sub>micro</sub> / σ<sub>lim</sub> on ρ &gt; 0.5", size=16))

        head = header("Calibrating and checking a stress limit",
                      "computed with TopOpt.jl: solid L-bracket (panels 1–2), 50 × 50 stress design (panels 3–4)")
        grid = Group(p1, p2, p3, p4)
        head.next_to(grid, UP, buff=0.3)
        allg = Group(head, grid)
        allg.scale(min(config.frame_width / (allg.width + 0.4), config.frame_height / (allg.height + 0.4))).move_to(ORIGIN)
        self.add(allg)
