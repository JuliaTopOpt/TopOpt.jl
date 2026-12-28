"""Static Manim figures for Chapter 11, "Optimizers: Gradient, SQP, and MMA"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def _halo(m, pad=0.04):
    """Label on a white backing so curves behind it do not cross the glyphs."""
    return VGroup(BackgroundRectangle(m, color=BG, fill_opacity=0.92, buff=pad), m)


# ---------------------------------------------------------------------------
# 1. Gradient descent versus Newton on an ill-conditioned quadratic
# ---------------------------------------------------------------------------


class GradientVsNewton(Scene):
    """Computed iterates on f = (x1^2 + 20 x2^2)/2: exact line search vs Newton."""

    def construct(self):
        self.camera.background_color = BG
        Hd = np.array([1.0, 20.0])
        x0 = np.array([-2.4, 0.3])
        xs = [x0]
        x = x0.copy()
        for _ in range(40):
            g = Hd * x
            a = g @ g / (g @ (Hd * g))
            x = x - a * g
            xs.append(x)
        f = lambda z: 0.5 * float(np.sum(Hd * z * z))
        head = header(
            "Ill-conditioning slows gradient descent",
            "Computed iterates on f = ½(x₁² + 20 x₂²), κ = 20: exact line search vs one Newton step",
        )
        s = 2.0
        ox, oy = -0.6, -0.55
        c2p = lambda a, b: np.array([ox + s * a, oy + s * b, 0])
        axes = VGroup(
            Line(c2p(-2.8, 0), c2p(2.8, 0), color=GRID, stroke_width=1.5),
            Line(c2p(0, -0.9), c2p(0, 0.9), color=GRID, stroke_width=1.5),
            T("x₁", 16, MUTED).move_to(c2p(2.95, 0)),
            T("x₂", 16, MUTED).move_to(c2p(0, 1.05)),
        )
        cont = VGroup()
        for k in [0, 2, 4, 8]:
            lev = f(xs[k])
            a, b = np.sqrt(2 * lev / Hd[0]), np.sqrt(2 * lev / Hd[1])
            cont.add(Ellipse(width=2 * s * a, height=2 * s * b, color=AMBER_STROKE, stroke_width=2).move_to(c2p(0, 0)))
        path = VMobject(color=ORANGE, stroke_width=3).set_points_as_corners([c2p(*p) for p in xs[:25]])
        pdots = VGroup(*[Dot(c2p(*p), color=ORANGE, radius=0.035) for p in xs[1:12]])
        newton = Arrow(c2p(*x0), c2p(0, 0), buff=0, color=BLUE, stroke_width=4, max_tip_length_to_length_ratio=0.06)
        start = Dot(c2p(*x0), color=INK, radius=0.07)
        opt = Dot(c2p(0, 0), color=INK, radius=0.07)
        labs = VGroup(
            T("x₀", 16, INK, BOLD).next_to(c2p(*x0), LEFT, buff=0.1),
            T("minimum x*", 15, INK).next_to(c2p(0, 0), DR, buff=0.08),
            T("Newton: one step", 16, BLUE, BOLD).move_to(c2p(-1.0, 0.62)),
            T("gradient descent, exact line search", 16, ORANGE, BOLD).move_to(c2p(-1.1, -0.72)),
        )
        errs = [np.sqrt(f(p) / f(x0)) for p in xs]
        ratio = (Hd[1] - Hd[0]) / (Hd[1] + Hd[0])
        info = VGroup(
            T("Each step ends tangent to a contour,", 14, INK),
            T("so consecutive steps are orthogonal.", 14, INK),
            T(f"Error after 10 steps: {100 * errs[10]:.0f}% of the start;", 14, INK),
            T(f"worst-case rate per step (κ−1)/(κ+1) = {ratio:.2f}.", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.2, -2.55, 0])
        self.add(head, axes, cont, path, pdots, newton, start, opt, labs, info)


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
        contour_lab = M("J contours", 14.5, AMBER, BOLD).move_to(c2p(-1.18, -1.68))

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
        xk_lab = M("x<sub>k</sub>", 15.5, INK, BOLD).move_to(c2p(0.0, 1.2))
        x1_lab = M("x<sub>k</sub> + d", 15, INK, BOLD).move_to(c2p(0.92, 1.78))
        step_arrow = arrow(xk_pt, x1_pt, color=ORANGE, stroke_width=4.2, tip_length=0.13)
        step_lab = M("d", 16, ORANGE, BOLD).move_to(c2p(0.27, 1.65))

        # Right panel: only the QP subproblem.
        panel = rounded_panel([3.72, -0.35, 0], 6.30, 4.90)
        ptitle = T("Quadratic subproblem at xₖ", 21, INK, BOLD).move_to([3.72, 1.48, 0])
        qp_obj = M(
            "min<sub>d</sub>  ½ d<sup>T</sup>W<sub>k</sub>d + ∇J(x<sub>k</sub>)<sup>T</sup>d",
            20,
            INK,
            BOLD,
        ).move_to([3.72, 0.55, 0])
        qp_con = M("s.t.   h(x<sub>k</sub>) + A<sub>k</sub>d = 0", 18, MUTED).move_to([3.72, -0.15, 0])
        update = M("x<sub>k+1</sub> = x<sub>k</sub> + d,  then relinearize", 18, BLUE, BOLD).move_to(
            [3.72, -1.18, 0]
        )
        defs = VGroup(M("W<sub>k</sub>: Hessian of the Lagrangian at x<sub>k</sub>", 15, MUTED),
                      M("A<sub>k</sub> = ∇h(x<sub>k</sub>)<sup>T</sup>: constraint Jacobian", 15, MUTED),
                      M("the step leaves the curved h = 0; the next", 15, MUTED),
                      M("linearization pulls the iterate back", 15, MUTED)).arrange(DOWN, buff=0.07).move_to([3.72, -2.05, 0])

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
            defs,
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
                legend_row(M("shaded: move limits", 14.5, INK), "#C7D2FE", sample_width=0.34),
            ],
            center=c2p_l(0.66, 3.20),
            buff=0.10,
        )

        rtitle = T("Lift raises the model", 21, INK, BOLD).move_to([3.55, 1.72, 0])
        rsub = M("MMA lift ρ<sub>MMA</sub> = 0 vs 0.5 (not a density),  same σ = 1", 16, MUTED).move_to([3.55, 1.34, 0])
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
                legend_row(M("ρ<sub>MMA</sub> = 0", 14.5, INK), ORANGE, sample_width=0.34),
                legend_row(M("ρ<sub>MMA</sub> = 0.5", 14.5, INK), PURPLE, sample_width=0.34),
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
        for c2 in (c2p_l, c2p_r):
            self.add(M("L = 0", 13, MUTED).next_to(c2(0, 4.2), UP, buff=0.05),
                     M("U = 2", 13, MUTED).next_to(c2(2, 4.2), UP, buff=0.05),
                     M("xᵏ", 15, INK).next_to(c2(1.0, 1.0), DR, buff=0.06))
        d03 = lifted(0.3) - (-1 + 2 / 1.7); d15 = lifted(1.5) - (-1 + 2 / 0.5)
        self.add(M(f"lift: +{d03:.2f} at x = 0.3,  +{d15:.2f} at x = 1.5", 14, PURPLE).move_to(c2p_r(1.0, -0.6)))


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
        lsub = T("bars: asymptote window x ± σ", 16, MUTED).move_to([-3.55, 1.34, 0])
        rtitle = T("Same-sign steps relax", 21, INK, BOLD).move_to([3.55, 1.72, 0])
        rsub = T("bars: asymptote window x ± σ", 16, MUTED).move_to([3.55, 1.34, 0])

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


# ---------------------------------------------------------------------------
# Trust-region steps: Cauchy point, dogleg, Steihaug-Toint CG, exact solution
# ---------------------------------------------------------------------------


def _tr_exact(B, g, Delta):
    """Exact trust-region step via the secular equation (no hard case)."""
    w, V = np.linalg.eigh(B)
    gt = V.T @ g
    def step(lam):
        return -V @ (gt / (w + lam))
    if w[0] > 0:
        d = step(0.0)
        if np.linalg.norm(d) <= Delta:
            return d
    lo = max(0.0, -w[0]) + 1e-12
    hi = lo + 1.0
    while np.linalg.norm(step(hi)) > Delta:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(step(mid)) > Delta:
            lo = mid
        else:
            hi = mid
    return step(0.5 * (lo + hi))


def _to_boundary(d, p, Delta):
    a, b, c = p @ p, 2 * d @ p, d @ d - Delta**2
    tau = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return d + tau * p


def _steihaug(B, g, Delta, tol=1e-10):
    """Steihaug-Toint truncated CG; returns the list of iterates and the stop reason."""
    d = np.zeros_like(g)
    r = -g.copy()
    p = r.copy()
    path = [d.copy()]
    for _ in range(len(g) + 1):
        curv = p @ B @ p
        if curv <= 0:
            d = _to_boundary(d, p, Delta)
            path.append(d)
            return path, "negative curvature"
        a = (r @ r) / curv
        if np.linalg.norm(d + a * p) >= Delta:
            d = _to_boundary(d, p, Delta)
            path.append(d)
            return path, "hit the boundary"
        d = d + a * p
        path.append(d.copy())
        rn = r - a * (B @ p)
        if np.linalg.norm(rn) < tol:
            return path, "converged inside"
        p = rn + (rn @ rn) / (r @ r) * p
        r = rn
    return path, "converged inside"


def _cauchy(B, g, Delta):
    gBg = g @ B @ g
    gn = np.linalg.norm(g)
    tau = 1.0 if gBg <= 0 else min(1.0, gn**3 / (Delta * gBg))
    return -tau * Delta / gn * g


class TrustRegionSteps(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Trust-region steps on a quadratic model",
            "Minimize m(d) = gᵀd + ½ dᵀBd over ‖d‖ ≤ Δ (dotted: contours of m): three ways to pick the step (computed)",
        )
        cases = [
            (-3.55, "Convex model, Δ smaller than the Newton step", np.array([[1.0, 0.0], [0.0, 8.0]]), np.array([-1.6, -4.0]), 1.0),
            (3.55, "Indefinite model: the Newton point is a saddle", np.array([[2.0, 0.0], [0.0, -1.0]]), np.array([-1.2, -0.3]), 1.0),
        ]
        out = VGroup()
        for cx, title, B, g, Delta in cases:
            out.add(rounded_panel([cx, -0.6, 0], 6.75, 5.2))
            out.add(T(title, 16, INK, BOLD).move_to([cx, 1.7, 0]))
            s = 1.25
            o = np.array([cx - 0.3, -0.55, 0])
            P = lambda v, o=o: o + s * np.array([v[0], v[1], 0])
            m = lambda v, B=B, g=g: g @ v + 0.5 * v @ B @ v
            # contours of m by marching over a grid (simple sampled level curves)
            xs = np.linspace(-1.9, 1.9, 161)
            ys = np.linspace(-1.5, 1.5, 131)
            X, Y = np.meshgrid(xs, ys)
            Z = g[0] * X + g[1] * Y + 0.5 * (B[0, 0] * X**2 + 2 * B[0, 1] * X * Y + B[1, 1] * Y**2)
            levels = np.quantile(Z, [0.08, 0.2, 0.35, 0.5, 0.65, 0.8])
            for lev in levels:
                pts = []
                for i in range(len(ys) - 1):
                    for j in range(len(xs) - 1):
                        z00, z01, z10 = Z[i, j], Z[i, j + 1], Z[i + 1, j]
                        if (z00 - lev) * (z01 - lev) < 0:
                            t = (lev - z00) / (z01 - z00)
                            pts.append((xs[j] + t * (xs[j + 1] - xs[j]), ys[i]))
                        if (z00 - lev) * (z10 - lev) < 0:
                            t = (lev - z00) / (z10 - z00)
                            pts.append((xs[j], ys[i] + t * (ys[i + 1] - ys[i])))
                out.add(VGroup(*[Dot(P(q), radius=0.012, color=GRID) for q in pts[::2]]))
            out.add(Circle(radius=s * Delta, color=TEAL, stroke_width=3).move_to(P((0, 0))))
            out.add(T("‖d‖ = Δ", 13, TEAL).move_to(P((Delta * 0.85, -Delta * 0.85))))
            out.add(Dot(P((0, 0)), color=INK, radius=0.06), T("current x", 14, INK).next_to(P((0, 0)), DOWN, buff=0.08))
            # Newton point
            dN = -np.linalg.solve(B, g)
            if np.all(np.abs(dN) < 1.9):
                out.add(Cross(scale_factor=0.09, stroke_color=MUTED, stroke_width=3).move_to(P(dN)))
                nlab = T("Newton point", 12, MUTED)
                if np.linalg.norm(dN) < Delta:  # inside the circle: label outside it, with a leader line
                    nlab.move_to(P((1.55, -1.2)))
                    out.add(Line(P(dN) + np.array([0.08, -0.08, 0]), nlab.get_corner(UL) + np.array([0.05, 0.02, 0]),
                                 color=MUTED, stroke_width=1.2))
                else:
                    nlab.next_to(P(dN), UR, buff=0.05)
                out.add(nlab)
            # steepest descent direction
            gd = -g / np.linalg.norm(g)
            out.add(DashedLine(P((0, 0)), P(1.35 * gd), color=ORANGE, stroke_width=1.8, dash_length=0.06))
            dc = _cauchy(B, g, Delta)
            out.add(Dot(P(dc), color=ORANGE, radius=0.07))
            path, why = _steihaug(B, g, Delta)
            out.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([P(v) for v in path]))
            out.add(Dot(P(path[-1]), color=BLUE, radius=0.08))
            de = _tr_exact(B, g, Delta)
            out.add(Square(side_length=0.16, color=PURPLE, stroke_width=3).move_to(P(de)))
            mc, ms, me = m(dc), m(path[-1]), m(de)
            info = VGroup(
                T(f"● Cauchy point (along the dashed −g): m = {mc:.2f}", 14, ORANGE, BOLD),
                T(f"● Steihaug–Toint CG ({why}): m = {ms:.2f}", 14, BLUE, BOLD),
                T(f"□ exact solution: m = {me:.2f}", 14, PURPLE, BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([cx, -2.7, 0])
            out.add(info)
        self.add(head, out)


def _rosen_tr_run(x0=(-1.2, 1.0), Delta0=1.0, eta=0.1, maxit=100):
    f = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    g = lambda x: np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])
    H = lambda x: np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200.0]])
    x = np.array(x0, float)
    D = Delta0
    hist = []
    for _ in range(maxit):
        gk, Bk = g(x), H(x)
        if np.linalg.norm(gk) < 1e-8:
            break
        path, _why = _steihaug(Bk, gk, D)
        d = path[-1]
        pred = -(gk @ d + 0.5 * d @ Bk @ d)
        rho = (f(x) - f(x + d)) / pred
        hist.append(dict(x=x.copy(), D=D, rho=rho, ok=rho > eta, f=f(x)))
        if rho < 0.25:
            D *= 0.25
        elif rho > 0.75 and abs(np.linalg.norm(d) - D) < 1e-9:
            D = min(2 * D, 10.0)
        if rho > eta:
            x = x + d
    hist.append(dict(x=x.copy(), D=D, rho=np.nan, ok=True, f=f(x)))
    return hist, f


class TrustRegionRun(Scene):
    def construct(self):
        self.camera.background_color = BG
        hist, f = _rosen_tr_run()
        n = len(hist) - 1
        nrej = sum(1 for h in hist[:-1] if not h["ok"])
        head = header(
            "A Newton trust-region run on the Rosenbrock function",
            f"Steihaug–Toint CG steps, start (−1.2, 1): {n} iterations, {nrej} rejected steps, radius adapted by the ratio r",
        )
        out = VGroup()
        out.add(rounded_panel([-3.55, -0.45, 0], 6.75, 4.9), rounded_panel([3.55, -0.45, 0], 6.75, 4.9))
        out.add(T("Iterates on log-spaced contours of f", 16, INK, BOLD).move_to([-3.55, 1.65, 0]))
        s = 1.75
        o = np.array([-3.55, -1.25, 0])
        P = lambda v: o + s * np.array([v[0], v[1] - 0.45, 0]) * np.array([1.0, 1.15, 1])
        xs = np.linspace(-1.75, 1.75, 241)
        ys = np.linspace(-0.3, 1.55, 161)
        X, Y = np.meshgrid(xs, ys)
        Z = np.log10(100 * (Y - X**2) ** 2 + (1 - X) ** 2 + 1e-3)
        for lev in [-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
            pts = []
            for i in range(len(ys) - 1):
                for j in range(len(xs) - 1):
                    z00, z01, z10 = Z[i, j], Z[i, j + 1], Z[i + 1, j]
                    if (z00 - lev) * (z01 - lev) < 0:
                        t = (lev - z00) / (z01 - z00)
                        pts.append((xs[j] + t * (xs[j + 1] - xs[j]), ys[i]))
                    if (z00 - lev) * (z10 - lev) < 0:
                        t = (lev - z00) / (z10 - z00)
                        pts.append((xs[j], ys[i] + t * (ys[i + 1] - ys[i])))
            out.add(VGroup(*[Dot(P(q), radius=0.01, color=GRID) for q in pts[::2]]))
        acc = [h["x"] for h in hist if h["ok"]]
        out.add(VMobject(color=BLUE, stroke_width=3).set_points_as_corners([P(v) for v in acc]))
        out.add(VGroup(*[Dot(P(v), radius=0.045, color=BLUE) for v in acc]))
        out.add(Dot(P(hist[0]["x"]), radius=0.07, color=INK), T("start", 13, INK).next_to(P(hist[0]["x"]), LEFT, buff=0.08))
        out.add(Star(n=5, outer_radius=0.12, color=ROSE, fill_opacity=1).move_to(P((1, 1))), T("minimum (1, 1)", 13, ROSE).next_to(P((1, 1)), UP, buff=0.14))
        out.add(T("Trust radius Δ per iteration", 16, INK, BOLD).move_to([3.55, 1.65, 0]))
        c2p, ax = make_plot_axes(origin=(0.85, -1.95), width=5.6, height=3.05, xlim=(0, n), ylim=(np.log10(0.05), np.log10(2.5)),
                                 xticks=list(range(0, n + 1, 5)), yticks=[np.log10(v) for v in [0.1, 0.25, 0.5, 1, 2]],
                                 ytick_labels=["0.1", "0.25", "0.5", "1", "2"], x_label="iteration k", label_font=15, tick_font=12, x_label_buff=0.55)
        out.add(ax)
        pts = []
        for k, h in enumerate(hist[:-1]):
            pts += [c2p(k, np.log10(h["D"])), c2p(k + 1, np.log10(h["D"]))]
        out.add(VMobject(color=TEAL, stroke_width=3).set_points_as_corners(pts))
        for k, h in enumerate(hist[:-1]):
            if not h["ok"]:
                out.add(Cross(scale_factor=0.08, stroke_color=ROSE, stroke_width=3).move_to(c2p(k + 0.5, np.log10(h["D"]))))
        out.add(VGroup(legend_row("Δ", TEAL, font_size=13), VGroup(Cross(scale_factor=0.07, stroke_color=ROSE, stroke_width=3), T("rejected step (r < 0.1): shrink Δ", 13)).arrange(RIGHT, buff=0.12), T("drop without ×: step kept, but r < 0.25", 13, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(c2p(n * 0.55, np.log10(1.9))))
        out.add(T("Δ doubles only when r > 0.75 and the step hit the boundary; flat Δ at the end: full Newton steps inside the region", 13, MUTED).move_to([0, -3.3, 0]))
        self.add(head, out)


# ---------------------------------------------------------------------------
# Computed TopOpt.jl runs (data/runs1.jl): 60 x 20 cantilever, V = 0.4, rmin = 2
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import runs_data as RD  # noqa: E402
from plotkit import colorbar, field_image, polyline  # noqa: E402


class MMAHistory(Scene):
    def construct(self):
        self.camera.background_color = BG
        r = RD.run("mma87")
        k, c, ch = r["k"], r["c"], r["change"]
        self.add(header("One MMA run, iteration by iteration",
                        "TopOpt.jl MMA87 on a 60 × 20 cantilever, V = 0.4, density filter r = 2, start ρ = 0.4 (computed)"))
        c2p, ax = make_plot_axes((-6.0, -1.0), 5.6, 3.1, (0, 220), (2.4, 3.3), [0, 50, 100, 150, 200], [np.log10(300), np.log10(600), np.log10(1200)],
                                 ytick_labels=["300", "600", "1200"], x_label="iteration", y_label="compliance (log)")
        self.add(ax, polyline(c2p, k, np.log10(c), BLUE, 3.2))
        self.add(DashedLine(c2p(0, np.log10(c[-1] * 1.01)), c2p(220, np.log10(c[-1] * 1.01)), color=MUTED, stroke_width=1.5))
        k1 = int(np.argmax(c < 1.01 * c[-1]))
        self.add(M(f"within 1% of the final c = {c[-1]:.1f} after {k1} iterations", 15, MUTED).move_to(c2p(118, 2.62)))
        self.add(Circle(radius=0.1, color=INK, stroke_width=2.2).move_to(c2p(k1, np.log10(c[k1]))),
                 Arrow(c2p(70, 2.585), c2p(k1 + 2, np.log10(c[k1]) + 0.02), buff=0.05, color=MUTED, stroke_width=2, tip_length=0.12))
        c2q, ax2 = make_plot_axes((-6.0, -3.55), 5.6, 1.7, (0, 220), (-4, 0), [0, 50, 100, 150, 200], [-4, -2, 0],
                                  ytick_labels=["10⁻⁴", "10⁻²", "1"], x_label=None, y_label="max |Δρ|")
        m = ch > 0
        self.add(ax2, polyline(c2q, k[m], np.log10(ch[m]), ORANGE, 2.4))
        its = [(1, "1"), (5, "5"), (20, "20"), ("final", f"{int(k[-1])} (final)")]
        w = 3.0
        for i, (it, lab) in enumerate(its):
            cx = 2.3 + 3.25 * (i % 2); cy = 1.35 - 2.25 * (i // 2)
            s = RD.snap("mma87", it)
            kk = int(k[-1]) if it == "final" else it
            self.add(field_image(s, w, (cx, cy), cmap="density", vmin=0, vmax=1, scale=6))
            self.add(M(f"iteration {lab}:  c = {c[kk]:.1f}", 15, INK).move_to([cx, cy + 0.75, 0]))
        self.add(colorbar((3.9, -1.75), 2.2, "ρ = 0", "1", cmap="density", size=13))
        txt = VGroup(M("The topology is set in the first ~20 iterations;", 16, INK),
                     M("the long tail only sharpens gray edges.", 16, INK),
                     M("max |Δρ| falls slowly and noisily: a loose change", 15, MUTED),
                     M("tolerance stops early, a tight one runs long.", 15, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        self.add(txt.move_to([3.9, -2.95, 0]))


class MMAVariants(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Same problem, different update rules",
                        "60 × 20 cantilever, V = 0.4, r = 2; all runs from ρ = 0.4, capped at 300 iterations (computed with TopOpt.jl)"))
        runs = [("mma87", "MMA87, s_incr = 1.2, s_decr = 0.7 (default)", BLUE, False),
                ("mma02", "MMA02 (same defaults)", PURPLE, False),
                ("sweep_1.05_0.7", "MMA87, s_incr = 1.05", TEAL, True),
                ("sweep_1.5_0.7", "MMA87, s_incr = 1.5", ROSE, False),
                ("sweep_1.2_0.5", "MMA87, s_decr = 0.5", AMBER, True),
                ("sweep_1.2_0.9", "MMA87, s_decr = 0.9", GREEN, False)]
        c2p, ax = make_plot_axes((-6.1, -2.6), 7.0, 4.9, (0, 300), (np.log10(285), np.log10(2100)), [0, 50, 100, 150, 200, 250, 300], [np.log10(v) for v in (300, 400, 600, 1000, 1600)],
                                 ytick_labels=["300", "400", "600", "1000", "1600"], x_label="iteration", y_label="compliance c (log)")
        self.add(ax)
        rows = []
        table = []
        for name, lab, col, dash in runs:
            r = RD.run(name)
            self.add(polyline(c2p, r["k"], np.log10(r["c"]), col, 2.6, dashed=dash))
            rows.append(legend_row(lab, col, dashed=dash, font_size=14))
            table.append((lab.split(",")[0] if name in ("mma87", "mma02") else lab.replace("MMA87, ", ""), r["c"][-1], int(r["k"][-1])))
        for name, lab, col in (("oc", "OC (move 0.2)", INK), ("pgrad", "projected gradient", MUTED)):
            r = RD.raw(name)
            self.add(polyline(c2p, r["k"], np.log10(r["f"]), col, 2.6))
            rows.append(legend_row(lab, col, font_size=14))
        self.add(legend_block(rows, (4.2, 0.9), buff=0.09))
        res = [("MMA87 default", 294.72, 220), ("MMA02", 293.84, 301), ("s_incr = 1.5", 290.36, 301), ("s_decr = 0.9", 294.08, 301),
               ("OC", 295.12, 72), ("projected gradient", 302.95, 159)]
        lines = [M("final c (iterations)", 15, INK, BOLD)] + [M(f"{a}: {b:.2f} ({n if n < 300 else 'cap'})", 14, INK) for a, b, n in res]
        self.add(VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to([4.2, -2.1, 0]))
        self.add(M("Faster asymptote expansion (s_incr = 1.5) or weaker damping (s_decr = 0.9) causes compliance spikes; all end at 290–303.", 16, INK).move_to([0, -3.65, 0]))


class MMAOneD(Scene):
    """Plain MMA87 iterations on a 1-D function, with the moving asymptotes (computed, NumPy)."""

    def construct(self):
        import opt_data as OD
        self.camera.background_color = BG
        H, fun = OD.mma1d(iters=12)
        H = H[:-1]
        self.add(header("MMA in one dimension: models and moving asymptotes",
                        "f(x) = (x − 0.35)²(1 + 2x²) on [−1, 2], x⁰ = 1.8, σ⁰ = 0.5·(u − l), s_incr = 1.2, s_decr = 0.7 (computed)"))
        xs = np.linspace(-1, 2, 400)
        fy = np.array([fun(np.array([x])) for x in xs])
        size_w, size_h = 3.05, 2.25
        for i, k in enumerate((0, 1, 2, 5)):
            h = H[k]
            xk, sig = float(h["x"][0]), float(h["sig"][0]); xn = float(h["xnew"][0])
            ox = -6.6 + 3.45 * i
            c2p, ax = make_plot_axes((ox, -0.15), size_w, size_h, (-1, 2), (-1, 16), [-1, 0, 1, 2], [0, 8, 16],
                                     tick_font=12, x_label=None, y_label=None)
            mk = fy <= 16
            self.add(ax, polyline(c2p, xs[mk], fy[mk], GRID, 3))
            L, U = xk - sig, xk + sig
            mx = np.linspace(max(-1, L + 0.02), min(2, U - 0.02), 300)
            my = OD.MMA.model(h["co"][0], np.array([xk]), np.array([sig]), mx[:, None])
            m = (my <= 16) & (my >= -1)
            self.add(polyline(c2p, mx[m], my[m], BLUE, 3))
            for a in (L, U):
                if -1 <= a <= 2:
                    self.add(DashedLine(c2p(a, -1), c2p(a, 16), color=PURPLE, stroke_width=1.6, dash_length=0.06))
            self.add(Dot(c2p(xk, fun(np.array([xk]))), radius=0.06, color=INK))
            self.add(Dot(c2p(xn, -0.4), radius=0.06, color=ORANGE))
            self.add(M(f"k = {k}: x = {xk:.2f}, σ = {sig:.2f}", 15, INK, BOLD).move_to([ox + size_w / 2, 2.35, 0]))
            self.add(M(f"→ x = {xn:.2f}", 14, ORANGE).move_to([ox + size_w / 2, -0.55, 0]))
        dot_row = lambda col, txt: VGroup(Dot(radius=0.06, color=col), M(txt, 15, INK)).arrange(RIGHT, buff=0.15)
        self.add(VGroup(legend_row("f", GRID), legend_row("MMA model at xᵏ", BLUE),
                        legend_row("asymptotes xᵏ ± σ", PURPLE, dashed=True), dot_row(INK, "current xᵏ"),
                        dot_row(ORANGE, "model minimizer = next iterate (on the axis)")).arrange(RIGHT, buff=0.4).move_to([0, -1.05, 0]))
        c2q, ax2 = make_plot_axes((-5.8, -3.3), 6.2, 1.6, (0, 11), (-1, 2), list(range(0, 12)), [-1, 0, 1, 2],
                                  tick_font=12, x_label="iteration k", y_label="xᵏ, σᵏ", label_font=15, x_label_buff=0.4, y_label_buff=0.6)
        ks = np.arange(len(H))
        xk = np.array([float(h["x"][0]) for h in H]); sg = np.array([float(h["sig"][0]) for h in H])
        self.add(ax2, DashedLine(c2q(0, 0.35), c2q(11, 0.35), color=MUTED, stroke_width=1.4))
        self.add(polyline(c2q, ks, xk, INK, 2.6), polyline(c2q, ks, sg, PURPLE, 2.6))
        for k in ks:
            self.add(Dot(c2q(k, xk[k]), radius=0.04, color=INK))
        self.add(M("xᵏ", 15, INK).next_to(c2q(11, xk[-1]), RIGHT, buff=0.12).shift(UP * 0.13), M("σᵏ", 15, PURPLE).next_to(c2q(11, sg[-1]), RIGHT, buff=0.12).shift(DOWN * 0.13))
        txt = VGroup(M("Each model is convex and matches f and f′ at xᵏ;", 15, INK),
                     M("its minimizer overshoots the optimum x* = 0.35 (dashed).", 15, INK),
                     M("While the steps keep the same sign σ grows (k = 2);", 15, INK),
                     M("once they alternate, σ mostly shrinks by 0.7", 15, INK),
                     M(f"(1.80 → {sg[-1]:.3f}) and the iterates close in.", 15, INK),
                     M("f is not monotone (0.014 → 4.09 at k = 2):", 15, MUTED),
                     M("plain MMA has no line search.", 15, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        self.add(txt.move_to([4.0, -2.75, 0]))


# ---------------------------------------------------------------------------
# Line search, BFGS, affine invariance, SQP iterates, OC bisection, 2-D MMA
# ---------------------------------------------------------------------------
import ls_data as LS  # noqa: E402
from plotkit import contour_lines  # noqa: E402


class LineSearchWolfe(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = LS.wolfe_profile()
        a, phi = w["a"], w["phi"]
        self.add(header("Line search: which step lengths are acceptable",
                        "φ(α) = f(x⁰ + α d) for Rosenbrock at x⁰ = (−1.2, 1), d = −∇f(x⁰); c₁ = 10⁻⁴, c₂ = 0.9 (computed)"))
        sc = 1e3
        ymax = 30
        c2p, ax = make_plot_axes((-5.85, -2.5), 6.6, 4.9, (0, a[-1] * sc), (0, ymax), [0, 0.5, 1.0, 1.5, 2.0, 2.5], [0, 10, 20, 30],
                                 x_label="step length α (×10⁻³)", y_label="φ(α)")
        self.add(ax)
        # shading: armijo ok, strong-wolfe ok
        def bands(mask, color, y0, y1, op):
            g = VGroup()
            i = 0
            while i < len(mask):
                if mask[i]:
                    j = i
                    while j + 1 < len(mask) and mask[j + 1]:
                        j += 1
                    r = Polygon(c2p(a[i] * sc, y0), c2p(a[j] * sc, y0), c2p(a[j] * sc, y1), c2p(a[i] * sc, y1),
                                fill_color=color, fill_opacity=op, stroke_width=0)
                    g.add(r); i = j + 1
                else:
                    i += 1
            return g
        okA = w["ok_armijo"]; okC = w["ok_curv"]; okS = np.abs(w["dphi"]) <= LS.C2 * abs(w["dphi0"])
        self.add(bands(okA & okC, GREEN, 0, ymax, 0.10), bands(okA & okS, GREEN, 0, 1.6, 0.45))
        okW = np.where(okA & okC)[0]
        aL, aR = a[okW[0]] * sc, a[okW[-1]] * sc
        self.add(M("curvature holds →", 14, GREEN).next_to(c2p(aL, 28.3), RIGHT, buff=0.05))
        self.add(M("← Armijo holds", 14, GREEN).next_to(c2p(aR, 28.3), LEFT, buff=0.05))
        self.add(DashedLine(c2p(a[0] * sc, w["armijo"][0]), c2p(a[-1] * sc, min(w["armijo"][-1], ymax)), color=ORANGE, stroke_width=2.6, dash_length=0.12))
        tl = np.array([0, 0.25e-3]); self.add(polyline(c2p, tl * sc, w["phi0"] + w["dphi0"] * tl, MUTED, 2))
        mph = phi <= ymax
        self.add(polyline(c2p, a[mph] * sc, phi[mph], BLUE, 3.6))
        tries = []
        for k, t in enumerate(w["bt"]):
            ft = LS.rosen(LS.X0R + t * w["d"])
            col = ROSE if k < len(w["bt"]) - 1 else GREEN
            if ft > ymax:
                self.add(Arrow(c2p(t * sc, ymax - 4), c2p(t * sc, ymax), buff=0, color=col, stroke_width=3))
                self.add(T(str(k + 1), 18, col, BOLD).next_to(c2p(t * sc, ymax - 2), LEFT, buff=0.1))
                tries.append(M(f"try {k + 1}: α = {t * 1e3:.2f}·10⁻³, φ = {ft:.0f} (off scale): rejected", 16, col))
            else:
                self.add(Dot(c2p(t * sc, ft), radius=0.07, color=col))
                self.add(T(str(k + 1), 18, col, BOLD).next_to(c2p(t * sc, ft), DR, buff=0.06))
                tries.append(M(f"try {k + 1}: α = {t * 1e3:.2f}·10⁻³, φ = {ft:.2f}: accepted", 16, col))
        same = bool(np.array_equal(okA & okC, okA & okS))
        self.add(legend_block([legend_row("φ(α)", BLUE), legend_row("Armijo line φ(0) + c₁αφ′(0)", ORANGE, dashed=True),
                               legend_row("tangent φ(0) + αφ′(0)", MUTED),
                               M("light green: Armijo + curvature (Wolfe)", 16, GREEN),
                               M("dark strip: strong Wolfe |φ′| ≤ c₂|φ′(0)|", 16, GREEN)]
                              + ([M("(here the same α range)", 16, GREEN)] if same else []) + tries, (3.85, 1.05)))
        txt = VGroup(M(f"φ(0) = {w['phi0']:.2f},  φ′(0) = {w['dphi0']:.0f}", 16, INK),
                     M("Armijo rejects steps that do not decrease φ", 16, INK),
                     M("by a fraction of the predicted amount;", 16, INK),
                     M("the curvature test rejects steps so short", 16, INK),
                     M("that φ is still falling steeply.", 16, INK),
                     M("Backtracking halves α until Armijo holds.", 16, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        self.add(txt.move_to([3.85, -2.55, 0]))


class BFGSRosenbrock(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("GD, BFGS and Newton on the Rosenbrock valley",
                        "f = 100(x₂ − x₁²)² + (1 − x₁)², start (−1.2, 1), Armijo backtracking from α = 1 for all three (computed)"))
        lim = ((-1.6, 1.4), (-0.4, 1.4))
        c2p, ax = make_plot_axes((-5.9, -2.75), 6.0, 4.7, lim[0], lim[1], [-1.5, -1, -0.5, 0, 0.5, 1], [0, 0.5, 1],
                                 x_label="x₁", y_label="x₂", tick_font=13)
        self.add(ax)
        fz = lambda X, Y: np.log10(100 * (Y - X ** 2) ** 2 + (1 - X) ** 2 + 1e-12)
        self.add(contour_lines(c2p, fz, lim[0], lim[1], [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5], n=120))
        runs = [("gd", "gradient descent", ORANGE), ("bfgs", "BFGS", BLUE), ("newton", "Newton (Hessian shifted if indefinite)", PURPLE)]
        res = {}
        for m, lab, col in runs:
            p, fs = LS.run(m); res[m] = (p, fs)
            pp = p if m != "gd" else p[:400]
            self.add(VMobject(stroke_color=col, stroke_width=2.4).set_points_as_corners([c2p(*q) for q in pp]))
            if m != "gd":
                for q in p:
                    self.add(Dot(c2p(*q), radius=0.035, color=col))
        self.add(Dot(c2p(1, 1), radius=0.07, color=INK), Dot(c2p(-1.2, 1), radius=0.06, color=INK))
        self.add(M("start", 14, INK).next_to(c2p(-1.2, 1), LEFT, buff=0.1),
                 M("minimum (1, 1)", 14, INK).next_to(c2p(1, 1), UP, buff=0.12))
        c2q, ax2 = make_plot_axes((1.75, -2.75), 5.0, 4.7, (0, np.log10(4001)), (-21, 2), [0, 1, 2, 3], [-20, -15, -10, -5, 0],
                                  xtick_labels=["1", "10", "100", "1000"], ytick_labels=["10⁻²⁰", "10⁻¹⁵", "10⁻¹⁰", "10⁻⁵", "1"],
                                  x_label="iteration + 1 (log)", y_label="f(xᵏ)", tick_font=13)
        self.add(ax2)
        rows = []
        for m, lab, col in runs:
            p, fs = res[m]
            k = np.arange(len(fs))
            self.add(polyline(c2q, np.log10(k + 1), np.log10(np.maximum(fs, 1e-21)), col, 2.6))
            nit = len(fs) - 1
            tail = f"{nit} its to ‖∇f‖ &lt; 10⁻⁸" if m != "gd" else f"f = {fs[-1]:.1e} after {nit} its"
            rows.append(legend_row(f"{lab}: {tail}", col, font_size=14))
        self.add(legend_block(rows, (0, -3.55)).arrange(RIGHT, buff=0.4).move_to([0, -3.6, 0]).scale_to_fit_width(13.0))


class AffineInvariance(Scene):
    """Gradient descent depends on the coordinates; Newton does not."""

    def construct(self):
        self.camera.background_color = BG
        th = np.deg2rad(30)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = R @ np.diag([1.0, 20.0]) @ R.T
        ev, V = np.linalg.eigh(A)
        Dm = V @ np.diag(ev ** -0.5) @ V.T        # x = D y gives f = 1/2 |y|^2
        x0 = V @ np.array([1.9, 1.9 / 20]); y0 = np.linalg.solve(Dm, x0)

        def gd_exact(H, z0):
            z = z0.copy(); P = [z.copy()]
            for _ in range(500):
                g = H @ z
                if np.linalg.norm(g) < 1e-6:
                    break
                z = z - (g @ g) / (g @ H @ g) * g; P.append(z.copy())
            return np.array(P)
        self.add(header("Newton is affine-invariant, gradient descent is not",
                        "f = ½ xᵀAx with eigenvalues 1 and 20, and the same f in y = A^(1/2) x; exact line search (computed)"))
        panels = [("original coordinates x", A, x0, -3.55), ("rescaled coordinates y (Hessian = I)", np.eye(2), y0, 3.55)]
        for title, H, z0, cx in panels:
            P = gd_exact(H, z0)
            lim = (-2.4, 2.4)
            c2p, ax = make_plot_axes((cx - 2.6, -2.2), 5.2, 4.05, lim, (lim[0] * 0.83, lim[1] * 0.83), [lim[0] / 2, 0, lim[1] / 2], [0],
                                     x_label=None, y_label=None, tick_font=12)
            fz = lambda X, Y, H=H: 0.5 * (H[0, 0] * X ** 2 + 2 * H[0, 1] * X * Y + H[1, 1] * Y ** 2)
            f0 = fz(z0[0], z0[1])
            self.add(ax, contour_lines(c2p, fz, lim, (lim[0] * 0.83, lim[1] * 0.83), [f0 * s for s in (0.02, 0.08, 0.25, 0.55, 1.0)], n=110))
            self.add(VMobject(stroke_color=ORANGE, stroke_width=2.6).set_points_as_corners([c2p(*q) for q in P[:40]]))
            for q in P[:12]:
                self.add(Dot(c2p(*q), radius=0.04, color=ORANGE))
            newton = z0 - np.linalg.solve(H, H @ z0)
            self.add(DashedLine(c2p(*z0), c2p(*newton), color=PURPLE, stroke_width=4, dash_length=0.12))
            self.add(Dot(c2p(*z0), radius=0.07, color=INK), Dot(c2p(0, 0), radius=0.06, color=INK))
            v = "x" if cx < 0 else "y"
            self.add(M(f"{v}₁", 16, MUTED).next_to(c2p(lim[1], lim[0] * 0.83), RIGHT, buff=0.1),
                     M(f"{v}₂", 16, MUTED).next_to(c2p(lim[0], lim[1] * 0.83), UP, buff=0.08),
                     M("start", 14, INK).next_to(c2p(*z0), DOWN, buff=0.1),
                     M("minimum", 14, INK).next_to(c2p(0, 0), DR, buff=0.06))
            self.add(M(title, 17, INK, BOLD).move_to([cx, 2.25, 0]))
            self.add(M(f"gradient descent: {len(P) - 1} step{'s' if len(P) > 2 else ''} to ‖∇f‖ &lt; 10⁻⁶;  Newton: 1 step", 15, INK).move_to([cx, -2.85, 0]))
        self.add(legend_block([legend_row("gradient descent, exact line search", ORANGE), legend_row("Newton step", PURPLE)], (0, -3.4)).arrange(RIGHT, buff=0.6).move_to([0, -3.4, 0]))


class SQPIterates(Scene):
    def construct(self):
        import opt_data as OD
        self.camera.background_color = BG
        rows = LS.sqp_trace()
        P = np.array([r["x"] for r in rows])
        self.add(header("SQP iterates, the QP model and the merit function",
                        "the problem of the optimizer zoo, from (0.25, 0.3); exact Hessian of the Lagrangian, ℓ₁ merit (computed)"))
        fz = lambda X, Y: (X - 1.8) ** 2 + 2 * (Y - 1.6) ** 2
        # left: whole run
        lim = ((0, 2), (0, 2))
        c2p, ax = make_plot_axes((-6.3, -2.5), 3.85, 4.2, lim[0], lim[1], [0, 1, 2], [0, 1, 2], x_label="x₁", y_label="x₂", tick_font=12, label_font=16, y_label_buff=0.55)
        self.add(ax, contour_lines(c2p, fz, lim[0], lim[1], [0.2, 0.6, 1.2, 2.0, 3.0, 4.5], n=100))
        th = np.linspace(0, np.pi / 2, 100)
        circ = lambda c: VMobject(stroke_color=INK, stroke_width=2.4).set_points_smoothly([c(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t)) for t in th])
        self.add(circ(c2p))
        self.add(VMobject(stroke_color=PURPLE, stroke_width=2.8).set_points_as_corners([c2p(*q) for q in P]))
        for k, q in enumerate(P[:5]):
            self.add(Dot(c2p(*q), radius=0.05, color=PURPLE))
            if k < 4:
                self.add(M(str(k), 13, PURPLE).next_to(c2p(*q), DL if k != 2 else UR, buff=0.04))
        self.add(M("whole run", 16, INK, BOLD).move_to([-4.38, 2.1, 0]))
        # middle: zoom at iterate 1 with QP model
        r1 = rows[1]
        z = ((0.7, 1.15), (0.85, 1.3))
        c2q, axq = make_plot_axes((-1.75, -2.5), 3.85, 4.2, z[0], z[1], [0.8, 1.0], [0.9, 1.1, 1.3], x_label="x₁", y_label="x₂", tick_font=12, label_font=16, y_label_buff=0.62)
        self.add(axq, contour_lines(c2q, fz, z[0], z[1], [1.2, 1.3, 1.4, 1.5, 1.6], n=100))
        xk, W, gr = r1["x"], r1["W"], OD.df(r1["x"])
        mz = lambda X, Y: gr[0] * (X - xk[0]) + gr[1] * (Y - xk[1]) + 0.5 * (W[0, 0] * (X - xk[0]) ** 2 + 2 * W[0, 1] * (X - xk[0]) * (Y - xk[1]) + W[1, 1] * (Y - xk[1]) ** 2)
        m_at = lambda q: mz(q[0], q[1])
        mstar = m_at(xk + r1["d"])
        self.add(contour_lines(c2q, mz, z[0], z[1], [mstar + s for s in (0.0, 0.02, 0.06, 0.12)], n=100, color=ORANGE, width=1.8))
        a, c = OD.dg(xk), OD.g(xk)
        # linearized constraint c + a.(x - xk) = 0
        xs_ = np.array([z[0][0], z[0][1]]); ys_ = xk[1] + (-c - a[0] * (xs_ - xk[0])) / a[1]
        self.add(DashedLine(c2q(xs_[0], ys_[0]), c2q(xs_[1], ys_[1]), color=TEAL, stroke_width=2.4))
        th2 = np.linspace(np.arcsin(0.85 / np.sqrt(2)), np.arccos(0.7 / np.sqrt(2)), 60)
        self.add(VMobject(stroke_color=INK, stroke_width=2.4).set_points_smoothly([c2q(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t)) for t in th2]))
        for k in (1, 2, 3, 4):
            self.add(Dot(c2q(*P[k]), radius=0.06, color=PURPLE))
        self.add(M("1", 14, PURPLE).next_to(c2q(*P[1]), RIGHT, buff=0.08), M("2", 14, PURPLE).next_to(c2q(*P[2]), UP, buff=0.08),
                 _halo(M("3, 4 ≈ x*", 14, PURPLE).next_to(c2q(*P[4]), RIGHT, buff=0.25)))
        self.add(M("zoom at iterate 1", 16, INK, BOLD).move_to([0.17, 2.1, 0]))
        # right: values
        ks = np.arange(len(rows) - 1)
        lines = [M("k     f(xᵏ)     g(xᵏ)     step t     λᵏ", 14, INK, BOLD)]
        for k in range(6):
            r = rows[k]
            gs = f"{r['g']:+.4f}" if abs(r['g']) >= 1e-3 else f"{r['g']:+.0e}"
            lines.append(M(f"{k}   {r['f']:.4f}   {gs}   {r.get('t', 1.0):.2f}   {r['lam']:.4f}", 14, INK))
        tab = VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to([4.75, 1.05, 0])
        self.add(tab)
        txt = VGroup(M("Step 0 is halved by the ℓ₁ merit test.", 14, INK),
                     M("At iterate 1 the QP minimizes the model", 14, INK),
                     M("(orange; here f itself, since λ¹ = 0)", 14, INK),
                     M("on the tangent line of the constraint", 14, INK),
                     M("(teal) and lands outside the circle,", 14, INK),
                     M("g = +0.074. Later linearizations pull", 14, INK),
                     M("it back; g falls quadratically (table).", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        if txt.width > 4.3:
            txt.scale_to_fit_width(4.3)
        self.add(txt.move_to([4.75, -1.55, 0]))
        key = VGroup(legend_row("constraint x₁² + x₂² = 2", INK, font_size=14), legend_row("contours of f", GRID, font_size=14),
                     legend_row("QP model at iterate 1", ORANGE, font_size=14), legend_row("linearized constraint", TEAL, dashed=True, font_size=14),
                     legend_row("iterates", PURPLE, font_size=14)).arrange(RIGHT, buff=0.4).move_to([0, -3.5, 0])
        if key.width > 13.5:
            key.scale_to_fit_width(13.5)
        self.add(key)


class OCBisection(Scene):
    """One optimality-criteria update of the 88-line code, with the bisection on λ."""

    def construct(self):
        import topopt_simp  # noqa: E402
        from plotkit import colorbar
        self.camera.background_color = BG
        nelx, nely, vf, it = 60, 30, 0.5, 10
        _, _, i9 = topopt_simp.simp(nelx, nely, volfrac=vf, maxit=it - 1, tol=0, return_info=True)
        _, _, i10 = topopt_simp.simp(nelx, nely, volfrac=vf, maxit=it, tol=0, return_info=True)
        x, dc = i9["x"], i10["dc"]
        P = topopt_simp.filter_matrix(nelx, nely, 1.5)   # the run's density filter (TopOpt.jl)
        dv = P.T @ np.ones_like(x)
        move = 0.2

        def update(l):
            return np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / l), np.maximum(0, x - move), np.minimum(1, x + move))

        def vol(l):
            return float((P @ update(l)).mean())
        l1, l2 = 0.0, 1e9; mids = []
        while (l2 - l1) / (l1 + l2) > 1e-3:
            lm = 0.5 * (l1 + l2); mids.append((lm, vol(lm)))
            if vol(lm) > vf:
                l1 = lm
            else:
                l2 = lm
        lam = lm
        B = np.maximum(-dc, 0) / dv / lam
        self.add(header("One optimality-criteria update and its bisection on λ",
                        f"88-line code, 60 × 30 cantilever, V = 0.5, update {it}: ρ ← clip(ρ·B<sup>1/2</sup>, ρ ± 0.2), B = −∂c/∂ρ / (λ ∂V/∂ρ) (computed)"))
        sh = lambda v: v.reshape(nelx, nely).T
        w = 3.3
        self.add(field_image(sh(P @ x), w, (-5.0, 1.0), cmap="density", vmin=0, vmax=1, scale=4))
        self.add(field_image(sh(np.log10(B)), w, (-1.5, 1.0), cmap="div", vmin=-1, vmax=1, scale=4))
        self.add(field_image(sh(update(lam) - x), w, (-5.0, -1.55), cmap="div", vmin=-0.2, vmax=0.2, scale=4))
        self.add(colorbar((-5.0, -2.85), 2.4, "−0.2", "+0.2", cmap="div", size=13))
        self.add(M(f"densities before (update {it})", 15, INK, BOLD).move_to([-5.0, 2.1, 0]))
        self.add(M("log₁₀ B at the final λ", 15, INK, BOLD).move_to([-1.5, 2.1, 0]))
        self.add(M("change of the design variables", 15, INK, BOLD).move_to([-5.0, -0.45, 0]))
        self.add(colorbar((-1.4, -0.35), 2.2, "0.1", "10", cmap="div", size=13))
        self.add(M("orange: B &gt; 1, grows\nblue: B &lt; 1, shrinks", 13, MUTED).move_to([-1.4, -0.92, 0]))
        # bisection plot
        ls = np.logspace(-6, 9, 400)
        vs = np.array([vol(l) for l in ls])
        c2p, ax = make_plot_axes((1.4, -2.6), 5.1, 4.2, (-6, 9), (0, 1), [-6, -3, 0, 3, 6, 9], [0, 0.5, 1],
                                 xtick_labels=["10⁻⁶", "10⁻³", "1", "10³", "10⁶", "10⁹"], x_label="λ (log)", y_label="volume after update",
                                 tick_font=13)
        self.add(ax, polyline(c2p, np.log10(ls), vs, BLUE, 3), DashedLine(c2p(-6, vf), c2p(9, vf), color=MUTED, stroke_width=1.6))
        for k, (lm_, v_) in enumerate(mids):
            self.add(Dot(c2p(np.log10(lm_), v_), radius=0.05, color=ORANGE if k < len(mids) - 1 else ROSE))
        self.add(M("bisection starts at [0, 10⁹]: most steps", 13, MUTED).move_to(c2p(4.5, 0.25)))
        self.add(M("only halve the upper bound", 13, MUTED).move_to(c2p(4.5, 0.18)))
        self.add(M("move limits ±0.2 cap the volume (min, max)", 13, MUTED).move_to(c2p(3.0, 0.725)))
        self.add(M(f"max {vs[0]:.2f}", 13, BLUE).next_to(c2p(-6, vs[0]), UR, buff=0.06).shift(RIGHT * 0.15))
        self.add(M(f"min {vs[-1]:.2f}", 13, BLUE).next_to(c2p(9, vs[-1]), UP, buff=0.08).shift(LEFT * 0.35))
        self.add(M(f"final λ = {lam:.3g}", 13, ROSE).next_to(c2p(np.log10(lam), vf), LEFT, buff=0.15).shift(DOWN * 0.22))
        self.add(M("V = 0.5", 13, MUTED).next_to(c2p(-6, vf), UR, buff=0.05).shift(RIGHT * 0.1))
        self.add(M(f"{len(mids)} bisection steps: λ = {lam:.3g}", 15, INK).move_to(c2p(3.0, 0.93)))
        self.add(M("each step costs only the closed-form update,", 13, MUTED).move_to(c2p(3.0, 0.86)))
        self.add(M("no new finite-element solve", 13, MUTED).move_to(c2p(3.0, 0.80)))
        self.add(M(f"At the final λ, {np.mean(B > 1) * 100:.0f}% of the elements have B > 1. The updated volume decreases monotonically in λ, so bisection always finds the price that meets V = 0.5.", 15, INK).move_to([0, -3.6, 0]).scale_to_fit_width(13.4))


class MMATwoD(Scene):
    """MMA on the 2-D test problem: separable models, approximate constraint, asymptotes (animation)."""

    def construct(self):
        import opt_data as OD
        self.camera.background_color = BG
        H = OD.mma2d(8)
        mma = OD.MMA([OD.f, OD.g], [OD.df, OD.dg], OD.LB, OD.UB)
        self.add(header("MMA in two dimensions",
                        "min (x₁ − 1.8)² + 2(x₂ − 1.6)² s.t. x₁² + x₂² ≤ 2, 0 ≤ x ≤ 2; NonconvexMMA's MMA87 rules in NumPy (computed)"))
        lim = (-0.25, 2.25)
        c2p, ax = make_plot_axes((-5.75, -3.1), 5.4, 5.4, lim, lim, [0, 1, 2], [0, 1, 2], x_label="x₁", y_label="x₂", tick_font=13, y_label_buff=0.5)
        fz = lambda X, Y: (X - 1.8) ** 2 + 2 * (Y - 1.6) ** 2
        th = np.linspace(0, np.pi / 2, 120)
        box = Polygon(c2p(0, 0), c2p(2, 0), c2p(2, 2), c2p(0, 2), stroke_color=GRID, stroke_width=1.5, fill_opacity=0)
        self.add(ax, box, contour_lines(c2p, fz, lim, lim, [0.3, 1.0, 2.0, 3.5, 5.5], n=110),
                 VMobject(stroke_color=INK, stroke_width=2.6).set_points_smoothly([c2p(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t)) for t in th]))
        xs_, lam_ = OD.solution()
        self.add(Dot(c2p(*xs_), radius=0.06, color=INK))
        self.add(legend_block([legend_row("true f contours", GRID), legend_row("true constraint g = 0", INK),
                               legend_row("MMA model of f (contours)", ORANGE), legend_row("MMA model of g = 0", TEAL),
                               legend_row("asymptotes xᵏ ± σ", PURPLE, dashed=True),
                               VGroup(Square(0.22, color=GRID, stroke_width=1.5), M("bounds 0 ≤ x ≤ 2", 16, INK)).arrange(RIGHT, buff=0.2),
                               VGroup(Dot(radius=0.08, color=BLUE), M("current xᵏ (line: path so far)", 16, INK)).arrange(RIGHT, buff=0.2),
                               VGroup(Dot(radius=0.06, color=INK), M("optimum x*", 16, INK)).arrange(RIGHT, buff=0.2)], (3.6, 0.95)))
        info = VGroup()
        self.add(info)
        dot = Dot(c2p(*H[0]["x"]), radius=0.08, color=BLUE)
        trail = VGroup()
        self.add(trail, dot)
        layer = VGroup()
        for k in range(5):
            h = H[k]
            xk, sig, co = h["x"], h["sig"], h["co"]

            def model(i, X, Y, xk=xk, sig=sig, co=co):
                P = np.stack([X, Y], -1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    v = OD.MMA.model(co[i], xk, sig, P)
                L, U = xk - sig, xk + sig
                bad = (X <= L[0]) | (X >= U[0]) | (Y <= L[1]) | (Y >= U[1])
                return np.where(bad, np.nan, v)
            f0 = OD.f(xk)
            mlev = [f0 * s for s in (0.25, 0.45, 0.7, 1.0)]
            new = VGroup(contour_lines(c2p, lambda X, Y: model(0, X, Y), lim, lim, mlev, n=110, color=ORANGE, width=2.0),
                         contour_lines(c2p, lambda X, Y: model(1, X, Y), lim, lim, [0.0], n=140, color=TEAL, width=3.0))
            for j in range(2):
                for a in (xk[j] - sig[j], xk[j] + sig[j]):
                    if lim[0] < a < lim[1]:
                        p, q = ((a, lim[0]), (a, lim[1])) if j == 0 else ((lim[0], a), (lim[1], a))
                        new.add(DashedLine(c2p(*p), c2p(*q), color=PURPLE, stroke_width=2, dash_length=0.08))
            txt = VGroup(M(f"iteration {k}", 20, INK, BOLD),
                         M(f"xᵏ = ({xk[0]:.4f}, {xk[1]:.4f}),  g(xᵏ) = {OD.g(xk):+.4f}", 16, INK),
                         M(f"σ = ({sig[0]:.2f}, {sig[1]:.2f}),  subproblem λ = {h['lam'][0]:.4f}", 16, INK),
                         M(f"next x = ({h['xnew'][0]:.4f}, {h['xnew'][1]:.4f})", 16, BLUE)).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.6, -1.9, 0])
            self.play(FadeOut(layer), FadeIn(new), FadeOut(info), FadeIn(txt), run_time=0.8)
            layer, info = new, txt
            self.wait(2.4)  # three lines of numbers per iteration
            seg = Line(c2p(*xk), c2p(*h["xnew"]), color=BLUE, stroke_width=3)
            self.play(Create(seg), dot.animate.move_to(c2p(*h["xnew"])), run_time=1.0)
            trail.add(seg, Dot(c2p(*xk), radius=0.045, color=BLUE))
            self.wait(0.6)
        end = VGroup(M(f"x* = ({xs_[0]:.4f}, {xs_[1]:.4f}), λ* = {lam_:.4f}", 16, INK),
                     M("within 10⁻⁴ after 5 subproblems, every iterate feasible", 16, INK)).arrange(DOWN, buff=0.1).move_to([3.6, -3.1, 0])
        self.play(FadeOut(layer), FadeIn(end), run_time=0.8)
        self.wait(5.0)
