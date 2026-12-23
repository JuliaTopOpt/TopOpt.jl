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
            "Minimize m(d) = gᵀd + ½ dᵀBd over ‖d‖ ≤ Δ: three ways to pick the step (computed)",
        )
        cases = [
            (-3.55, "Convex model, Δ smaller than the Newton step", np.array([[1.0, 0.0], [0.0, 8.0]]), np.array([-1.6, -4.0]), 1.0),
            (3.55, "Indefinite model: the Newton point is a saddle", np.array([[2.0, 0.0], [0.0, -1.0]]), np.array([-1.2, -0.3]), 1.0),
        ]
        out = VGroup()
        for cx, title, B, g, Delta in cases:
            out.add(rounded_panel([cx, -0.45, 0], 6.75, 4.9))
            out.add(T(title, 16, INK, BOLD).move_to([cx, 1.65, 0]))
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
            out.add(Dot(P((0, 0)), color=INK, radius=0.06), T("x", 13, INK).next_to(P((0, 0)), DL, buff=0.05))
            # Newton point
            dN = -np.linalg.solve(B, g)
            if np.all(np.abs(dN) < 1.9):
                out.add(Cross(scale_factor=0.09, stroke_color=MUTED, stroke_width=3).move_to(P(dN)))
                out.add(T("Newton point", 12, MUTED).next_to(P(dN), UR, buff=0.05))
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
                T(f"Cauchy point: m = {mc:.2f}", 13, ORANGE, BOLD),
                T(f"Steihaug–Toint CG ({why}): m = {ms:.2f}", 13, BLUE, BOLD),
                T(f"exact solution: m = {me:.2f}", 13, PURPLE, BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([cx, -2.55, 0])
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
            f"Steihaug–Toint CG steps, start (−1.2, 1): {n} iterations, {nrej} rejected steps, radius adapted by the ratio ρ",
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
        out.add(Star(n=5, outer_radius=0.12, color=ROSE, fill_opacity=1).move_to(P((1, 1))), T("minimum (1, 1)", 13, ROSE).next_to(P((1, 1)), UP, buff=0.08))
        out.add(T("Trust radius Δ per iteration", 16, INK, BOLD).move_to([3.55, 1.65, 0]))
        c2p, ax = make_plot_axes(origin=(0.85, -2.1), width=5.6, height=3.2, xlim=(0, n), ylim=(np.log10(0.05), np.log10(2.5)),
                                 xticks=list(range(0, n + 1, 5)), yticks=[np.log10(v) for v in [0.1, 0.25, 0.5, 1, 2]],
                                 ytick_labels=["0.1", "0.25", "0.5", "1", "2"], x_label="iteration k", label_font=15, tick_font=12, x_label_buff=0.42)
        out.add(ax)
        pts = []
        for k, h in enumerate(hist[:-1]):
            pts += [c2p(k, np.log10(h["D"])), c2p(k + 1, np.log10(h["D"]))]
        out.add(VMobject(color=TEAL, stroke_width=3).set_points_as_corners(pts))
        for k, h in enumerate(hist[:-1]):
            if not h["ok"]:
                out.add(Cross(scale_factor=0.08, stroke_color=ROSE, stroke_width=3).move_to(c2p(k + 0.5, np.log10(h["D"]))))
        out.add(VGroup(legend_row("Δ", TEAL, font_size=13), VGroup(Cross(scale_factor=0.07, stroke_color=ROSE, stroke_width=3), T("rejected step (ρ < 0.1): shrink Δ", 13)).arrange(RIGHT, buff=0.12)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(c2p(n * 0.55, np.log10(1.9))))
        out.add(T("Last iterations: full Newton steps inside the region, quadratic convergence", 13, MUTED).move_to([3.55, -2.72, 0]))
        self.add(head, out)
