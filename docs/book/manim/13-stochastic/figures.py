"""Static and animated Manim figures for Chapter 26, "Stochastic and Reliability-Based Design"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def trapz_manual(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def matrix_block(center, width, height, cols=5, rows=5, col_fills=None, fill="#EFF6FF", stroke="#93C5FD"):
    g = VGroup()
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=fill,
        fill_opacity=1,
        stroke_color=stroke,
        stroke_width=1.8,
    ).move_to([center[0], center[1], 0])
    g.add(rect)
    if col_fills is not None:
        cw = width / cols
        for c, col in enumerate(col_fills):
            col_rect = Rectangle(
                width=cw,
                height=height,
                fill_color=col,
                fill_opacity=1,
                stroke_width=0,
            ).move_to([center[0] - width / 2 + (c + 0.5) * cw, center[1], 0])
            g.add(col_rect)
    for c in range(1, cols):
        x = center[0] - width / 2 + c * width / cols
        g.add(Line([x, center[1] - height / 2, 0], [x, center[1] + height / 2, 0], color=stroke, stroke_width=1.0))
    for r in range(1, rows):
        y = center[1] - height / 2 + r * height / rows
        g.add(Line([center[0] - width / 2, y, 0], [center[0] + width / 2, y, 0], color=stroke, stroke_width=1.0))
    g.add(rect.copy().set_fill(opacity=0))
    return g


# ---------------------------------------------------------------------------
# 1. Risk measures: mean, VaR, CVaR
# ---------------------------------------------------------------------------


class RiskMeasures(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Mean, VaR, and CVaR are different risk measures",
            "VaR marks a quantile; CVaR averages the tail beyond it",
        )

        # Lognormal compliance/loss distribution.
        mu, sigma = 0.0, 0.45
        x = np.linspace(0.02, 3.5, 1400)
        pdf = (1 / (x * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(x) - mu) ** 2) / (2 * sigma**2))
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(x))])
        cdf /= cdf[-1]
        mean = trapz_manual(x * pdf, x) / trapz_manual(pdf, x)
        var_q = float(np.interp(0.9, cdf, x))
        tail_mask = x >= var_q
        cvar = trapz_manual(x[tail_mask] * pdf[tail_mask], x[tail_mask]) / trapz_manual(pdf[tail_mask], x[tail_mask])
        pdf_scaled = pdf / pdf.max()

        c2p, axes = make_plot_axes(
            origin=(-4.8, -2.35),
            width=9.4,
            height=4.25,
            xlim=(0, 3.5),
            ylim=(0, 1.15),
            xticks=[0, 1, 2, 3],
            yticks=[0],
            xtick_labels=["0", "1", "2", "3"],
            ytick_labels=["0"],
            x_label="compliance / loss  z",
            y_label="scaled density",
            label_font=19,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.88,
        )
        density_curve = plot_curve(c2p, lambda z: np.interp(z, x, pdf_scaled), (0.02, 3.4), INK, stroke_width=4.2)
        tail_x = np.linspace(var_q, 3.4, 140)
        tail_pts = [c2p(var_q, 0)] + [c2p(xx, np.interp(xx, x, pdf_scaled)) for xx in tail_x] + [c2p(3.4, 0)]
        tail_fill = Polygon(*tail_pts, fill_color=ROSE, fill_opacity=0.22, stroke_width=0)
        mean_line = DashedLine(c2p(mean, 0), c2p(mean, 1.02), color=MUTED, stroke_width=2.4, dash_length=0.08, dashed_ratio=0.55)
        var_line = Line(c2p(var_q, 0), c2p(var_q, 1.02), color=BLUE, stroke_width=3.2)
        cvar_line = Line(c2p(cvar, 0), c2p(cvar, 0.96), color=ROSE, stroke_width=3.2)
        dots = VGroup(
            Dot(c2p(mean, 0), radius=0.08, color=MUTED),
            Dot(c2p(var_q, 0), radius=0.08, color=BLUE),
            Dot(c2p(cvar, 0), radius=0.08, color=ROSE),
        )
        legend = legend_block(
            [
                legend_row(M("mean", 16, INK), MUTED, dashed=True, sample_width=0.38),
                legend_row(M("VaR<sub>0.9</sub>", 16, INK), BLUE, sample_width=0.38),
                legend_row(M("CVaR<sub>0.9</sub>", 16, INK), ROSE, sample_width=0.38),
            ],
            center=c2p(2.60, 0.82),
            buff=0.08,
        )
        tail_note = M("worst 10% tail", 16, ROSE, BOLD).move_to(c2p(2.85, 0.21))

        self.add(head, axes, tail_fill, density_curve, mean_line, var_line, cvar_line, dots, legend, tail_note)


# ---------------------------------------------------------------------------
# 2. FORM and PMA geometry in standard normal space
# ---------------------------------------------------------------------------


class FormPmaGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "RIA and PMA in standard normal space",
            "RIA measures distance to failure; PMA tests the worst point on a target sphere",
        )

        # Smooth limit state: failure inside an off-center ellipse in 2-D standard normal space.
        cx, cy, a, b = 1.6, 0.55, 1.05, 0.68

        theta = np.linspace(0, 2 * np.pi, 4000)
        bx = cx + a * np.cos(theta)
        by = cy + b * np.sin(theta)
        radii = np.hypot(bx, by)
        idx = int(np.argmin(radii))
        mpp = np.array([bx[idx], by[idx]])
        grad = np.array([2 * (mpp[0] - cx) / a**2, 2 * (mpp[1] - cy) / b**2])
        grad_unit = grad / np.linalg.norm(grad)
        tangent = np.array([-grad_unit[1], grad_unit[0]])

        beta_target = 1.15
        pma_x = beta_target * np.cos(theta)
        pma_y = beta_target * np.sin(theta)
        pma_g = ((pma_x - cx) / a) ** 2 + ((pma_y - cy) / b) ** 2 - 1.0
        jdx = int(np.argmin(pma_g))
        pma_pt = np.array([pma_x[jdx], pma_y[jdx]])

        panels = VGroup(
            rounded_panel([-3.25, -0.30, 0], 6.05, 4.75),
            rounded_panel([3.25, -0.30, 0], 6.05, 4.75),
        )

        def make_axes(origin):
            return make_plot_axes(
                origin=origin,
                width=4.45,
                height=2.80,
                xlim=(-2.8, 2.8),
                ylim=(-1.7, 1.7),
                xticks=[-2, -1, 0, 1, 2],
                yticks=[-1, 0, 1],
                xtick_labels=["−2", "−1", "0", "1", "2"],
                ytick_labels=["−1", "0", "1"],
                x_label="u₁",
                y_label="u₂",
                label_font=18,
                tick_font=14,
                x_label_buff=0.46,
                y_label_buff=0.70,
            )

        def common_background(c2p):
            g = VGroup()
            ellipse_pts = [c2p(cx + a * np.cos(t), cy + b * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 180)]
            g.add(Polygon(*ellipse_pts, fill_color=ROSE, fill_opacity=0.10, stroke_width=0))
            g.add(
                ParametricFunction(
                    lambda t: c2p(cx + a * np.cos(t), cy + b * np.sin(t)),
                    t_range=[0, 2 * np.pi],
                    color=ROSE,
                    stroke_width=3.4,
                )
            )
            g.add(Dot(c2p(0, 0), radius=0.06, color=INK))
            return g

        # Left: RIA.
        lt = T("RIA: closest point on G = 0", 21, INK, BOLD).move_to([-3.25, 1.72, 0])
        c2pl, axes_l = make_axes((-5.35, -1.80))
        bg_l = common_background(c2pl)
        failure_lab_l = M("failure  G &lt; 0", 14, ROSE, BOLD).move_to(c2pl(1.60, 0.62))
        radial_l = Line(c2pl(0, 0), c2pl(*mpp), color=BLUE, stroke_width=3.8)
        mpp_dot = Dot(c2pl(*mpp), radius=0.085, color=BLUE)
        mpp_lab = M("u<sup>*</sup>", 18, BLUE, BOLD).move_to(c2pl(0.46, -0.02))
        beta_lab = M("β<sub>rel</sub>", 18, BLUE, BOLD).move_to(c2pl(-0.12, 0.58))
        t_max = 1.8
        for cand in np.linspace(0.1, 2.4, 200):
            p1 = mpp + cand * tangent
            p2 = mpp - cand * tangent
            if np.all(np.abs(p1) <= np.array([2.6, 1.55])) and np.all(np.abs(p2) <= np.array([2.6, 1.55])):
                t_max = cand
        tangent_line = DashedLine(
            c2pl(*(mpp - t_max * tangent)),
            c2pl(*(mpp + t_max * tangent)),
            color=BLUE,
            stroke_width=2.8,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        tangent_lab = M("tangent", 16, BLUE, BOLD).move_to(c2pl(1.98, -1.20))

        # Right: PMA.
        rt = M("PMA: worst point on ‖u‖ = β<sub>t</sub>", 21, INK, BOLD).move_to([3.25, 1.72, 0])
        c2pr, axes_r = make_axes((1.15, -1.80))
        bg_r = common_background(c2pr)
        failure_lab_r = M("G &lt; 0", 15, ROSE, BOLD).move_to(c2pr(1.95, 0.90))
        sphere = ParametricFunction(
            lambda t: c2pr(beta_target * np.cos(t), beta_target * np.sin(t)),
            t_range=[0, 2 * np.pi],
            color=BLUE,
            stroke_width=3.4,
        )
        sphere_lab = M("‖u‖ = β<sub>t</sub>", 17, BLUE, BOLD).move_to(c2pr(-1.55, 1.40))
        pma_radial = DashedLine(
            c2pr(0, 0),
            c2pr(*pma_pt),
            color=ORANGE,
            stroke_width=2.6,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        pma_dot = Dot(c2pr(*pma_pt), radius=0.09, color=ORANGE)
        pma_group = VGroup(
            M("worst point", 16, ORANGE, BOLD),
            M("G<sub>p</sub> &lt; 0", 15, ROSE, BOLD),
        ).arrange(DOWN, buff=0.08)
        pma_group.move_to(c2pr(2.02, -0.62))
        pma_leader = arrow(c2pr(1.40, -0.27), c2pr(1.12, 0.31), color=ORANGE, stroke_width=2.6, tip_length=0.12)

        self.add(
            head,
            panels,
            lt,
            axes_l,
            bg_l,
            failure_lab_l,
            radial_l,
            mpp_dot,
            mpp_lab,
            beta_lab,
            tangent_line,
            tangent_lab,
            rt,
            axes_r,
            bg_r,
            failure_lab_r,
            sphere,
            sphere_lab,
            pma_radial,
            pma_dot,
            pma_group,
            pma_leader,
        )


# ---------------------------------------------------------------------------
# 3. Exact SVD-based scenario compliance (animation)
# ---------------------------------------------------------------------------


class ExactSvdCompliance(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Exact SVD reduces scenario solves to load rank",
            "Factor the load matrix, solve r reduced systems, and recover every scenario response",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: the load matrix.
        act1 = VGroup()
        act1.add(T("1 · Load scenarios", 26, BLUE, BOLD).move_to([3.15, 1.35, 0]))
        F_block = matrix_block(
            [-2.0, -0.20],
            2.75,
            2.45,
            cols=5,
            rows=6,
            col_fills=["#DBEAFE", "#BFDBFE", "#DBEAFE", "#BFDBFE", "#DBEAFE"],
        )
        act1.add(F_block)
        act1.add(M("F = [f<sub>1</sub>, …, f<sub>L</sub>]", 26, INK, BOLD).move_to([-2.0, 1.55, 0]))
        act1.add(M("n<sub>dof</sub> × L", 18, MUTED).move_to([-2.0, -1.70, 0]))
        act1.add(M("One column per load case f<sub>i</sub>", 21, INK).move_to([3.15, 0.55, 0]))
        act1.add(T("Direct solves need L systems", 21, INK).move_to([3.15, -0.15, 0]))
        act1.add(M("K u<sub>i</sub> = f<sub>i</sub>", 23, MUTED).move_to([3.15, -0.80, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: truncated SVD.
        act2 = VGroup()
        act2.add(T("2 · Truncate the SVD of F", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act2.add(M("F = U S V<sup>T</sup>", 30, INK, BOLD).move_to([0, 1.35, 0]))
        U_block = matrix_block([-3.0, -0.20], 1.25, 2.25, cols=2, rows=6, fill="#DBEAFE", stroke=BLUE)
        S_block = matrix_block([-1.25, -0.20], 0.72, 1.05, cols=2, rows=2, fill="#BFDBFE", stroke=BLUE)
        Vt_block = matrix_block([1.05, -0.20], 2.55, 1.05, cols=5, rows=2, fill="#DBEAFE", stroke=BLUE)
        act2.add(U_block, S_block, Vt_block)
        act2.add(T("×", 24, MUTED, BOLD).move_to([-2.12, -0.20, 0]))
        act2.add(T("×", 24, MUTED, BOLD).move_to([-0.62, -0.20, 0]))
        act2.add(M("U", 23, BLUE, BOLD).move_to([-3.0, -1.72, 0]))
        act2.add(M("S", 23, BLUE, BOLD).move_to([-1.25, -1.72, 0]))
        act2.add(M("V<sup>T</sup>", 23, BLUE, BOLD).move_to([1.05, -1.72, 0]))
        act2.add(M("n<sub>dof</sub> × r", 17, MUTED).move_to([-3.0, -2.08, 0]))
        act2.add(T("r × r", 17, MUTED).move_to([-1.25, -2.08, 0]))
        act2.add(T("r × L", 17, MUTED).move_to([1.05, -2.08, 0]))
        act2.add(T("Keep the r singular values above rtol", 20, BLUE, BOLD).move_to([0, -2.58, 0]))
        self.play(FadeOut(act1), run_time=0.4)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.6)
        self.wait(2.4)

        # Act 3: reduced solves.
        act3 = VGroup()
        act3.add(T("3 · Solve only r reduced systems", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act3.add(M("K Q = U S", 28, INK, BOLD).move_to([0, 1.38, 0]))
        US_block = matrix_block([-2.55, -0.15], 1.25, 2.20, cols=2, rows=6, fill="#DBEAFE", stroke=BLUE)
        Q_block = matrix_block([2.55, -0.15], 1.25, 2.20, cols=2, rows=6, fill="#BFDBFE", stroke=BLUE)
        solve_arrow = arrow([-1.55, -0.15, 0], [1.55, -0.15, 0], color=BLUE, stroke_width=4.5, tip_length=0.20)
        act3.add(US_block, Q_block, solve_arrow)
        act3.add(M("K<sup>−1</sup>", 30, BLUE, BOLD).move_to([0, 0.25, 0]))
        act3.add(M("U S", 24, BLUE, BOLD).move_to([-2.55, -1.75, 0]))
        act3.add(M("Q", 24, BLUE, BOLD).move_to([2.55, -1.75, 0]))
        act3.add(T("r linear solves instead of L", 23, BLUE, BOLD).move_to([0, -2.35, 0]))
        self.play(FadeOut(act2), run_time=0.4)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.6)
        self.wait(2.4)

        # Act 4: recover every scenario compliance.
        act4 = VGroup()
        act4.add(T("4 · Recover every scenario compliance", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act4.add(M("c<sub>i</sub> = (V S U<sup>T</sup> Q V<sup>T</sup>)<sub>ii</sub>", 38, BLUE, BOLD).move_to([0, 0.80, 0]))
        act4.add(M("mean c = (1/L) tr(V<sup>T</sup> F<sup>T</sup> Q)", 28, INK).move_to([0, -0.35, 0]))
        act4.add(T("All L scenario values come from the same r reduced solutions.", 20, MUTED).move_to([0, -1.35, 0]))
        self.play(FadeOut(act3), run_time=0.4)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.6)
        self.wait(2.4)

        # Act 5: weighted gradient reuse.
        act5 = VGroup()
        act5.add(T("5 · Reuse Q for the weighted gradient", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act5.add(M("X = V<sup>T</sup> diag(w) V", 28, INK, BOLD).move_to([-2.6, 0.85, 0]))
        act5.add(M("Y<sub>e</sub> = Q<sup>T</sup> K<sub>e</sub><sup>0</sup> Q", 28, INK, BOLD).move_to([2.6, 0.85, 0]))
        act5.add(M("d(c<sup>T</sup> w) / dρ<sub>e</sub> = −g′(ρ<sub>e</sub>) tr(X Y<sub>e</sub>)", 36, ORANGE, BOLD).move_to([0, -0.25, 0]))
        act5.add(M("r solves + O(L r²) recovery; Q, X, and Y<sub>e</sub> are reused.", 20, MUTED).move_to([0, -1.30, 0]))
        self.play(FadeOut(act4), run_time=0.4)
        self.play(FadeIn(act5, shift=UP * 0.05), run_time=0.6)
        # Hold the final frame before the looping video restarts.
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 4. Choosing a compliance estimator
# ---------------------------------------------------------------------------


class EstimatorChoice(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Choosing a compliance estimator for many scenarios",
            "Exact values or probe estimates, depending on what you need",
        )

        centers = [-4.40, 0.0, 4.40]
        panels = VGroup(*[rounded_panel([x, -0.28, 0], 3.85, 3.55) for x in centers])

        def estimator_panel(xc, title, color, lines):
            g = VGroup()
            g.add(T(title, 23, color, BOLD).move_to([xc, 0.98, 0]))
            content = VGroup()
            for i, (txt, size, col, bold) in enumerate(lines):
                content.add(M(txt, size, col, BOLD if bold else NORMAL))
            content.arrange(DOWN, buff=0.42).move_to([xc, -0.42, 0])
            g.add(content)
            return g

        exact = estimator_panel(
            centers[0],
            "Exact",
            BLUE,
            [
                ("L linear solves", 21, INK, True),
                ("all scenario values exact", 19, INK, False),
                ("exact SVD uses rank r", 19, MUTED, False),
            ],
        )
        trace = estimator_panel(
            centers[1],
            "Trace probes",
            AMBER,
            [
                ("n<sub>v</sub> probes", 21, INK, True),
                ("mean compliance only", 19, INK, False),
                ("fix probes during optimization", 18, MUTED, False),
            ],
        )
        diagonal = estimator_panel(
            centers[2],
            "Diagonal probes",
            GREEN,
            [
                ("n<sub>v</sub> solves give each c<sub>i</sub>", 19, INK, True),
                ("2n<sub>v</sub> solves (value + gradient)", 18, INK, False),
                ("watch variance / std bias", 19, MUTED, False),
            ],
        )

        self.add(head, panels, exact, trace, diagonal)
