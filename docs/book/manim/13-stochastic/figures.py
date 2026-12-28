"""Static and animated Manim figures for Chapter 28, "Stochastic and Reliability-Based Design"."""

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
                legend_row(M(r"$\mathrm{VaR}_{0.9}$", 16, INK), BLUE, sample_width=0.38),
                legend_row(M(r"$\mathrm{CVaR}_{0.9}$", 16, INK), ROSE, sample_width=0.38),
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
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.5)

        # Widths are to scale for the rank-3 example of the load-rank figure:
        # n = 1680 free DOFs, L = 100 scenarios, r = 3 (heights are not to scale).
        nL, nr, W = 100, 3, 0.04          # W: scene units per column
        Hn = 2.4

        def blk(cx, cy, w, h, fill, stroke=BLUE):
            return Rectangle(width=w, height=h, fill_color=fill, fill_opacity=1, stroke_color=stroke,
                             stroke_width=2).move_to([cx, cy, 0])

        # Act 1: the load matrix.
        act1 = VGroup()
        act1.add(T("1 · Load scenarios", 26, BLUE, BOLD).move_to([3.4, 1.35, 0]))
        act1.add(blk(-2.4, -0.2, nL * W, Hn, "#DBEAFE"))
        for k in range(1, 10):
            x = -2.4 - nL * W / 2 + k * nL * W / 10
            act1.add(Line([x, -0.2 - Hn / 2, 0], [x, -0.2 + Hn / 2, 0], color="#93C5FD", stroke_width=1))
        act1.add(M("F = [f<sub>1</sub>, …, f<sub>L</sub>]", 26, INK, BOLD).move_to([-2.4, 1.45, 0]))
        act1.add(M("n × L = 1680 × 100", 18, MUTED).move_to([-2.4, -1.75, 0]))
        act1.add(M("One column per load case f<sub>i</sub>", 21, INK).move_to([3.4, 0.55, 0]))
        act1.add(T("Direct solves: 100 systems", 21, INK).move_to([3.4, -0.15, 0]))
        act1.add(M("K u<sub>i</sub> = f<sub>i</sub>", 23, MUTED).move_to([3.4, -0.80, 0]))
        act1.add(M("widths to scale (L = 100, r = 3); heights are not", 15, MUTED).move_to([0, -2.6, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(5.0)

        # Act 2: truncated SVD.
        act2 = VGroup()
        act2.add(T("2 · Truncate the SVD of F", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act2.add(M("F = U S V<sup>T</sup>", 30, INK, BOLD).move_to([0, 1.35, 0]))
        act2.add(blk(-3.6, -0.2, nr * W, Hn, "#DBEAFE"),
                 blk(-2.6, -0.2, nr * W, nr * W, "#BFDBFE"),
                 blk(0.4, -0.2, nL * W, nr * W, "#DBEAFE"))
        act2.add(T("×", 24, MUTED, BOLD).move_to([-3.1, -0.20, 0]))
        act2.add(T("×", 24, MUTED, BOLD).move_to([-2.1, -0.20, 0]))
        act2.add(M("U", 23, BLUE, BOLD).move_to([-3.6, -1.72, 0]))
        act2.add(M("S", 23, BLUE, BOLD).move_to([-2.6, 0.25, 0]))
        act2.add(M("V<sup>T</sup>", 23, BLUE, BOLD).move_to([0.4, 0.25, 0]))
        act2.add(M("1680 × 3", 17, MUTED).move_to([-3.6, -2.08, 0]))
        act2.add(T("3 × 3", 17, MUTED).move_to([-2.6, -0.65, 0]))
        act2.add(T("3 × 100", 17, MUTED).move_to([0.4, -0.65, 0]))
        act2.add(T("Keep the r singular values above rtol (here r = 3)", 20, BLUE, BOLD).move_to([0, -2.58, 0]))
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(5.5)

        # Act 3: reduced solves.
        act3 = VGroup()
        act3.add(T("3 · Solve only r reduced systems", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act3.add(M("K Q = U S", 28, INK, BOLD).move_to([0, 1.38, 0]))
        act3.add(blk(-2.55, -0.15, nr * W, Hn, "#DBEAFE"), blk(2.55, -0.15, nr * W, Hn, "#BFDBFE"))
        act3.add(arrow([-1.55, -0.15, 0], [1.55, -0.15, 0], color=BLUE, stroke_width=4.5, tip_length=0.20))
        act3.add(M("K<sup>−1</sup>", 30, BLUE, BOLD).move_to([0, 0.25, 0]))
        act3.add(M("U S  (1680 × 3)", 20, BLUE, BOLD).move_to([-2.55, -1.75, 0]))
        act3.add(M("Q  (1680 × 3)", 20, BLUE, BOLD).move_to([2.55, -1.75, 0]))
        act3.add(T("3 linear solves instead of 100", 23, BLUE, BOLD).move_to([0, -2.35, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(5.5)

        # Act 4: recover every scenario compliance.
        act4 = VGroup()
        act4.add(T("4 · Recover every scenario compliance", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act4.add(M("c<sub>i</sub> = (V S U<sup>T</sup> Q V<sup>T</sup>)<sub>ii</sub>", 38, BLUE, BOLD).move_to([0, 0.80, 0]))
        act4.add(M("mean c = (1/L) tr(V<sup>T</sup> F<sup>T</sup> Q)", 28, INK).move_to([0, -0.35, 0]))
        act4.add(T("All L scenario values come from the same r reduced solutions.", 20, MUTED).move_to([0, -1.35, 0]))
        self.play(FadeOut(act3), run_time=0.5)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.8)
        self.wait(6.0)

        # Act 5: weighted gradient reuse.
        act5 = VGroup()
        act5.add(T("5 · Reuse Q for the weighted gradient", 26, BLUE, BOLD).move_to([0, 2.05, 0]))
        act5.add(M("X = V<sup>T</sup> diag(w) V", 28, INK, BOLD).move_to([-2.6, 0.85, 0]))
        act5.add(M("Y<sub>e</sub> = Q<sup>T</sup> K<sub>e</sub><sup>0</sup> Q", 28, INK, BOLD).move_to([2.6, 0.85, 0]))
        act5.add(M("d(c<sup>T</sup> w) / dρ<sub>e</sub> = −g′(ρ<sub>e</sub>) tr(X Y<sub>e</sub>)", 36, ORANGE, BOLD).move_to([0, -0.25, 0]))
        act5.add(M("w: scenario weights. r solves + O(L r²) recovery; Q, X, Y<sub>e</sub> reused.", 20, MUTED).move_to([0, -1.30, 0]))
        self.play(FadeOut(act4), run_time=0.5)
        self.play(FadeIn(act5, shift=UP * 0.05), run_time=0.8)
        # Hold the final frame before the looping video restarts.
        self.wait(8.0)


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


# ---------------------------------------------------------------------------
# Computed additions (manim/13-stochastic/stoch_data.py)
# ---------------------------------------------------------------------------


def _scache(name, fn):
    import os
    import tempfile
    path = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / f"topopt-book-13-{name}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    d = fn()
    np.savez(path, **d)
    return d


class LoadRankSpectrum(Scene):
    def construct(self):
        from stoch_data import load_rank
        self.camera.background_color = BG
        d = load_rank()
        self.add(header("When does the SVD save solves?",
                        "singular values of two 100-scenario load matrices on a 40 × 20 cantilever (computed)"))
        self.add(rounded_panel([-2.3, -0.45, 0], 8.6, 5.7), rounded_panel([4.4, -0.45, 0], 3.9, 5.7))
        c2p, ax = make_plot_axes(origin=(-5.5, -2.5), width=6.95, height=4.0, xlim=(0, 101), ylim=(-17, 2),
                                 xticks=[1, 25, 50, 75, 100], yticks=[-16, -12, -8, -4, 0],
                                 ytick_labels=["1e-16", "1e-12", "1e-8", "1e-4", "1"],
                                 x_label="index i", y_label="σ<sub>i</sub> / σ<sub>1</sub>", tick_font=12, label_font=15,
                                 x_label_buff=0.42, y_label_buff=0.7)
        self.add(ax)
        for key, col in [("s_full", BLUE), ("s_low", ROSE)]:   # red on top: its first 3 values sit on the blue row
            s = d[key] / d[key][0]
            for i, v in enumerate(s):
                self.add(Dot(c2p(i + 1, np.log10(max(v, 1e-17))), radius=0.045 if key == "s_low" else 0.035, color=col))
        self.add(M("red: 3 values near 1, then a drop to round-off", 13, ROSE).next_to(c2p(4, 0), DOWN, buff=0.2, aligned_edge=LEFT))
        rt = float(d["rtol"])
        self.add(DashedLine(c2p(0, np.log10(rt)), c2p(101, np.log10(rt)), color=MUTED))
        self.add(VGroup(M("cut-off: TopOpt.jl default rtol", 13, MUTED), M(f"= max(L, loaded DOFs) × eps ≈ {rt:.1e}", 13, MUTED))
                 .arrange(DOWN, buff=0.06).move_to(c2p(62, np.log10(rt) + 1.25)))
        self.add(legend_block([legend_row(M("3 base loads, 100 random combinations", 14, INK), ROSE),
                               legend_row(M("100 independent point loads", 14, INK), BLUE)], c2p(55, -6.5)))
        # bars: solves needed
        r_low, r_full = int(d["r_low"]), int(d["r_full"])
        self.add(T("linear solves needed", 16, INK, BOLD).move_to([4.4, 1.95, 0]))
        base = -2.4
        for k, (lab, n, col) in enumerate([("naive, low rank", 100, MUTED), ("SVD, low rank", r_low, ROSE),
                                           ("naive, full rank", 100, MUTED), ("SVD, full rank", r_full, BLUE)]):
            x = 3.0 + 0.95 * k
            h = 3.6 * n / 100
            self.add(Rectangle(width=0.6, height=max(h, 0.03), fill_color=col, fill_opacity=0.85, stroke_width=0)
                     .move_to([x, base + max(h, 0.03) / 2, 0]))
            self.add(M(str(n), 13, INK, BOLD).move_to([x, base + h + 0.18, 0]))
            self.add(M(lab.replace(", ", "\n"), 11, INK).move_to([x, base - 0.35, 0]))
        self.add(M("The SVD pays off only when the scenarios share a few load patterns.", 14, MUTED).move_to([0, -3.65, 0]))


class HutchinsonError(Scene):
    def construct(self):
        from stoch_data import estimator_errors
        self.camera.background_color = BG
        d = estimator_errors()
        self.add(header("Trace estimators: error versus linear solves",
                        "mean compliance of 100 independent load scenarios on a 40 × 20 cantilever (computed, 200 trials per point)"))
        self.add(rounded_panel([-3.3, -0.45, 0], 6.4, 5.7), rounded_panel([3.3, -0.45, 0], 6.4, 5.7))
        # left: Hutchinson in one picture with a 3x3 matrix
        A = np.array([[4.0, 1.0, -2.0], [1.0, 3.0, 0.5], [-2.0, 0.5, 2.0]])
        rng = np.random.default_rng(5)
        NP = 400
        V = rng.choice([-1.0, 1.0], size=(3, NP))
        q = np.einsum("ik,ij,jk->k", V, A, V)
        run = np.cumsum(q) / np.arange(1, NP + 1)
        self.add(T("Hutchinson with a 3 × 3 matrix, tr A = 9", 16, INK, BOLD).move_to([-3.3, 1.95, 0]))
        self.add(M("A = [[4, 1, −2], [1, 3, 0.5], [−2, 0.5, 2]],  v<sub>k</sub> ∈ {±1}³", 13, INK).move_to([-3.3, 1.55, 0]))
        c2p, ax = make_plot_axes(origin=(-6.0, -1.7), width=5.3, height=2.85, xlim=(0, NP), ylim=(0, 18),
                                 xticks=[0, 100, 200, 300, 400], yticks=[0, 9, 18], x_label="number of probes k",
                                 tick_font=12, label_font=14, x_label_buff=0.47)
        self.add(ax)
        for k in range(NP):
            self.add(Dot(c2p(k + 1, q[k]), radius=0.02, color="#94A3B8"))
        self.add(VMobject(color=ORANGE, stroke_width=3.5).set_points_as_corners([c2p(k + 1, run[k]) for k in range(NP)]))
        self.add(DashedLine(c2p(0, 9), c2p(NP, 9), color=INK))
        self.add(VGroup(M("grey: v<sup>T</sup>Av, one per probe;  orange: running mean → tr A", 12, MUTED),
                        M("v<sup>T</sup>Av = Σ<sub>i</sub>A<sub>ii</sub> + Σ<sub>i≠j</sub>v<sub>i</sub>v<sub>j</sub>A<sub>ij</sub>;", 12, MUTED),
                        M("the second sum has mean zero", 12, MUTED)).arrange(DOWN, buff=0.05).move_to([-3.3, -2.82, 0]))
        # right: relative error vs probes
        nv, hut, had = d["nv"], d["hut"], d["had"]
        q2p, ax2 = make_plot_axes(origin=(1.15, -2.3), width=4.7, height=3.6, xlim=(0, np.log10(128)), ylim=(-3, 0.5),
                                  xticks=[0, 1, 2], xtick_labels=["1", "10", "100"], yticks=[-3, -2, -1, 0],
                                  ytick_labels=["0.1%", "1%", "10%", "100%"], x_label="linear solves n<sub>v</sub>",
                                  y_label="relative error", tick_font=12, label_font=14, x_label_buff=0.45, y_label_buff=0.82)
        self.add(ax2)
        self.add(VMobject(color=ORANGE, stroke_width=3.5).set_points_as_corners([q2p(np.log10(a), np.log10(b)) for a, b in zip(nv, hut)]))
        self.add(VMobject(color=PURPLE, stroke_width=3.5).set_points_as_corners([q2p(np.log10(a), np.log10(max(b, 1e-3))) for a, b in zip(nv, had)]))
        self.add(DashedLine(q2p(0, np.log10(hut[0])), q2p(np.log10(64), np.log10(hut[0]) - 0.5 * np.log10(64)), color=MUTED))
        self.add(Dot(q2p(2, -3), radius=0.08, color=GREEN))
        self.add(legend_block([legend_row(M("Hutchinson (Rademacher), RMS error", 13, INK), ORANGE),
                               legend_row(M("Hadamard probes, one run", 13, INK), PURPLE),
                               legend_row(TL(r"slope $-\tfrac12$: error $\propto 1/\sqrt{n_v}$", 13, INK), MUTED, dashed=True),
                               ], [3.85, 1.45, 0]))
        self.add(M("exact (100 solves):\nerror 0, drawn on the axis", 12, GREEN).next_to(q2p(2, -3), UP, buff=0.15).shift(LEFT * 0.75))


class FormMonteCarlo(Scene):
    def construct(self):
        from scipy.stats import norm
        from stoch_data import G_u, M_R, MU_P, S_P, S_R, form_example
        self.camera.background_color = BG
        d = _scache("form", form_example)
        beta, pf_form, pf_ex = float(d["beta"]), float(d["pf_form"]), float(d["pf_exact"])
        self.add(header("From physical variables to FORM and Monte Carlo",
                        "lognormal load P against a normal resistance R; failure when R &lt; P (computed)"))
        for cx in (-4.45, 0, 4.45):
            self.add(rounded_panel([cx, -0.45, 0], 4.25, 5.7))
        # panel 1: physical space
        self.add(T("physical space (P, R)", 16, INK, BOLD).move_to([-4.45, 1.95, 0]))
        c1, a1 = make_plot_axes(origin=(-5.85, -2.15), width=3.3, height=3.3, xlim=(0.4, 2.6), ylim=(1.2, 2.8),
                                xticks=[0.5, 1.5, 2.5], yticks=[1.5, 2, 2.5], x_label="load P", y_label="resistance R",
                                tick_font=11, label_font=13, x_label_buff=0.46, y_label_buff=0.45)
        self.add(a1)
        rng = np.random.default_rng(7)
        u = rng.normal(size=(400, 2))
        P, R = np.exp(MU_P + S_P * u[:, 0]), M_R + S_R * u[:, 1]
        for p_, r_ in zip(P, R):
            if 0.4 < p_ < 2.6 and 1.2 < r_ < 2.8:
                self.add(Dot(c1(p_, r_), radius=0.022, color=ROSE if r_ < p_ else "#94A3B8"))
        self.add(Line(c1(1.2, 1.2), c1(2.6, 2.6), color=INK, stroke_width=3))
        self.add(M("G = R − P = 0", 12, INK).move_to(c1(1.75, 2.62)))
        self.add(M("failure", 12, ROSE).move_to(c1(2.2, 1.5)))
        # panel 2: u-space
        self.add(T("standard normal space u", 16, INK, BOLD).move_to([0, 1.95, 0]))
        c2, a2 = make_plot_axes(origin=(-1.22, -1.98), width=3.15, height=3.15, xlim=(-1, 4), ylim=(-3, 2),
                                xticks=[0, 2, 4], yticks=[-2, 0, 2], x_label="u<sub>1</sub> (load)", y_label="u<sub>2</sub> (resistance)",
                                tick_font=11, label_font=13, x_label_buff=0.46, y_label_buff=0.45)
        self.add(a2)
        for r in (1, 2):
            # only the part of each circle inside the axes (the full r = 2 circle crossed the axis label and card edge)
            th = np.linspace(0, 2 * np.pi, 400)
            pts = [(r * np.cos(a), r * np.sin(a)) for a in th]
            run = []
            for x_, y_ in pts + [(None, None)]:
                if x_ is not None and x_ >= -1 and -3 <= y_ <= 2:
                    run.append(c2(x_, y_))
                elif len(run) > 1:
                    self.add(VMobject(color=GRID, stroke_width=1.5).set_points_smoothly(run))
                    run = []
                else:
                    run = []
        u1 = np.linspace(-1, 4, 200)
        u2 = (np.exp(MU_P + S_P * u1) - M_R) / S_R
        ok = (u2 > -3) & (u2 < 2)
        self.add(VMobject(color=INK, stroke_width=3).set_points_smoothly([c2(a, b) for a, b in zip(u1[ok], u2[ok])]))
        path = d["path"]
        self.add(VMobject(color=ORANGE, stroke_width=2.5).set_points_as_corners([c2(*p) for p in path[:5]]))
        for p in path[:5]:
            self.add(Dot(c2(*p), radius=0.04, color=ORANGE))
        us = path[-1]
        g = np.array([-S_P * np.exp(MU_P + S_P * us[0]), S_R])
        t = np.array([g[1], -g[0]]) / np.linalg.norm(g)
        self.add(DashedLine(c2(*(us - 2.2 * t)), c2(*(us + 1.6 * t)), color=TEAL))
        self.add(Line(c2(0, 0), c2(*us), color=ROSE, stroke_width=3), Dot(c2(*us), radius=0.06, color=ROSE))
        self.add(M(rf"$\beta = \|u^*\| = {beta:.3f}$", 13, ROSE, BOLD).move_to(c2(1.85, 1.65))
                 .add_background_rectangle(color=PANEL, opacity=1, buff=0.04))  # left of the limit-state curve
        self.add(M("orange: HL-RF iterates from u = 0\ndashed teal: tangent plane at u*", 11, MUTED).move_to([0, -2.95, 0]))
        # panel 3: Monte Carlo convergence
        self.add(T("Monte Carlo versus FORM", 16, INK, BOLD).move_to([4.45, 1.95, 0]))
        n, pm = d["mc_n"], d["mc_p"]
        c3, a3 = make_plot_axes(origin=(3.25, -1.6), width=3.1, height=2.8, xlim=(1, 6), ylim=(0, 0.012),
                                xticks=[2, 4, 6], xtick_labels=["10²", "10⁴", "10⁶"], yticks=[0, 0.005, 0.01],
                                ytick_labels=["0", "0.005", "0.010"], x_label="samples N", tick_font=11, label_font=13,
                                x_label_buff=0.5)
        self.add(a3)
        band = 1.96 * np.sqrt(pf_ex * (1 - pf_ex) / n)
        lx = np.log10(n)
        up = [c3(a, min(pf_ex + b, 0.012)) for a, b in zip(lx, band)]
        lo = [c3(a, max(pf_ex - b, 0)) for a, b in zip(lx, band)][::-1]
        self.add(Polygon(*up, *lo, fill_color=BLUE, fill_opacity=0.15, stroke_width=0))
        self.add(VMobject(color=BLUE, stroke_width=2.5).set_points_as_corners([c3(a, min(b, 0.012)) for a, b in zip(lx, pm)]))
        self.add(DashedLine(c3(1, pf_ex), c3(6, pf_ex), color=INK), DashedLine(c3(1, pf_form), c3(6, pf_form), color=ROSE))
        self.add(VGroup(M(f"exact P<sub>f</sub> = {pf_ex:.5f}", 12, INK),
                        M(f"FORM Φ(−β) = {pf_form:.5f} ({100 * (pf_form / pf_ex - 1):+.1f}%)", 12, ROSE),
                        M("blue band: 95% Monte Carlo interval", 12, BLUE))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([4.45, -2.78, 0]))
        hw = lambda N: 100 * 1.96 * np.sqrt((1 - pf_ex) / (pf_ex * N))
        self.add(M(f"95% half-width of MC: ±{hw(1e4):.0f}% at 10<sup>4</sup> samples, ±{hw(1e6):.1f}% at 10<sup>6</sup>;  HL-RF used {len(path) - 1} gradient evaluations (converged after about 4)",
                   13, MUTED).move_to([0, -3.75, 0]))


class MeanVsCVaR(Scene):
    def construct(self):
        from stoch_data import cvar, two_bar_risk
        self.camera.background_color = BG
        d = _scache("two-bar-risk", two_bar_risk)
        self.add(header("Optimizing the mean versus optimizing the tail",
                        "two bars at ±45° share a fixed volume, areas (a, 1 − a); unit load with a random direction (computed)"))
        self.add(rounded_panel([-3.3, -0.45, 0], 6.4, 5.7), rounded_panel([3.3, -0.45, 0], 6.4, 5.7))
        cm, cc = d["c_mean"], d["c_cvar"]
        eta = float(d["eta"])
        self.add(T("compliance distributions", 16, INK, BOLD).move_to([-3.3, 1.95, 0]))
        bins = np.linspace(2.0, 4.0, 41)
        hm, _ = np.histogram(cm, bins)
        hc, _ = np.histogram(cc, bins)
        hmax = max(hm.max(), hc.max())
        c2p, ax = make_plot_axes(origin=(-6.0, -2.3), width=5.3, height=3.5, xlim=(2, 4), ylim=(0, 1.25),
                                 xticks=[2, 2.5, 3, 3.5, 4], yticks=[], x_label="compliance c", tick_font=12, label_font=14, x_label_buff=0.4)
        self.add(ax)
        for i in range(40):
            if hm[i]:
                self.add(Rectangle(width=5.3 / 40 * 0.9, height=3.5 / 1.25 * hm[i] / hmax, fill_color=ORANGE, fill_opacity=0.7, stroke_width=0)
                         .move_to(c2p((bins[i] + bins[i + 1]) / 2, hm[i] / hmax / 2)))
        self.add(Line(c2p(float(cc[0]), 0), c2p(float(cc[0]), 1.0), color=TEAL, stroke_width=6))
        self.add(legend_block([legend_row(M(f"mean-optimal $a = {float(d['a_mean']):.3f}$: mean {cm.mean():.2f}, $\\mathrm{{CVaR}}_{{{eta:g}}}$ {cvar(cm, eta):.2f}", 12, INK), ORANGE),
                               legend_row(M(f"CVaR-optimal $a = {float(d['a_cvar']):.2f}$: mean {cc.mean():.2f}, $\\mathrm{{CVaR}}_{{{eta:g}}}$ {cvar(cc, eta):.2f}", 12, INK), TEAL)],
                              [-3.3, 1.35, 0]))
        self.add(M("CVaR design: the same compliance in every direction", 12, MUTED).move_to([-3.3, -3.05, 0]))
        # right: trade-off over a
        self.add(T("mean and CVaR over the area split", 16, INK, BOLD).move_to([3.3, 1.95, 0]))
        A, mu, cv = d["A"], d["means"], d["cvars"]
        q2p, ax2 = make_plot_axes(origin=(0.9, -2.3), width=4.9, height=3.3, xlim=(0.05, 0.95), ylim=(2.5, 6),
                                  xticks=[0.25, 0.5, 0.75], yticks=[3, 4, 5, 6], x_label="area share a of bar 1",
                                  tick_font=12, label_font=14, x_label_buff=0.4)
        self.add(ax2)
        for y, col in [(mu, ORANGE), (cv, TEAL)]:
            ok = y < 6
            self.add(VMobject(color=col, stroke_width=3.5).set_points_as_corners([q2p(a, b) for a, b in zip(A[ok], y[ok])]))
        self.add(Dot(q2p(float(d["a_mean"]), mu.min()), radius=0.07, color=ORANGE), Dot(q2p(float(d["a_cvar"]), cv.min()), radius=0.07, color=TEAL))
        self.add(legend_block([legend_row(M("mean", 13, INK), ORANGE), legend_row(M(f"$\\mathrm{{CVaR}}_{{{eta:g}}}$", 13, INK), TEAL)], [3.3, 1.5, 0]))
        self.add(M("Buying a lighter tail costs a little mean performance.", 12, MUTED).move_to([3.3, -3.05, 0]))


class SVDRotateStretch(Scene):
    """Animation: the SVD as rotate, stretch, rotate; then rank truncation."""

    def construct(self):
        self.camera.background_color = BG
        A = np.array([[1.6, 0.9], [0.4, 1.1]])
        U, s, Vt = np.linalg.svd(A)
        if np.linalg.det(U) < 0:
            U[:, 1] *= -1
            Vt[1] *= -1
        self.add(header("The SVD: rotate, stretch, rotate",
                        f"A = [[1.6, 0.9], [0.4, 1.1]] = U S V<sup>T</sup>,  singular values {s[0]:.2f} and {s[1]:.2f} (computed)"))
        plane = NumberPlane(x_range=[-4, 4], y_range=[-3, 3], background_line_style={"stroke_color": GRID, "stroke_width": 1},
                            axis_config={"stroke_color": AXIS}).shift(DOWN * 0.5)
        self.add(plane)
        o = plane.c2p(0, 0)

        def capt(txt):
            # caption on an opaque backing so the grid and y-axis do not run through the text
            c = M(txt, 18, INK).move_to([0, 2.2, 0])
            c.add_background_rectangle(color=BG, opacity=1, buff=0.08)
            return c

        circle = Circle(radius=1.0, color=BLUE, stroke_width=4).move_to(o)
        v1 = Arrow(o, o + np.array([*Vt[0], 0]), buff=0, color=ROSE, stroke_width=5)
        v2 = Arrow(o, o + np.array([*Vt[1], 0]), buff=0, color=TEAL, stroke_width=5)
        shape = VGroup(circle, v1, v2)
        self.add(shape)
        cap = capt("unit circle; arrows are the right singular vectors v<sub>1</sub>, v<sub>2</sub>")
        self.add(cap)
        self.wait(3.5)

        def lin(Mx):
            M3 = np.eye(3)
            M3[:2, :2] = Mx
            return M3

        for mat, txt in [(Vt, "V<sup>T</sup>: rotate v<sub>1</sub>, v<sub>2</sub> onto the axes"),
                         (np.diag(s), f"S: stretch by {s[0]:.2f} and {s[1]:.2f}"),
                         (U, "U: rotate onto the left singular vectors u<sub>1</sub>, u<sub>2</sub>")]:
            new_cap = capt(txt)
            self.play(ApplyMatrix(lin(mat), shape, about_point=o), Transform(cap, new_cap), run_time=2)
            self.wait(3.0)
        self.play(Transform(cap, capt("the image of the circle is the ellipse A·circle")), run_time=0.8)
        self.wait(3.5)
        # rank-1 truncation
        A1 = s[0] * np.outer(U[:, 0], Vt[0])
        target = VGroup(Circle(radius=1.0).move_to(o), Arrow(o, o + RIGHT, buff=0), Arrow(o, o + UP, buff=0))
        ghost = VGroup(circle.copy(), v1.copy(), v2.copy()).set_stroke(opacity=0.3)
        ghost[0].set_fill(opacity=0)
        self.add(ghost)
        trunc = VGroup(Circle(radius=1.0, color=BLUE, stroke_width=4).move_to(o),
                       Arrow(o, o + np.array([*Vt[0], 0]), buff=0, color=ROSE, stroke_width=5),
                       Arrow(o, o + np.array([*Vt[1], 0]), buff=0, color=TEAL, stroke_width=5))
        trunc.apply_matrix(lin(A1), about_point=o)
        self.play(Transform(shape, trunc), Transform(cap, capt(f"rank-1 truncation: drop σ<sub>2</sub> = {s[1]:.2f}; the ellipse collapses to a segment")), run_time=2)
        self.add(M(f"relative error ‖A − A<sub>1</sub>‖<sub>2</sub> / ‖A‖<sub>2</sub> = σ<sub>2</sub>/σ<sub>1</sub> = {s[1] / s[0]:.2f}", 16, MUTED).move_to([0, -3.6, 0]))
        self.play(FadeIn(VGroup(M("rose: A<sub>1</sub>v<sub>1</sub> = σ<sub>1</sub>u<sub>1</sub>", 16, ROSE),
                                M("teal: A<sub>1</sub>v<sub>2</sub> = 0, dropped", 16, TEAL),
                                M("faint: the full A, before", 16, MUTED))
                         .arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([5.4, -0.5, 0])), run_time=0.6)
        self.wait(6.0)


# ---------------------------------------------------------------------------
# Taxonomy of uncertainty formulations (schematic)
# ---------------------------------------------------------------------------


class UncertaintyTaxonomy(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Four ways to treat an uncertain load",
                        "schematic: what is known about the load, and what the optimizer controls"))
        rng = np.random.default_rng(3)
        titles = [("nominal", "one known load f", "min c(ρ; f)"),
                  ("robust (worst case)", "f in a bounded set 𝒰", "min max<sub>f∈𝒰</sub> c(ρ; f)"),
                  ("stochastic", "f random with a distribution", r"$\min\ \mathrm{E}[c] + \kappa\,\mathrm{std}[c]$"),
                  ("reliability-based", "f random;\nfailure if g(ρ, f) &lt; 0", "min V  s.t. P[g &lt; 0] ≤ P<sub>f</sub>")]
        for k, (t, sub, form) in enumerate(titles):
            cx = -5.1 + 3.4 * k
            self.add(rounded_panel([cx, -0.45, 0], 3.2, 5.7))
            self.add(T(t, 15, INK, BOLD).move_to([cx, 1.95, 0]))
            self.add(M(sub, 12, MUTED).move_to([cx, 1.6, 0], aligned_edge=UP).shift(UP * 0.12))
            beam = Rectangle(width=2.2, height=0.7, fill_color="#CBD5E1", fill_opacity=1, stroke_color=INK, stroke_width=1.5)
            beam.move_to([cx - 0.35, 0.3, 0])
            self.add(beam, Line([cx - 1.45, -0.2, 0], [cx - 1.45, 0.8, 0], color=INK, stroke_width=5))
            tip = np.array([cx + 0.75, 0.3, 0])
            if k == 0:
                self.add(arrow(tip, tip + DOWN * 1.2, color=ORANGE, stroke_width=4, tip_length=0.15))
            elif k == 1:
                for a in np.linspace(-0.45, 0.45, 7):
                    d = np.array([np.sin(a), -np.cos(a), 0])
                    self.add(arrow(tip, tip + 1.2 * d, color=ORANGE if abs(a) < 0.44 else ROSE,
                                   stroke_width=2 if abs(a) < 0.44 else 4, tip_length=0.1))
                self.add(Arc(radius=1.2, start_angle=-np.pi / 2 - 0.45, angle=0.9, arc_center=tip, color=MUTED, stroke_width=1.5))
                self.add(M("red: the worst case", 11, ROSE).move_to([cx, -1.35, 0]))
            else:
                ang = rng.normal(0, 0.25, 40)
                mag = rng.normal(0.95, 0.12, 40)
                for a, m in zip(ang, mag):
                    d = np.array([np.sin(a), -np.cos(a), 0])
                    fail = k == 3 and m * np.cos(a) > 1.1
                    self.add(Line(tip, tip + m * d, color=ROSE if fail else ORANGE, stroke_width=1.2,
                                  stroke_opacity=0.9 if fail else 0.45))
                if k == 3:
                    self.add(M("red: samples that fail", 11, ROSE).move_to([cx, -1.35, 0]))
                else:
                    self.add(M("a cloud of possible loads", 11, ORANGE).move_to([cx, -1.35, 0]))
            self.add(M(form, 13, BLUE, BOLD).move_to([cx, -2.1, 0]))
        notes = ["one solve per design", "inner max:\na worst-case search", "expectations:\nSVD, trace estimators", "inner MPP search:\nFORM / PMA"]
        for k, n in enumerate(notes):
            self.add(M(n, 11, MUTED).move_to([-5.1 + 3.4 * k, -2.75, 0]))


# ---------------------------------------------------------------------------
# Mean-std trade-off of the two-bar truss
# ---------------------------------------------------------------------------


def _pareto():
    from stoch_data import two_bar_pareto
    return two_bar_pareto()


class MeanStdPareto(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _scache("pareto", _pareto)
        A, mean, std = d["A"], d["mean"], d["std"]
        self.add(header(r"Mean + $\kappa\cdot$std: the trade-off curve",
                        "two bars at ±45°, areas (a, 1 − a), unit load in a random direction (computed)"))
        self.add(rounded_panel([-2.2, -0.45, 0], 8.4, 5.7), rounded_panel([4.45, -0.45, 0], 4.3, 5.7))
        sel = (A > 0.35) & (A < 0.8)
        c2p, ax = make_plot_axes(origin=(-5.5, -2.3), width=6.6, height=3.8, xlim=(2.6, 3.4), ylim=(0, 0.8),
                                 xticks=[2.6, 2.8, 3.0, 3.2, 3.4], yticks=[0, 0.2, 0.4, 0.6, 0.8],
                                 x_label="mean compliance", y_label="standard deviation", tick_font=12, label_font=14,
                                 x_label_buff=0.42, y_label_buff=0.6)
        self.add(ax)
        pts = [c2p(m, s) for m, s in zip(mean[sel], std[sel]) if 2.6 <= m <= 3.4 and s <= 0.8]
        self.add(VMobject(color="#94A3B8", stroke_width=3).set_points_as_corners(pts))
        front = (A >= d["a_opt"].min() - 1e-9) & (A <= d["a_opt"].max() + 1e-9)
        self.add(VMobject(color=BLUE, stroke_width=6).set_points_as_corners([c2p(m, s) for m, s in zip(mean[front], std[front])]))
        picks = [(0.0, ORANGE), (0.25, PURPLE), (1.0, TEAL)]
        for kap, col in picks:
            i = int(np.argmin(np.abs(d["kappas"] - kap)))
            a, m, s = float(d["a_opt"][i]), float(d["m_opt"][i]), float(d["s_opt"][i])
            self.add(Dot(c2p(m, s), radius=0.08, color=col))
            lab = f"κ = {kap:g}: a = {a:.3f}" if kap < 1 else f"κ ≥ 0.75: a = {a:.2f}"
            lm = M(lab, 13, col, BOLD)
            if kap < 1:
                lm.next_to(c2p(m, s), RIGHT + UP * 0.6, buff=0.1)
            else:   # open space under the grey branch: on the left the blue front ran through the label
                lm.move_to(c2p(2.93, 0.05), aligned_edge=LEFT)
            self.add(lm)
        self.add(M("grey: all splits a ∈ [0.35, 0.8];  blue: the Pareto front", 12, MUTED).move_to([-2.2, 1.95, 0]))
        # right: the three designs
        self.add(T("the three designs", 15, INK, BOLD).move_to([4.45, 1.95, 0]))
        for r, (kap, col) in enumerate(picks):
            i = int(np.argmin(np.abs(d["kappas"] - kap)))
            a = float(d["a_opt"][i])
            cy = 1.32 - 1.3 * r
            node = np.array([5.3, cy, 0])
            for sgn, ar in ((1, a), (-1, 1 - a)):
                sup = np.array([3.6, cy + 0.35 * sgn, 0])
                self.add(Line(sup, node, color=col, stroke_width=2 + 14 * ar), Dot(sup, radius=0.05, color=INK))
            self.add(M(f"mean {float(d['m_opt'][i]):.2f}, std {float(d['s_opt'][i]):.2f}", 12, INK).move_to([4.45, cy - 0.65, 0]))
        self.add(M("Weighting the spread moves\nthe design to the symmetric\nsplit: equal compliance in all\ndirections, +4.5% mean, no spread.", 12, MUTED)
                 .move_to([4.45, -2.68, 0]))


# ---------------------------------------------------------------------------
# HL-RF search for the most probable point, animated, then PMA
# ---------------------------------------------------------------------------


class HLRFSearch(Scene):
    def construct(self):
        from scipy.stats import norm
        from stoch_data import G_u, M_R, MU_P, S_P, S_R, grad_G_u, hlrf
        self.camera.background_color = BG
        self.add(header("FORM: the HL-RF search for the most probable point",
                        "lognormal load against a normal resistance, in standard normal space u (computed)"))
        self.add(rounded_panel([-2.3, -0.45, 0], 8.0, 5.7), rounded_panel([4.4, -0.45, 0], 4.6, 5.7))
        c2p, ax = make_plot_axes(origin=(-5.2, -2.6), width=5.0, height=4.2, xlim=(-1, 4), ylim=(-3.2, 1.0),
                                 xticks=[0, 1, 2, 3, 4], yticks=[-3, -2, -1, 0, 1], x_label="u<sub>1</sub> (load)",
                                 y_label="u<sub>2</sub> (resistance)", tick_font=12, label_font=14, x_label_buff=0.62, y_label_buff=0.55)
        self.add(ax)
        u1 = np.linspace(-1, 4, 300)
        u2 = (np.exp(MU_P + S_P * u1) - M_R) / S_R
        ok = (u2 > -3.2) & (u2 < 1.0)
        self.add(VMobject(color=INK, stroke_width=3.5).set_points_smoothly([c2p(a, b) for a, b in zip(u1[ok], u2[ok])]))
        self.add(M("G(u) = 0", 13, INK).move_to(c2p(3.55, 0.75)))
        self.add(M("failure: G &lt; 0", 13, ROSE).move_to(c2p(3.3, -2.6)))
        self.add(VGroup(M(f'circles: <span foreground="{ROSE}">red: radius β of the MPP</span>, <span foreground="{PURPLE}">purple: target β<sub>t</sub> = 3</span>', 16, INK),
                        M("grey: contours of equal probability density", 16, MUTED)).arrange(DOWN, buff=0.06).move_to([-2.3, 1.95, 0]))
        sx = c2p(1, 0)[0] - c2p(0, 0)[0]
        def in_box(p):
            return -1 <= p[0] <= 4 and -3.2 <= p[1] <= 1.0

        def circ(r, **kw):
            th = np.linspace(0, 2 * np.pi, 721)
            P = r * np.stack([np.cos(th), np.sin(th)], 1)
            g, cur = VGroup(), []
            for p in P:
                if in_box(p):
                    cur.append(c2p(*p))
                elif cur:
                    if len(cur) > 1:
                        g.add(VMobject(**kw).set_points_as_corners(cur))
                    cur = []
            if len(cur) > 1:
                g.add(VMobject(**kw).set_points_as_corners(cur))
            return g

        for r in (1, 2, 3):
            self.add(circ(r, color=GRID, stroke_width=1.2))
        self.add(Dot(c2p(0, 0), radius=0.05, color=INK))
        path = hlrf(iters=6)
        info = VGroup().move_to([4.4, 0.6, 0])
        self.add(T("iterations", 15, INK, BOLD).move_to([4.4, 1.95, 0]))
        lines = []
        prev_line = None
        self.wait(3.0)
        for k in range(len(path) - 1):
            u = path[k]
            g, dg = G_u(u), grad_G_u(u)
            # linearized limit state: g + dg.(v - u) = 0
            n = dg / np.linalg.norm(dg)
            p0 = u - g * dg / (dg @ dg)
            t = np.array([-n[1], n[0]])
            ts = [x for x in np.linspace(-6, 6, 1201) if in_box(p0 + x * t)]
            ln = DashedLine(c2p(*(p0 + ts[0] * t)), c2p(*(p0 + ts[-1] * t)), color=TEAL, stroke_width=2)
            nxt = path[k + 1]
            seg = Line(c2p(*u), c2p(*nxt), color=ORANGE, stroke_width=3)
            dot = Dot(c2p(*nxt), radius=0.06, color=ORANGE)
            row = M(f"k = {k + 1}: u = ({nxt[0]:.3f}, {nxt[1]:.3f}),  β = {np.linalg.norm(nxt):.4f}", 12, INK)
            row.move_to([4.4, 1.55 - 0.32 * k, 0])
            anims = [Create(ln), Create(seg), FadeIn(dot), FadeIn(row)]
            if prev_line is not None:
                anims.append(FadeOut(prev_line))
            self.play(*anims, run_time=0.9)
            self.wait(1.0)
            prev_line = ln
        us = path[-1]
        beta = float(np.linalg.norm(us))
        self.play(FadeOut(prev_line), run_time=0.3)
        self.play(Create(circ(beta, color=ROSE, stroke_width=2.5)),
                  Create(Line(c2p(0, 0), c2p(*us), color=ROSE, stroke_width=3)), run_time=1.0)
        self.play(FadeIn(VGroup(M(rf"$\beta = \|u^*\| = {beta:.3f}$", 15, ROSE, BOLD),
                                M(f"P<sub>f</sub> ≈ Φ(−β) = {norm.cdf(-beta):.5f}", 14, ROSE))
                         .arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.4, -0.85, 0])), run_time=0.6)
        self.wait(4.0)
        # PMA: fixed target reliability index, minimize G on the sphere
        bt = 3.0
        ang = np.linspace(-np.pi, np.pi, 20001)
        U = bt * np.stack([np.cos(ang), np.sin(ang)], 1)
        Gv = G_u(U)
        j = int(np.argmin(Gv))
        up = U[j]
        self.play(Create(circ(bt, color=PURPLE, stroke_width=2.5)),
                  FadeIn(Dot(c2p(*up), radius=0.07, color=PURPLE)), run_time=1.0)
        self.play(FadeIn(VGroup(M("PMA: fix β<sub>t</sub> = 3, find the worst point", 13, PURPLE, BOLD),
                                M(f"on the circle: min G = {Gv[j]:.3f} at", 13, PURPLE),
                                M(f"u = ({up[0]:.2f}, {up[1]:.2f}); G &lt; 0, so the", 13, PURPLE),
                                M("design misses β<sub>t</sub> = 3 (β = 2.555).", 13, PURPLE),
                                M("RIA computes β; PMA checks G at β<sub>t</sub>.", 13, INK))
                         .arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([4.4, -2.35, 0])), run_time=0.6)
        self.wait(11.0)


class ExactSvdComplianceStatic(Storyboard, ExactSvdCompliance):
    story_cols = 2
    story_font_floor = 24


class HLRFSearchStatic(FinalFrame, HLRFSearch):
    final_font_floor = 17
