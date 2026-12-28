"""Static and animated Manim figures for Chapter 13, "Optimizers: Native Interior-Point Solver"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def tile_matrix(center, entries, tile_w, tile_h, gap=0.07, font=15.0, fills=None, strokes=None):
    rows = len(entries)
    cols = len(entries[0])
    group = VGroup()
    for r in range(rows):
        for c in range(cols):
            x = center[0] + (c - (cols - 1) / 2) * (tile_w + gap)
            y = center[1] + ((rows - 1) / 2 - r) * (tile_h + gap)
            fill = PANEL if fills is None else fills[r][c]
            stroke = PANEL_STROKE if strokes is None else strokes[r][c]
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


# ---------------------------------------------------------------------------
# 1. Unslacked primal barrier versus slacked formulation
# ---------------------------------------------------------------------------


class PrimalVsSlacked(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Unslacked primal barrier versus Ipopt-style slacks",
            "The unslacked path keeps only equality rows; slacks add explicit inequality blocks",
        )

        left_panel = rounded_panel([-4.55, -0.35, 0], 4.55, 4.55)
        right_panel = rounded_panel([2.55, -0.35, 0], 8.45, 4.55)

        # ---- Left: unslacked primal barrier ----
        ltitle = T("Unslacked primal barrier", 20, INK, BOLD).move_to([-4.55, 1.68, 0])
        lsub = T("state x only", 15, MUTED).move_to([-4.55, 1.34, 0])
        lmatrix = tile_matrix(
            (-4.55, -0.35, 0),
            [
                ["H + δ<sub>w</sub>I", "J<sub>E</sub><sup>T</sup>"],
                ["J<sub>E</sub>", "−δ<sub>c</sub>I"],
            ],
            1.95,
            0.82,
            gap=0.14,
            font=18,
            fills=[["#EFF6FF", "#EFF6FF"], ["#EFF6FF", "#EFF6FF"]],
            strokes=[["#BFDBFE", "#BFDBFE"], ["#BFDBFE", "#BFDBFE"]],
        )
        l_cols = VGroup(
            M("d<sub>x</sub>", 16, MUTED, BOLD).move_to([-5.595, 0.78, 0]),
            M("d<sub>λ<sub>E</sub></sub>", 16, MUTED, BOLD).move_to([-3.505, 0.78, 0]),
        )
        lnote = T("inequalities only in the barrier", 15.5, MUTED).move_to([-4.55, -1.80, 0])

        # ---- Right: slacked formulation ----
        rtitle = T("Slacked formulation", 20, INK, BOLD).move_to([2.55, 1.68, 0])
        rsub = M("state (x, s) with slacks", 15, MUTED).move_to([2.55, 1.34, 0])
        rmatrix = tile_matrix(
            (2.55, -0.35, 0),
            [
                ["H + σ<sub>x</sub>I", "J<sub>E</sub><sup>T</sup>", "J<sub>I</sub><sup>T</sup>"],
                ["J<sub>E</sub>", "−δ<sub>c</sub>I", "0"],
                ["J<sub>I</sub>", "0", "−δ<sub>c</sub>I−diag(s<sub>i</sub><sup>2</sup>/μ)"],
            ],
            2.48,
            0.74,
            gap=0.10,
            font=16,
            fills=[["#EFF6FF"] * 3, ["#EFF6FF"] * 3, ["#EFF6FF"] * 3],
            strokes=[["#BFDBFE"] * 3, ["#BFDBFE"] * 3, ["#BFDBFE"] * 3],
        )
        r_cols = VGroup()
        for c, lab in enumerate(["d<sub>x</sub>", "d<sub>λ<sub>E</sub></sub>", "d<sub>λ<sub>I</sub></sub>"]):
            x = 2.55 + (c - 1) * 2.58
            r_cols.add(M(lab, 16, MUTED, BOLD).move_to([x, 1.05, 0]))
        rnote = T("explicit inequality rows and slack diagonal", 15.5, MUTED).move_to([2.55, -1.80, 0])
        self.add(VGroup(
            M("H: Hessian of the Lagrangian;  J<sub>E</sub>, J<sub>I</sub>: Jacobians of the equality and inequality constraints;  s<sub>i</sub>: slacks", 15, INK),
            M("δ<sub>w</sub>, σ<sub>x</sub> (primal) and δ<sub>c</sub> (dual): regularization shifts, zero unless the factorization needs them", 15, INK),
        ).arrange(DOWN, buff=0.1).move_to([0, -3.15, 0]))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            lsub,
            l_cols,
            lmatrix,
            lnote,
            rtitle,
            rsub,
            r_cols,
            rmatrix,
            rnote,
        )


# ---------------------------------------------------------------------------
# 2. Scalar barrier choices
# ---------------------------------------------------------------------------


class BarrierChoices(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Scalar barriers trade curvature near the boundary",
            "All three diverge as the slack t → 0⁺, but their curvature profiles differ",
        )

        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        # ---- Left: barrier values ----
        ltitle = T("Barrier value φ(t)", 20, INK, BOLD).move_to([-3.52, 1.55, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.92, -1.98),
            width=4.55,
            height=2.90,
            xlim=(0, 1.05),
            ylim=(0, 3.2),
            xticks=[0, 0.5, 1.0],
            yticks=[0, 1, 2, 3],
            x_label="slack or bound distance t > 0",
            y_label="barrier value φ(t)",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.68,
        )

        # Start each curve where it reaches the top of the plotted range so
        # the divergence as t -> 0+ is visible for all three barriers.
        curves_l = VGroup(
            plot_curve(c2p_l, lambda t: -np.log(t), (np.exp(-3.2), 1.0), TEAL, stroke_width=4.0),
            plot_curve(c2p_l, lambda t: 1.0 / t, (1.0 / 3.2, 1.0), PURPLE, stroke_width=4.0),
            plot_curve(c2p_l, lambda t: 1.0 / (2.0 * t**2), (np.sqrt(1.0 / 6.4), 1.0), ORANGE, stroke_width=4.0),
        )
        leg_l = legend_block(
            [
                legend_row(T("−log t   (IPMAlg option :log)", 16, INK), TEAL, sample_width=0.36),
                legend_row(T("1/t   (:inv)", 16, INK), PURPLE, sample_width=0.36),
                legend_row(T("1/(2t²)   (:quad)", 16, INK), ORANGE, sample_width=0.36),
            ],
            center=c2p_l(0.80, 2.75),
            buff=0.09,
        )
        leg_l.arrange(RIGHT, buff=0.6).move_to([0, -2.95, 0])

        # ---- Right: curvature ----
        rtitle = M("Barrier curvature  φ″(t)", 20, INK, BOLD).move_to([3.52, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.12, -1.98),
            width=4.55,
            height=2.90,
            xlim=(0, 1.05),
            ylim=(0, 24),
            xticks=[0, 0.5, 1.0],
            yticks=[0, 6, 12, 18, 24],
            x_label="slack or bound distance t > 0",
            y_label="second derivative φ″(t)",
            label_font=15.5,
            tick_font=13,
            x_label_buff=0.48,
            y_label_buff=0.72,
        )
        curves_r = VGroup(
            plot_curve(c2p_r, lambda t: 1.0 / t**2, (1.0 / np.sqrt(24.0), 1.0), TEAL, stroke_width=4.0),
            plot_curve(c2p_r, lambda t: 2.0 / t**3, ((2.0 / 24.0) ** (1.0 / 3.0), 1.0), PURPLE, stroke_width=4.0),
            plot_curve(c2p_r, lambda t: 3.0 / t**4, ((3.0 / 24.0) ** (1.0 / 4.0), 1.0), ORANGE, stroke_width=4.0),
        )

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
            curves_r,
        )


# ---------------------------------------------------------------------------
# 3. Trace-estimated log-determinant barriers (animation)
# ---------------------------------------------------------------------------


class TraceLogDet(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Trace mode avoids dense log-determinants",
            "Matrix products and randomized probes avoid dense factorization of X(x)",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Each act is a narrow column, so the three fit side by side in the static storyboard.
        # Act 1: matrix oracle.
        act1 = VGroup()
        act1.add(T("1 · X is only an operator", 24, BLUE, BOLD).move_to([0, 2.05, 0]))
        field = np.array(
            [
                [1.0, 0.55, 0.30, 0.18, 0.10],
                [0.55, 1.0, 0.55, 0.30, 0.18],
                [0.30, 0.55, 1.0, 0.55, 0.30],
                [0.18, 0.30, 0.55, 1.0, 0.55],
                [0.10, 0.18, 0.30, 0.55, 1.0],
            ]
        )
        grid = cell_squares(field, [0, 0.75], cell_size=0.36, spacing=0.40, color_func=soft_blue_color, stroke_width=1.0)
        act1.add(grid, M("X = X<sup>T</sup> ≻ 0 (SPD)", 20, BLUE, BOLD).move_to([0, -0.58, 0]))
        act1.add(M("used only through  v ↦ Xv", 20, INK).move_to([0, -1.15, 0]))
        act1.add(M("and  v ↦ (X + tI)<sup>−1</sup>v", 20, INK).move_to([0, -1.65, 0]))
        act1.add(T("never factorized densely", 18, MUTED).move_to([0, -2.2, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(4.0)

        # Act 2: randomized estimator.
        act2 = VGroup()
        act2.add(T("2 · Probes estimate tr log X", 24, BLUE, BOLD).move_to([0, 2.05, 0]))
        act2.add(M("E[z<sup>T</sup> log(X) z]", 26, INK, BOLD).move_to([0, 1.1, 0]))
        act2.add(M("= tr log X = log det X", 26, INK, BOLD).move_to([0, 0.5, 0]))
        act2.add(T("z: a random ±1 vector", 18, MUTED).move_to([0, -0.1, 0]))
        act2.add(T("Hutchinson · SLQ · Hutch++", 20, BLUE, BOLD).move_to([0, -0.9, 0]))
        act2.add(T("each needs only the two", 18, MUTED).move_to([0, -1.5, 0]))
        act2.add(T("operations of panel 1", 18, MUTED).move_to([0, -1.9, 0]))
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.6)
        self.wait(5.5)

        # Act 3: barrier terms in the KKT loop.
        act3 = VGroup()
        act3.add(T("3 · Inside the Newton solver", 24, BLUE, BOLD).move_to([0, 2.05, 0]))
        act3.add(M("−μ log det X ≈ −μ t̂", 28, BLUE, BOLD).move_to([0, 1.0, 0]))
        act3.add(M("t̂: the probe estimate of panel 2", 18, MUTED).move_to([0, 0.4, 0]))
        act3.add(T("gives the barrier's value,", 20, INK).move_to([0, -0.4, 0]))
        act3.add(T("gradient and Hessian-vector", 20, INK).move_to([0, -0.9, 0]))
        act3.add(T("products for the KKT system", 20, INK).move_to([0, -1.4, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.6)
        # Hold the final frame before the looping animation restarts.
        self.wait(6.0)


# ---------------------------------------------------------------------------
# 4. log det as a sum of scalar log barriers on the eigenvalues
# ---------------------------------------------------------------------------


def _logdet_X(t):
    return np.array([[1.2 - t, 0.3], [0.3, 0.8 + 0.2 * t]])


_T_SING = 1.111971337416094  # det X(t) = 0


class LogDetEigenvalues(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "−log det X is the log barrier applied to every eigenvalue",
            "As the design parameter t changes, the smallest eigenvalue of X(t) approaches zero and the barrier blows up",
        )
        left_panel = rounded_panel([-3.52, -0.35, 0], 6.65, 4.55)
        right_panel = rounded_panel([3.52, -0.35, 0], 6.65, 4.55)

        ts = np.linspace(0, _T_SING - 1e-4, 400)
        lam = np.array([np.linalg.eigvalsh(_logdet_X(t)) for t in ts])

        ltitle = T("Eigenvalues of X(t)", 21, INK, BOLD).move_to([-3.52, 1.55, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.92, -1.95), width=4.60, height=3.00,
            xlim=(0, 1.2), ylim=(0, 1.4),
            xticks=[0, 0.4, 0.8, 1.2], yticks=[0, 0.5, 1],
            x_label="design parameter t",
            y_label="eigenvalue",
            label_font=16.5, tick_font=14, x_label_buff=0.50, y_label_buff=0.62,
        )
        lmin = VMobject(color=ROSE, stroke_width=4.2).set_points_smoothly([c2p_l(t, l) for t, l in zip(ts[::8], lam[::8, 0])])
        lmax = VMobject(color=TEAL, stroke_width=4.2).set_points_smoothly([c2p_l(t, l) for t, l in zip(ts[::8], lam[::8, 1])])
        sing = DashedLine(c2p_l(_T_SING, 0), c2p_l(_T_SING, 1.4), color=MUTED, stroke_width=2.2, dash_length=0.07)
        sing_lab = T("X singular", 14, MUTED, BOLD).next_to(c2p_l(_T_SING, 1.3), LEFT, buff=0.1)
        leg_l = legend_block(
            [
                legend_row(M("λ<sub>max</sub>", 15, INK), TEAL, sample_width=0.36),
                legend_row(M("λ<sub>min</sub>", 15, INK), ROSE, sample_width=0.36),
            ],
            center=c2p_l(0.22, 0.32), buff=0.09,
        )
        note_l = T("X(t) = [[1.2 − t, 0.3], [0.3, 0.8 + 0.2t]]", 13.5, MUTED).move_to([-3.52, -2.75, 0])

        rtitle = T("Barrier value", 21, INK, BOLD).move_to([3.52, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.42, -1.95), width=4.55, height=3.00,
            xlim=(0, 1.2), ylim=(-0.5, 4.0),
            xticks=[0, 0.4, 0.8, 1.2], yticks=[0, 2, 4],
            x_label="design parameter t",
            y_label="barrier",
            label_font=16.5, tick_font=14, x_label_buff=0.50, y_label_buff=0.62,
        )
        keep = (-np.log(lam[:, 0]) - np.log(lam[:, 1])) < 4.0
        tt = ts[keep]
        bmin = -np.log(lam[keep, 0])
        bmax = -np.log(lam[keep, 1])
        step = 6
        cmin = VMobject(color=ROSE, stroke_width=3.2).set_points_smoothly([c2p_r(t, v) for t, v in zip(tt[::step], bmin[::step])])
        cmax = VMobject(color=TEAL, stroke_width=3.2).set_points_smoothly([c2p_r(t, v) for t, v in zip(tt[::step], bmax[::step])])
        ctot = VMobject(color=INK, stroke_width=4.6).set_points_smoothly([c2p_r(t, a + b) for t, a, b in zip(tt[::step], bmin[::step], bmax[::step])])
        sing_r = DashedLine(c2p_r(_T_SING, -0.5), c2p_r(_T_SING, 4.0), color=MUTED, stroke_width=2.2, dash_length=0.07)
        leg_r = legend_block(
            [
                legend_row(M("−log det X = sum of both", 15, INK), INK, sample_width=0.36),
                legend_row(M("−log λ<sub>min</sub>", 15, INK), ROSE, sample_width=0.36),
                legend_row(M("−log λ<sub>max</sub>", 15, INK), TEAL, sample_width=0.36),
            ],
            center=c2p_r(0.42, 3.2), buff=0.09,
        )
        note_r = T("the smallest eigenvalue controls the blow-up", 13.5, MUTED).move_to([3.52, -2.75, 0])

        self.add(head, left_panel, right_panel, ltitle, axes_l, lmin, lmax, sing, sing_lab, leg_l, note_l,
                 rtitle, axes_r, cmin, cmax, ctot, sing_r, leg_r, note_r)


# ---------------------------------------------------------------------------
# Computed: primal vs slacked iterates, and central paths of the barrier family
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import ipm_data as ID  # noqa: E402
import opt_data as OD  # noqa: E402
from plotkit import contour_lines  # noqa: E402


def _circle(c2p, t0, t1, color=INK, width=2.6):
    th = np.linspace(t0, t1, 120)
    return VMobject(stroke_color=color, stroke_width=width).set_points_smoothly([c2p(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t)) for t in th])


class PrimalSlackedRun(Scene):
    def construct(self):
        self.camera.background_color = BG
        x0 = (1.6, 1.5)
        P = ID.primal_barrier(x0, mu0=0.01)
        S, res, _ = ID.slacked(x0, mu0=0.01)
        self.add(header("Primal versus slacked barrier from an infeasible start",
                        "min (x₁−1.8)² + 2(x₂−1.6)²  s.t.  x₁² + x₂² ≤ 2 from (1.6, 1.5); μ₀ = 0.01, μ ← 0.2μ (computed)"))
        lim = ((0.55, 1.75), (0.75, 1.65))
        c2p, ax = make_plot_axes((-6.1, -2.5), 4.9, 3.9, lim[0], lim[1], [0.6, 1.0, 1.4], [0.8, 1.2, 1.6], x_label="x₁", y_label="x₂", tick_font=12, label_font=15, y_label_buff=0.62)
        self.add(ax, contour_lines(c2p, lambda X, Y: (X - 1.8) ** 2 + 2 * (Y - 1.6) ** 2, lim[0], lim[1], [0.6, 0.8, 1.0, 1.33, 1.7], n=110))
        self.add(_circle(c2p, 0.56, 1.17))
        self.add(VMobject(stroke_color=BLUE, stroke_width=2.6).set_points_as_corners([c2p(*q) for q in P]))
        self.add(VMobject(stroke_color=ORANGE, stroke_width=2.6).set_points_as_corners([c2p(*q) for q in S]))
        for q in P[1:]:
            self.add(Dot(c2p(*q), radius=0.035, color=BLUE))
        for q in S[1:]:
            self.add(Dot(c2p(*q), radius=0.045, color=ORANGE))
        self.add(Dot(c2p(*x0), radius=0.07, color=INK), M("start (infeasible)", 14, INK).next_to(c2p(*x0), UP, buff=0.08))
        self.add(Dot(c2p(*ID.XSTAR), radius=0.06, color=PURPLE), M("x*", 15, PURPLE).next_to(c2p(*ID.XSTAR), RIGHT, buff=0.1))
        self.add(M("phase-1 point", 13, BLUE).next_to(c2p(*P[1]), DOWN, buff=0.1))
        gl = M("g ≤ 0 inside the circle", 13, MUTED).move_to(c2p(0.9, 1.58))
        self.add(VGroup(BackgroundRectangle(gl, color=BG, fill_opacity=0.92, buff=0.04), gl).set_z_index(5))
        # right: g(x_k) per Newton step
        n = len(P)
        c2q, axq = make_plot_axes((0.4, -2.5), 5.6, 3.9, (0, n), (-0.45, 0.5), [0, 20, 40, 60, 80, 100], [-0.4, 0, 0.4],
                                  x_label="iterate k", y_label="g(xᵏ)", tick_font=12, label_font=15)
        self.add(axq, DashedLine(c2q(0, 0), c2q(n, 0), color=AXIS, stroke_width=1.4))
        self.add(VMobject(stroke_color=BLUE, stroke_width=2.6).set_points_as_corners([c2q(k, min(OD.g(q), 0.5)) for k, q in enumerate(P)]))
        self.add(VMobject(stroke_color=ORANGE, stroke_width=2.6).set_points_as_corners([c2q(k, min(OD.g(q), 0.5)) for k, q in enumerate(S)]))
        for k, q in enumerate(S):
            self.add(Dot(c2q(k, min(OD.g(q), 0.5)), radius=0.04, color=ORANGE))
        self.add(M(f"g(x⁰) = {OD.g(np.array(x0)):.2f} (off scale)", 13, INK).move_to(c2q(25, 0.45)))
        self.add(M(f"slacked: g = {OD.g(S[1]):+.3f}, {OD.g(S[2]):+.3f}, then &lt; 0", 13, ORANGE).move_to(c2q(48, 0.2)))
        self.add(M(f"slacked: {len(S) - 1} Newton steps", 15, ORANGE, BOLD).move_to(c2q(70, -0.25)))
        self.add(M(f"primal: 1 phase-1 step + {n - 2} Newton steps", 15, BLUE, BOLD).move_to(c2q(62, -0.36)))
        self.add(legend_block([legend_row("primal barrier −μ log(−g), feasible iterates", BLUE, font_size=15),
                               legend_row("slacked g + s = 0, s > 0 (primal–dual Newton)", ORANGE, font_size=15)], (0, 0)).arrange(RIGHT, buff=0.5).move_to([0, -3.55, 0]))


class BarrierFamilyPaths(Scene):
    def construct(self):
        self.camera.background_color = BG
        mus = np.logspace(0, -4, 41)
        cols = {"log": BLUE, "inv": ORANGE, "quad": PURPLE}
        paths = {k: ID.family_path(k, mus) for k in cols}
        self.add(header("Central paths of the :log, :inv and :quad barriers",
                        "x(μ) minimizing f + μ φ(−g(x)) on the same problem, μ from 1 to 10⁻⁴ (computed)"))
        lim = ((0.6, 0.95), (0.83, 1.12))
        c2p, ax = make_plot_axes((-6.0, -2.5), 4.2, 4.2 * 0.29 / 0.35, lim[0], lim[1], [0.6, 0.7, 0.8, 0.9], [0.9, 1.0, 1.1], x_label="x₁", y_label="x₂", tick_font=12, label_font=15)
        self.add(ax, _circle(c2p, 0.835, 0.912))
        marks = [1e-2]
        for k, col in cols.items():
            C = paths[k]
            self.add(VMobject(stroke_color=col, stroke_width=2.8).set_points_smoothly([c2p(*q) for q in C]))
            for mu in marks:
                i = int(np.argmin(np.abs(np.log10(mus) - np.log10(mu))))
                self.add(Dot(c2p(*C[i]), radius=0.05, color=col))
        self.add(Dot(c2p(*ID.XSTAR), radius=0.06, color=INK), M("x*", 15, INK).next_to(c2p(*ID.XSTAR), UR, buff=0.06))
        self.add(legend_block([legend_row(f":{k}", col, font_size=14) for k, col in cols.items()], (0, 0)).move_to(c2p(0.885, 0.96)))
        self.add(M("dots: x(μ) at μ = 10⁻²", 14, MUTED).move_to(c2p(0.615, 1.1), aligned_edge=LEFT))
        for kk, dirn in (("log", RIGHT), ("quad", RIGHT)):
            P_ = paths[kk]; p0 = P_[int(np.argmax(np.linalg.norm(P_ - ID.XSTAR, axis=1)))]
            self.add(Dot(c2p(*p0), radius=0.045, color=cols[kk]), T(f"μ = 1 (:{kk})", 13, cols[kk]).next_to(c2p(*p0), dirn, buff=0.12))
        self.add(VGroup(M("the three paths", 13, MUTED), M("nearly coincide, but", 13, MUTED), M("move at different speeds", 13, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(c2p(0.615, 1.075), DOWN, buff=0, aligned_edge=LEFT))
        self.add(M("g = 0", 14, INK).move_to(c2p(0.94, 1.03)))
        # right: distance vs mu
        c2q, axq = make_plot_axes((0.2, -2.5), 5.2, 4.4, (-4, 0), (-5, 0), [-4, -3, -2, -1, 0], [-5, -4, -3, -2, -1, 0],
                                  xtick_labels=["10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"], ytick_labels=["10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"],
                                  x_label="μ", y_label="‖x(μ) − x*‖", tick_font=12, label_font=15)
        self.add(axq)
        rows = []
        for k, col in cols.items():
            dist = np.linalg.norm(paths[k] - ID.XSTAR, axis=1)
            self.add(VMobject(stroke_color=col, stroke_width=2.8).set_points_smoothly([c2q(np.log10(m), np.log10(d)) for m, d in zip(mus, dist)]))
            sl = (np.log10(dist[-1]) - np.log10(dist[-21])) / (np.log10(mus[-1]) - np.log10(mus[-21]))
            rows.append(legend_row(f":{k}   slope {sl:.2f}", col, font_size=14))
        self.add(legend_block(rows, (0, 0)).move_to(c2q(-1.0, -4.3)))
        self.add(M("slope for μ ≤ 10⁻² (ideal 1, 1/2, 1/3)", 13, MUTED).move_to(c2q(-1.0, -3.5)))


class TraceLogDetStatic(Storyboard, TraceLogDet):
    story_cols = 3
