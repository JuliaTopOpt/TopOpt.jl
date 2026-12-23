"""Static and animated Manim figures for Chapter 5d, "Optimizers: Native Interior-Point Solver"."""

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
            y_label_buff=0.78,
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
                legend_row(M(":log    −log t", 15, INK), TEAL, sample_width=0.36),
                legend_row(M(":inv    1/t", 15, INK), PURPLE, sample_width=0.36),
                legend_row(M(":quad   1/(2t<sup>2</sup>)", 15, INK), ORANGE, sample_width=0.36),
            ],
            center=c2p_l(0.77, 2.40),
            buff=0.09,
        )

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
            y_label_buff=0.82,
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

        # Act 1: matrix oracle.
        act1 = VGroup()
        act1.add(T("1 · SPD matrix oracle", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        field = np.array(
            [
                [1.0, 0.55, 0.30, 0.18, 0.10],
                [0.55, 1.0, 0.55, 0.30, 0.18],
                [0.30, 0.55, 1.0, 0.55, 0.30],
                [0.18, 0.30, 0.55, 1.0, 0.55],
                [0.10, 0.18, 0.30, 0.55, 1.0],
            ]
        )
        grid = cell_squares(
            field,
            [-3.3, 0.10],
            cell_size=0.48,
            spacing=0.54,
            color_func=soft_blue_color,
            stroke_width=1.0,
        )
        xlabel = M("X = X<sup>T</sup> ≻ 0", 26, BLUE, BOLD).move_to([-3.3, -1.55, 0])
        act1.add(grid, xlabel)
        act1.add(M("matvec  v ↦ Xv", 27, INK).move_to([2.55, 0.65, 0]))
        act1.add(M("shifted solve  (X + tI)<sup>−1</sup>v", 27, INK).move_to([2.55, -0.20, 0]))
        act1.add(T("no dense factorization", 23, MUTED).move_to([2.55, -1.05, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.5)

        # Act 2: randomized estimator.
        act2 = VGroup()
        act2.add(T("2 · Estimate tr log X from probes", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        act2.add(M("E[z<sup>T</sup> log(X) z] = tr log X = log det X", 34, INK, BOLD).move_to([0, 0.80, 0]))
        act2.add(T("Hutchinson  ·  SLQ  ·  Hutch++", 26, BLUE, BOLD).move_to([0, -0.20, 0]))
        act2.add(T("all use matrix-vector products or shifted solves", 22, MUTED).move_to([0, -1.15, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.5)

        # Act 3: barrier terms in the KKT loop.
        act3 = VGroup()
        act3.add(T("3 · Trace-barrier terms in the KKT loop", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        act3.add(M("−μ log det X ≈ −μ t̂", 40, BLUE, BOLD).move_to([0, 0.80, 0]))
        act3.add(T("value, gradient, Hessian-vector products", 26, INK).move_to([0, -0.20, 0]))
        act3.add(T("approximate barrier inside the same Newton solver", 22, MUTED).move_to([0, -1.15, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.45)
        # Hold the final frame before the looping animation restarts.
        self.wait(4.0)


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
