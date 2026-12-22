"""Manim figures for Chapter 27, "Reading a Result"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def mini_grid(pattern, center, cell=0.26, spacing=0.28, on_color="#93C5FD", stroke=GRID):
    arr = np.asarray(pattern, dtype=float)
    rows, cols = arr.shape
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            x = center[0] + (c - (cols - 1) / 2) * spacing
            y = center[1] + ((rows - 1) / 2 - r) * spacing
            sq = Square(
                side_length=cell,
                fill_color=on_color if arr[r, c] > 0.5 else "#F8FAFC",
                fill_opacity=1,
                stroke_color=stroke,
                stroke_width=1.0,
            ).move_to([x, y, 0])
            g.add(sq)
    return g


# ---------------------------------------------------------------------------
# 1. Four basic checks dashboard (animation)
# ---------------------------------------------------------------------------


class VerificationDashboard(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Four basic checks on a returned design", None)
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: grayness.
        act1 = VGroup()
        act1.add(T("1 · Grayness", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        field = np.array(
            [
                [0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.55, 1.0, 0.0],
                [0.0, 1.0, 0.30, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
            ]
        )
        grid_center = [0.0, -0.35]
        grid1 = cell_squares(field, grid_center, 0.55, 0.60, stroke_width=1.3)
        highlights = VGroup()
        for r in range(field.shape[0]):
            for c in range(field.shape[1]):
                if 0.1 < field[r, c] < 0.9:
                    cx = grid_center[0] + (c - 2) * 0.60
                    cy = grid_center[1] + (1.5 - r) * 0.60
                    highlights.add(
                        Square(
                            side_length=0.60,
                            fill_opacity=0,
                            stroke_color=AMBER_HL,
                            stroke_width=3.2,
                        ).move_to([cx, cy, 0])
                    )
        act1.add(grid1, highlights)
        act1.add(M("count 0.1 &lt; ρ̂ &lt; 0.9 on the physical field", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: mesh dependence.
        act2 = VGroup()
        act2.add(T("2 · Mesh dependence", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        coarse = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=float)
        fine = np.zeros((5, 8))
        for r in range(5):
            center_col = 0.8 + 1.55 * r
            for c in range(8):
                if abs(c - center_col) <= 1.15:
                    fine[r, c] = 1.0
        coarse_grid = mini_grid(coarse, [-1.40, -0.20, 0], cell=0.42, spacing=0.46)
        fine_grid = mini_grid(fine, [1.20, -0.20, 0], cell=0.22, spacing=0.24)
        mesh_arrow = arrow([-0.38, -0.20, 0], [0.12, -0.20, 0], color=MUTED, stroke_width=3.4, tip_length=0.12)
        lab_coarse = T("coarse", 20, MUTED, BOLD).move_to([-1.40, -1.38, 0])
        lab_fine = T("refined", 20, MUTED, BOLD).move_to([1.20, -1.38, 0])
        act2.add(coarse_grid, fine_grid, mesh_arrow, lab_coarse, lab_fine)
        act2.add(T("members and contours persist under refinement", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.35)
        self.wait(2.0)

        # Act 3: feasibility.
        act3 = VGroup()
        act3.add(T("3 · Feasibility", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        bar_x0, bar_w = -2.4, 4.8
        vol_label = M("volume  V<sub>f</sub> = 0.47 ≤ 0.50", 20, GREEN, BOLD).move_to([bar_x0, 0.78, 0], aligned_edge=LEFT)
        vol_track = RoundedRectangle(
            width=bar_w,
            height=0.42,
            corner_radius=0.10,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=GRID,
            stroke_width=1.3,
        ).move_to([bar_x0 + bar_w / 2, 0.28, 0])
        vol_w = bar_w * (0.47 / 0.60)
        vol_fill = RoundedRectangle(
            width=vol_w, height=0.42, corner_radius=0.10, fill_color=GREEN, fill_opacity=0.85, stroke_width=0
        ).move_to([bar_x0 + vol_w / 2, 0.28, 0])
        vol_bound_x = bar_x0 + bar_w * (0.50 / 0.60)
        vol_bound = DashedLine(
            [vol_bound_x, 0.0, 0],
            [vol_bound_x, 0.56, 0],
            color=INK,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        stress_label = M("stress  g = 1.02 &gt; 1.00", 20, ROSE, BOLD).move_to([bar_x0, -0.48, 0], aligned_edge=LEFT)
        st_track = RoundedRectangle(
            width=bar_w,
            height=0.42,
            corner_radius=0.10,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=GRID,
            stroke_width=1.3,
        ).move_to([bar_x0 + bar_w / 2, -0.98, 0])
        st_w = bar_w * (1.02 / 1.15)
        st_fill = RoundedRectangle(
            width=st_w, height=0.42, corner_radius=0.10, fill_color=ROSE, fill_opacity=0.85, stroke_width=0
        ).move_to([bar_x0 + st_w / 2, -0.98, 0])
        st_bound_x = bar_x0 + bar_w * (1.00 / 1.15)
        st_bound = DashedLine(
            [st_bound_x, -1.26, 0],
            [st_bound_x, -0.70, 0],
            color=INK,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        act3.add(
            vol_label,
            vol_track,
            vol_fill,
            vol_bound,
            stress_label,
            st_track,
            st_fill,
            st_bound,
        )
        act3.add(T("recheck every constraint on the returned design", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.35)
        self.wait(2.0)

        # Act 4: path dependence.
        act4 = VGroup()
        act4.add(T("4 · Path dependence", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        pattern_a = np.array([[1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 1, 1]], dtype=float)
        pattern_b = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]], dtype=float)
        grid_a = mini_grid(pattern_a, [-1.55, -0.15, 0], cell=0.42, spacing=0.46)
        grid_b = mini_grid(pattern_b, [1.05, -0.15, 0], cell=0.42, spacing=0.46)
        lab_a = T("start A", 20, MUTED, BOLD).move_to([-1.55, -1.12, 0])
        lab_b = T("start B", 20, MUTED, BOLD).move_to([1.05, -1.12, 0])
        path_note = M("near-equal c, different topology", 20, AMBER, BOLD).move_to([0, -1.65, 0])
        act4.add(grid_a, grid_b, lab_a, lab_b, path_note)
        act4.add(T("try another start; report competing optima", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act3), run_time=0.35)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.35)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 2. Reading an optimization history
# ---------------------------------------------------------------------------


class HistoryDiagnostics(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "What an optimization history reveals",
            "Illustrative histories that expose what the final design hides",
        )
        self.play(FadeIn(head), run_time=0.6)

        x = np.linspace(2, 100, 400)
        obj = 1.0 + 0.62 * np.exp(-x / 38) + 0.055 * np.exp(-x / 80) * np.sin(x / 2.8)
        obj = obj + 0.12 * (x >= 62) * np.exp(-(x - 62) / 12)
        viol = 0.34 * np.exp(-x / 20) * (1 + 0.35 * np.sin(x / 2.2))
        viol = np.maximum(viol, 0.0)
        gray = 0.18 + 0.38 / (1 + np.exp((x - 28) / 2.2)) + 0.22 / (1 + np.exp((x - 62) / 2.2))

        def label(text, size, color, point):
            return T(text, size, color, BOLD).move_to(point).add_background_rectangle(
                color=BG, opacity=0.88, buff=0.04
            )

        # Act 1: objective history.
        act1 = VGroup()
        act1.add(T("1 · Objective history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p1, axes1 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(0.85, 1.80),
            xticks=[0, 50, 100],
            yticks=[1.0, 1.6],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["1.0", "1.6"],
            x_label="iteration",
            y_label="objective c",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        obj_curve = plot_curve(c2p1, lambda t: np.interp(t, x, obj), (2, 100), BLUE, stroke_width=4.2)
        obj_osc_lab = label("oscillatory steps", 20, MUTED, c2p1(22, 1.70))
        obj_jump_lab = label("continuation jump", 20, MUTED, c2p1(80, 1.56))
        obj_jump_arrow = arrow(c2p1(74, 1.47), c2p1(65, 1.30), color=MUTED, stroke_width=2.6, tip_length=0.11)
        act1.add(axes1, obj_curve, obj_osc_lab, obj_jump_lab, obj_jump_arrow)

        # Act 2: constraint history.
        act2 = VGroup()
        act2.add(T("2 · Constraint history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p2, axes2 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(-0.12, 0.42),
            xticks=[0, 50, 100],
            yticks=[0.0, 0.3],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["0", "0.3"],
            x_label="iteration",
            y_label="violation",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        bound_line = Line(c2p2(0, 0), c2p2(100, 0), color=MUTED, stroke_width=2.2)
        viol_curve = plot_curve(c2p2, lambda t: np.interp(t, x, viol), (2, 100), ROSE, stroke_width=4.2)
        infeas_lab = label("infeasible", 20, ROSE, c2p2(19, 0.35))
        feas_lab = label("feasible", 20, GREEN, c2p2(80, -0.065))
        act2.add(axes2, bound_line, viol_curve, infeas_lab, feas_lab)

        # Act 3: grayness history.
        act3 = VGroup()
        act3.add(T("3 · Grayness history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p3, axes3 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(0.0, 1.0),
            xticks=[0, 50, 100],
            yticks=[0.0, 0.4, 0.8],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["0", "0.4", "0.8"],
            x_label="iteration",
            y_label="grayness",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        gray_curve = plot_curve(c2p3, lambda t: np.interp(t, x, gray), (2, 100), PURPLE, stroke_width=4.2)
        gray_early_lab = label("gray during continuation", 20, PURPLE, c2p3(28, 0.90))
        gray_final_lab = label("final physical field", 20, PURPLE, c2p3(72, 0.48))
        gray_arrow = arrow(c2p3(91, 0.40), c2p3(97, 0.22), color=PURPLE, stroke_width=2.6, tip_length=0.11)
        act3.add(axes3, gray_curve, gray_early_lab, gray_final_lab, gray_arrow)

        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.4)
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.35)
        self.wait(2.4)
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.35)
        self.wait(4.0)
