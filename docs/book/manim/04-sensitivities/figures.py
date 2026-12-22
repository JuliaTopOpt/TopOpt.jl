"""Static figures and one looping animation for Chapter 8, "Sensitivities"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def flow_box(center, lines, width, height, fill=PANEL, stroke=PANEL_STROKE, radius=0.14):
    bg = rounded_panel(center, width, height, fill=fill, stroke=stroke, radius=radius)
    txt = VGroup(*lines).arrange(DOWN, buff=0.08).move_to(center)
    return VGroup(bg, txt)


def matrix_block(center, width, height, cols, rows, fill="#EFF6FF", stroke="#93C5FD", col_fills=None):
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
            g.add(
                Rectangle(
                    width=cw,
                    height=height,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([center[0] - width / 2 + (c + 0.5) * cw, center[1], 0])
            )
    for c in range(1, cols):
        x = center[0] - width / 2 + c * width / cols
        g.add(Line([x, center[1] - height / 2, 0], [x, center[1] + height / 2, 0], color=stroke, stroke_width=1.0))
    for r in range(1, rows):
        y = center[1] - height / 2 + r * height / rows
        g.add(Line([center[0] - width / 2, y, 0], [center[0] + width / 2, y, 0], color=stroke, stroke_width=1.0))
    return g


# ---------------------------------------------------------------------------
# 1. One adjoint solve feeds three representation routes
# ---------------------------------------------------------------------------


class SensitivityRoutes(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "One adjoint solve feeds three sensitivity routes",
            "Density, sharp boundary, and nodal level-set representations",
        )

        # Central adjoint box.
        adj_bg = rounded_panel([0, 1.55, 0], 6.2, 0.88, fill=AMBER_BG, stroke=AMBER_STROKE, radius=0.16)
        adj_txt = M("Adjoint solve    K λ = ∂J/∂u", 24, INK, BOLD).move_to([0, 1.55, 0])

        # Simple one-to-three connector.
        bus_y = 0.72
        stem = Line([0, 1.11, 0], [0, bus_y, 0], color=MUTED, stroke_width=3.2)
        bus = Line([-4.70, bus_y, 0], [4.70, bus_y, 0], color=MUTED, stroke_width=3.2)
        centers = [-4.70, 0.0, 4.70]
        drops = VGroup(
            *[arrow([xc, bus_y, 0], [xc, 0.46, 0], color=MUTED, stroke_width=3.0, tip_length=0.11) for xc in centers]
        )

        titles = ["Element density", "Sharp boundary", "Nodal level set"]
        subtitles = ["per element ρ<sub>e</sub> or α<sub>e</sub>", "normal velocity V<sub>n</sub> on Γ", "nodal values φ<sub>a</sub>"]

        cards = VGroup()
        for xc, title, subtitle in zip(centers, titles, subtitles):
            cards.add(rounded_panel([xc, -1.05, 0], 4.35, 2.55))
            cards.add(T(title, 23, INK, BOLD).move_to([xc, -0.72, 0]))
            cards.add(M(subtitle, 18, MUTED).move_to([xc, -1.32, 0]))

        self.add(head, stem, bus, drops, adj_bg, adj_txt, cards)


# ---------------------------------------------------------------------------
# 2. Finite differences versus the adjoint method
# ---------------------------------------------------------------------------


class AdjointWorkflow(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Finite differences versus the adjoint method",
            "The adjoint cost is independent of the number of design variables",
        )

        left_panel = rounded_panel([-3.55, -0.35, 0], 6.55, 5.00)
        right_panel = rounded_panel([3.55, -0.35, 0], 6.55, 5.00)

        # Left: perturb one variable and re-solve each time.
        ltitle = T("Finite differences", 23, INK, BOLD).move_to([-3.55, 1.73, 0])
        lsub = T("perturb one variable at a time", 16, MUTED).move_to([-3.55, 1.28, 0])

        arr = np.full((4, 4), 0.12)
        arr[1, 2] = 1.0

        def cfunc(v):
            if v > 0.5:
                return ORANGE
            return interpolate_color(ManimColor("#EFF6FF"), ManimColor("#93C5FD"), 0.35 + 0.65 * v)

        grid_l = cell_squares(arr, [-3.55, 0.22], 0.36, 0.44, color_func=cfunc, stroke_width=1.2)
        down_l = arrow([-3.55, -0.72, 0], [-3.55, -1.07, 0], color=MUTED, stroke_width=3.5, tip_length=0.14)
        solve_bg = rounded_panel([-3.55, -1.45, 0], 2.25, 0.62, radius=0.16)
        solve_txt = T("solve", 20, INK, BOLD).move_to([-3.55, -1.45, 0])
        times_n = M("× n", 26, ORANGE, BOLD).move_to([-1.65, -1.45, 0])
        n_note = T("n solves per iteration", 20, ORANGE, BOLD).move_to([-3.55, -2.45, 0])

        # Right: one forward solve plus one adjoint solve.
        rtitle = T("Adjoint method", 23, INK, BOLD).move_to([3.55, 1.73, 0])
        rsub = T("one forward solve and one adjoint solve", 16, MUTED).move_to([3.55, 1.28, 0])

        b1 = flow_box(
            [3.55, 0.72, 0],
            [M("Forward solve   K u = f", 19, INK, BOLD)],
            5.05,
            0.70,
        )
        a1 = arrow([3.55, 0.32, 0], [3.55, -0.06, 0], color=MUTED, stroke_width=3.2, tip_length=0.12)
        b2 = flow_box(
            [3.55, -0.50, 0],
            [M("Adjoint solve   K λ = ∂J/∂u", 19, INK, BOLD)],
            5.05,
            0.70,
            fill=AMBER_BG,
            stroke=AMBER_STROKE,
        )
        a2 = arrow([3.55, -0.90, 0], [3.55, -1.28, 0], color=MUTED, stroke_width=3.2, tip_length=0.12)
        b3 = flow_box(
            [3.55, -1.72, 0],
            [M("every ∂J/∂ρ<sub>e</sub> at once", 19, BLUE, BOLD)],
            5.05,
            0.70,
            fill="#EFF6FF",
            stroke="#BFDBFE",
        )
        r_note = T("2 solves, independent of n", 20, BLUE, BOLD).move_to([3.55, -2.45, 0])

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            lsub,
            grid_l,
            down_l,
            solve_bg,
            solve_txt,
            times_n,
            n_note,
            rtitle,
            rsub,
            b1,
            a1,
            b2,
            a2,
            b3,
            r_note,
        )


# ---------------------------------------------------------------------------
# 3. Compliance sensitivity weights element strain energy
# ---------------------------------------------------------------------------


class ComplianceEnergy(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Compliance sensitivity weights element strain energy",
            "Material is valuable where element strain energy is high",
        )

        left_panel = rounded_panel([-3.65, -0.25, 0], 6.55, 4.85)
        right_panel = rounded_panel([3.55, -0.25, 0], 6.35, 4.85)

        rows, cols = 5, 10
        energy = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                x = (c + 0.5) / cols
                yn = 1.0 - 2.0 * (r + 0.5) / rows
                energy[r, c] = (1.0 - x) ** 2 * yn**2 + 0.08 * (1.0 - yn**2)
        energy = energy / energy.max()

        def energy_color(v):
            v = float(np.clip(v, 0.0, 1.0))
            if v < 0.5:
                return interpolate_color(ManimColor("#EFF6FF"), ManimColor("#FDBA74"), v / 0.5)
            return interpolate_color(ManimColor("#FDBA74"), ManimColor("#C2410C"), (v - 0.5) / 0.5)

        cell_size = 0.46
        spacing = 0.51
        gcx, gcy = -3.65, 0.10
        grid = cell_squares(energy, [gcx, gcy], cell_size, spacing, color_func=energy_color, stroke_width=1.0)

        left_edge = gcx - (cols - 1) / 2 * spacing - cell_size / 2
        y_top = gcy + (rows - 1) / 2 * spacing + cell_size / 2
        y_bot = gcy - (rows - 1) / 2 * spacing - cell_size / 2
        fixed = VGroup(Line([left_edge, y_bot, 0], [left_edge, y_top, 0], color=INK, stroke_width=5))
        for yy in np.linspace(y_bot + 0.12, y_top - 0.12, 6):
            fixed.add(Line([left_edge, yy, 0], [left_edge - 0.20, yy - 0.13, 0], color=INK, stroke_width=2.4))
        load_arrow = arrow([-0.95, 0.78, 0], [-0.95, 0.12, 0], color=ORANGE, stroke_width=4.5, tip_length=0.14)
        load_label = T("F", 18, ORANGE, BOLD).move_to([-0.70, 0.54, 0])

        bar_left = -5.60
        bar_w = 3.90
        bar_n = 30
        bar_y = -1.82
        bar_h = 0.24
        bar = VGroup()
        seg_w = bar_w / bar_n
        for i in range(bar_n):
            v = (i + 0.5) / bar_n
            bar.add(
                Rectangle(
                    width=seg_w,
                    height=bar_h,
                    fill_color=energy_color(v),
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([bar_left + (i + 0.5) * seg_w, bar_y, 0])
            )
        low_lab = T("low", 15, MUTED).move_to([bar_left - 0.42, bar_y, 0])
        high_lab = T("high", 15, MUTED).move_to([bar_left + bar_w + 0.46, bar_y, 0])

        # Right panel: one key formula and two sign labels.
        formula = M(
            "∂c/∂ρ<sub>e</sub> = −g′(ρ<sub>e</sub>) u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub>",
            22,
            BLUE,
            BOLD,
        ).move_to([3.55, 0.85, 0])
        divider = Line([0.85, 0.20, 0], [6.25, 0.20, 0], color=GRID, stroke_width=1.5)

        def sign_row(y, swatch_color, stroke_color, text_m):
            sq = Square(
                side_length=0.36,
                fill_color=swatch_color,
                fill_opacity=1,
                stroke_color=stroke_color,
                stroke_width=1.6,
            ).move_to([1.05, y, 0])
            txt = text_m.move_to([3.95, y, 0])
            return VGroup(sq, txt)

        row_high = sign_row(-0.47, "#C2410C", ORANGE, T("high energy → add material", 20, INK, BOLD))
        row_low = sign_row(-1.33, "#DBEAFE", "#93C5FD", T("low energy → remove material", 20, INK, BOLD))

        self.add(
            head,
            left_panel,
            right_panel,
            grid,
            fixed,
            load_arrow,
            load_label,
            bar,
            low_lab,
            high_lab,
            formula,
            divider,
            row_high,
            row_low,
        )


# ---------------------------------------------------------------------------
# 4. Multi-load sensitivities: ranking and probing (animation)
# ---------------------------------------------------------------------------


class MultiLoadEstimators(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Multi-load sensitivities via rank or probes",
            "Reduce L scenario solves using load rank or probe vectors",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: load matrix and direct solves.
        act1 = VGroup()
        act1.add(T("1 · L load cases", 28, BLUE, BOLD).move_to([0, 2.08, 0]))
        act1.add(M("F = [f<sub>1</sub>, …, f<sub>L</sub>]", 28, INK, BOLD).move_to([-3.25, 1.38, 0]))
        act1.add(
            matrix_block(
                [-3.25, -0.25],
                2.65,
                2.45,
                cols=5,
                rows=6,
                col_fills=["#DBEAFE", "#BFDBFE", "#DBEAFE", "#BFDBFE", "#DBEAFE"],
            )
        )
        act1.add(T("n × L", 20, MUTED).move_to([-3.25, -1.78, 0]))
        act1.add(T("One system per load case", 25, INK).move_to([2.30, 0.62, 0]))
        act1.add(M("K u<sub>i</sub> = f<sub>i</sub>", 27, MUTED).move_to([2.30, -0.12, 0]))
        act1.add(T("L solves", 30, ORANGE, BOLD).move_to([2.30, -0.95, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: low-rank load matrix and reduced solves.
        act2 = VGroup()
        act2.add(T("2 · Low-rank loads: SVD", 28, BLUE, BOLD).move_to([0, 2.08, 0]))
        act2.add(M("F = U S V<sup>T</sup>", 32, INK, BOLD).move_to([0, 1.30, 0]))
        act2.add(matrix_block([-3.75, -0.20], 1.05, 2.05, cols=2, rows=6, fill="#DBEAFE", stroke=BLUE))
        act2.add(matrix_block([-2.25, 0.02], 0.78, 1.05, cols=2, rows=2, fill="#BFDBFE", stroke=BLUE))
        act2.add(matrix_block([-0.10, 0.02], 2.35, 1.05, cols=5, rows=2, fill="#DBEAFE", stroke=BLUE))
        act2.add(M("U", 24, BLUE, BOLD).move_to([-3.75, -1.50, 0]))
        act2.add(M("S", 24, BLUE, BOLD).move_to([-2.25, -1.50, 0]))
        act2.add(M("V<sup>T</sup>", 24, BLUE, BOLD).move_to([-0.10, -1.50, 0]))
        act2.add(T("×", 24, MUTED, BOLD).move_to([-2.90, -0.20, 0]))
        act2.add(T("×", 24, MUTED, BOLD).move_to([-1.55, 0.02, 0]))
        act2.add(M("K Q = U S", 27, INK, BOLD).move_to([3.55, 0.38, 0]))
        act2.add(T("r solves", 29, BLUE, BOLD).move_to([3.55, -0.48, 0]))
        act2.add(T("r solves give every element derivative", 24, BLUE, BOLD).move_to([0, -2.35, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.55)
        self.wait(2.4)

        # Act 3: probe vectors for high-rank loads.
        act3 = VGroup()
        act3.add(T("3 · Many loads: trace probes", 28, BLUE, BOLD).move_to([0, 2.08, 0]))
        act3.add(M("z<sub>k</sub> = K<sup>−1</sup> F v<sub>k</sub>", 32, INK, BOLD).move_to([0, 1.30, 0]))
        v_col = VGroup()
        vals = ["+", "−", "+", "+", "−"]
        cell_h = 0.36
        for i, sym in enumerate(vals):
            cell = Rectangle(
                width=0.62,
                height=cell_h,
                fill_color="#DBEAFE" if sym == "+" else "#FEE2E2",
                fill_opacity=1,
                stroke_color=BLUE,
                stroke_width=1.4,
            ).move_to([-3.55, -0.35 + (2 - i) * cell_h, 0])
            v_col.add(cell)
            v_col.add(T(sym, 18, INK, BOLD).move_to(cell.get_center()))
        act3.add(v_col)
        act3.add(M("v<sub>k</sub>", 22, BLUE, BOLD).move_to([-3.55, -1.68, 0]))
        act3.add(matrix_block([2.35, -0.35], 0.70, 6 * cell_h, cols=1, rows=6, fill="#DBEAFE", stroke=BLUE))
        act3.add(M("z<sub>k</sub>", 22, BLUE, BOLD).move_to([2.35, -1.68, 0]))
        solve_arrow = arrow([-2.75, -0.35, 0], [1.45, -0.35, 0], color=BLUE, stroke_width=4.5, tip_length=0.18)
        act3.add(solve_arrow)
        act3.add(M("K<sup>−1</sup>F", 24, BLUE, BOLD).move_to([-0.65, 0.14, 0]))
        act3.add(M("n<sub>v</sub> probes replace L solves", 26, BLUE, BOLD).move_to([0, -2.35, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.55)
        self.wait(4.0)
