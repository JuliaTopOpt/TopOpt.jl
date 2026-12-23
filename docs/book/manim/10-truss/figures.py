"""Static Manim figures for Chapter 24, "Truss Optimization"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def support_marker(point, side="left"):
    x, y = point[0], point[1]
    g = VGroup()
    dx = -0.20 if side == "left" else 0.20
    g.add(Line([x + dx, y - 0.28, 0], [x + dx, y + 0.28, 0], color=INK, stroke_width=4))
    for yy in np.linspace(y - 0.22, y + 0.22, 4):
        g.add(
            Line(
                [x + dx, yy, 0],
                [x + dx + (-0.18 if side == "left" else 0.18), yy - 0.13, 0],
                color=INK,
                stroke_width=2.2,
            )
        )
    return g


# ---------------------------------------------------------------------------
# 1. Ground structure versus selected topology
# ---------------------------------------------------------------------------


class TrussGroundStructure(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Ground structure: candidates and active bars",
            "Member areas select which candidate bars carry load (schematic)",
        )

        cols, rows = 4, 3
        sx, sy = 1.10, 0.86
        cy = -0.35
        centers = [-3.25, 3.25]
        panels = VGroup(
            rounded_panel([centers[0], -0.35, 0], 6.05, 4.55),
            rounded_panel([centers[1], -0.35, 0], 6.05, 4.55),
        )

        candidate_edges = []
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    candidate_edges.append(((c, r), (c + 1, r)))
                if r + 1 < rows:
                    candidate_edges.append(((c, r), (c, r + 1)))
                if c + 1 < cols and r + 1 < rows:
                    candidate_edges.append(((c, r), (c + 1, r + 1)))
                    candidate_edges.append(((c, r + 1), (c + 1, r)))

        def node_pos(c, r, xc):
            return np.array([xc + (c - 1.5) * sx, cy + (1 - r) * sy, 0.0])

        active_edges = [
            ((0, 0), (1, 0)),
            ((1, 0), (2, 0)),
            ((2, 0), (3, 0)),
            ((0, 2), (1, 2)),
            ((1, 2), (2, 2)),
            ((2, 2), (3, 2)),
            ((0, 0), (0, 2)),
            ((0, 0), (1, 1)),
            ((0, 2), (1, 1)),
            ((1, 1), (2, 0)),
            ((1, 1), (2, 2)),
            ((2, 0), (3, 1)),
            ((2, 2), (3, 1)),
            ((3, 0), (3, 1)),
            ((3, 2), (3, 1)),
        ]

        # Left panel: all candidate bars.
        xl = centers[0]
        left_t = T("Candidate bars", 22, INK, BOLD).move_to([xl, 1.50, 0])
        left_s = T("nearest-neighbor and diagonal connections", 15, MUTED).move_to([xl, 1.12, 0])
        left_graph = VGroup()
        for a, b in candidate_edges:
            left_graph.add(Line(node_pos(*a, xl), node_pos(*b, xl), color=GRID, stroke_width=2.1))
        for r in range(rows):
            for c in range(cols):
                left_graph.add(Dot(node_pos(c, r, xl), radius=0.065, color=INK))
        left_load = arrow(
            [xl + 1.5 * sx, cy + 0.58, 0],
            [xl + 1.5 * sx, cy + 0.12, 0],
            color=ORANGE,
            stroke_width=4.4,
            tip_length=0.14,
        )
        left_load_lab = T("F", 19, ORANGE, BOLD).move_to([xl + 1.5 * sx + 0.28, cy + 0.38, 0])
        left_sup = VGroup(support_marker(node_pos(0, 0, xl)), support_marker(node_pos(0, 2, xl)))
        left_count = T("29 candidate bars", 17, MUTED).move_to([xl, -1.88, 0])

        # Right panel: active members after optimization.
        xr = centers[1]
        right_t = T("Active subset", 22, INK, BOLD).move_to([xr, 1.50, 0])
        right_s = T("thickness sketches remaining member area", 15, MUTED).move_to([xr, 1.12, 0])
        right_graph = VGroup()
        active_nodes = {node for edge in active_edges for node in edge}
        for a, b in active_edges:
            right_graph.add(
                Line(
                    node_pos(*a, xr),
                    node_pos(*b, xr),
                    color=BLUE,
                    stroke_width=2.4 if (a, b) in [((3, 0), (3, 1)), ((3, 2), (3, 1))] else 5.2,
                )
            )
        for c, r in active_nodes:
            right_graph.add(Dot(node_pos(c, r, xr), radius=0.065, color=INK))
        right_load = arrow(
            [xr + 1.5 * sx, cy + 0.58, 0],
            [xr + 1.5 * sx, cy + 0.12, 0],
            color=ORANGE,
            stroke_width=4.4,
            tip_length=0.14,
        )
        right_load_lab = T("F", 19, ORANGE, BOLD).move_to([xr + 1.5 * sx + 0.28, cy + 0.38, 0])
        right_sup = VGroup(support_marker(node_pos(0, 0, xr)), support_marker(node_pos(0, 2, xr)))
        right_count = T("15 active bars", 17, MUTED).move_to([xr, -1.88, 0])

        self.add(
            head,
            panels,
            left_t,
            left_s,
            left_graph,
            left_load,
            left_load_lab,
            left_sup,
            left_count,
            right_t,
            right_s,
            right_graph,
            right_load,
            right_load_lab,
            right_sup,
            right_count,
        )


# ---------------------------------------------------------------------------
# 2. Bar geometry, local axes, and rank-one stiffness
# ---------------------------------------------------------------------------


class TrussBarModel(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "A truss bar resists axial extension only",
            "One spring mode between two end nodes; transverse motion needs other bars",
        )

        left_panel = rounded_panel([-3.28, -0.30, 0], 6.0, 4.55)
        right_panel = rounded_panel([3.28, -0.30, 0], 6.0, 4.55)

        # Left panel geometry.
        lt = T("Geometry", 22, INK, BOLD).move_to([-3.28, 1.48, 0])
        p1 = np.array([-4.75, -0.40, 0.0])
        p2 = np.array([-1.80, 0.25, 0.0])
        u1 = np.array([-0.08, -0.32, 0.0])
        u2 = np.array([0.22, 0.28, 0.0])
        q1, q2 = p1 + u1, p2 + u2

        undeformed = DashedLine(p1, p2, color=MUTED, stroke_width=2.4, dash_length=0.09, dashed_ratio=0.55)
        deformed = Line(q1, q2, color=BLUE, stroke_width=5.4)
        nodes = VGroup(
            Dot(p1, radius=0.075, color=INK),
            Dot(p2, radius=0.075, color=INK),
            Dot(q1, radius=0.07, color=BLUE),
            Dot(q2, radius=0.07, color=BLUE),
        )
        disp1 = arrow(p1, q1, color=ORANGE, stroke_width=3.8, tip_length=0.12)
        disp2 = arrow(p2, q2, color=ORANGE, stroke_width=3.8, tip_length=0.12)
        lab_u1 = M("u<sub>1</sub>", 19, ORANGE, BOLD).next_to(disp1, DL, buff=0.10)
        lab_u2 = M("u<sub>2</sub>", 19, ORANGE, BOLD).next_to(disp2, UR, buff=0.08)
        lab_x1 = M("x<sub>1</sub>", 19, INK, BOLD).next_to(p1, LEFT, buff=0.16)
        lab_x2 = M("x<sub>2</sub>", 19, INK, BOLD).next_to(p2, RIGHT, buff=0.12)

        rdir = (p2 - p1)[:2]
        rdir = rdir / np.linalg.norm(rdir)
        mid = (p1 + p2) / 2
        r_arrow = arrow(
            mid - 0.50 * np.array([*rdir, 0]),
            mid + 0.58 * np.array([*rdir, 0]),
            color=BLUE,
            stroke_width=3.8,
            tip_length=0.13,
        )
        r_lab = M("r<sub>e</sub>", 20, BLUE, BOLD).next_to(r_arrow, DOWN, buff=0.12)
        sdir = np.array([-rdir[1], rdir[0], 0.0])
        s_arrow = DashedLine(
            mid + 0.25 * np.array([*rdir, 0]),
            mid + 0.25 * np.array([*rdir, 0]) + 0.85 * sdir,
            color=PURPLE,
            stroke_width=3.0,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        s_lab = M("s<sub>e,1</sub>", 19, PURPLE, BOLD).next_to(s_arrow, RIGHT, buff=0.10)
        L_line = Line([p1[0], -1.00, 0], [p2[0], -1.00, 0], color=MUTED, stroke_width=2.0)
        L_ticks = VGroup(
            Line([p1[0], -1.10, 0], [p1[0], -0.90, 0], color=MUTED, stroke_width=2.0),
            Line([p2[0], -1.10, 0], [p2[0], -0.90, 0], color=MUTED, stroke_width=2.0),
        )
        L_lab = M("L<sub>e</sub>", 20, MUTED, BOLD).move_to([(p1[0] + p2[0]) / 2, -1.35, 0])
        ext_lab = M("Δ<sub>e</sub> = r<sub>e</sub> · (u<sub>2</sub> − u<sub>1</sub>)", 21, BLUE, BOLD).move_to([-3.28, -1.88, 0])

        # Right panel: local stiffness and rank-one form.
        rt = T("Local stiffness", 22, INK, BOLD).move_to([3.28, 1.48, 0])
        mat_center = np.array([3.90, 0.22, 0.0])
        cell = 0.54
        entries = [["1", "−1"], ["−1", "1"]]
        matrix = VGroup()
        for rr in range(2):
            for cc in range(2):
                sq = Square(
                    side_length=cell,
                    fill_color="#EFF6FF",
                    fill_opacity=1,
                    stroke_color="#93C5FD",
                    stroke_width=1.5,
                ).move_to(mat_center + np.array([(cc - 0.5) * cell, (0.5 - rr) * cell, 0]))
                matrix.add(sq)
                matrix.add(T(entries[rr][cc], 22, INK, BOLD).move_to(sq.get_center()))
        mat_prefix = M("k<sub>local</sub> = (EA/L) ·", 20, INK, BOLD).next_to(matrix, LEFT, buff=0.18)
        rank_formula = M(
            "K<sub>e</sub><sup>0</sup> = (E<sub>e</sub>A<sub>e</sub><sup>0</sup>/L<sub>e</sub>) γ<sub>e</sub>γ<sub>e</sub><sup>T</sup>",
            22,
            BLUE,
            BOLD,
        ).move_to([3.28, -0.62, 0])

        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            undeformed,
            deformed,
            L_line,
            L_ticks,
            L_lab,
            r_arrow,
            r_lab,
            s_arrow,
            s_lab,
            disp1,
            disp2,
            lab_u1,
            lab_u2,
            lab_x1,
            lab_x2,
            nodes,
            ext_lab,
            rt,
            matrix,
            mat_prefix,
            rank_formula,
        )


# ---------------------------------------------------------------------------
# 3. Stress singularity and epsilon-relaxation
# ---------------------------------------------------------------------------


class TrussStressRelaxation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "ε-relaxation removes the zero-area stress singularity",
            "A vanishing bar stays feasible while its microscopic stress can remain finite",
        )

        ltitle = T("Relaxed constraint", 22, INK, BOLD).move_to([-3.25, 2.22, 0])
        rtitle = T("Allowed stress ratio", 22, INK, BOLD).move_to([3.25, 2.22, 0])

        eps_colors = [(0.05, TEAL), (0.10, BLUE), (0.20, ROSE)]
        legend = VGroup(
            *[legend_row(M(f"ε = {eps:.2f}", 17, INK), col, sample_width=0.42) for eps, col in eps_colors]
        ).arrange(RIGHT, buff=0.55)
        legend.move_to([0, 1.66, 0])

        # Left: relaxed constraint vs rho for stress ratio 2.
        c2pl, axes_l = make_plot_axes(
            origin=(-5.55, -2.20),
            width=4.55,
            height=3.30,
            xlim=(0, 1),
            ylim=(-0.25, 1.0),
            xticks=[0, 0.5, 1],
            yticks=[-0.2, 0, 0.4, 0.8],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["−0.2", "0", "0.4", "0.8"],
            x_label="bar scale ρ",
            y_label="constraint g",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.80,
        )
        feasible = Rectangle(
            width=4.55,
            height=3.30 * (0.25 / 1.25),
            fill_color=GREEN,
            fill_opacity=0.07,
            stroke_width=0,
        ).move_to([-5.55 + 4.55 / 2, -2.20 + 3.30 * (0.25 / 1.25) / 2, 0])
        zero_line = Line(c2pl(0, 0), c2pl(1, 0), color=MUTED, stroke_width=2.0)
        l_curves = VGroup(
            *[plot_curve(c2pl, lambda rho, e=eps: rho - e, (0, 1), col, stroke_width=4.0) for eps, col in eps_colors]
        )
        l_dots = VGroup(*[Dot(c2pl(0, -eps), radius=0.07, color=col) for eps, col in eps_colors])
        feas_note = M("feasible region  g ≤ 0", 16, GREEN, BOLD).move_to(c2pl(0.62, -0.13))

        # Right: allowed stress ratio 1 + eps/rho.
        c2pr, axes_r = make_plot_axes(
            origin=(1.05, -2.20),
            width=4.55,
            height=3.30,
            xlim=(0, 1),
            ylim=(0, 4.5),
            xticks=[0, 0.5, 1],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="bar scale ρ",
            y_label="allowed stress / σ<sub>lim</sub>",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.90,
        )
        ref_line = DashedLine(c2pr(0, 1), c2pr(1, 1), color=MUTED, stroke_width=2.2, dash_length=0.08, dashed_ratio=0.55)
        r_curves = VGroup(
            *[
                plot_curve(
                    c2pr,
                    lambda rho, e=eps: 1.0 + e / np.maximum(rho, 1e-3),
                    (eps / 3.5, 1),
                    col,
                    stroke_width=4.0,
                )
                for eps, col in eps_colors
            ]
        )

        self.add(
            head,
            ltitle,
            rtitle,
            legend,
            axes_l,
            feasible,
            zero_line,
            l_curves,
            l_dots,
            feas_note,
            axes_r,
            ref_line,
            r_curves,
        )


# ---------------------------------------------------------------------------
# 4. Two parallel bars: non-unique optimum
# ---------------------------------------------------------------------------


class TrussRedundantOptimum(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Parallel bars make the optimum non-unique",
            "Compliance and volume depend only on the sum ρ₁ + ρ₂",
        )

        left_panel = rounded_panel([-3.42, -0.35, 0], 5.85, 4.40)
        right_panel = rounded_panel([3.42, -0.35, 0], 5.85, 4.40)

        # Left: two parallel bars sharing extension.
        lt = T("Two parallel bars", 22, INK, BOLD).move_to([-3.42, 1.38, 0])
        top_y = 0.78
        beam = Line([-5.55, top_y, 0], [-1.30, top_y, 0], color=INK, stroke_width=4.8)
        hatches = VGroup()
        for xx in np.linspace(-5.35, -1.50, 9):
            hatches.add(Line([xx, top_y, 0], [xx - 0.14, top_y + 0.20, 0], color=INK, stroke_width=2.2))
        bar1_x, bar2_x = -4.75, -2.30
        load_y = -0.48
        bar1 = Line([bar1_x, top_y, 0], [bar1_x, load_y, 0], color=BLUE, stroke_width=6.0)
        bar2 = Line([bar2_x, top_y, 0], [bar2_x, load_y, 0], color=TEAL, stroke_width=8.5)
        bar1_lab = M("k<sub>1</sub>", 22, BLUE, BOLD).move_to([bar1_x - 0.42, 0.10, 0])
        bar2_lab = M("k<sub>2</sub>", 22, TEAL, BOLD).move_to([bar2_x + 0.44, 0.10, 0])
        crossbar = Line([-5.05, load_y, 0], [-1.95, load_y, 0], color=INK, stroke_width=6.2)
        load_arrow = arrow([-3.42, load_y - 0.12, 0], [-3.42, load_y - 0.72, 0], color=ORANGE, stroke_width=4.6, tip_length=0.16)
        load_lab = T("F", 21, ORANGE, BOLD).next_to(load_arrow, RIGHT, buff=0.14)
        shared_note = T("shared extension u", 16, MUTED).move_to([-3.42, -1.66, 0])

        # Right: constant-sum volume budget.
        rt = M("Volume budget  ρ<sub>1</sub> + ρ<sub>2</sub> = 1", 21, INK, BOLD).move_to([3.42, 1.38, 0])
        c2p, axes = make_plot_axes(
            origin=(1.45, -1.82),
            width=4.15,
            height=2.85,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="ρ₁",
            y_label="ρ₂",
            label_font=18,
            tick_font=15,
            x_label_buff=0.46,
            y_label_buff=0.68,
        )
        budget = Line(c2p(0, 1), c2p(1, 0), color=BLUE, stroke_width=5.0)
        pts = [(0.5, 0.5), (0.2, 0.8), (0.8, 0.2)]
        dots = VGroup(*[Dot(c2p(x, y), radius=0.075, color=ORANGE) for x, y in pts])
        same_label = M("same c, same V", 17, BLUE, BOLD).move_to(c2p(0.54, 0.80))

        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            beam,
            hatches,
            bar1,
            bar2,
            bar1_lab,
            bar2_lab,
            crossbar,
            load_arrow,
            load_lab,
            shared_note,
            rt,
            axes,
            budget,
            dots,
            same_label,
        )
