"""Static Manim figures for the FEA formulation chapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def bracket(matrix_group, height, side=-1, gap=0.14, color=INK):
    """Draw a square matrix bracket beside a matrix group."""
    x = side * (matrix_group.width / 2 + gap)
    cx = matrix_group.get_center()[0]
    cy = matrix_group.get_center()[1]
    top = cy + height / 2
    bottom = cy - height / 2
    xt = cx + x
    hook = 0.12
    return VGroup(
        Line([xt - side * hook, top, 0], [xt, top, 0], color=color, stroke_width=2.4),
        Line([xt, top, 0], [xt, bottom, 0], color=color, stroke_width=2.4),
        Line([xt, bottom, 0], [xt - side * hook, bottom, 0], color=color, stroke_width=2.4),
    )


# ---------------------------------------------------------------------------
# 1. Isoparametric quadrilateral and Gauss quadrature
# ---------------------------------------------------------------------------


class IsoparametricQuadrature(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Isoparametric mapping and quadrature",
            "Same shape functions map the reference square and interpolate u<sub>h</sub>",
        )

        lpanel = rounded_panel([-3.55, -0.25, 0], 6.2, 4.55)
        rpanel = rounded_panel([3.55, -0.25, 0], 6.2, 4.55)

        # Left: reference square.
        rc = np.array([-3.55, -0.15, 0.0])
        s = 1.10
        ltitle = T("Reference square", 22, INK, BOLD).move_to([-3.55, 1.55, 0])
        ref_square = Square(
            side_length=2 * s,
            fill_color="#EFF6FF",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.6,
        ).move_to(rc)
        cross_h = Line([rc[0] - s, rc[1], 0], [rc[0] + s, rc[1], 0], color=GRID, stroke_width=1.3)
        cross_v = Line([rc[0], rc[1] - s, 0], [rc[0], rc[1] + s, 0], color=GRID, stroke_width=1.3)
        axis1 = Line([rc[0] - 1.38, rc[1], 0], [rc[0] + 1.38, rc[1], 0], color=AXIS, stroke_width=1.8)
        axis1.add_tip(tip_length=0.10)
        axis2 = Line([rc[0], rc[1] - 1.38, 0], [rc[0], rc[1] + 1.25, 0], color=AXIS, stroke_width=1.8)
        axis2.add_tip(tip_length=0.10)
        xi1 = M("ξ<sub>1</sub>", 19, AXIS).move_to([rc[0] + 1.66, rc[1] + 0.05, 0])
        xi2 = M("ξ<sub>2</sub>", 19, AXIS).move_to([rc[0] + 0.30, rc[1] + 1.34, 0])

        corners = [
            rc + np.array([-s, -s, 0]),
            rc + np.array([s, -s, 0]),
            rc + np.array([s, s, 0]),
            rc + np.array([-s, s, 0]),
        ]
        node_labels_l = [
            T("1", 17, INK, BOLD).move_to(corners[0] + np.array([-0.22, -0.22, 0])),
            T("2", 17, INK, BOLD).move_to(corners[1] + np.array([0.22, -0.22, 0])),
            T("3", 17, INK, BOLD).move_to(corners[2] + np.array([0.22, 0.22, 0])),
            T("4", 17, INK, BOLD).move_to(corners[3] + np.array([-0.22, 0.22, 0])),
        ]
        nodes_l = VGroup(*[Dot(p, radius=0.060, color=INK) for p in corners])

        gp = 1 / np.sqrt(3)
        gauss_dots_l = VGroup()
        for a, b in [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]:
            p = rc + np.array([a * s, b * s, 0])
            gauss_dots_l.add(Dot(p, radius=0.085, color=ROSE).set_stroke(BG, width=1.1))

        # Right: physical quadrilateral.
        X = [
            np.array([1.65, -1.15, 0.0]),
            np.array([4.90, -1.20, 0.0]),
            np.array([5.50, 0.55, 0.0]),
            np.array([2.25, 0.85, 0.0]),
        ]
        rtitle = T("Physical element", 22, INK, BOLD).move_to([3.55, 1.55, 0])

        def xmap(xi1_val, xi2_val):
            val = np.zeros(3)
            for xa, (sa, ta) in zip(X, [(-1, -1), (1, -1), (1, 1), (-1, 1)]):
                val += xa * 0.25 * (1 + sa * xi1_val) * (1 + ta * xi2_val)
            return val

        poly = Polygon(*X, fill_color="#EFF6FF", fill_opacity=1, stroke_color=INK, stroke_width=2.6)
        mapped_grid = VGroup()
        for sv in [-0.5, 0.0, 0.5]:
            mapped_grid.add(
                ParametricFunction(lambda t, sv=sv: xmap(sv, t), t_range=[-1, 1], color=GRID, stroke_width=1.2)
            )
            mapped_grid.add(
                ParametricFunction(lambda t, sv=sv: xmap(t, sv), t_range=[-1, 1], color=GRID, stroke_width=1.2)
            )
        nodes_r = VGroup(*[Dot(p, radius=0.060, color=INK) for p in X])
        node_labels_r = [
            T("1", 17, INK, BOLD).move_to(X[0] + np.array([-0.20, -0.22, 0])),
            T("2", 17, INK, BOLD).move_to(X[1] + np.array([0.23, -0.18, 0])),
            T("3", 17, INK, BOLD).move_to(X[2] + np.array([0.22, 0.18, 0])),
            T("4", 17, INK, BOLD).move_to(X[3] + np.array([-0.20, 0.20, 0])),
        ]
        gauss_dots_r = VGroup()
        for a, b in [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]:
            p = xmap(a, b)
            gauss_dots_r.add(Dot(p, radius=0.085, color=ROSE).set_stroke(BG, width=1.1))

        map_arrow = arrow([-0.34, -0.15, 0], [0.34, -0.15, 0], color=BLUE, stroke_width=4, tip_length=0.14)
        map_label = M("x(ξ)", 18, BLUE, BOLD).next_to(map_arrow, UP, buff=0.10)

        legend = VGroup(
            Dot(radius=0.070, color=ROSE),
            M("2×2 Gauss points, weights w<sub>q</sub> = 1", 18, INK),
        ).arrange(RIGHT, buff=0.18).move_to([0, -3.20, 0])

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            rtitle,
            ref_square,
            cross_h,
            cross_v,
            axis1,
            axis2,
            xi1,
            xi2,
            nodes_l,
            *node_labels_l,
            gauss_dots_l,
            poly,
            mapped_grid,
            nodes_r,
            *node_labels_r,
            gauss_dots_r,
            map_arrow,
            map_label,
            legend,
        )


# ---------------------------------------------------------------------------
# 2. Local-to-global assembly of two bar elements
# ---------------------------------------------------------------------------


class BarAssembly(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Assembly sums element blocks",
            "Two bar elements share node 2; their 2×2 stiffness blocks add into a 3×3 global matrix",
        )

        lpanel = rounded_panel([-3.55, -0.25, 0], 6.2, 4.55)
        rpanel = rounded_panel([3.55, -0.25, 0], 6.2, 4.55)

        ltitle = T("Element contributions", 22, INK, BOLD).move_to([-3.55, 1.55, 0])

        bx0, bx1, bx2 = -5.55, -3.55, -1.55
        by = 0.55
        e1 = Line([bx0, by, 0], [bx1, by, 0], color=BLUE, stroke_width=11)
        e2 = Line([bx1, by, 0], [bx2, by, 0], color=ORANGE, stroke_width=11)
        nodes_bar = VGroup(*[Dot([x, by, 0], radius=0.080, color=INK) for x in [bx0, bx1, bx2]])
        node_ulabels = VGroup(
            M("u<sub>1</sub>", 18, INK, BOLD).move_to([bx0, by - 0.37, 0]),
            M("u<sub>2</sub>", 18, INK, BOLD).move_to([bx1, by - 0.37, 0]),
            M("u<sub>3</sub>", 18, INK, BOLD).move_to([bx2, by - 0.37, 0]),
        )
        bar_e1_label = T("element 1", 16, BLUE, BOLD).move_to([(bx0 + bx1) / 2, by + 0.35, 0])
        bar_e2_label = T("element 2", 16, ORANGE, BOLD).move_to([(bx1 + bx2) / 2, by + 0.35, 0])

        def local_matrix(center, fill, stroke, text_color, title, title_color):
            cell = 0.52
            spacing = 0.55
            g = VGroup()
            vals = [["1", "−1"], ["−1", "1"]]
            for r in range(2):
                for c in range(2):
                    sq = RoundedRectangle(
                        width=cell,
                        height=cell,
                        corner_radius=0.07,
                        fill_color=fill,
                        fill_opacity=1,
                        stroke_color=stroke,
                        stroke_width=1.5,
                    ).move_to([center[0] + (c - 0.5) * spacing, center[1] + (0.5 - r) * spacing, 0])
                    g.add(sq)
                    g.add(T(vals[r][c], 18, text_color, BOLD).move_to(sq.get_center()))
            ttl = M(title, 18, title_color, BOLD).move_to([center[0], center[1] + 0.78, 0])
            return VGroup(g, ttl)

        k1 = local_matrix([-4.60, -1.02, 0], "#EFF6FF", "#93C5FD", BLUE, "K<sub>1</sub><sup>0</sup>", BLUE)
        k2 = local_matrix([-2.50, -1.02, 0], AMBER_BG, AMBER_STROKE, AMBER, "K<sub>2</sub><sup>0</sup>", ORANGE)
        lcap1 = T("nodes 1–2", 15.5, MUTED).move_to([-4.60, -1.88, 0])
        lcap2 = T("nodes 2–3", 15.5, MUTED).move_to([-2.50, -1.88, 0])

        rtitle = T("Assembled matrix K", 22, INK, BOLD).move_to([3.55, 1.55, 0])
        cell = 0.72
        spacing = 0.75
        mc = np.array([3.65, -0.18, 0.0])
        entries = [["1", "−1", "0"], ["−1", "2", "−1"], ["0", "−1", "1"]]
        cell_style = [
            [("#EFF6FF", "#93C5FD", BLUE), ("#EFF6FF", "#93C5FD", BLUE), (BG, GRID, MUTED)],
            [("#EFF6FF", "#93C5FD", BLUE), ("#F5F3FF", "#C4B5FD", PURPLE), (AMBER_BG, AMBER_STROKE, AMBER)],
            [(BG, GRID, MUTED), (AMBER_BG, AMBER_STROKE, AMBER), (AMBER_BG, AMBER_STROKE, AMBER)],
        ]
        matrix_group = VGroup()
        for r in range(3):
            for c in range(3):
                fill, stroke, txt_col = cell_style[r][c]
                sq = RoundedRectangle(
                    width=cell,
                    height=cell,
                    corner_radius=0.08,
                    fill_color=fill,
                    fill_opacity=1,
                    stroke_color=stroke,
                    stroke_width=1.5,
                ).move_to([mc[0] + (c - 1) * spacing, mc[1] + (1 - r) * spacing, 0])
                matrix_group.add(sq)
                matrix_group.add(T(entries[r][c], 22, txt_col, BOLD).move_to(sq.get_center()))
        brackets = VGroup(
            bracket(matrix_group, 3 * spacing + 0.10, side=-1),
            bracket(matrix_group, 3 * spacing + 0.10, side=1),
        )
        row_labels = VGroup(
            *[
                M(f"u<sub>{i + 1}</sub>", 19, INK, BOLD).move_to([mc[0] - 1.50, mc[1] + (1 - i) * spacing, 0])
                for i in range(3)
            ]
        )
        col_labels = VGroup(
            *[
                M(f"u<sub>{i + 1}</sub>", 19, INK, BOLD).move_to([mc[0] + (i - 1) * spacing, mc[1] - 1.50, 0])
                for i in range(3)
            ]
        )

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            e1,
            e2,
            nodes_bar,
            node_ulabels,
            bar_e1_label,
            bar_e2_label,
            k1,
            k2,
            lcap1,
            lcap2,
            rtitle,
            matrix_group,
            brackets,
            row_labels,
            col_labels,
        )


# ---------------------------------------------------------------------------
# 3. Dirichlet partition and homogeneous reduction
# ---------------------------------------------------------------------------


class DirichletPartition(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Dirichlet conditions reduce to the free block",
            "Homogeneous supports u<sub>p</sub> = 0 leave K<sub>ff</sub> u<sub>f</sub> = f<sub>f</sub>",
        )

        panel = rounded_panel([0, 0.03, 0], 12.0, 3.65)

        # Block matrix.
        bw, bh = 0.96, 0.60
        blocks = VGroup()
        for label, (cx, cy), fill, stroke, col in [
            ("K<sub>ff</sub>", (-1, 1), "#EFF6FF", "#93C5FD", BLUE),
            ("K<sub>fp</sub>", (1, 1), PANEL, PANEL_STROKE, INK),
            ("K<sub>pf</sub>", (-1, -1), PANEL, PANEL_STROKE, INK),
            ("K<sub>pp</sub>", (1, -1), "#F1F5F9", GRID, MUTED),
        ]:
            rect = RoundedRectangle(
                width=bw,
                height=bh,
                corner_radius=0.08,
                fill_color=fill,
                fill_opacity=1,
                stroke_color=stroke,
                stroke_width=1.5,
            ).move_to([cx * 0.50, cy * 0.34, 0])
            blocks.add(rect)
            blocks.add(M(label, 19, col, BOLD).move_to(rect.get_center()))
        matrix_br = VGroup(
            bracket(blocks, 2 * bh + 0.24, side=-1, gap=0.14),
            bracket(blocks, 2 * bh + 0.24, side=1, gap=0.14),
        )
        col_labels = VGroup(
            M("f", 18, INK, BOLD).move_to([-0.50, 0.82, 0]),
            M("p", 18, INK, BOLD).move_to([0.50, 0.82, 0]),
        )
        row_labels = VGroup(
            M("f", 18, INK, BOLD).move_to([-1.26, 0.34, 0]),
            M("p", 18, INK, BOLD).move_to([-1.26, -0.34, 0]),
        )
        matrix_part = VGroup(blocks, matrix_br, col_labels, row_labels)

        def vector2(top_label, bottom_label, top_col=INK, bottom_col=INK, fill=PANEL, stroke=PANEL_STROKE):
            g = VGroup()
            for cy, lab, col in [(0.34, top_label, top_col), (-0.34, bottom_label, bottom_col)]:
                rect = RoundedRectangle(
                    width=0.82,
                    height=0.56,
                    corner_radius=0.08,
                    fill_color=fill,
                    fill_opacity=1,
                    stroke_color=stroke,
                    stroke_width=1.4,
                ).move_to([0, cy, 0])
                g.add(rect)
                g.add(M(lab, 19, col, BOLD).move_to(rect.get_center()))
            g.add(bracket(g, 2 * 0.56 + 0.24, side=-1, gap=0.07))
            g.add(bracket(g, 2 * 0.56 + 0.24, side=1, gap=0.07))
            return g

        u_vec = vector2("u<sub>f</sub>", "u<sub>p</sub>", BLUE, MUTED, "#EFF6FF", "#BFDBFE")
        eq_sign = T("=", 27, INK, BOLD)
        f_vec = vector2("f<sub>f</sub>", "f<sub>p</sub>", BLUE, INK)
        equation = VGroup(matrix_part, u_vec, eq_sign, f_vec).arrange(RIGHT, buff=0.30).move_to([0, 0.50, 0])

        down_arrow = arrow([0, -0.42, 0], [0, -0.80, 0], color=BLUE, stroke_width=4.0, tip_length=0.14)
        reduced = M("K<sub>ff</sub> u<sub>f</sub> = f<sub>f</sub>", 32, BLUE, BOLD).move_to([0, -1.25, 0])

        self.add(head, panel, equation, down_arrow, reduced)


# ---------------------------------------------------------------------------
# 4. Compliance and potential energy
# ---------------------------------------------------------------------------


class ComplianceEnergy(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Compliance and energy at equilibrium",
            "At Ku = f, Π = −c/2 and compliance c is twice the strain energy",
        )

        lpanel = rounded_panel([-3.55, -0.25, 0], 6.2, 4.55)
        rpanel = rounded_panel([3.55, -0.25, 0], 6.2, 4.55)

        ltitle = T("Quadratic potential energy", 22, INK, BOLD).move_to([-3.55, 1.55, 0])
        lsub = M("Π(u) = ½ k u<sup>2</sup> − f u", 17, MUTED).move_to([-3.55, 1.16, 0])

        c2p, axes = make_plot_axes(
            origin=(-5.45, -1.72),
            width=4.20,
            height=2.55,
            xlim=(-0.4, 2.4),
            ylim=(-0.85, 0.90),
            xticks=[0, 1, 2],
            yticks=[-0.5, 0.0, 0.5],
            ytick_labels=["−0.5", "0", "0.5"],
            x_label="candidate displacement u",
            y_label="Π(u)",
            label_font=16.5,
            tick_font=14,
            x_label_buff=0.46,
            y_label_buff=0.76,
        )
        curve = plot_curve(c2p, lambda u: 0.5 * u * u - u, (-0.4, 2.4), BLUE, stroke_width=4.8)
        dot_min = Dot(c2p(1.0, -0.5), color=ORANGE, radius=0.085)
        dash_u = dashed_segment(c2p, 1.0, -0.85, 1.0, -0.5, color=ORANGE)
        dash_p = dashed_segment(c2p, -0.4, -0.5, 1.0, -0.5, color=ORANGE)
        ulabel = M("u*", 18, ORANGE, BOLD).move_to(c2p(1.32, -0.66))
        plabel = M("−c/2", 17, ORANGE, BOLD).move_to(c2p(0.32, -0.68))

        rtitle = T("Energy at equilibrium", 22, INK, BOLD).move_to([3.55, 1.55, 0])
        rsub = T("normalized to compliance c", 17, MUTED).move_to([3.55, 1.16, 0])

        zero_x = 3.55
        scale = 1.22

        def bar_row(y, sign, width, color, label, value_label):
            if sign > 0:
                bar = RoundedRectangle(
                    width=width,
                    height=0.28,
                    corner_radius=0.06,
                    fill_color=color,
                    fill_opacity=0.88,
                    stroke_color=color,
                    stroke_width=1.2,
                ).move_to([zero_x + width / 2, y, 0])
                val = M(value_label, 18, color, BOLD).next_to(bar, RIGHT, buff=0.12)
            else:
                bar = RoundedRectangle(
                    width=width,
                    height=0.28,
                    corner_radius=0.06,
                    fill_color=color,
                    fill_opacity=0.88,
                    stroke_color=color,
                    stroke_width=1.2,
                ).move_to([zero_x - width / 2, y, 0])
                val = M(value_label, 18, color, BOLD).next_to(bar, LEFT, buff=0.12)
            lab = T(label, 18, INK, BOLD).move_to([zero_x, y + 0.34, 0])
            return VGroup(lab, bar, val)

        row1 = bar_row(0.38, +1, scale, BLUE, "strain energy", "+c/2")
        row2 = bar_row(-0.36, -1, scale, ORANGE, "potential energy", "−c/2")
        row3 = bar_row(-1.10, +1, 2 * scale, PURPLE, "compliance", "c")
        zero_ticks = VGroup(
            *[
                DashedLine(
                    [zero_x, y - 0.23, 0],
                    [zero_x, y + 0.17, 0],
                    color=AXIS,
                    stroke_width=1.8,
                    dash_length=0.055,
                )
                for y in [0.38, -0.36, -1.10]
            ]
        )

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            lsub,
            axes,
            curve,
            dash_u,
            dash_p,
            dot_min,
            ulabel,
            plabel,
            rtitle,
            rsub,
            zero_ticks,
            row1,
            row2,
            row3,
        )
