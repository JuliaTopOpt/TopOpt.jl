"""Manim figures and animations for the FEA formulation chapter."""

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
        k0note = TL(r"$K_e^0$: stiffness of element $e$ with $EA/\ell=1$", 16, MUTED).move_to([-3.55, -2.25, 0])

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
            lcap2, k0note,
            rtitle,
            matrix_group,
            brackets,
            row_labels,
            col_labels,
        )
        self.add(M("Every row sums to zero, so K·[1, 1, 1]<sup>T</sup> = 0: a rigid translation stores no energy "
                   "and K is singular until a support is added.", 16, ROSE).move_to([0, -2.95, 0]))


# ---------------------------------------------------------------------------
# 3. Dirichlet partition and homogeneous reduction
# ---------------------------------------------------------------------------


class DirichletPartition(Scene):
    """Block partition; the free rows give the lifted system, the prescribed rows give the reactions."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Free rows solve, prescribed rows give reactions",
                        "Partition the DOFs into free (f) and prescribed (p); r<sub>p</sub> = support reactions"))

        def cell(label, w, h, fill, stroke, col, size=19):
            rect = RoundedRectangle(width=w, height=h, corner_radius=0.08, fill_color=fill, fill_opacity=1,
                                    stroke_color=stroke, stroke_width=1.5)
            return VGroup(rect, M(label, size, col, BOLD).move_to(rect))

        F_FILL, F_STROKE, P_FILL, P_STROKE = "#EFF6FF", "#93C5FD", "#FFF1F2", "#FDA4AF"
        bw, bh = 0.96, 0.56
        Kb = VGroup(cell("K<sub>ff</sub>", bw, bh, F_FILL, F_STROKE, BLUE), cell("K<sub>fp</sub>", bw, bh, F_FILL, F_STROKE, BLUE),
                    cell("K<sub>pf</sub>", bw, bh, P_FILL, P_STROKE, ROSE), cell("K<sub>pp</sub>", bw, bh, P_FILL, P_STROKE, ROSE)
                    ).arrange_in_grid(2, 2, buff=0.08)
        uv = VGroup(cell("u<sub>f</sub>", 0.8, bh, PANEL, PANEL_STROKE, INK),
                    cell("u<sub>p</sub>", 0.8, bh, PANEL, PANEL_STROKE, MUTED)).arrange(DOWN, buff=0.08)
        fv = VGroup(cell("f<sub>f</sub>", 1.5, bh, PANEL, PANEL_STROKE, INK),
                    cell("f<sub>p</sub> + r<sub>p</sub>", 1.5, bh, PANEL, PANEL_STROKE, INK)).arrange(DOWN, buff=0.08)
        eq = VGroup(Kb, uv, T("=", 27, INK, BOLD), fv).arrange(RIGHT, buff=0.3).move_to([0, 1.5, 0])
        for g in (Kb, uv, fv):
            self.add(bracket(g, g.height + 0.16, side=-1, gap=0.08), bracket(g, g.height + 0.16, side=1, gap=0.08))
        self.add(eq, M("free rows", 15, BLUE).next_to(Kb, LEFT, buff=0.35).shift(UP * 0.32),
                 M("prescribed rows", 15, ROSE).next_to(Kb, LEFT, buff=0.35).shift(DOWN * 0.32))

        lp, rp = np.array([-3.4, -1.05, 0]), np.array([3.4, -1.05, 0])
        self.add(rounded_panel(lp, 6.4, 3.0), rounded_panel(rp, 6.4, 3.0))
        self.add(VGroup(
            M("Free rows: solve for u<sub>f</sub>", 19, BLUE, BOLD),
            M("K<sub>ff</sub> u<sub>f</sub> = f<sub>f</sub> − K<sub>fp</sub> u<sub>p</sub>", 24, BLUE, BOLD),
            M("The known u<sub>p</sub> moves to the right-hand side", 15, MUTED),
            M("(the Dirichlet lift). With u<sub>p</sub> = 0 it is K<sub>ff</sub> u<sub>f</sub> = f<sub>f</sub>.", 15, MUTED),
        ).arrange(DOWN, buff=0.2).move_to(lp + UP * 0.5))
        self.add(VGroup(
            T("Prescribed rows: read off the reactions", 19, ROSE, BOLD),
            M("r<sub>p</sub> = K<sub>pf</sub> u<sub>f</sub> + K<sub>pp</sub> u<sub>p</sub> − f<sub>p</sub>", 24, ROSE, BOLD),
            M("The rows dropped from the solve return the", 15, MUTED),
            M("forces the supports exert, as in statics.", 15, MUTED),
        ).arrange(DOWN, buff=0.2).move_to(rp + UP * 0.5))
        # Worked example: the 3-node bar of the assembly figure (EA/L = 1), u1 = 0.5 prescribed, f3 = 1.
        K = np.array([[1.0, -1, 0], [-1, 2, -1], [0, -1, 1]])
        up, f = 0.5, np.array([0.0, 0.0, 1.0])
        uf = np.linalg.solve(K[1:, 1:], f[1:] - K[1:, 0] * up)
        r1 = K[0, 1:] @ uf + K[0, 0] * up - f[0]
        self.add(M(f"u<sub>2</sub> = {uf[0]:g}, u<sub>3</sub> = {uf[1]:g}", 16, BLUE).move_to(lp + DOWN * 0.95))
        self.add(M(f"r<sub>1</sub> = {str(round(r1, 6)).replace('-', '−')}: it balances the applied load f<sub>3</sub> = 1", 16, ROSE).move_to(rp + DOWN * 0.95))
        self.add(M("Example: the bar of the assembly figure with u<sub>1</sub> = 0.5 prescribed and f<sub>3</sub> = 1", 15, MUTED)
                 .move_to([0, -3.0, 0]))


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


# ---------------------------------------------------------------------------
# Figures added in the review follow-up. Computed quantities come from
# fea_data.py (plane-stress Q4, E = 1, nu = 0.3 unless stated).
# ---------------------------------------------------------------------------
from fea_data import GP1, GP2, assemble, bc_spectrum, hourglass, q4_stiffness, rigid_modes, spy_data  # noqa: E402


def _blob(center, scale, n=240):
    th = np.linspace(0, 2 * np.pi, n)
    r = 1.0 + 0.18 * np.cos(2 * th) + 0.08 * np.sin(3 * th)
    return np.stack([center[0] + scale * 1.45 * r * np.cos(th), center[1] + scale * r * np.sin(th)], 1)


class BoundaryValueProblem(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The boundary-value problem of linear elasticity",
                        "Every symbol in the strong form has a place on the body"))
        pts = _blob((-1.6, -0.5), 1.6)
        body = VMobject(color=INK, stroke_width=3, fill_color="#EFF6FF", fill_opacity=1)
        body.set_points_as_corners([[x, y, 0] for x, y in pts])
        self.add(body)
        n = len(pts)
        # Dirichlet part: left arc, hatched
        dl = [i for i in range(n) if pts[i, 0] < -3.3]
        for i in dl[::8]:
            x, y = pts[i]
            self.add(Line([x, y, 0], [x - 0.28, y - 0.18, 0], color=INK, stroke_width=2))
        self.add(VMobject(color=INK, stroke_width=7).set_points_as_corners([[pts[i, 0], pts[i, 1], 0] for i in dl]))
        # Neumann part with traction: right arc
        nr = list(range(n - 18, n)) + list(range(0, 22))  # theta in about (-0.47, 0.57) rad
        for i in nr[::8]:
            x, y = pts[i]
            self.add(arrow([x + 0.75, y + 0.35, 0], [x + 0.05, y + 0.02, 0], ORANGE, 3.5, 0.13))
        self.add(VMobject(color=ORANGE, stroke_width=6).set_points_as_corners([[pts[i, 0], pts[i, 1], 0] for i in nr]))
        # body force
        for x in (-2.6, -1.6, -0.6):
            for y in (0.1, -0.9):
                self.add(arrow([x, y, 0], [x, y - 0.45, 0], TEAL, 3, 0.11))
        # outward normal at a free point
        k = int(n * 0.30)
        x, y = pts[k]
        dp = pts[k + 1] - pts[k - 1]
        nv = np.array([dp[1], -dp[0]]) / np.linalg.norm(dp)
        self.add(arrow([x, y, 0], [x + 0.7 * nv[0], y + 0.7 * nv[1], 0], PURPLE, 4, 0.14),
                 TX(r"n", 22, PURPLE).move_to([x + 0.95 * nv[0], y + 0.95 * nv[1], 0]))
        self.add(TX(r"\Omega", 30, INK).move_to([-2.1, -0.62, 0]), TX(r"b", 22, TEAL).move_to([-0.3, -0.35, 0]),
                 TL(r"$\Gamma_D$: $u=\bar u$", 21, INK).move_to([-5.6, 1.0, 0]),
                 TL(r"$\Gamma_N$: $\sigma n=\bar t$", 21, ORANGE).move_to([1.2, 1.55, 0]))
        panel = (4.55, -0.4)
        self.add(rounded_panel(panel, 4.3, 4.3))

        self.add(VGroup(
            M("<b>Strong form</b>", 20),
            TL(r"$-\nabla\cdot\sigma(u)=b$ in $\Omega$", 19),
            TL(r"$\sigma=\mathbb{C}:\varepsilon(u)$", 19),
            TL(r"$\varepsilon(u)=\tfrac12\left(\nabla u+\nabla u^{\mathsf T}\right)$", 19),
            TL(r"$u=\bar u$ on $\Gamma_D$ (supports)", 19),
            TL(r"$\sigma n=\bar t$ on $\Gamma_N$ (tractions)", 19, ORANGE),
            TL(r"$\Gamma_D\cup\Gamma_N=\partial\Omega$, no overlap", 17, MUTED),
        ).arrange(DOWN, buff=0.22).move_to([panel[0], panel[1], 0]))


class StrainModes(Scene):
    """Unit square under eps_xx, eps_yy, shear, then uniaxial stress with Poisson contraction.

    Width and height are dimensioned in every mode, so the Poisson contraction
    of the last mode (height 1 -> 1 - nu*eps) is read off against the first
    mode, where the same stretch leaves the height at 1.
    """

    def construct(self):
        self.camera.background_color = BG
        self.add(header("What the strain components mean", "A unit square, deformation exaggerated"))
        c, s = np.array([-3.2, -0.55, 0]), 2.4
        base = [np.array(p, float) for p in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
        ref = Polygon(*[c + s * np.array([*p, 0]) for p in base], color=MUTED, stroke_width=2)
        self.add(DashedVMobject(ref, num_dashes=48))
        self.add(T("undeformed (dashed)", 15, MUTED).move_to(c + np.array([0, 0.5 * s + 0.95, 0])))
        tr = ValueTracker(0)
        mode = {"F": np.eye(2), "label": " ", "lines": lambda t: [" "], "load": False}

        def F_now():
            return np.eye(2) + tr.get_value() * (mode["F"] - np.eye(2))

        def corners():
            F = F_now()
            return [c + s * np.array([*(F @ p), 0]) for p in base]

        def shape():
            return Polygon(*corners(), color=BLUE, stroke_width=4, fill_color="#DBEAFE", fill_opacity=0.7)

        def dims():
            F = F_now()
            w, h = F[0, 0], F[1, 1]
            g = VGroup()
            if abs(F[0, 1]) < 1e-9:  # no shear: dimension the box
                y0 = c[1] - 0.5 * s * h - 0.45
                x0, x1 = c[0] - 0.5 * s * w, c[0] + 0.5 * s * w
                g.add(DoubleArrow([x0, y0, 0], [x1, y0, 0], buff=0, color=INK, stroke_width=2.5,
                                  tip_length=0.12),
                      T(f"width {w:.3f}", 16, INK).move_to([c[0], y0 - 0.3, 0]))
                xr = c[0] + 0.5 * s * max(w, 1) + (1.0 if mode["load"] else 0.45)
                y_lo, y_hi = c[1] - 0.5 * s * h, c[1] + 0.5 * s * h
                col = ROSE if h < 1 - 1e-6 else INK
                g.add(DoubleArrow([xr, y_lo, 0], [xr, y_hi, 0], buff=0, color=col, stroke_width=2.5,
                                  tip_length=0.12),
                      T(f"height {h:.3f}", 16, col).next_to([xr, c[1], 0], RIGHT, buff=0.12))
            if mode["load"] and tr.get_value() > 0.02:
                a = min(1.0, tr.get_value() * 3)
                xl, xr2 = c[0] - 0.5 * s * w, c[0] + 0.5 * s * w
                for yy in (-0.3, 0.0, 0.3):
                    y = c[1] + yy * s * h
                    g.add(arrow([xr2 + 0.05, y, 0], [xr2 + 0.05 + 0.55 * a, y, 0], ORANGE, 3, 0.12),
                          arrow([xl - 0.05, y, 0], [xl - 0.05 - 0.55 * a, y, 0], ORANGE, 3, 0.12))
                g.add(M("σ<sub>xx</sub>", 18, ORANGE).move_to([xr2 + 0.4, c[1] + 0.3 * s * h + 0.28, 0]))
            return g

        self.add(always_redraw(shape), always_redraw(dims))
        panel_c, panel_w = np.array([4.0, -0.55, 0]), 5.6
        self.add(rounded_panel(panel_c, panel_w, 4.4))

        def readout():
            # final values only: the panel appears after the shape has stopped moving,
            # so the eye never has to follow the square and the numbers at once
            g = VGroup(
                M(mode["label"], 21, INK, BOLD),
                *[M(t, 18, INK) for t in mode["lines"](1.0)],
            ).arrange(DOWN, buff=0.2)
            if g.width > panel_w - 0.5:  # keep every line inside the panel
                g.scale_to_fit_width(panel_w - 0.5)
            return g.move_to(panel_c)

        e, g_, nu = 0.4, 0.35, 0.3
        acts = [
            ("ε<sub>xx</sub>: stretch along x", np.array([[1 + e, 0], [0, 1]]), False,
             lambda t: [f"ε<sub>xx</sub> = ∂u<sub>x</sub>/∂x = {e * t:.3f}",
                        "ε<sub>yy</sub> = 0,   γ<sub>xy</sub> = 0",
                        "change of length per unit length;",
                        "the height stays 1 (y is held)"]),
            ("ε<sub>yy</sub>: stretch along y", np.array([[1, 0], [0, 1 + e]]), False,
             lambda t: [f"ε<sub>yy</sub> = ∂u<sub>y</sub>/∂y = {e * t:.3f}",
                        "ε<sub>xx</sub> = 0,   γ<sub>xy</sub> = 0"]),
            ("γ<sub>xy</sub>: pure shear", np.array([[1, g_ / 2], [g_ / 2, 1]]), False,
             lambda t: [f"ε<sub>xy</sub> = ½(∂u<sub>x</sub>/∂y + ∂u<sub>y</sub>/∂x) = {g_ / 2 * t:.3f}",
                        f"γ<sub>xy</sub> = 2ε<sub>xy</sub> = {g_ * t:.3f}",
                        "the right angle closes by γ<sub>xy</sub> radians"]),
            ("Uniaxial stress σ<sub>xx</sub>: the Poisson effect", np.array([[1 + e, 0], [0, 1 - nu * e]]), True,
             lambda t: [f"ε<sub>xx</sub> = {e * t:.3f}   (same stretch as the first case)",
                        f"ε<sub>yy</sub> = −ν ε<sub>xx</sub> = {-nu * e * t:.3f}",
                        f"height 1 → {1 - nu * e * t:.3f}: the bar thins as it stretches",
                        f"ν = −ε<sub>yy</sub>/ε<sub>xx</sub> = {nu}"]),
        ]
        for k, (label, F, load, lines) in enumerate(acts):
            mode["F"], mode["label"], mode["lines"], mode["load"] = F, label, lines, load
            tr.set_value(0)
            self.play(tr.animate.set_value(1), run_time=2.0, rate_func=smooth)
            panel_text = readout()
            self.play(FadeIn(panel_text), run_time=0.6)
            self.wait(4.0)  # time to read the panel before the next mode replaces it
            if k < len(acts) - 1:
                self.play(FadeOut(panel_text), run_time=0.5)
                self.play(tr.animate.set_value(0), run_time=0.8)
        self.wait(1.0)


def _iso_box(origin, w, h, d, fill, stroke=INK):
    o = np.array([*origin, 0.0])
    dx, dy, dz = np.array([w, 0, 0]), np.array([0, h, 0]), np.array([d * 0.6, d * 0.4, 0])
    front = Polygon(o, o + dx, o + dx + dy, o + dy, color=stroke, stroke_width=2.5, fill_color=fill, fill_opacity=1)
    top = Polygon(o + dy, o + dx + dy, o + dx + dy + dz, o + dy + dz, color=stroke, stroke_width=2.5,
                  fill_color=interpolate_color(ManimColor(fill), ManimColor("#FFFFFF"), 0.45), fill_opacity=1)
    side = Polygon(o + dx, o + dx + dz, o + dx + dy + dz, o + dx + dy, color=stroke, stroke_width=2.5,
                   fill_color=interpolate_color(ManimColor(fill), ManimColor("#000000"), 0.12), fill_opacity=1)
    return VGroup(front, top, side)


class PlaneStressStrain(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Plane stress and plane strain", "Two ways a 3D body can be modelled in 2D"))
        self.add(_iso_box((-6.0, -0.6), 4.2, 2.3, 0.25, "#DBEAFE"))
        for y in (-0.1, 0.6, 1.3):
            self.add(arrow([-6.05, y, 0], [-6.6, y, 0], ORANGE, 3, 0.12), arrow([-1.55, y, 0], [-1.0, y, 0], ORANGE, 3, 0.12))
        self.add(T("Plane stress: a thin plate", 22, INK, BOLD).move_to([-3.6, 2.35, 0]))
        self.add(VGroup(M("loaded in its own plane, faces free", 17, MUTED),
                        M("σ<sub>zz</sub> = 0, the plate may thin: ε<sub>zz</sub> ≠ 0", 18, INK),
                        M("e.g. a bracket cut from sheet", 16, MUTED)).arrange(DOWN, buff=0.12).move_to([-3.6, -2.15, 0]))
        self.add(_iso_box((1.6, -1.25), 1.9, 1.7, 2.6, "#FFEDD5"))
        for z in (0.4, 1.3, 2.2):
            for xx in (0.45, 1.55):
                top = np.array([1.6 + xx * 0.95 + z * 0.6, -1.25 + 1.7 + z * 0.4, 0])
                self.add(arrow(top + np.array([0, 0.5, 0]), top, ORANGE, 3, 0.11))
        self.add(T("Plane strain: a long body", 22, INK, BOLD).move_to([3.6, 2.35, 0]))
        self.add(VGroup(M("same section and load along its length", 17, MUTED),
                        M("ε<sub>zz</sub> = 0, so σ<sub>zz</sub> = ν(σ<sub>xx</sub> + σ<sub>yy</sub>) ≠ 0", 18, INK),
                        M("e.g. a dam, tunnel lining, or retaining wall", 16, MUTED)).arrange(DOWN, buff=0.12)
                 .move_to([3.6, -2.15, 0]))
        self.add(M("TopOpt.jl's 2D problems default to <b>plane strain</b>; most textbook codes (top88) use plane stress.",
                   17, ROSE).move_to([0, -3.4, 0]))


class VirtualWork(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The weak form as virtual work",
                        "A cantilever bar: real deflection u (blue) and one admissible virtual displacement v (dashed)"))
        x = np.linspace(0, 1, 100)
        u = 0.5 * x ** 2 * (3 - x)                     # cantilever tip-load shape
        v = 0.75 * np.sin(np.pi * x / 2)               # admissible: v(0) = 0
        c2p, ax = make_plot_axes((-6.0, -1.9), 7.4, 3.6, (0, 1), (-0.1, 1.1), [0, 0.5, 1], [0, 0.5, 1],
                                 x_label="position along the bar", y_label="deflection")
        self.add(ax)
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([c2p(a, b) for a, b in zip(x, u)]))
        self.add(DashedVMobject(VMobject(color=PURPLE, stroke_width=3).set_points_as_corners(
            [c2p(a, b) for a, b in zip(x, v)]), num_dashes=40))
        self.add(arrow(c2p(1, 0.45), c2p(1, 0.98), ORANGE, 4, 0.14),
                 M("F", 20, ORANGE).move_to(c2p(1, 0.6) + np.array([-0.3, 0, 0])))
        self.add(M("u (real)", 17, BLUE).move_to(c2p(0.7, 0.42)), M("v (virtual)", 17, PURPLE).move_to(c2p(0.3, 0.62)))
        self.add(M("← clamped end at x = 0: u = v = 0", 15, MUTED).move_to(c2p(0.62, 0.06)))
        pc = (4.25, -0.1)
        self.add(rounded_panel(pc, 5.2, 4.3))
        self.add(VGroup(
            M("<b>For every admissible v:</b>", 19),
            M(r"$\int_\Omega \varepsilon(v) : \sigma(u)\,dx$", 19, BLUE),
            M("internal virtual work", 15, MUTED),
            M("=", 22, INK),
            M(r"$\int_\Omega b\cdot v\,dx + \int_{\Gamma_N} \bar t\cdot v\,ds$", 19, ORANGE),
            M("external virtual work", 15, MUTED),
            M("a(u, v) = ℓ(v). Testing with every v is", 16, INK),
            M("the same as equilibrium at every point.", 16, INK),
        ).arrange(DOWN, buff=0.13).move_to([pc[0], pc[1], 0]))
        self.add(M("(schematic shapes)", 14, MUTED).move_to([-2.3, -3.35, 0]))


class HatFunctions(Scene):
    """Element shape functions combine into global hats; u_h is built hat by hat."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Global hat functions and the piecewise-linear solution",
                        "Bar on [0, 3] with 3 elements; exact u(x) = 3x − x²/2 (Exercise 3)"))
        nodes = np.array([0, 1, 2, 3.0])
        ue = lambda x: 3 * x - x ** 2 / 2
        d = ue(nodes)
        c2p, ax = make_plot_axes((-6.2, -2.3), 5.8, 4.4, (0, 3), (0, 5), [0, 1, 2, 3], [0, 1, 2, 3, 4, 5],
                                 x_label="x", y_label="u")
        self.add(ax)

        def hat(i, scale=1.0, color=BLUE, width=3.5):
            xs = [max(0, nodes[i] - 1), nodes[i], min(3, nodes[i] + 1)]
            ys = [0 if xs[0] != nodes[i] else scale, scale, 0 if xs[2] != nodes[i] else scale]
            return VMobject(color=color, stroke_width=width).set_points_as_corners([c2p(a, b) for a, b in zip(xs, ys)])

        info = VGroup(M("1. Node 2's hat N<sub>2</sub> (orange + teal) is the right", 17, INK),
                      M("half of element 1's shape function joined to", 17, INK),
                      M("the left half of element 2's.", 17, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        info.move_to([3.4, 1.55, 0])
        left = VMobject(color=ORANGE, stroke_width=5).set_points_as_corners([c2p(0, 0), c2p(1, 1)])
        right = VMobject(color=TEAL, stroke_width=5).set_points_as_corners([c2p(1, 1), c2p(2, 0)])
        self.play(FadeIn(info), Create(left), run_time=0.9)
        self.play(Create(right), run_time=0.7)
        self.wait(0.8)
        n2 = hat(1, 1.0, BLUE, 4)  # node 2 sits at x = 1 (nodes are numbered from 1)
        self.play(Transform(VGroup(left, right), n2), run_time=0.8)
        self.wait(0.6)
        info2 = VGroup(M("2. u<sub>h</sub> = Σ N<sub>i</sub> d<sub>i</sub>: scale each hat (purple)", 17, INK),
                       M("by its nodal value and add them up.", 17, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([3.4, 0.15, 0]).align_to(info, LEFT)
        self.play(FadeIn(info2), FadeOut(VGroup(left, right)), run_time=0.6)
        hats = VGroup(*[hat(i, d[i], PURPLE, 2.5) for i in range(4)])
        for h in hats:
            self.play(Create(h), run_time=0.5)
        uh = VMobject(color=BLUE, stroke_width=5).set_points_as_corners([c2p(a, b) for a, b in zip(nodes, d)])
        self.play(Create(uh), run_time=0.8)
        xs = np.linspace(0, 3, 80)
        exact = DashedVMobject(VMobject(color=INK, stroke_width=2.5).set_points_as_corners([c2p(a, ue(a)) for a in xs]),
                               num_dashes=40)
        self.play(Create(exact), run_time=0.8)
        info3 = VGroup(M("3. u<sub>h</sub> (blue) matches u (dashed) at the nodes.", 17, INK),
                       M("Between nodes it has kinks, so u<sub>h</sub>′ jumps.", 17, INK),
                       M("The weak form needs only one integrable", 17, INK),
                       M("derivative, so kinks are allowed.", 17, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        info3.move_to([3.4, -1.5, 0]).align_to(info, LEFT)
        self.play(FadeIn(info3), run_time=0.6)
        self.wait(9.5)  # four lines of text to read before the loop restarts


class HatFunctionsIntro(Scene):
    """First look at hat functions: one per node of a 3-element bar, 1 at its node and 0 at the others."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Hat functions: one per node",
                      "Bar on [0, 3] with 3 linear elements; nodes 1–4 at x = 0, 1, 2, 3")
        self.add(head)
        cols = [MUTED, BLUE, TEAL, ORANGE]
        W = 3.3
        for n in range(1, 5):
            cx = -5.25 + (n - 1) * 3.5
            self.add(rounded_panel([cx, -0.55], W, 4.6))
            c2p, ax = make_plot_axes((cx - W / 2 + 0.45, -1.55), W - 0.8, 2.0, (0, 3), (0, 1.2), [0, 1, 2, 3], [0, 1],
                                     x_label=None, y_label=None, tick_font=18, label_font=20)
            xs = [0, 1, 2, 3]
            ys = [1.0 if i == n - 1 else 0.0 for i in range(4)]
            line = VMobject(color=cols[n - 1], stroke_width=6).set_points_as_corners([c2p(x, y) for x, y in zip(xs, ys)])
            dots = VGroup(*[Dot(c2p(x, 0), radius=0.05, color=INK) for x in xs])
            self.add(ax, line, dots, TL(rf"$N_{n}$", 26, cols[n - 1], BOLD).move_to([cx, 1.25, 0]))
            note = "at the support" if n == 1 else ("free end" if n == 4 else "interior node")
            self.add(T(note, 18, MUTED).move_to([cx, -2.45, 0]))
        self.add(VGroup(
            M("Each hat is 1 at its own node, 0 at every other node, and linear in between.", 20, INK),
            M("It has kinks, so its derivative jumps; the weak form allows that.", 20, INK),
        ).arrange(DOWN, buff=0.1).move_to([0, -3.35, 0]))


class HatFunctionsStatic(Scene):
    """HatFunctions as two panels: one global hat, then u_h assembled from all hats."""

    def construct(self):
        self.camera.background_color = BG
        nodes = np.array([0, 1, 2, 3.0])
        ue = lambda x: 3 * x - x ** 2 / 2
        d = ue(nodes)
        W, H = 7.0, 6.4

        def panel(cx, title, lines, ylim, yticks):
            g = Group(rounded_panel([cx, 0], W, H))
            c2p, ax = make_plot_axes((cx - W / 2 + 0.95, -0.55), W - 1.5, 3.1, (0, 3), ylim, [0, 1, 2, 3], yticks,
                                     x_label="x", y_label="u", tick_font=18, label_font=20)
            text = VGroup(*[M(t, 20, INK) for t in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            text.move_to([cx, -2.35, 0])
            g.add(ax, T(title, 23, BLUE, BOLD).move_to([cx, H / 2 - 0.4, 0]), text)
            return g, c2p

        def hat(c2p, i, scale=1.0, color=BLUE, width=3.5):
            xs = [max(0, nodes[i] - 1), nodes[i], min(3, nodes[i] + 1)]
            ys = [0 if xs[0] != nodes[i] else scale, scale, 0 if xs[2] != nodes[i] else scale]
            return VMobject(color=color, stroke_width=width).set_points_as_corners([c2p(a, b) for a, b in zip(xs, ys)])

        p1, c1 = panel(-W / 2 - 0.2, "1 · One global hat",
                       ["Node 2's hat N<sub>2</sub> joins the right half of",
                        "element 1's shape function (orange) to the",
                        "left half of element 2's (teal)."], (0, 1.2), [0, 1])
        # node 2 sits at x = 1 (nodes are numbered from 1, node 1 at the support)
        p1.add(VMobject(color=ORANGE, stroke_width=6).set_points_as_corners([c1(0, 0), c1(1, 1)]),
               VMobject(color=TEAL, stroke_width=6).set_points_as_corners([c1(1, 1), c1(2, 0)]),
               on_bg(M("N<sub>2</sub>", 22, INK, BOLD).next_to(c1(1, 1), UP, buff=0.12)))
        p2, c2 = panel(W / 2 + 0.2, "2 · u<sub>h</sub> = Σ N<sub>i</sub> d<sub>i</sub>",
                       ["Each hat (purple) is scaled by its nodal value.",
                        "u<sub>h</sub> (blue) matches u (dashed) at the nodes;",
                        "its kinks are allowed: the weak form needs",
                        "only one integrable derivative."], (0, 5), [0, 1, 2, 3, 4, 5])
        p2.add(*[hat(c2, i, d[i], PURPLE, 2.5) for i in range(4)])
        xs = np.linspace(0, 3, 80)
        p2.add(DashedVMobject(VMobject(color=INK, stroke_width=2.5).set_points_as_corners([c2(a, ue(a)) for a in xs]), num_dashes=40),
               VMobject(color=BLUE, stroke_width=5).set_points_as_corners([c2(a, b) for a, b in zip(nodes, d)]))
        p2[2].become(M("2 · u<sub>h</sub> = Σ N<sub>i</sub> d<sub>i</sub>", 23, BLUE, BOLD).move_to(p2[2]))
        head = header("Global hat functions and the piecewise-linear solution",
                      "Bar on [0, 3] with 3 elements; exact u(x) = 3x − x²/2 (Exercise 3)")
        grid = Group(p1, p2)
        head.next_to(grid, UP, buff=0.3)
        allg = Group(head, grid)
        allg.scale(min(config.frame_width / (allg.width + 0.4), config.frame_height / (allg.height + 0.4))).move_to(ORIGIN)
        self.add(allg)


class Q4ShapeFunctions(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The four bilinear shape functions of the Q4 element",
                        "M<sub>a</sub> = 1 at node a, 0 at the other nodes; nodes counter-clockwise from (ξ, η) = (−1, −1), ξ to the right, η up"))
        nodes = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        n = 24
        for a, (xa, ya) in enumerate(nodes):
            cx = -5.1 + a * 3.4
            size = 2.6
            g = np.linspace(-1, 1, n)
            img = np.zeros((n, n, 3), dtype=np.uint8)
            for i, eta in enumerate(g[::-1]):
                for j, xi in enumerate(g):
                    val = 0.25 * (1 + xa * xi) * (1 + ya * eta)
                    img[i, j] = (np.array(ManimColor(soft_blue_color(val)).to_rgb()) * 255).astype(np.uint8)
            im = ImageMobject(np.kron(img, np.ones((8, 8, 1), dtype=np.uint8)))
            im.width = size
            im.move_to([cx, 0.2, 0])
            self.add(im)
            for b, (xb, yb) in enumerate(nodes):
                p = np.array([cx + xb * size / 2, 0.2 + yb * size / 2, 0])
                self.add(Dot(p, radius=0.08, color=ROSE if a == b else INK))
                self.add(M(str(b + 1), 15, ROSE if a == b else MUTED).move_to(p + np.array([0.22 * xb, 0.22 * yb, 0])))
            sx = "−" if xa < 0 else "+"
            sy = "−" if ya < 0 else "+"
            self.add(M(f"M<sub>{a + 1}</sub> = ¼(1 {sx} ξ)(1 {sy} η)", 17, INK).move_to([cx, -1.6, 0]))
        key = VGroup(*[Rectangle(width=0.12, height=0.22, stroke_width=0, fill_color=soft_blue_color(i / 29), fill_opacity=1)
                       for i in range(30)]).arrange(RIGHT, buff=0).move_to([0.6, -2.12, 0])
        self.add(key, TL(r"colour = value of $M_a$:", 16, MUTED).next_to(key, LEFT, buff=0.55),
                 TL("0", 16, MUTED).next_to(key, LEFT, buff=0.12), TL("1", 16, MUTED).next_to(key, RIGHT, buff=0.12))
        self.add(M("Each is bilinear: linear along every edge, so neighbouring elements agree on shared edges.\n"
                   "They sum to 1 everywhere, which is why a rigid translation is represented exactly.",
                   17, MUTED).move_to([0, -3.0, 0]))


class IsoparametricMap(Scene):
    """Morph the reference square into a distorted quad, then into a bow-tie with det J < 0."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("The isoparametric map and det J",
                        "x(ξ) = Σ M<sub>a</sub>(ξ) x<sub>a</sub>; the colour shows det J, the local area change"))
        ref = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        good = np.array([[-1.3, -1.1], [1.5, -0.8], [1.0, 1.3], [-0.9, 0.9]])
        bad = np.array([[-1.3, -1.1], [1.5, -0.8], [-0.9, 0.9], [1.0, 1.3]])  # nodes 3 and 4 swapped
        tr = ValueTracker(0.0)
        state = {"A": ref, "B": good}
        center, sc = np.array([-2.4, -0.3, 0]), 1.55

        def nodes_now():
            t = tr.get_value()
            return (1 - t) * state["A"] + t * state["B"]

        def mapped(xi, eta, X):
            M_ = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
            return M_ @ X

        def detJ(xi, eta, X):
            dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                                  [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
            return np.linalg.det(dN @ X)

        def draw():
            X = nodes_now()
            g = VGroup()
            m = 8
            for i in range(m):
                for j in range(m):
                    xs = [-1 + 2 * i / m, -1 + 2 * (i + 1) / m]
                    ys = [-1 + 2 * j / m, -1 + 2 * (j + 1) / m]
                    corners = [mapped(xs[0], ys[0], X), mapped(xs[1], ys[0], X), mapped(xs[1], ys[1], X), mapped(xs[0], ys[1], X)]
                    dj = detJ(np.mean(xs), np.mean(ys), X)
                    col = interpolate_color(ManimColor("#DBEAFE"), ManimColor(BLUE), min(1, dj / 2.0)) if dj > 0 \
                        else interpolate_color(ManimColor("#FECDD3"), ManimColor(ROSE), min(1, -dj / 1.0))
                    g.add(Polygon(*[center + sc * np.array([*p, 0]) for p in corners], stroke_color=WHITE, stroke_width=1,
                                  fill_color=col, fill_opacity=1))
            for a in range(4):
                p = center + sc * np.array([*X[a], 0])
                g.add(Dot(p, radius=0.08, color=INK), M(str(a + 1), 16, INK).move_to(p + 0.3 * np.array([*np.sign(X[a]), 0])))
            return g

        self.add(always_redraw(draw))
        pc = np.array([3.9, -0.2, 0])
        self.add(rounded_panel(pc, 5.0, 4.4))
        text = {"t": ["Reference square: J = I, det J = 1"]}

        def panel():
            X = nodes_now()
            vals = [detJ(x, y, X) for x in (-1, 1) for y in (-1, 1)]
            return VGroup(*[M(t, 18, INK) for t in text["t"]],
                          M(f"det J at the corners: min {min(vals):.2f}, max {max(vals):.2f}", 17, MUTED)) \
                .arrange(DOWN, buff=0.2).move_to(pc)

        self.add(always_redraw(panel))
        self.wait(3.0)
        text["t"] = ["Distorted element: det J varies,", "but stays positive: a valid map"]
        self.play(tr.animate.set_value(1), run_time=2.2)
        self.wait(2.5)
        state["A"], state["B"] = good, bad
        tr.set_value(0)
        text["t"] = ["Nodes 3 and 4 listed in the wrong order:", "the element folds into a bow-tie,",
                     "det J &lt; 0 (red) somewhere. Reject it."]
        self.play(tr.animate.set_value(1), run_time=2.2)
        self.wait(5.0)


class IsoparametricMapStatic(Scene):
    """The three states of IsoparametricMap side by side."""

    def construct(self):
        self.camera.background_color = BG
        ref = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        good = np.array([[-1.3, -1.1], [1.5, -0.8], [1.0, 1.3], [-0.9, 0.9]])
        bad = np.array([[-1.3, -1.1], [1.5, -0.8], [-0.9, 0.9], [1.0, 1.3]])  # nodes 3 and 4 swapped

        def mapped(xi, eta, X):
            M_ = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
            return M_ @ X

        def detJ(xi, eta, X):
            dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                                  [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
            return np.linalg.det(dN @ X)

        def element(X, center, sc=1.25, m=8):
            g = VGroup()
            for i in range(m):
                for j in range(m):
                    xs = [-1 + 2 * i / m, -1 + 2 * (i + 1) / m]
                    ys = [-1 + 2 * j / m, -1 + 2 * (j + 1) / m]
                    corners = [mapped(xs[0], ys[0], X), mapped(xs[1], ys[0], X), mapped(xs[1], ys[1], X), mapped(xs[0], ys[1], X)]
                    dj = detJ(np.mean(xs), np.mean(ys), X)
                    col = interpolate_color(ManimColor("#DBEAFE"), ManimColor(BLUE), min(1, dj / 2.0)) if dj > 0 \
                        else interpolate_color(ManimColor("#FECDD3"), ManimColor(ROSE), min(1, -dj / 1.0))
                    g.add(Polygon(*[center + sc * np.array([*p, 0]) for p in corners], stroke_color=WHITE, stroke_width=1,
                                  fill_color=col, fill_opacity=1))
            for a in range(4):
                p = center + sc * np.array([*X[a], 0])
                g.add(Dot(p, radius=0.08, color=INK), M(str(a + 1), 20, INK, BOLD).move_to(p + 0.32 * np.array([*np.sign(X[a]), 0])))
            return g

        W, H = 4.9, 6.6
        states = [
            ("Reference square", ref, ["J = I, det J = 1"]),
            ("Distorted element", good, ["det J varies but stays", "positive: a valid map"]),
            ("Nodes 3 and 4 swapped", bad, ["the element folds into a", "bow-tie with det J &lt; 0 (red)", "somewhere: reject it"]),
        ]
        panels = Group()
        for k, (title, X, lines) in enumerate(states):
            cx = (k - 1) * (W + 0.3)
            vals = [detJ(x, y, X) for x in (-1, 1) for y in (-1, 1)]
            g = Group(rounded_panel([cx, 0], W, H), T(title, 23, BLUE, BOLD).move_to([cx, H / 2 - 0.4, 0]),
                      element(X, np.array([cx, 0.5, 0]), sc=1.15))
            txt = VGroup(*[M(t, 20, INK) for t in lines],
                         M(f"det J at the corners: {min(vals):.2f} to {max(vals):.2f}", 18, MUTED)).arrange(DOWN, buff=0.12)
            txt.move_to([cx, -2.15, 0])
            g.add(txt)
            panels.add(g)
        def ramp(c0, c1, n=24):
            return VGroup(*[Rectangle(width=0.1, height=0.26, stroke_width=0, fill_opacity=1,
                                      fill_color=interpolate_color(ManimColor(c0), ManimColor(c1), i / (n - 1)))
                            for i in range(n)]).arrange(RIGHT, buff=0)
        key = VGroup(TL("colour of each cell:", 20, MUTED),
                     ramp(ROSE, "#FECDD3"), TL(r"$\det J<0$ (folded)", 20, ROSE),
                     ramp("#DBEAFE", BLUE), TL(r"$\det J>0$, darker = larger", 20, BLUE)).arrange(RIGHT, buff=0.2)
        key[3].shift(RIGHT * 0.5); key[4].shift(RIGHT * 0.5)
        key.next_to(panels, DOWN, buff=0.3)
        panels.add(key)
        head = header("The isoparametric map and det J",
                      "x(ξ) = Σ M<sub>a</sub>(ξ) x<sub>a</sub>; the colour shows det J, the local area change")
        head.next_to(panels, UP, buff=0.3)
        allg = Group(head, panels)
        allg.scale(min(config.frame_width / (allg.width + 0.4), config.frame_height / (allg.height + 0.4))).move_to(ORIGIN)
        self.add(allg)


class GaussQuadrature(Scene):
    def construct(self):
        self.camera.background_color = BG
        f = lambda x: 1 + x - 0.8 * x ** 2 + 1.5 * x ** 3
        exact = 2 - 0.8 * 2 / 3
        g = 1 / np.sqrt(3)
        approx = f(-g) + f(g)
        self.add(header("Two Gauss points integrate a cubic exactly",
                        "f(ξ) = 1 + ξ − 0.8ξ² + 1.5ξ³ on [−1, 1]"))
        c2p, ax = make_plot_axes((-6.0, -2.4), 7.4, 4.6, (-1, 1), (-2.5, 3), [-1, -g, 0, g, 1], [-2, -1, 0, 1, 2, 3],
                                 ["−1", "−1/√3", "0", "1/√3", "1"], x_label="ξ", y_label="f(ξ)")
        self.add(ax)
        xs = np.linspace(-1, 1, 200)
        self.add(Polygon(*([c2p(-1, 0)] + [c2p(x, f(x)) for x in xs] + [c2p(1, 0)]), stroke_width=0, fill_color=BLUE,
                         fill_opacity=0.10))
        for xq, lo, hi in ((-g, -1, 0), (g, 0, 1)):
            r = Polygon(c2p(lo, 0), c2p(hi, 0), c2p(hi, f(xq)), c2p(lo, f(xq)), stroke_color=ORANGE, stroke_width=2.5,
                        fill_color=ORANGE, fill_opacity=0.12)
            self.add(r, Dot(c2p(xq, f(xq)), color=ORANGE, radius=0.08))
        xs = np.linspace(-1, 1, 200)
        area = Polygon(*([c2p(-1, 0)] + [c2p(x, f(x)) for x in xs] + [c2p(1, 0)]), stroke_width=0, fill_color=BLUE,
                       fill_opacity=0.10)
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([c2p(x, f(x)) for x in xs]),
                 dashed_segment(c2p, -1, 0, 1, 0, MUTED))
        pc = (4.3, -0.1)
        self.add(rounded_panel(pc, 4.6, 4.2))
        self.add(VGroup(
            M("<b>Exact</b> ∫ f dξ", 19, BLUE), M(f"= {exact:.6f}", 19, BLUE),
            M("<b>2-point Gauss</b>", 19, ORANGE), M("1·f(−1/√3) + 1·f(1/√3)", 17, ORANGE), M(f"= {approx:.6f}", 19, ORANGE),
            M("Each orange rectangle has width w<sub>q</sub> = 1", 15, MUTED),
            M("and height f(ξ<sub>q</sub>); the errors cancel", 15, MUTED),
            M("for every polynomial up to degree 3.", 15, MUTED),
        ).arrange(DOWN, buff=0.13).move_to([pc[0], pc[1], 0]))


class HourglassMode(Scene):
    """The Q4 hourglass mode stores no energy under 1-point quadrature (computed)."""

    def construct(self):
        self.camera.background_color = BG
        u, e2, e1 = hourglass()
        self.add(header("The hourglass mode of an under-integrated Q4",
                        f"u<sub>x</sub> = ξη: energy ½u<sup>T</sup>Ku is {0.5 * e2:.3f} with 2×2 Gauss points and "
                        f"{0.5 * e1:.3f} with one point"))
        xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        center, sc = np.array([-2.6, -0.3, 0]), 1.5
        tr = ValueTracker(0.0)

        def quad():
            a = 0.35 * np.sin(tr.get_value())
            P = xy + a * u.reshape(4, 2)
            g = VGroup(Polygon(*[center + sc * np.array([*p, 0]) for p in P], color=BLUE, stroke_width=4,
                               fill_color="#DBEAFE", fill_opacity=0.8))
            for q in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                for r in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
                    g.add(Dot(center + sc * np.array([q + a * q * r, r, 0]), color=ORANGE, radius=0.07))
            g.add(Dot(center, color=ROSE, radius=0.1))
            return g

        self.add(DashedVMobject(Polygon(*[center + sc * np.array([*p, 0]) for p in xy], color=GRID), num_dashes=40))
        self.add(always_redraw(quad))
        pc = np.array([3.9, -0.3, 0])
        self.add(rounded_panel(pc, 5.2, 4.4))
        self.add(VGroup(
            M("<b>Why it is invisible to one point</b>", 19),
            M("ε<sub>xx</sub> ∝ ∂u<sub>x</sub>/∂ξ = η, which is 0 at the centre", 17, INK),
            M("(red dot), the only 1-point Gauss point.", 17, INK),
            M("At the four 2×2 points (orange)", 17, INK),
            M("η = ±1/√3 ≠ 0, so the mode stores energy.", 17, INK),
            M("Zero-energy modes make K singular or", 16, ROSE),
            M("produce spurious buckling modes.", 16, ROSE),
        ).arrange(DOWN, buff=0.14).move_to(pc))
        # same speed; stop at the largest deformation so the final frame (the poster) shows the mode
        self.play(tr.animate.set_value(5.5 * np.pi), run_time=8.25, rate_func=linear)
        self.wait(5.5)  # the side panel has about 45 words


class DofNumberingSpy(Scene):
    def construct(self):
        self.camera.background_color = BG
        K22 = assemble(2, 2)
        Kp, Kr, b1, b2 = spy_data()
        self.add(header("Degrees of freedom, sparsity, and numbering",
                        "Left: a 2×2 mesh and its stiffness pattern. Right: one 10×3 mesh, two DOF orderings"))
        # mesh with node/dof labels (simp88 numbering: column-wise from top-left)
        o, h = np.array([-6.3, 1.6, 0]), 1.0
        for ex in range(2):
            for ey in range(2):
                sq = Square(side_length=h, color=INK, stroke_width=2).move_to(o + np.array([(ex + 0.5) * h, -(ey + 0.5) * h, 0]))
                self.add(sq, M(f"e{ex * 2 + ey + 1}", 14, MUTED).move_to(sq.get_center()))
        for ix in range(3):
            for iy in range(3):
                node = 3 * ix + iy
                p = o + np.array([ix * h, -iy * h, 0])
                self.add(Dot(p, radius=0.05, color=INK),
                         M(f"{2 * node + 1},{2 * node + 2}", 11, BLUE).next_to(p, UR, buff=0.04))
        self.add(VGroup(M("node k carries DOFs", 14, MUTED), M("2k−1 (x) and 2k (y)", 14, MUTED)).arrange(DOWN, buff=0.05).move_to([-5.3, -0.97, 0]))

        def spy(A, center, size, color=INK):
            n = A.shape[0]
            r, c = A.nonzero()
            s = size / n
            g = VGroup(Square(side_length=size, color=GRID, stroke_width=1.5).move_to(center))
            x0, y0 = center[0] - size / 2, center[1] + size / 2
            for i, j in zip(r, c):
                g.add(Square(side_length=s, stroke_width=0, fill_color=color, fill_opacity=1)
                      .move_to([x0 + (j + 0.5) * s, y0 - (i + 0.5) * s, 0]))
            return g

        self.add(spy(K22, np.array([-5.3, -2.35, 0]), 2.0, BLUE),
                 M(f"{K22.nnz} nonzeros of 324", 16, MUTED).move_to([-5.3, -3.55, 0]))
        self.add(spy(Kp, np.array([-0.8, -0.2, 0]), 3.8, ROSE), spy(Kr, np.array([3.9, -0.2, 0]), 3.8, TEAL))
        self.add(M(f"random numbering: bandwidth {b1}", 17, ROSE).move_to([-0.8, 2.0, 0]),
                 M(f"after reverse Cuthill–McKee: bandwidth {b2}", 17, TEAL).move_to([3.9, 2.0, 0]))
        self.add(VGroup(M(f"Same matrix ({Kp.shape[0]} DOFs, {Kp.nnz} nonzeros), different order.", 16, MUTED),
                        M("A banded order keeps the Cholesky factor's fill-in small.", 16, MUTED),
                        TL(r"Each square is a nonzero $K_{ij}$: row $i$ and column $j$ are DOF numbers", 16, INK))
                 .arrange(DOWN, buff=0.1).move_to([1.55, -2.9, 0]))


class RigidBodyModes(Scene):
    """The three zero-energy modes of an unsupported plate, computed as K's null space."""

    def construct(self):
        self.camera.background_color = BG
        nelx, nely = 4, 2
        w, V = rigid_modes(nelx, nely)
        self.add(header("No supports, no unique solution",
                        f"Unsupported 4×2 plate: the smallest eigenvalues of K are {abs(w[0]):.0e}, {abs(w[1]):.0e}, "
                        f"{abs(w[2]):.0e}, then {w[3]:.3f}"))
        # combine the 3 null vectors into translation x, translation y, rotation by projecting known shapes
        nodes = np.array([[ix, -iy] for ix in range(nelx + 1) for iy in range(nely + 1)], float)
        N0 = V[:, :3]
        tx = np.zeros(2 * len(nodes)); tx[0::2] = 1
        ty = np.zeros(2 * len(nodes)); ty[1::2] = 1
        cen = nodes.mean(0)
        rot = np.zeros(2 * len(nodes)); rot[0::2] = -(nodes[:, 1] - cen[1]); rot[1::2] = nodes[:, 0] - cen[0]
        modes = []
        for m in (tx, ty, rot):
            p = N0 @ (N0.T @ m)          # projection onto the computed null space
            modes.append(p / np.abs(p).max())
        errs = [np.linalg.norm(N0 @ (N0.T @ m) - m) / np.linalg.norm(m) for m in (tx, ty, rot)]
        labels = ["translation in x", "translation in y", "rotation"]
        tr = ValueTracker(0.0)
        cur = {"k": 0}
        scale, org = 1.1, np.array([-4.8, 0.9, 0])

        def mesh():
            d = 0.45 * np.sin(tr.get_value()) * modes[cur["k"]].reshape(-1, 2)
            P = nodes + d
            g = VGroup()
            for ex in range(nelx):
                for ey in range(nely):
                    ids = [ex * (nely + 1) + ey + 1, (ex + 1) * (nely + 1) + ey + 1, (ex + 1) * (nely + 1) + ey, ex * (nely + 1) + ey]
                    g.add(Polygon(*[org + scale * np.array([*P[i], 0]) for i in ids], color=BLUE, stroke_width=2.5,
                                  fill_color="#DBEAFE", fill_opacity=0.7))
            return g

        for ex in range(nelx):
            for ey in range(nely):
                self.add(Square(side_length=scale, color=GRID, stroke_width=1).move_to(org + scale * np.array([ex + 0.5, -ey - 0.5, 0])))
        self.add(always_redraw(mesh))
        lab = {"t": labels[0]}
        self.add(always_redraw(lambda: M(f"zero-energy mode: <b>{lab['t']}</b>  (u<sup>T</sup>Ku = 0)", 20, INK)
                               .move_to([-2.6, -2.3, 0])))
        pc = np.array([4.2, -0.2, 0])
        self.add(rounded_panel(pc, 4.6, 4.2))
        self.add(VGroup(
            M("<b>What you see in code</b>", 19),
            M("solving K u = f without supports:", 16, INK),
            M("SingularException or", 16, ROSE), M("PosDefException from Cholesky", 16, ROSE),
            M("Fix: support enough DOFs to stop", 16, INK),
            M("all three motions (2D), six (3D).", 16, INK),
            M(f"The modes shown are projections onto", 14, MUTED),
            M(f"K's computed null space (error &lt; {max(errs):.0e}).", 14, MUTED),
        ).arrange(DOWN, buff=0.13).move_to(pc))
        for k in range(3):
            cur["k"], lab["t"] = k, labels[k]
            tr.set_value(0)
            self.play(tr.animate.set_value(2 * np.pi), run_time=2.4, rate_func=linear)
            self.wait(0.9)  # hold each mode's label at rest
        # end displaced, so the final frame (the poster) shows the rotation against the grey reference grid
        self.play(tr.animate.set_value(np.pi / 2), run_time=0.6)
        self.wait(3.0)


class BCSpectrum(Scene):
    """Spectrum of a Dirichlet-modified K with 1 vs the mean diagonal on constrained rows (E = 1e4)."""

    def construct(self):
        self.camera.background_color = BG
        E = 1e4
        s = bc_spectrum()
        free = E * s["free"]
        md = E * s["mean_diag"]
        one = np.sort(np.concatenate([free, np.ones(s["nfixed"])]))
        mean = np.sort(np.concatenate([free, np.full(s["nfixed"], md)]))
        self.add(header("What the diagonal value on constrained rows does",
                        f"12×6 cantilever, E = 10⁴: eigenvalues of K after zeroing the {s['nfixed']} constrained rows and columns"))
        lo, hi = 0, np.log10(one.max()) + 0.3
        c2p, ax = make_plot_axes((-5.6, -2.2), 8.0, 4.4, (0, len(one)), (lo - 0.3, hi),
                                 [0, 50, 100, 150], [0, 1, 2, 3, 4, 5], None, ["1", "10", "10²", "10³", "10⁴", "10⁵"],
                                 x_label="eigenvalue index (sorted)", y_label="eigenvalue")
        self.add(ax)
        for vals, col, special in ((one, ROSE, 1.0), (mean, TEAL, md)):
            for i, v in enumerate(vals):
                isd = np.isclose(v, special) and not np.any(np.isclose(free, v))
                if isd:
                    self.add(Dot(c2p(i, np.log10(v)), radius=0.07, color=col))
                elif col == TEAL:
                    self.add(Dot(c2p(i, np.log10(v)), radius=0.045, color=MUTED, fill_opacity=0.45))
        k1 = one.max() / one.min()
        k2 = mean.max() / mean.min()
        kf = free.max() / free.min()
        pc = np.array([4.75, -0.1, 0])
        self.add(rounded_panel(pc, 3.9, 4.3))
        self.add(VGroup(
            M("<b>Condition number</b>", 19),
            M(f"free DOFs only: {kf:,.0f}", 16, INK),
            M(f"1 on the diagonal: {k1:,.0f}", 16, ROSE),
            M(f"mean diagonal ({md:,.0f}): {k2:,.0f}", 16, TEAL),
            M("A value of 1 is tiny next to", 15, MUTED), M("stiffness in real units, so it", 15, MUTED),
            M("becomes a spurious smallest", 15, MUTED), M("eigenvalue and slows CG; the", 15, MUTED),
            M("mean diagonal hides inside the", 15, MUTED), M("physical spectrum.", 15, MUTED),
        ).arrange(DOWN, buff=0.1).move_to(pc))
        self.add(legend_block([legend_row("physical eigenvalues (free DOFs)", MUTED, font_size=15),
                               legend_row("14 spurious eigenvalues, diagonal = 1", ROSE, font_size=15),
                               legend_row("14 spurious eigenvalues, diagonal = mean", TEAL, font_size=15)], (-1.0, -0.6)))


# ---------------------------------------------------------------------------
# Review follow-up, round 2: assembly scatter, 2-DOF energy bowl, a real FE solution,
# mesh refinement. Data: fea_data.py.
# ---------------------------------------------------------------------------
from fea_data import refinement  # noqa: E402


def _heat(v):
    """Sequential map (light yellow -> orange -> dark purple) for fields in [0, 1]."""
    stops = [ManimColor("#FFF7BC"), ManimColor("#FDAE61"), ManimColor("#D7301F"), ManimColor("#5B1A6B")]
    v = float(np.clip(v, 0, 1)) * (len(stops) - 1)
    k = min(int(v), len(stops) - 2)
    return interpolate_color(stops[k], stops[k + 1], v - k)


def _colorbar(center, height, vmax, label, ticks, fmt="{:g}"):
    n = 40
    g = VGroup()
    for i in range(n):
        g.add(Rectangle(width=0.22, height=height / n, stroke_width=0, fill_color=_heat((i + 0.5) / n), fill_opacity=1)
              .move_to([center[0], center[1] - height / 2 + (i + 0.5) * height / n, 0]))
    for t in ticks:
        y = center[1] - height / 2 + t / vmax * height
        g.add(M(fmt.format(t), 12, MUTED).move_to([center[0] + 0.45, y, 0]))
    g.add(M(label, 13, INK).move_to([center[0], center[1] + height / 2 + 0.25, 0]))
    return g


class AssemblyScatter(Scene):
    """Element blocks scattered into the global matrix through the connectivity table."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Assembly is a scatter-add through the connectivity table",
                      "Local entry (a, b) of element e goes to global entry (dof[e][a], dof[e][b]); overlaps add")
        self.add(head)
        # --- Part 1: the two-element bar --------------------------------------------------------
        cols = {1: BLUE, 2: ORANGE}
        table = VGroup(M("<b>element → global DOFs</b>", 16),
                       M("1 → [1, 2]", 16, BLUE), M("2 → [2, 3]", 16, ORANGE)).arrange(DOWN, buff=0.15).move_to([-4.6, 1.2, 0])
        cs = 0.95
        gc = np.array([2.6, 0.1, 0])
        gpos = lambda r, c: gc + np.array([(c - 1) * cs, (1 - r) * cs, 0])
        grid = VGroup(*[Square(cs * 0.94, stroke_color=GRID, stroke_width=1.5).move_to(gpos(r, c)) for r in range(3) for c in range(3)])
        glabels = VGroup(*[M(f"{i + 1}", 15, MUTED).move_to(gpos(i, -1) + LEFT * 0.1) for i in range(3)],
                         *[M(f"{i + 1}", 15, MUTED).move_to(gpos(3, i) + UP * 0.1) for i in range(3)])
        gtitle = T("global K (3×3)", 18, INK, BOLD).move_to(gc + UP * 1.85)
        self.play(FadeIn(table), run_time=0.6)
        self.play(FadeIn(grid), FadeIn(glabels), FadeIn(gtitle), run_time=0.7)
        vals = [[1, -1], [-1, 1]]
        acc = np.zeros((3, 3))
        texts = {}
        for e, dofs in ((1, [0, 1]), (2, [1, 2])):
            lc = np.array([-4.6, -1.0, 0])
            local = VGroup()
            for a in range(2):
                for b in range(2):
                    sq = Square(cs * 0.94, stroke_color=cols[e], fill_color=cols[e], fill_opacity=0.15).move_to(lc + [(b - 0.5) * cs, (0.5 - a) * cs, 0])
                    local.add(VGroup(sq, TX(str(vals[a][b]), 22, cols[e]).move_to(sq)))
            ltitle = M(f"element {e} stiffness (local 2×2)", 16, cols[e], BOLD).next_to(local, UP, buff=0.2)
            self.play(table[e].animate.scale(1.15), run_time=0.4)
            self.play(FadeIn(local), FadeIn(ltitle), run_time=0.5)
            moves, news = [], []
            for a in range(2):
                for b in range(2):
                    r, c = dofs[a], dofs[b]
                    acc[r, c] += vals[a][b]
                    moves.append(local[2 * a + b].animate.move_to(gpos(r, c)))
            self.play(*moves, run_time=1.2)
            for a in range(2):
                for b in range(2):
                    r, c = dofs[a], dofs[b]
                    if (r, c) in texts:
                        old = texts[(r, c)]
                        summ = TX(f"{int(acc[r, c] - vals[a][b])}+{vals[a][b]}", 22, PURPLE).move_to(gpos(r, c))
                        self.play(FadeOut(old), FadeOut(local[2 * a + b][1]), FadeIn(summ), run_time=0.6)
                        self.wait(1.9)  # let the reader see the sum before it collapses
                        tot = VGroup(Square(cs * 0.94, stroke_color=PURPLE, fill_color=PURPLE, fill_opacity=0.15).move_to(gpos(r, c)),
                                     TX(str(int(acc[r, c])), 22, PURPLE).move_to(gpos(r, c)))
                        self.play(FadeOut(local[2 * a + b][0]), ReplacementTransform(summ, tot), run_time=0.8)
                        texts[(r, c)] = tot
                    else:
                        texts[(r, c)] = local[2 * a + b]
            self.play(FadeOut(ltitle), run_time=0.2)
            self.play(table[e].animate.scale(1 / 1.15), run_time=0.3)
        zeros = VGroup(*[TX("0", 22, MUTED).move_to(gpos(r, c)) for r, c in ((0, 2), (2, 0))])
        self.play(FadeIn(zeros), run_time=0.4)
        self.wait(2.5)
        part1 = VGroup(table, grid, glabels, gtitle, zeros, *texts.values())
        self.play(FadeOut(part1), run_time=0.6)

        # --- Part 2: a 2×2 Q4 mesh, 9 nodes, 18 DOFs -------------------------------------------------
        nelx = nely = 2
        node = lambda i, j: (nely + 1) * i + j
        ecol = [BLUE, ORANGE, TEAL, PURPLE]
        mo, h = np.array([-5.6, -1.6, 0]), 1.5
        mesh = VGroup()
        elems = []
        for i in range(nelx):
            for j in range(nely):
                n = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
                elems.append(n)
                corners = [mo + np.array([ii * h, jj * h, 0]) for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
                mesh.add(Polygon(*corners, stroke_color=INK, stroke_width=2, fill_opacity=0))
        nlab = VGroup()
        for i in range(nelx + 1):
            for j in range(nely + 1):
                p = mo + np.array([i * h, j * h, 0])
                nlab.add(Dot(p, radius=0.06, color=INK), M(f"{node(i, j) + 1}", 13, MUTED).move_to(p + np.array([-0.18, 0.18, 0])))
        mtitle = M("2×2 Q4 mesh: node n has DOFs 2n−1 (x), 2n (y)", 15, INK).move_to([-4.1, 2.25, 0])
        nd = 18
        sc = 0.235
        so = np.array([0.2, 1.95, 0])
        spos = lambda r, c: so + np.array([c * sc, -r * sc, 0])
        frame = Rectangle(width=nd * sc, height=nd * sc, stroke_color=GRID, stroke_width=1.5).move_to(spos(8.5, 8.5))
        stitle = T("global K (18×18)", 18, INK, BOLD).next_to(frame, UP, buff=0.12)
        self.play(FadeIn(mesh), FadeIn(nlab), FadeIn(mtitle), run_time=0.6)
        self.play(FadeIn(frame), FadeIn(stitle), run_time=0.6)
        count = np.zeros((nd, nd), int)
        cells = {}
        info = M(" ", 15)
        for e, n in enumerate(elems):
            dofs = [d for a in n for d in (2 * a, 2 * a + 1)]
            hl = mesh[e].copy().set_fill(ecol[e], 0.35)
            new_info = M(f"element {e + 1}: nodes {[a + 1 for a in n]} → DOFs {[d + 1 for d in dofs]}", 14, ecol[e]).move_to([0, -3.3, 0])
            self.play(FadeIn(hl), run_time=0.3)
            self.play(ReplacementTransform(info, new_info), run_time=0.4)
            info = new_info
            anims = []
            for r in dofs:
                for c in dofs:
                    count[r, c] += 1
                    sq = Square(sc * 0.92, stroke_width=0, fill_color=ecol[e], fill_opacity=0.55).move_to(spos(r, c))
                    if (r, c) in cells:
                        sq.set_fill(INK, 0.85)          # shared entry: two or more elements add here
                    cells[(r, c)] = sq
                    anims.append(FadeIn(sq, scale=1.4))
            self.play(LaggedStart(*anims, lag_ratio=0.004), run_time=1.0)
            self.play(FadeOut(hl), run_time=0.2)
            self.wait(3.0)  # read the element's DOF list before it is replaced
        nnz = int((count > 0).sum())
        shared = int((count > 1).sum())
        summary = M(f"{nnz} of {nd * nd} entries are nonzero; {shared} (dark) receive contributions from two or more elements",
                    14, INK).move_to([0, -3.3, 0])
        self.play(ReplacementTransform(info, summary), run_time=0.8)
        self.wait(7.0)


class EnergyBowl2D(Scene):
    """Potential-energy contours for two free DOFs; stiffening raises the minimum, so compliance drops."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Equilibrium is the bottom of the energy bowl",
                        "Bar of the assembly figure, u<sub>1</sub> = 0 clamped, load f<sub>3</sub> = 1 on node 3; Π(u) = ½ uᵀKu − fᵀu"))
        f = np.array([0.0, 1.0])
        levels = [-0.95, -0.8, -0.6, -0.3, 0.0, 0.4]
        lcols = [interpolate_color(ManimColor(BLUE), ManimColor("#BFDBFE"), t) for t in np.linspace(0, 1, len(levels))]

        def panel(cx, k1, k2, title, old=None):
            K = np.array([[k1 + k2, -k2], [-k2, k2]])
            us = np.linalg.solve(K, f)
            Ps = -0.5 * f @ us
            c2p, ax = make_plot_axes((cx - 2.3, -2.3), 4.3, 4.05, (-1.2, 3.2), (-0.8, 4.6), [-1, 0, 1, 2, 3], [0, 1, 2, 3, 4],
                                     None, None, x_label="u<sub>2</sub>", y_label="u<sub>3</sub>", tick_font=13, label_font=16)
            g = VGroup(ax)
            w, V = np.linalg.eigh(K)
            for L, col in zip(levels, lcols):
                if L <= Ps:
                    continue
                t = np.linspace(0, 2 * np.pi, 160)
                q = 2 * (L - Ps)
                pts = [us + V @ np.array([np.sqrt(q / w[0]) * np.cos(a), np.sqrt(q / w[1]) * np.sin(a)]) for a in t]
                g.add(VMobject(color=col, stroke_width=2.6).set_points_as_corners([c2p(*p) for p in pts]))
            g.add(Dot(c2p(*us), radius=0.08, color=ORANGE))
            ul = M(f"u* = ({us[0]:g}, {us[1]:g})", 15, ORANGE, BOLD).next_to(c2p(*us), RIGHT, buff=0.15)
            g.add(BackgroundRectangle(ul, color=BG, fill_opacity=0.9, buff=0.04), ul)
            g.add(M(f"Π* = {Ps:g} = −c/2,  c = {f @ us:g}".replace("= -", "= −"), 15, ORANGE).move_to([cx, 2.05, 0]))
            g.add(M(title, 17, INK, BOLD).move_to([cx, 2.45, 0]))
            if old is not None:
                P_old = 0.5 * old @ K @ old - f @ old
                g.add(Circle(radius=0.09, color=MUTED, stroke_width=3).move_to(c2p(*old)))
                ol = M(f"old u*: Π = {P_old:g} here".replace("-", "−"), 14, MUTED).next_to(c2p(*old), UP, buff=0.15).shift(RIGHT * 0.5)
                g.add(BackgroundRectangle(ol, color=BG, fill_opacity=0.9, buff=0.04), ol)
            return g, us, Ps

        gl, us1, P1 = panel(-3.4, 1.0, 1.0, "both elements k = 1")
        gr, us2, P2 = panel(3.4, 1.0, 2.0, "element 2 stiffened to k = 2", old=us1)
        self.add(gl, gr)
        self.add(legend_block([legend_row("contours Π = −0.95, −0.8, −0.6, −0.3, 0, 0.4 (dark to light)", BLUE, font_size=13)],
                              (0, -3.25)))
        self.add(M("Stiffening adds ½ uᵀΔKu ≥ 0 to Π, so "
                   f"Π* rises from {P1:g} to {P2:g} and c = −2Π* drops from {-2 * P1:g} to {-2 * P2:g}.".replace(" -", " −"),
                   14, INK).move_to([0, -3.65, 0]))


def _cantilever_solution():
    """The listing problem solved by TopOpt.jl (cantilever_solution_data.jl), in the listing's node order."""
    d = _load("cantilever_solution.json")
    nelx, nely = d["nelx"], d["nely"]
    node = lambda i, j: (nely + 1) * i + j
    conn = np.array([[2 * a + k for a in (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)) for k in (0, 1)]
                     for i in range(nelx) for j in range(nely)])
    xy = np.array([[i, j] for i in range(nelx + 1) for j in range(nely + 1)], float)
    return dict(u=np.array(d["u"]), xy=xy, conn=conn, vm=np.array(d["vm"]), c=d["c"])


class CantileverSolution(Scene):
    """Displacement and von Mises stress of the chapter's 60×30 listing problem."""

    def construct(self):
        self.camera.background_color = BG
        s = _cantilever_solution()
        u, xy, conn, vm = s["u"], s["xy"], s["conn"], s["vm"]
        nelx, nely = 60, 30
        self.add(header("What solving Ku = f produces",
                        f"The 60×30 cantilever of the plain-Julia listing (E = 1, ν = 0.3, plane stress, unit load); compliance {s['c']:.3f}"))
        disp = np.hypot(u[0::2], u[1::2])
        umax = disp.max()
        scale = 6.0 / umax                              # largest displacement drawn as 10% of the length
        cell = 5.2 / nelx

        def draw(cx, values, vmax, deformed):
            g = VGroup()
            o = np.array([cx - 2.6, -1.35, 0])
            for e, dofs in enumerate(conn):
                nodes = dofs[0::2] // 2
                p = xy[nodes] + (scale * u[dofs].reshape(4, 2) if deformed else 0)
                g.add(Polygon(*[o + np.array([q[0] * cell, q[1] * cell, 0]) for q in p], stroke_width=0.3,
                              stroke_color=WHITE, fill_color=_heat(values[e] / vmax), fill_opacity=1))
            return g, o

        dvals = np.array([disp[d[0::2] // 2].mean() for d in conn])
        gl, ol = draw(-3.45, dvals, umax, True)
        outline = Rectangle(width=nelx * cell, height=nely * cell, stroke_color=MUTED, stroke_width=1.5).move_to(ol + np.array([nelx * cell / 2, nely * cell / 2, 0]))
        self.add(DashedVMobject(outline, num_dashes=60), gl)
        self.add(M(f"displacement magnitude |u| on the deformed mesh (×{scale:.2f})", 15, INK, BOLD).move_to([-3.45, 2.2, 0]))
        self.add(_colorbar([-0.45, 0.0], 2.6, umax, "|u|", [0, 10, 20, 30], "{:g}"))
        vflat = vm.ravel()                               # element order matches conn (i outer, j inner)
        vcap = 0.3
        gr, orr = draw(3.15, np.minimum(vflat, vcap), vcap, False)
        self.add(gr)
        self.add(M("von Mises stress at element centres", 15, INK, BOLD).move_to([3.15, 2.2, 0]))
        self.add(_colorbar([6.15, 0.0], 2.6, vcap, "σ<sub>vM</sub>", [0, 0.1, 0.2, 0.3], "{:g}"))
        # supports and load
        for g_o in (ol, orr):
            self.add(Line(g_o + np.array([-0.05, 0, 0]), g_o + np.array([-0.05, nely * cell, 0]), color=INK, stroke_width=5))
        pl = orr + np.array([nelx * cell, nely // 2 * cell, 0])
        self.add(arrow(pl + UP * 0.7, pl, color=ORANGE, stroke_width=4, tip_length=0.14))
        tip = ol + np.array([nelx * cell, nely // 2 * cell, 0]) + scale * cell * np.array([*u[2 * ((nely + 1) * nelx + nely // 2):][:2], 0])
        self.add(arrow(tip + UP * 0.7, tip, color=ORANGE, stroke_width=4, tip_length=0.14))
        ie, je = np.unravel_index(np.argmax(vm), vm.shape)
        self.add(VGroup(
            M(f"Largest displacement {umax:.1f}, at the loaded right edge (with a unit load, c equals the load-point deflection).", 14, MUTED),
            M("Stress peaks in the top and bottom fibres at the clamp (bending) and at the point load, where it is singular;", 14, MUTED),
            M(f"the colour scale stops at {vcap:g} (peak element value {vm.max():.2f}, element ({ie + 1}, {je + 1})).", 14, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([0, -2.85, 0]))


class MeshRefinement(Scene):
    """Tip deflection of a clamped beam converging under mesh refinement, with the shear-locking coarse meshes."""

    def construct(self):
        self.camera.background_color = BG
        runs, beam = refinement()
        self.add(header("Refining the mesh: the answer converges",
                        "Clamped 4×1 plane-stress beam (E = 1, ν = 0.3), uniform end shear of total 1; Q4 elements"))
        tips = [r["tip"] for r in runs]
        c2p, ax = make_plot_axes((1.0, -1.95), 5.4, 3.9, (1, 4.2), (150, 290), [1, 2, 3, 4], [150, 200, 250, 290],
                                 ["10", "10²", "10³", "10⁴"], None, x_label="number of DOFs (log scale)", y_label="tip deflection",
                                 tick_font=13, label_font=16)
        self.add(ax)
        ref = DashedLine(c2p(1, beam["timoshenko"]), c2p(4.2, beam["timoshenko"]), color=TEAL, stroke_width=2.5)
        self.add(ref, M(f"Timoshenko beam theory {beam['timoshenko']:.1f}", 13, TEAL).next_to(c2p(1.05, beam["timoshenko"]), UP, buff=0.08, aligned_edge=LEFT)
                 .shift(RIGHT * 0.1))
        self.add(DashedLine(c2p(1, beam["euler"]), c2p(4.2, beam["euler"]), color=MUTED, stroke_width=2),
                 M(f"Euler–Bernoulli {beam['euler']:.0f}", 13, MUTED).next_to(c2p(4.2, beam["euler"]), DOWN, buff=0.08, aligned_edge=RIGHT))
        mesh_g = VGroup()
        pts = []
        label = M(" ", 15)
        for k, r in enumerate(runs):
            nelx, nely, u = r["nelx"], r["nely"], r["u"]
            h = 5.6 / nelx
            o = np.array([-6.4, -0.3, 0])
            scale = 1.1 / 268.0                       # same drawing scale for every mesh
            g = VGroup()
            node = lambda i, j: (nely + 1) * i + j
            for i in range(nelx):
                for j in range(nely):
                    ns = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
                    ps = [o + np.array([ii * h, jj * h, 0]) + 1.4 * scale * np.array([u[2 * n], u[2 * n + 1], 0]) * 1.0
                          for n, (ii, jj) in zip(ns, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))]
                    g.add(Polygon(*ps, stroke_color=INK if nelx <= 32 else BLUE, stroke_width=1.2 if nelx <= 32 else 0.25,
                                  fill_color=BLUE, fill_opacity=0.18))
            p = c2p(np.log10(r["ndof"]), r["tip"])
            dot = Dot(p, radius=0.07, color=ORANGE)
            new_label = M(f"{nelx}×{nely} elements, {r['ndof']:,} DOFs: tip deflection {r['tip']:.1f}", 15, ORANGE).move_to([-3.6, 2.15, 0])
            anims = [FadeIn(g), FadeIn(dot), ReplacementTransform(label, new_label)]
            if mesh_g:
                anims.append(FadeOut(mesh_g))
            if pts:
                anims.append(Create(Line(pts[-1], p, color=ORANGE, stroke_width=3)))
            self.play(*anims, run_time=0.9)
            mesh_g, label = g, new_label
            pts.append(p)
            self.wait(2.6)
        fine = runs[-1]["tip"] + (runs[-1]["tip"] - runs[-2]["tip"]) / 3
        self.add(M(f"The coarse meshes are far too stiff (one element through the depth: {tips[0]:.0f}, {100 * (1 - tips[0] / fine):.0f}% low):",
                   14, INK).move_to([0, -3.3, 0]))
        self.add(M(f"Q4 elements lock in bending. The error falls by a factor approaching 4 per halving of h (Richardson estimate of the limit: {fine:.1f}).",
                   14, INK).move_to([0, -3.65, 0]))
        self.wait(13.0)  # two long lines (about 40 words) before the loop restarts


class MeshRefinementStatic(Scene):
    """MeshRefinement as one diagram: the first four deformed meshes and the convergence plot."""

    def construct(self):
        self.camera.background_color = BG
        runs, beam = refinement()
        tips = [r["tip"] for r in runs]
        meshes = Group()
        for k, r in enumerate(runs[:4]):
            nelx, nely, u = r["nelx"], r["nely"], r["u"]
            h = 3.4 / nelx
            o = np.array([(k % 2) * 4.0, -(k // 2) * 2.0, 0])
            scale = 1.1 / 268.0 * 3.4 / 5.6
            g = VGroup()
            node = lambda i, j: (nely + 1) * i + j
            for i in range(nelx):
                for j in range(nely):
                    ns = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
                    ps = [o + np.array([ii * h, jj * h, 0]) + 1.4 * scale * np.array([u[2 * n], u[2 * n + 1], 0])
                          for n, (ii, jj) in zip(ns, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))]
                    g.add(Polygon(*ps, stroke_color=INK, stroke_width=1.2, fill_color=BLUE, fill_opacity=0.18))
            lab = M(f"{nelx}×{nely}: tip {r['tip']:.1f}", 20, ORANGE, BOLD).next_to(o + np.array([1.7, 0.85, 0]), UP, buff=0.12)
            meshes.add(g, lab)
        c2p, ax = make_plot_axes((0, 0), 6.0, 4.2, (1, 4.2), (150, 290), [1, 2, 3, 4], [150, 200, 250, 290],
                                 ["10", "10²", "10³", "10⁴"], None, x_label="number of DOFs (log scale)", y_label="tip deflection",
                                 tick_font=18, label_font=20)
        plot = VGroup(ax)
        plot.add(DashedLine(c2p(1, beam["timoshenko"]), c2p(4.2, beam["timoshenko"]), color=TEAL, stroke_width=2.5),
                 M(f"Timoshenko beam theory {beam['timoshenko']:.1f}", 18, TEAL).next_to(c2p(1.05, beam["timoshenko"]), UP, buff=0.08, aligned_edge=LEFT).shift(RIGHT * 0.1),
                 DashedLine(c2p(1, beam["euler"]), c2p(4.2, beam["euler"]), color=MUTED, stroke_width=2),
                 M(f"Euler–Bernoulli {beam['euler']:.0f}", 18, MUTED).next_to(c2p(4.2, beam["euler"]), DOWN, buff=0.08, aligned_edge=RIGHT))
        pts = [c2p(np.log10(r["ndof"]), r["tip"]) for r in runs]
        plot.add(VMobject(stroke_color=ORANGE, stroke_width=3).set_points_as_corners(pts), *[Dot(p, radius=0.07, color=ORANGE) for p in pts])
        plot.next_to(meshes, RIGHT, buff=0.9)
        fine = runs[-1]["tip"] + (runs[-1]["tip"] - runs[-2]["tip"]) / 3
        note = VGroup(
            M(f"The coarse meshes are far too stiff (one element through the depth: {tips[0]:.0f}, {100 * (1 - tips[0] / fine):.0f}% low):", 19, INK),
            M("Q4 elements lock in bending. The error falls by a factor approaching 4 per halving of h", 19, INK),
            M(f"(Richardson estimate of the limit: {fine:.1f}). Finest mesh: {runs[-1]['nelx']}×{runs[-1]['nely']}, tip {tips[-1]:.1f}.", 19, INK),
        ).arrange(DOWN, buff=0.1)
        body = Group(meshes, plot)
        note.next_to(body, DOWN, buff=0.45)
        head = header("Refining the mesh: the answer converges",
                      "Clamped 4×1 plane-stress beam (E = 1, ν = 0.3), uniform end shear of total 1; Q4 elements")
        head.next_to(body, UP, buff=0.35)
        allg = Group(head, body, note)
        allg.scale(min(config.frame_width / (allg.width + 0.4), config.frame_height / (allg.height + 0.4))).move_to(ORIGIN)
        self.add(allg)


class GalerkinProjection(Scene):
    """The Galerkin solution as an energy projection; compliance converges from below (TopOpt.jl)."""

    def construct(self):
        import json

        self.camera.background_color = BG
        d = json.loads((Path(__file__).resolve().parent / "julia_out" / "galerkin.json").read_text())
        head = header(
            "The finite-element solution is the best fit in energy, so the model is too stiff",
            "Galerkin's method projects the exact solution onto the finite-element space; the error is orthogonal to it",
        )
        # left: projection picture
        left = rounded_panel([-3.75, -0.55], 6.3, 5.75)
        p0 = np.array([-6.3, -2.9, 0])
        a = np.array([3.9, 0.0, 0])
        b = np.array([1.4, 1.0, 0])
        plane = Polygon(p0, p0 + a, p0 + a + b, p0 + b, fill_color="#DBEAFE", fill_opacity=0.8,
                        stroke_color=BLUE, stroke_width=2.5)
        tv = M("V<sub>h</sub>: displacements the mesh can represent", 15, BLUE).move_to([-3.75, -3.17, 0])
        o = p0 + 0.2 * a + 0.3 * b
        uh = p0 + 0.7 * a + 0.55 * b
        u = uh + np.array([0, 2.75, 0])
        vec_u = Arrow(o, u, buff=0, color=INK, stroke_width=5, max_tip_length_to_length_ratio=0.08)
        vec_uh = Arrow(o, uh, buff=0, color=BLUE, stroke_width=5, max_tip_length_to_length_ratio=0.1)
        err = DashedLine(uh, u, color=ROSE, stroke_width=4, dash_length=0.1)
        ra = VGroup(Line(uh + np.array([0, 0.28, 0]), uh + np.array([0.28, 0.28, 0]), color=ROSE, stroke_width=2.5),
                    Line(uh + np.array([0.28, 0.28, 0]), uh + np.array([0.28, 0.0, 0]), color=ROSE, stroke_width=2.5))
        tu = M("exact u", 19, INK).next_to(u, UP, buff=0.1)
        tuh = M("u<sub>h</sub>", 19, BLUE).next_to(uh, DR, buff=0.06)
        te = M("error u − u<sub>h</sub>", 18, ROSE).next_to(err, RIGHT, buff=0.12)
        eqs = VGroup(
            M("a(u − u<sub>h</sub>, v<sub>h</sub>) = 0 for every v<sub>h</sub> in V<sub>h</sub>", 17, INK),
            M("‖u‖²<sub>E</sub> = ‖u<sub>h</sub>‖²<sub>E</sub> + ‖u − u<sub>h</sub>‖²<sub>E</sub>   (Pythagoras)", 17, INK),
            M("compliance:  c = c<sub>h</sub> + ‖u − u<sub>h</sub>‖²<sub>E</sub>  ≥  c<sub>h</sub>", 17, ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([-3.75, 1.55, 0])
        if eqs.width > 5.9:
            eqs.scale_to_fit_width(5.9)

        # right: computed convergence
        right = rounded_panel([3.2, -0.55], 7.4, 5.75)
        runs = d["runs"]
        ns = np.array([r["n_through_depth"] for r in runs], dtype=float)
        err_rel = np.array([1 - r["ratio"] for r in runs])
        lx = np.log2(ns)
        ly = np.log10(err_rel)
        c2p, ax = make_plot_axes(
            (0.85, -2.65), 3.75, 4.1, (0, 5), (-3.5, 0),
            [0, 1, 2, 3, 4, 5], [-3, -2, -1, 0],
            xtick_labels=["1", "2", "4", "8", "16", "32"], ytick_labels=["10⁻³", "10⁻²", "10⁻¹", "1"],
            x_label="elements through the depth", y_label="(c − c<sub>h</sub>) / c", y_label_buff=0.9,
        )
        line = _poly([c2p(x, y) for x, y in zip(lx, ly)], ORANGE)
        dots = VGroup(*[Dot(c2p(x, y), radius=0.06, color=ORANGE) for x, y in zip(lx, ly)])
        # slope reference: error ∝ h², i.e. −2 log10(2) per halving
        s0x, s0y = 2.6, -1.35
        tri = VGroup(
            Line(c2p(s0x, s0y), c2p(s0x + 1, s0y), color=MUTED, stroke_width=2),
            Line(c2p(s0x + 1, s0y), c2p(s0x + 1, s0y - 2 * np.log10(2)), color=MUTED, stroke_width=2),
            Line(c2p(s0x, s0y), c2p(s0x + 1, s0y - 2 * np.log10(2)), color=MUTED, stroke_width=2),
        )
        tt = M("÷4 per halving: O(h²)", 15, MUTED).next_to(tri, UP, buff=0.08)
        rows = [M("elements → c<sub>h</sub> / c", 16, INK, BOLD)] + [
            M(f"{int(r['n_through_depth']):>2d}  →  {r['ratio']:.4f}", 16, INK) for r in runs
        ]
        table = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([5.85, -0.45, 0])
        cap = M(f"pure bending of a 4 × 1 beam, exact c = M²L/(EI) = {d['c_exact']:g}; Q4, plane stress, TopOpt.jl", 15, MUTED)
        if cap.width > 7.0:
            cap.scale_to_fit_width(7.0)
        cap.move_to([3.2, 1.95, 0])
        self.add(head, left, plane, tv, vec_u, vec_uh, err, ra, tu, tuh, te, eqs, right, ax, line, dots, tri, tt,
                 table, cap)


def _poly(points, color, width=4.2):
    return VMobject(color=color, stroke_width=width).set_points_as_corners([np.asarray(p) for p in points])


# --------------------------------------------------------------------------
# Weak form, Galerkin tests, quadrature exactness, convergence rates
# --------------------------------------------------------------------------
_JOUT = Path(__file__).resolve().parent / "julia_out"


def _load(name):
    import json

    return json.loads((_JOUT / name).read_text())


def _tl_lines(lines, size=18, color=INK, buff=0.12):
    return VGroup(*[TL(s, size, color) for s in lines]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


def _hatch_wall(x, y0, y1, side=-1, color=INK):
    g = VGroup(Line([x, y0, 0], [x, y1, 0], color=color, stroke_width=3))
    n = int((y1 - y0) / 0.16)
    for k in range(n + 1):
        y = y0 + k * (y1 - y0) / n
        g.add(Line([x, y, 0], [x + side * 0.16, y - 0.13, 0], color=color, stroke_width=1.6))
    return g


class BoundaryTerm(Scene):
    """Where the conditions on the test function come from: the two boundary terms of the bar."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Integration by parts leaves one boundary term at each end",
                      TL(r"The test function must vanish where the force is an unknown reaction", 20, MUTED))
        eq = TX(r"\int_0^L EA\,u'\,v'\,dx\;-\;\Bigl[EA\,u'\,v\Bigr]_0^L\;=\;\int_0^L q\,v\,dx", 26).move_to([0, 2.05, 0])
        x0, x1, yb = -4.3, 4.3, 1.0
        bar = Rectangle(width=x1 - x0, height=0.34, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE,
                        stroke_width=2.5).move_to([(x0 + x1) / 2, yb, 0])
        wall = _hatch_wall(x0, yb - 0.55, yb + 0.55)
        qarrows = VGroup(*[arrow([x, yb + 0.42, 0], [x + 0.32, yb + 0.42, 0], color=AXIS, stroke_width=2.2,
                                 tip_length=0.09) for x in np.linspace(x0 + 0.5, x1 - 0.9, 9)])
        qlab = TL(r"$q$", 20, MUTED).next_to(qarrows, RIGHT, buff=0.12)
        F = arrow([x1, yb, 0], [x1 + 1.0, yb, 0], color=ORANGE, stroke_width=5, tip_length=0.18)
        Flab = TL(r"$F$", 22, ORANGE).next_to(F, UP, buff=0.06)
        R = arrow([x0 - 0.05, yb, 0], [x0 - 1.05, yb, 0], color=ROSE, stroke_width=5, tip_length=0.18)
        Rlab = TL(r"$R$\,?", 22, ROSE).next_to(R, UP, buff=0.06)
        # a test function below the bar: v(0) = 0, v(L) free
        xs = np.linspace(0, 1, 80)
        vy = 0.55 * np.sin(2.2 * xs) + 0.25 * xs
        base = -0.05
        vcurve = VMobject(color=PURPLE, stroke_width=4).set_points_smoothly(
            [[x0 + (x1 - x0) * t, base + y - 0.4, 0] for t, y in zip(xs, vy)])
        vaxis = DashedLine([x0, base - 0.4, 0], [x1, base - 0.4, 0], color=GRID, stroke_width=1.5, dash_length=0.08)
        v0 = Dot([x0, base - 0.4, 0], radius=0.07, color=ROSE)
        vL = Dot(vcurve.get_end(), radius=0.07, color=ORANGE)
        vlab = TL(r"a test function $v$: $v(0)=0$, $v(L)$ anything", 17, PURPLE).move_to([0.2, base - 0.72, 0])
        # the two panels
        pl = rounded_panel([-3.55, -2.45], 6.6, 2.05, stroke=ROSE)
        pr = rounded_panel([3.55, -2.45], 6.6, 2.05, stroke=ORANGE)
        tl = VGroup(TL(r"\textbf{At the support, $x=0$}", 19, ROSE),
                    _tl_lines([r"$EA\,u'(0)$ is the reaction: unknown before the solve",
                               r"so require $v(0)=0$: the term drops out",
                               r"\emph{essential} condition: put into the trial space, $u(0)=0$"], 16)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(pl)
        tr = VGroup(TL(r"\textbf{At the loaded end, $x=L$}", 19, ORANGE),
                    _tl_lines([r"$EA\,u'(L)=F$ is known",
                               r"the term becomes the load $F\,v(L)$; $v(L)$ stays free",
                               r"\emph{natural} condition: the weak form recovers it"], 16)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(pr)
        for t, p in ((tl, pl), (tr, pr)):
            if t.width > p.width - 0.35:
                t.scale_to_fit_width(p.width - 0.35)
        self.add(head, eq, bar, wall, qarrows, qlab, F, Flab, R, Rlab, vaxis, vcurve, v0, vL, vlab, pl, pr, tl, tr)


class WeakStrongLoop(Scene):
    """Strong form ⇄ weak form → Galerkin form, with the role of the test function on each arrow."""

    def construct(self):
        self.camera.background_color = BG
        head = header("The strong and weak forms say the same thing",
                      TL(r"Each arrow names the property of the test function $v$ that it uses", 20, MUTED))

        def box(center, w, h, title, lines, color):
            r = RoundedRectangle(width=w, height=h, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                 stroke_color=color, stroke_width=2.8).move_to(center)
            t = VGroup(TL(rf"\textbf{{{title}}}", 22, color), _tl_lines(lines, 18)).arrange(DOWN, buff=0.16)
            if t.width > w - 0.3:
                t.scale_to_fit_width(w - 0.3)
            t.move_to(r)
            return VGroup(r, t)

        y = -0.25
        strong = box([-4.75, y, 0], 4.0, 2.1, "Strong form",
                     [r"$r=-\nabla\cdot\sigma-b=0$ at every point", r"$u=\bar u$ on $\Gamma_D$",
                      r"$\sigma n=\bar t$ on $\Gamma_N$"], INK)
        weak = box([0.3, y, 0], 3.9, 2.1, "Weak form",
                   [r"$a(u,v)=\ell(v)$", r"for every $v\in H^1$ with $v=0$ on $\Gamma_D$",
                    r"$u=\bar u$ on $\Gamma_D$"], BLUE)
        gal = box([5.55, y, 0], 2.95, 2.1, "Galerkin form",
                  [r"$a(u_h,N_i)=\ell(N_i)$", r"one test per free DOF", r"$\Rightarrow\;Ku=f$"], TEAL)
        sx, wx = strong[0].get_right()[0], weak[0].get_left()[0]
        top = arrow([sx + 0.05, y + 0.55, 0], [wx - 0.05, y + 0.55, 0], color=INK, stroke_width=4)
        bot = arrow([wx - 0.05, y - 0.55, 0], [sx + 0.05, y - 0.55, 0], color=BLUE, stroke_width=4)
        toplab = _tl_lines([r"\textbf{1.} multiply by \emph{any} $v$: $\int r\cdot v\,dx=0$",
                            r"\textbf{2.} integrate by parts",
                            r"\textbf{3.} $v=0$ on $\Gamma_D$ removes the reaction"], 17).move_to([-2.2, y + 1.75, 0])
        botlab = _tl_lines([r"\textbf{4.} $v=\varphi\,r$ with $\varphi>0$ inside: $\int\varphi\,|r|^2=0\Rightarrow r=0$",
                            r"\textbf{5.} $v$ free on $\Gamma_N$ $\Rightarrow$ $\sigma n=\bar t$"], 17, BLUE).move_to([-2.2, y - 1.75, 0])
        gx = gal[0].get_left()[0]
        gar = arrow([weak[0].get_right()[0] + 0.05, y, 0], [gx - 0.05, y, 0], color=TEAL, stroke_width=4)
        gl = _tl_lines([r"keep the test", r"functions", r"of the mesh"], 15, TEAL, buff=0.06).next_to(gar, UP, buff=0.12)
        gnote = _tl_lines([r"the residual is orthogonal to", r"every $N_i$, not zero pointwise"], 16, MUTED
                          ).next_to(gal, DOWN, buff=0.3)
        foot = TL(r"Holding for \emph{every} admissible $v$ is what makes the weak form as strong as the strong form;"
                  r" holding for finitely many is what makes it computable.", 17, MUTED).move_to([0, -3.45, 0])
        if foot.width > 13.4:
            foot.scale_to_fit_width(13.4)
        self.add(head, strong, weak, gal, top, bot, toplab, botlab, gar, gl, gnote, foot)


class GalerkinTests(Scene):
    """Any mesh test function is a sum of hats; each hat gives one row of Ku = f."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Testing with each hat function tests with every function of the mesh",
                      TL(r"The weak form is linear in $v$, so one equation per free node is enough", 20, MUTED))
        left = rounded_panel([-3.55, -0.45], 6.7, 5.6)
        c2p, ax = make_plot_axes((-6.5, -2.2), 5.8, 3.9, (0, 4), (-1.0, 1.5), [0, 1, 2, 3, 4], [-1, 0, 1],
                                 xtick_labels=["0", "1", "2", "3", "4"], x_label="node", y_label=None)
        cols = [BLUE, ORANGE, GREEN, ROSE]
        cs = [0.8, -0.5, 0.6, 1.1]

        def hat(i, x):
            return np.clip(1 - abs(x - i), 0, None) if i < 4 else np.clip(x - 3, 0, None)

        g = VGroup()
        xs = np.linspace(0, 4, 401)
        for i, (c, col) in enumerate(zip(cs, cols), start=1):
            pts = [c2p(x, c * hat(i, x)) for x in xs]
            g.add(DashedVMobject(VMobject(color=col, stroke_width=2.6).set_points_as_corners(pts), num_dashes=40))
            g.add(TL(rf"${c:+.1f}\,N_{i}$".replace("+", "+"), 15, col).move_to(c2p(i, c * 1.0) + np.array([0, 0.22 if c > 0 else -0.22, 0])))
        vh = [sum(c * hat(i, x) for i, c in enumerate(cs, start=1)) for x in xs]
        g.add(VMobject(color=PURPLE, stroke_width=5).set_points_as_corners([c2p(x, y) for x, y in zip(xs, vh)]))
        sup = _hatch_wall(c2p(0, -0.6)[0], c2p(0, -0.6)[1], c2p(0, 0.6)[1])
        vlab = TL(r"$v_h=\sum_i c_i\,N_i$", 21, PURPLE).move_to([-4.6, 1.75, 0])
        note = TL(r"node 0 is fixed: no test function there", 15, MUTED).move_to([-3.4, -3.05, 0])
        # right: the assembled system, one coloured row per test function
        right = rounded_panel([3.55, -0.45], 6.7, 5.6)
        K = [["2", "-1", "0", "0"], ["-1", "2", "-1", "0"], ["0", "-1", "2", "-1"], ["0", "0", "-1", "1"]]
        f = ["1", "1", "1", r"\tfrac12"]
        top = TL(r"Testing with $N_i$ gives row $i$ of $K\,u=f$", 18, INK, BOLD).move_to([3.55, 2.02, 0])
        defs = TL(r"$K_{ij}=a(N_j,N_i)=\int EA\,N_j'\,N_i'\,dx$, \quad $f_i=\ell(N_i)=\int q\,N_i\,dx$", 16).move_to([3.55, 1.55, 0])
        dy, x0 = 0.5, 3.55
        ys = [0.55 - k * dy for k in range(4)]
        kx = [x0 - 1.1 + 0.56 * j for j in range(4)]
        ux, ex, fx = x0 + 1.45, x0 + 1.95, x0 + 2.45
        rows = VGroup()
        for i in range(4):
            rows.add(Rectangle(width=6.3, height=0.44, fill_color=cols[i], fill_opacity=0.12, stroke_width=0).move_to([x0, ys[i], 0]))
            rows.add(TX(rf"N_{i + 1}", 20, cols[i]).move_to([x0 - 2.35, ys[i], 0]))
            for j in range(4):
                rows.add(TX(K[i][j].replace("-", "-"), 20).move_to([kx[j], ys[i], 0]))
            rows.add(TX(rf"u_{i + 1}", 20).move_to([ux, ys[i], 0]))
            rows.add(TX(f[i], 20).move_to([fx, ys[i], 0]))
        rows.add(TX("=", 22).move_to([ex, (ys[0] + ys[3]) / 2, 0]))

        def bracket(xl, xr):
            yt, yb, t = ys[0] + 0.27, ys[3] - 0.27, 0.08
            return VGroup(VMobject(color=INK, stroke_width=2).set_points_as_corners([[xl + t, yt, 0], [xl, yt, 0], [xl, yb, 0], [xl + t, yb, 0]]),
                          VMobject(color=INK, stroke_width=2).set_points_as_corners([[xr - t, yt, 0], [xr, yt, 0], [xr, yb, 0], [xr - t, yb, 0]]))
        rows.add(bracket(kx[0] - 0.32, kx[3] + 0.3), bracket(ux - 0.3, ux + 0.3), bracket(fx - 0.25, fx + 0.25))
        rows.add(TL("test with", 16, MUTED).move_to([x0 - 2.35, ys[0] + 0.5, 0]), TL("K", 16, MUTED).move_to([(kx[1] + kx[2]) / 2, ys[0] + 0.5, 0]), TL("u", 16, MUTED).move_to([ux, ys[0] + 0.5, 0]),
                 TL("f", 16, MUTED).move_to([fx, ys[0] + 0.5, 0]))
        bottom = _tl_lines([r"diagonal 2: $N_i$ spans two elements, each gives $1\cdot1$",
                            r"$-1$: neighbours share one element, $(+1)(-1)=-1$",
                            r"0: the hats do not overlap",
                            r"last row: $N_4$ is half a hat, so $K_{44}=1$, $f_4=\tfrac12$",
                            r"($EA=1$, elements of length 1, load $q=1$)"], 16, MUTED, buff=0.08).move_to([3.55, -2.25, 0])
        self.add(head, left, ax, g, sup, vlab, note, right, top, defs, rows, bottom)


class QuadratureExactness(Scene):
    """Gauss rules: exact to degree 2n−1; the Q4 stiffness is exact on a square, not on a trapezoid (Ferrite.jl)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("quadrature.json")
        head = header("An n-point Gauss rule is exact for polynomials up to degree 2n − 1",
                      TL(r"Distorted elements turn the stiffness integrand into a rational function, which no rule integrates exactly", 20, MUTED))
        left = rounded_panel([-3.55, -0.45], 6.8, 5.6)
        cw, ch = 0.53, 0.62
        x0, y0 = -6.15, 1.2
        g = VGroup()
        for k in range(10):
            g.add(TL(rf"$\xi^{{{k}}}$", 16, MUTED).move_to([x0 + (k + 0.5) * cw + 0.55, y0 + 0.45, 0]))
        for n in range(1, 5):
            errs = d["monomials"][str(n)]["err"]
            yy = y0 - (n - 0.5) * ch
            g.add(TL(rf"$n={n}$", 17).move_to([x0 + 0.05, yy, 0]))
            for k, e in enumerate(errs):
                exact = e < 1e-12
                cell = Rectangle(width=cw - 0.04, height=ch - 0.06, stroke_width=1,
                                 stroke_color=GREEN_STROKE if exact else AMBER_STROKE,
                                 fill_color=GREEN_BG if exact else AMBER_BG, fill_opacity=1
                                 ).move_to([x0 + (k + 0.5) * cw + 0.55, yy, 0])
                txt = T("✓", 16, GREEN) if exact else T(f"{100 * e:.1f}", 11, AMBER)
                txt.move_to(cell)
                g.add(cell, txt)
            # mark degree 2n-1
            xk = x0 + (2 * n - 1 + 1) * cw + 0.55
            g.add(Line([xk, yy - ch / 2 + 0.03, 0], [xk, yy + ch / 2 - 0.03, 0], color=INK, stroke_width=3))
        xlab = TL(r"integrand $\xi^k+1$ on $[-1,1]$", 17, MUTED).move_to([-3.4, y0 + 0.95, 0])
        leg = _tl_lines([r"black bar: degree $2n-1$, the last one integrated exactly",
                         r"orange: relative error (\%) of $\int_{-1}^{1}(\xi^k+1)\,d\xi$",
                         r"odd powers integrate to zero by symmetry"], 15, MUTED).move_to([-3.55, -2.45, 0])
        # right: Q4 stiffness error vs points per direction
        right = rounded_panel([3.55, -0.45], 6.8, 5.6)
        c2p, ax = make_plot_axes((1.35, -2.35), 4.9, 3.6, (0.6, 6.4), (-16, 0), [1, 2, 3, 4, 5, 6],
                                 [-16, -12, -8, -4, 0], ytick_labels=["10⁻¹⁶", "10⁻¹²", "10⁻⁸", "10⁻⁴", "1"],
                                 x_label="Gauss points per direction", y_label="relative error of K", y_label_buff=0.95)
        lines = VGroup()
        for key, col in (("square", BLUE), ("trapezoid", ORANGE)):
            err = np.maximum(np.array(d["elements"][key]["err"]), 1e-16)
            pts = [c2p(n, np.log10(e)) for n, e in zip(range(1, 7), err)]
            lines.add(_poly(pts, col), *[Dot(p, radius=0.06, color=col) for p in pts])

        def shape(xy, col, center, s=0.7):
            xy = np.array(xy)
            xy = xy.T if xy.shape[0] == 2 else xy  # Julia matrices arrive column by column
            pts = [np.array([center[0] + s * (x - 0.5), center[1] + s * (y - 0.5), 0]) for x, y in xy]
            return Polygon(*pts, color=col, fill_color=col, fill_opacity=0.15, stroke_width=2.5)

        sq = shape(d["elements"]["square"]["xy"], BLUE, (3.6, -0.5), s=0.6)
        tr = shape(d["elements"]["trapezoid"]["xy"], ORANGE, (3.6, -1.45), s=0.6)
        sql = TL(r"square: exact from $2\times2$", 15, BLUE).next_to(sq, RIGHT, buff=0.12)
        trl = TL(r"trapezoid: never exact", 15, ORANGE).next_to(tr, RIGHT, buff=0.12)
        cap = TL(r"Q4 stiffness, $E=1$, $\nu=0.3$, reference $8\times8$ points", 15, MUTED).move_to([3.55, 1.95, 0])
        self.add(head, left, g, xlab, leg, right, ax, lines, sq, tr, sql, trl, cap)


class ConvergenceRates(Scene):
    """Compliance error against element size: Q4 vs Q9, smooth vs singular (TopOpt.jl)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("convergence.json")
        head = header("Smooth solutions reward higher-degree elements; corners cap the rate",
                      TL(r"Relative compliance error $(c-c_h)/c$ against element size, computed with TopOpt.jl", 20, MUTED))
        panels = []
        for cx, key, title, ylim in ((-3.55, "beam", "smooth: cantilever with an exact solution", (-7.5, 0)),
                                     (3.55, "lshape", "singular: L-shaped bracket", (-3.5, 0))):
            p = rounded_panel([cx, -0.45], 6.8, 5.6)
            ox = cx - 2.25
            yt = list(range(int(ylim[0]), 1, 1 if key == "lshape" else 2))
            if key == "beam":
                yt = [-7, -6, -5, -4, -3, -2, -1, 0]
            sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
            c2p, ax = make_plot_axes((ox, -2.35), 4.7, 3.9, (-5.6, 0.3) if key == "beam" else (-6.3, -0.7),
                                     ylim, [], yt, ytick_labels=[("10" + str(v).translate(sup)) if v else "1" for v in yt],
                                     x_label="element size h (log scale)", y_label=None)
            runs = d[key]
            g = VGroup()
            for ct, col, lab in (("Linear", BLUE, "Q4"), ("Quadratic", ORANGE, "Q9")):
                h = np.array([r["h"] for r in runs[ct]])
                e = np.array([r["err"] for r in runs[ct]])
                pts = [c2p(np.log2(hh), np.log10(ee)) for hh, ee in zip(h, e)]
                g.add(_poly(pts, col), *[Dot(q, radius=0.06, color=col) for q in pts])
                g.add(T(lab, 17, col, BOLD).next_to(pts[0], UP if ct == "Linear" else DOWN, buff=0.12))
            # x ticks at h values of the linear runs
            for r in runs["Linear"]:
                q = c2p(np.log2(r["h"]), ylim[0])
                g.add(T(f"{r['h']:g}" if r["h"] >= 1 / 16 else f"1/{round(1 / r['h'])}", 13, MUTED).next_to(q, DOWN, buff=0.08))
            panels.append((p, ax, g, c2p))
            p_title = TL(rf"\textbf{{{title}}}", 18).move_to([cx, 1.95, 0])
            self.add(p, ax, g, p_title)

        def slope(c2p, x, y, s, label, col=MUTED, dx=1.0):
            tri = VGroup(Line(c2p(x, y), c2p(x - dx, y), color=col, stroke_width=2),
                         Line(c2p(x - dx, y), c2p(x - dx, y - s * dx * np.log10(2)), color=col, stroke_width=2),
                         Line(c2p(x, y), c2p(x - dx, y - s * dx * np.log10(2)), color=col, stroke_width=2))
            return VGroup(tri, TL(label, 15, col).next_to(tri, RIGHT, buff=0.08))

        c2pb = panels[0][3]
        self.add(slope(c2pb, -3.7, -0.75, 2, r"slope 2: $O(h^2)$", BLUE))
        self.add(slope(c2pb, -1.6, -5.3, 4, r"slope 4: $O(h^4)$", ORANGE))
        c2pl = panels[1][3]
        self.add(slope(c2pl, -2.9, -2.85, 1.09, r"slope $2\lambda=1.09$", MUTED))
        nb = TL(r"$\times4$ per halving with Q4, $\times16$ with Q9", 15, MUTED).move_to([-3.55, -3.55, 0])
        nl = TL(r"corner: $u\sim r^{\lambda}$, $\lambda=0.544$; both degrees converge alike", 16, MUTED).move_to([3.55, -3.55, 0])
        self.add(head, nb, nl)


class _TestFunctionBase(Scene):
    """Shared layout of the three test-function videos: residual plot, test function, meter, inset of u."""

    title = ""
    subtitle = r"Bar: $EA=1$, $L=3$, $q=1$, fixed at $x=0$, free at $x=L$;\; residual $r=-(EA\,u')'-q$"

    def setup_plot(self):
        self.camera.background_color = BG
        self.bar = bar = _load("weakform_bar.json")
        self.L = bar["L"]
        self.k = (np.pi / 6) ** 2
        head = header(self.title, TL(self.subtitle, 20, MUTED))
        panel = rounded_panel([-1.65, -0.62], 9.7, 5.55)
        self.c2p, ax = make_plot_axes((-5.95, -3.0), 8.4, 3.85, (0, 3), (-1.25, 1.25), [0, 1, 2, 3], [-1, 0, 1],
                                      x_label=None, y_label=None)
        c2p = self.c2p
        zero = DashedLine(c2p(0, 0), c2p(3, 0), color=GRID, stroke_width=1.5, dash_length=0.08)
        xlab = TL(r"$x$", 18, MUTED).next_to(c2p(3, 0), DOWN + RIGHT, buff=0.08)
        side = rounded_panel([5.15, -0.62], 3.55, 5.55)
        self.i2p, iax = make_plot_axes((3.75, -0.1), 2.8, 1.55, (0, 3), (0, 5), [0, 3], [0, 5], tick_font=12,
                                       x_label=None, y_label=None)
        self.xs = xs = np.linspace(0, self.L, 301)
        self.exact = 3 * xs - xs ** 2 / 2
        iex = DashedVMobject(VMobject(color=INK, stroke_width=2).set_points_smoothly(
            [self.i2p(x, y) for x, y in zip(xs, self.exact)]), num_dashes=30)
        ilab = VGroup(TL(r"$u$ (blue) and", 16, MUTED), TL(r"the exact $u$ (dashed)", 16, MUTED)).arrange(DOWN, buff=0.06).move_to([5.15, 1.75, 0])
        legend = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=ORANGE, stroke_width=4), TL(r"residual $r(x)$", 16, ORANGE)).arrange(RIGHT, buff=0.12),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=PURPLE, stroke_width=4), TL(r"test function $v(x)$", 16, PURPLE)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.25, fill_color=GREEN, fill_opacity=0.35, stroke_width=0), TL(r"$r\,v>0$", 16, GREEN)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.25, fill_color=ROSE, fill_opacity=0.35, stroke_width=0), TL(r"$r\,v<0$", 16, ROSE)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([5.15, -2.3, 0])
        self.add(head, panel, ax, zero, xlab, side, iax, iex, ilab, legend)
        self.state = {"r": lambda x: 0 * x, "spikes": [], "u": self.exact, "v": lambda x: 0 * x, "spike_labels": False}
        self.c = ValueTracker(0.5)
        rr, vv, ro, uu = (always_redraw(self.draw_r), always_redraw(self.draw_v),
                          always_redraw(self.draw_readout), always_redraw(self.draw_u))
        self.add(rr, vv, ro, uu)

    def bump(self, x, cc, w=0.45):
        t = (x - cc) / w
        return np.where(np.abs(t) < 1, (1 - t ** 2) ** 2, 0.0)

    def integral(self):
        st, xs = self.state, self.xs
        val = np.trapezoid(st["r"](xs) * st["v"](xs), xs)
        for xp, sp in st["spikes"]:
            val += sp * float(st["v"](np.array([xp]))[0])
        return val

    def draw_r(self):
        st, c2p, xs = self.state, self.c2p, self.xs
        g = VGroup(VMobject(color=ORANGE, stroke_width=4).set_points_as_corners(
            [c2p(x, y) for x, y in zip(xs, st["r"](xs))]))
        for xp, sp in st["spikes"]:
            g.add(Arrow(c2p(xp, 0), c2p(xp, sp), buff=0, color=ORANGE, stroke_width=5,
                        max_tip_length_to_length_ratio=0.25))
        return g

    def draw_v(self):
        st, c2p, xs = self.state, self.c2p, self.xs
        v = st["v"](xs)
        prod = st["r"](xs) * v
        g = VGroup()
        for sign, col in ((1, GREEN), (-1, ROSE)):
            yy = np.where(sign * prod > 0, prod, 0.0)
            if np.max(np.abs(yy)) > 1e-9:
                pts = [c2p(x, y) for x, y in zip(xs, yy)] + [c2p(xs[-1], 0), c2p(xs[0], 0)]
                g.add(Polygon(*pts, fill_color=col, fill_opacity=0.35, stroke_width=0))
        g.add(VMobject(color=PURPLE, stroke_width=4).set_points_as_corners([c2p(x, y) for x, y in zip(xs, v)]))
        return g

    def draw_readout(self):
        val = self.integral()
        col = INK if abs(val) < 5e-4 else (GREEN if val > 0 else ROSE)
        txt = "0.000" if abs(val) < 5e-4 else f"{val:+.3f}"
        return VGroup(TL(r"$\int_0^L r\,v\,dx\;=$", 22), T(txt, 24, col, BOLD)).arrange(RIGHT, buff=0.15).move_to([5.15, -0.95, 0])

    def draw_u(self):
        return VMobject(color=BLUE, stroke_width=3).set_points_as_corners(
            [self.i2p(x, y) for x, y in zip(self.xs, self.state["u"])])

    def caption(self, text, color=INK, y=1.82, size=20):
        t = TL(text, size, color)
        if t.width > 9.4:
            t.scale_to_fit_width(9.4)
        return t.move_to([-1.65, y, 0])


class TestFunctionWrongGuess(_TestFunctionBase):
    """Video 1: a wrong guess has a residual, and a test function detects it."""

    title = "A test function detects a wrong guess"

    def construct(self):
        self.setup_plot()
        st, L, k = self.state, self.L, self.k
        st["r"] = lambda x: 4.5 * k * np.sin(np.pi * x / 6) - 1
        st["u"] = 4.5 * np.sin(np.pi * self.xs / 6)
        st["v"] = lambda x: self.bump(x, self.c.get_value())
        a1 = self.caption(r"The guess $u=4.5\sin(\pi x/6)$ meets both end conditions, but $r\neq0$")
        self.play(FadeIn(a1), run_time=0.8)
        self.wait(1.5, frozen_frame=False)
        a1b = self.caption(r"Slide a bump $v$ along the bar: the meter changes sign", PURPLE, y=1.35, size=18)
        self.play(FadeIn(a1b), run_time=0.5)
        self.play(self.c.animate.set_value(2.5), run_time=5.0, rate_func=linear)
        self.wait(1.0, frozen_frame=False)
        a2 = self.caption(r"Choose $v=\varphi\,r$ with $\varphi=x(L-x)$: every contribution is $\varphi\,r^2\ge0$")
        a2b = self.caption(r"$\int\varphi\,r^2\,dx>0$, so this guess fails the weak form", GREEN, y=1.35, size=18)
        st["v"] = lambda x: x * (L - x) * st["r"](x)
        self.play(FadeOut(a1), FadeOut(a1b), FadeIn(a2), run_time=0.8)
        self.play(FadeIn(a2b), run_time=0.6)
        self.wait(5.0, frozen_frame=False)


class TestFunctionExact(_TestFunctionBase):
    """Video 2: the exact solution has zero residual; every test function gives zero."""

    title = "The exact solution passes every test"

    def construct(self):
        self.setup_plot()
        st = self.state
        st["r"] = lambda x: 0 * x
        st["u"] = self.exact
        st["v"] = lambda x: self.bump(x, self.c.get_value())
        a3 = self.caption(r"The exact solution $u=3x-x^2/2$ has $r=0$ everywhere")
        a3b = self.caption(r"whatever $v$ is, $\int r\,v\,dx=0$", INK, y=1.35, size=18)
        self.play(FadeIn(a3), run_time=0.8)
        self.play(FadeIn(a3b), run_time=0.5)
        self.play(self.c.animate.set_value(2.5), run_time=4.0, rate_func=linear)
        st["v"] = lambda x: 0.8 * np.sin(np.pi * x / 3) * np.cos(2.0 * x)
        self.wait(2.0, frozen_frame=False)
        st["v"] = lambda x: x * (self.L - x) / 2.25
        self.wait(3.0, frozen_frame=False)


class TestFunctionGalerkin(_TestFunctionBase):
    """Video 3: the TopOpt.jl solution passes the hat tests of its free nodes, not a bump inside an element."""

    title = "The finite-element solution passes only the tests it can represent"
    subtitle = r"Same bar, 3 linear elements (TopOpt.jl); nodes $1,\dots,4$ at $x=0,1,2,3$, node 1 fixed"

    def construct(self):
        self.setup_plot()
        st, c2p, bar = self.state, self.c2p, self.bar
        st["u"] = np.interp(self.xs, bar["x"], bar["u"])
        st["r"] = lambda x: -np.ones_like(x)
        st["spikes"] = [(1.0, 1.0), (2.0, 1.0), (3.0, 0.5)]

        def hat(node):  # global hat of node `node` (1-based), peak at x = node - 1
            return lambda x: np.clip(1 - np.abs(x - (node - 1)), 0, None)

        a1 = self.caption(r"$u_h$ is linear in each element: $r=-1$ inside, force jumps at the nodes")
        jumps = VGroup(TL(r"jump $1$", 16, ORANGE).next_to(c2p(1.0, 0.55), LEFT, buff=0.1),
                       TL(r"jump $1$", 16, ORANGE).next_to(c2p(2.0, 0.55), LEFT, buff=0.1),
                       TL(r"jump $\tfrac12$", 16, ORANGE).next_to(c2p(3.0, 0.3), LEFT, buff=0.1))
        self.play(FadeIn(a1), FadeIn(jumps), run_time=0.8)
        self.wait(2.5, frozen_frame=False)
        # show the three test functions the method uses
        ghosts = VGroup(*[DashedVMobject(VMobject(color=PURPLE, stroke_width=2).set_points_as_corners(
            [c2p(x, y) for x, y in zip(self.xs, hat(n)(self.xs))]), num_dashes=28) for n in (2, 3, 4)])
        names = VGroup(*[TL(rf"$N_{n}$", 18, PURPLE).next_to(c2p(n - 1, 1.0), UP, buff=0.12)
                         for n in (2, 3, 4)])
        a2 = self.caption(r"Galerkin tests with the hats $N_2,N_3,N_4$ of the free nodes")
        self.play(FadeOut(a1), FadeIn(a2), Create(ghosts), FadeIn(names), run_time=1.0)
        self.wait(1.0, frozen_frame=False)
        a2b = self.caption(r"each hat test gives zero, exactly: these are the rows of $Ku=f$", TEAL, y=1.35, size=18)
        self.play(FadeIn(a2b), run_time=0.5)
        for n in (2, 3, 4):
            st["v"] = hat(n)
            self.wait(2.0, frozen_frame=False)
        a3 = self.caption(r"A bump inside one element is not a sum of hats", ROSE)
        a3b = self.caption(r"it sees $-\int q\,v\,dx\neq0$: Galerkin never tested it", ROSE, y=1.35, size=18)
        self.c.set_value(1.5)
        st["v"] = lambda x: self.bump(x, self.c.get_value(), w=0.4)
        self.play(FadeOut(a2), FadeOut(a2b), FadeIn(a3), FadeIn(a3b), run_time=0.8)
        self.wait(5.0, frozen_frame=False)


class EquilibriumPiece(Scene):
    """Force balance on a slice of the bar (1D) and on a small square (2D) gives the strong form."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Equilibrium of a small piece gives the strong form",
                      TL(r"Only forces along $x$ are drawn; each arrow is the force a neighbour exerts on the piece", 19, MUTED))
        pl = rounded_panel([-3.55, -0.6], 6.75, 6.15)
        pr = rounded_panel([3.55, -0.6], 6.75, 6.15)
        tl = VGroup(TL(r"\textbf{1D: a slice of the bar, from $x$ to $x+dx$}", 19, INK),
                    TL(r"$N$: axial force, positive when the bar is pulled (tension)", 15, MUTED)
                    ).arrange(DOWN, buff=0.08).move_to([-3.55, 1.95, 0])
        tr = VGroup(TL(r"\textbf{2D: a small square, $dx$ wide and $dy$ high}", 19, INK),
                    TL(r"$\sigma_{xy}$: force along $x$ per unit length, on a face whose normal is $y$", 15, MUTED)
                    ).arrange(DOWN, buff=0.08).move_to([3.55, 1.95, 0])

        # ---- left: the bar and one slice
        yb = 0.6
        bar = Rectangle(width=6.0, height=0.5, fill_color="#EEF2FF", fill_opacity=1, stroke_color=GRID,
                        stroke_width=1.5).move_to([-3.55, yb, 0])
        sl = Rectangle(width=1.6, height=0.5, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE,
                       stroke_width=3).move_to([-3.55, yb, 0])
        xl, xr = -4.35, -2.75
        nl = arrow([xl, yb, 0], [xl - 1.1, yb, 0], color=ROSE, stroke_width=5, tip_length=0.17)
        nr = arrow([xr, yb, 0], [xr + 1.1, yb, 0], color=ROSE, stroke_width=5, tip_length=0.17)
        nll = TL(r"$N(x)$", 19, ROSE).next_to(nl, DOWN, buff=0.32)
        nrl = TL(r"$N(x+dx)$", 19, ROSE).next_to(nr, DOWN, buff=0.32)
        qa = VGroup(*[arrow([x, yb, 0], [x + 0.28, yb, 0], color=ORANGE, stroke_width=2.6, tip_length=0.09)
                      for x in (-4.15, -3.7, -3.25)])
        ql = TL(r"load $q\,dx$", 17, ORANGE).next_to(sl, DOWN, buff=0.32)
        dxb = BraceBetweenPoints([xl, yb + 0.3, 0], [xr, yb + 0.3, 0], direction=UP, color=MUTED, buff=0.02)
        dxl = TL(r"$dx$", 16, MUTED).next_to(dxb, UP, buff=0.04)
        lsteps = VGroup(
            TL(r"\textbf{1.} Add the three forces on the slice:", 17, INK),
            TX(r"N(x+dx)-N(x)+q\,dx=0", 21),
            TL(r"\textbf{2.} Divide by $dx$ and let $dx\to0$:", 17, INK),
            TX(r"N'(x)+q(x)=0", 21),
            TL(r"\textbf{3.} Hooke: force $=$ stiffness $\times$ strain, $N=EA\,u'$:", 17, INK),
            TX(r"-\bigl(EA\,u'\bigr)'=q", 23, BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.55, -2.05, 0])

        # ---- right: the square, x-forces only
        c = np.array([3.55, 0.55, 0])
        s = 1.1
        sq = Square(side_length=s, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE, stroke_width=3).move_to(c)
        L_, R_, T_, B_ = c[0] - s / 2, c[0] + s / 2, c[1] + s / 2, c[1] - s / 2
        sxl = arrow([L_, c[1], 0], [L_ - 1.75, c[1], 0], color=ROSE, stroke_width=5, tip_length=0.17)
        sxr = arrow([R_, c[1], 0], [R_ + 1.75, c[1], 0], color=ROSE, stroke_width=5, tip_length=0.17)
        sxll = TL(r"$\sigma_{xx}(x)\,dy$", 17, ROSE).next_to(sxl, DOWN, buff=0.12)
        sxll.align_to(sxl, LEFT)
        sxrl = TL(r"$\sigma_{xx}(x{+}dx)\,dy$", 17, ROSE).next_to(sxr, DOWN, buff=0.12)
        sxrl.align_to(sxr, RIGHT)
        tt = arrow([c[0] - 0.5, T_ + 0.09, 0], [c[0] + 0.5, T_ + 0.09, 0], color=PURPLE, stroke_width=5, tip_length=0.17)
        tb = arrow([c[0] + 0.5, B_ - 0.09, 0], [c[0] - 0.5, B_ - 0.09, 0], color=PURPLE, stroke_width=5, tip_length=0.17)
        ttl = TL(r"$\sigma_{xy}(y{+}dy)\,dx$", 17, PURPLE).next_to(tt, UP, buff=0.06)
        tbl = TL(r"$\sigma_{xy}(y)\,dx$", 17, PURPLE).next_to(tb, DOWN, buff=0.06)
        bx = arrow(c + [-0.28, -0.12, 0], c + [0.28, -0.12, 0], color=ORANGE, stroke_width=3.5, tip_length=0.11)
        bxl = TL(r"$b_x\,dx\,dy$", 15, ORANGE).next_to(bx, UP, buff=0.05)
        rsteps = VGroup(
            TL(r"\textbf{1.} Add the $x$-forces (stress $\times$ face length):", 17, INK),
            TX(r"\bigl(\sigma_{xx}(x{+}dx)-\sigma_{xx}(x)\bigr)\,dy", 20),
            TX(r"{}+\bigl(\sigma_{xy}(y{+}dy)-\sigma_{xy}(y)\bigr)\,dx+b_x\,dx\,dy=0", 20),
            TL(r"\textbf{2.} Divide by $dx\,dy$ and shrink the square:", 17, INK),
            TX(r"\frac{\partial\sigma_{xx}}{\partial x}+\frac{\partial\sigma_{xy}}{\partial y}+b_x=0", 21),
            TL(r"\textbf{3.} The same balance along $y$; both rows together:", 17, INK),
            TX(r"-\nabla\cdot\sigma=b", 23, BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to([3.55, -2.15, 0])
        for g, p in ((lsteps, pl), (rsteps, pr)):
            if g.width > p.width - 0.4:
                g.scale_to_fit_width(p.width - 0.4)
        self.add(head, pl, pr, tl, tr, bar, sl, nl, nr, nll, nrl, qa, ql, dxb, dxl, lsteps,
                 sq, sxl, sxr, sxll, sxrl, tt, tb, ttl, tbl, bx, bxl, rsteps)


class NodalBalance(Scene):
    """The finite-element bar balances forces at the nodes, not inside the elements (TopOpt.jl data)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("weakform_bar.json")
        x, u, q = d["x"], d["u"], d["q"]
        Nh = [(u[i + 1] - u[i]) / (x[i + 1] - x[i]) for i in range(3)]  # EA = 1: axial force per element
        fi = [q * 1.0, q * 1.0, q * 0.5]                                   # nodal loads of nodes 2, 3, 4
        head = header("The finite-element bar balances forces at its nodes, not inside its elements",
                      TL(r"Three linear elements, $EA=1$, load $q=1$, left end fixed, right end free; computed with TopOpt.jl", 18, MUTED))
        pl = rounded_panel([-2.8, -0.6], 8.3, 6.15)
        pr = rounded_panel([4.3, -0.6], 5.3, 6.15)
        c2p, ax = make_plot_axes((-5.55, -2.55), 5.0, 4.3, (0, 3), (0, 3), [0, 1, 2, 3], [0, 1, 2, 3],
                                 x_label=r"position $x$", y_label=r"axial force $N$")
        exact = DashedLine(c2p(0, 3), c2p(3, 0), color=MUTED, stroke_width=3, dash_length=0.12)
        exl = TL(r"exact $N=3-x$", 16, MUTED).move_to(c2p(0.55, 3.0) + np.array([0.6, 0.1, 0]))
        steps = VGroup(*[Line(c2p(i, Nh[i]), c2p(i + 1, Nh[i]), color=BLUE, stroke_width=6) for i in range(3)])
        stl = TL(r"finite element $N_h=EA\,u_h'$ (one value per element)", 16, BLUE)
        stl.next_to(c2p(0.62, 2.5), UP, buff=0.1).align_to(c2p(0.62, 0), LEFT)
        exl.next_to(c2p(0.3, 3.0), RIGHT, buff=0.1)
        drops = VGroup()
        tops = [Nh[0], Nh[1], Nh[2]]
        bots = [Nh[1], Nh[2], 0.0]
        names = [r"$f_2=1$", r"$f_3=1$", r"$f_4=\tfrac12$"]
        for k, xn in enumerate((1, 2, 3)):
            a = arrow(c2p(xn, tops[k]), c2p(xn, bots[k]), color=ORANGE, stroke_width=4.5, tip_length=0.15)
            lab = TL(r"drop $=$ " + names[k], 15, ORANGE).next_to(a, RIGHT, buff=0.08)
            drops.add(a, lab)
        inner = VGroup(TL(r"inside an element $N_h$ is flat,", 15, ROSE),
                       TL(r"yet $q=1$ acts: residual $r=-q$", 15, ROSE)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        inner.next_to(c2p(0.12, 0.5), RIGHT, buff=0)
        node_dots = VGroup(*[Dot(c2p(xn, 0), radius=0.06, color=INK) for xn in x])

        # right panel: free body of one node, then the hat test
        rt = TL(r"\textbf{Free body of node $i$}", 18, INK).move_to([4.3, 2.0, 0])
        nc = np.array([4.3, 0.95, 0])
        dot = Dot(nc, radius=0.11, color=INK)
        al = arrow(nc, nc + [-1.45, 0, 0], color=ROSE, stroke_width=5, tip_length=0.16)
        ar = arrow(nc, nc + [1.45, 0, 0], color=ROSE, stroke_width=5, tip_length=0.16)
        af = arrow(nc + [-0.35, 0.42, 0], nc + [0.45, 0.42, 0], color=ORANGE, stroke_width=4, tip_length=0.14)
        all_ = TL(r"$N_{\mathrm{left}}$", 16, ROSE).next_to(al, DOWN, buff=0.1)
        arl = TL(r"$N_{\mathrm{right}}$", 16, ROSE).next_to(ar, DOWN, buff=0.1)
        afl = TL(r"nodal load $f_i$", 16, ORANGE).next_to(af, UP, buff=0.06)
        g1 = VGroup(
            TL(r"The two elements pull on the node, the load pushes:", 15, INK),
            TX(r"N_{\mathrm{right}}-N_{\mathrm{left}}+f_i=0", 19),
            TL(r"so $N_h$ drops by exactly $f_i$ at node $i$.", 15, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        g2 = VGroup(
            TL(r"\textbf{Testing with the hat $N_i$} sees both parts:", 15, INK),
            TL(r"inside: $\int r\,N_i\,dx=-f_i$; at the node: $+f_i$", 15, INK),
            TL(r"total $0$: this is row $i$ of $Ku=f$.", 15, BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        g3 = VGroup(
            TL(r"\textbf{A bump inside one element}", 15, INK),
            TL(r"misses the nodes: $-\int q\,v\,dx\neq0$.", 15, ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        rsteps = VGroup(g1, g2, g3).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([4.3, -1.5, 0])
        if rsteps.width > pr.width - 0.35:
            rsteps.scale_to_fit_width(pr.width - 0.35)
        self.add(head, pl, pr, ax, exact, exl, steps, stl, drops, inner, node_dots,
                 rt, dot, al, ar, af, all_, arl, afl, rsteps)


class QuadratureRules(Scene):
    """One point, two end points, two Gauss points on the same parabola.

    The Gauss points and weights are Ferrite.jl's (julia_out/quadrature.json)."""

    def construct(self):
        self.camera.background_color = BG
        q = _load("quadrature.json")["monomials"]
        g = lambda x: x ** 2 + 0.5
        exact = 2 / 3 + 1
        rules = [
            ("1 point at the centre", q["1"]["points"], q["1"]["weights"], [(-1, 1)]),
            ("2 end points (trapezoid)", [-1.0, 1.0], [1.0, 1.0], [(-1, 0), (0, 1)]),
            ("2 Gauss points", q["2"]["points"], q["2"]["weights"], [(-1, 0), (0, 1)]),
        ]
        self.add(header("Where the samples go matters",
                        "Three rules Σ w<sub>q</sub> g(ξ<sub>q</sub>) for g(ξ) = ξ² + ½ on [−1, 1]; "
                        "exact area ∫ g(ξ) dξ = 5/3 ≈ 1.667"))
        xs = np.linspace(-1, 1, 160)
        for k, (name, pts, wts, cells) in enumerate(rules):
            ox = -6.55 + 4.45 * k
            c2p, ax = make_plot_axes((ox, -1.25), 3.6, 3.0, (-1, 1), (0, 1.6), [-1, 0, 1], [0, 0.5, 1, 1.5],
                                     ["−1", "0", "1"], ["0", "0.5", "1", "1.5"], x_label="ξ")
            self.add(ax)
            self.add(Polygon(*([c2p(-1, 0)] + [c2p(x, g(x)) for x in xs] + [c2p(1, 0)]), stroke_width=0,
                             fill_color=BLUE, fill_opacity=0.12))
            for (lo, hi), xq in zip(cells, pts):
                self.add(Polygon(c2p(lo, 0), c2p(hi, 0), c2p(hi, g(xq)), c2p(lo, g(xq)), stroke_color=ORANGE,
                                 stroke_width=2.5, fill_color=ORANGE, fill_opacity=0.14))
            self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([c2p(x, g(x)) for x in xs]))
            for xq in pts:
                self.add(Dot(c2p(xq, g(xq)), color=ORANGE, radius=0.08))
            approx = sum(w * g(x) for x, w in zip(pts, wts))
            ok = abs(approx - exact) < 1e-12
            ptxt = ", ".join(("0" if abs(x) < 1e-12 else ("±1/√3" if abs(abs(x) - 1 / np.sqrt(3)) < 1e-9 else "±1"))
                             for x in pts[:1]) if len(pts) == 1 else ("±1/√3" if abs(abs(pts[0]) - 1 / np.sqrt(3)) < 1e-9 else "±1")
            wtxt = " , ".join(f"{w:g}" for w in sorted(set(wts)))
            verdict = ("exact" if ok else ("too small" if approx < exact else "too large"))
            self.add(VGroup(
                M(f"<b>{name}</b>", 18, INK),
                M(f"ξ<sub>q</sub> = {ptxt},  w<sub>q</sub> = {wtxt}", 16, MUTED),
                M(f"sum = {approx:.3f}: {verdict}", 18, GREEN if ok else ROSE),
            ).arrange(DOWN, buff=0.12).move_to([ox + 1.8, -3.0, 0]))
        self.add(M("Blue: the area to compute.  Orange: each rectangle has width w<sub>q</sub> and height g(ξ<sub>q</sub>); "
                   "the rule's answer is their total area.", 16, MUTED).move_to([0, 2.35, 0]))


class HigherOrderBar(Scene):
    """Linear vs quadratic shape functions, and the bar solved both ways.

    Three linear elements: TopOpt.jl (weakform_bar.json). One quadratic element:
    Ferrite.jl (higherorder.json)."""

    def construct(self):
        self.camera.background_color = BG
        d = _load("higherorder.json")
        lin = _load("weakform_bar.json")
        bar = d["bar"]
        self.add(header("Higher-order elements: more nodes per element, curved shape functions",
                        "Left: the shape functions on one element.  Right: the bar −u″ = 1, u(0) = 0, N(3) = 0, "
                        "solved with 3 linear elements and with 1 quadratic element"))
        # ---- left: shape functions -------------------------------------------------
        cols = [BLUE, ORANGE, PURPLE]
        xi = np.array(d["xi"])
        c2p, ax = make_plot_axes((-6.35, 0.35), 3.3, 1.75, (-1, 1), (-0.25, 1.05), [-1, 0, 1], [0, 1],
                                 ["−1", "0", "1"], ["0", "1"], x_label=None)
        self.add(ax, M("<b>Linear</b>: 2 nodes, straight lines", 17, INK).next_to(ax, UP, buff=0.12))
        for k, f in enumerate((lambda s: (1 - s) / 2, lambda s: (1 + s) / 2)):
            self.add(plot_curve(c2p, f, (-1, 1), cols[k], 3.6))
            self.add(Dot(c2p(-1 + 2 * k, 1), color=cols[k], radius=0.07))
        c2p, ax = make_plot_axes((-6.35, -2.75), 3.3, 1.75, (-1, 1), (-0.25, 1.05), [-1, 0, 1], [0, 1],
                                 ["−1", "0", "1"], ["0", "1"], x_label="ξ")
        self.add(ax, M("<b>Quadratic</b>: 3 nodes, parabolas", 17, INK).next_to(ax, UP, buff=0.12))
        order = np.argsort(d["xi_nodes"])                     # left, middle, right
        for k, a in enumerate(order):
            sh = d["shapes"][a]
            self.add(VMobject(color=[BLUE, PURPLE, ORANGE][k], stroke_width=3.6)
                     .set_points_as_corners([c2p(x, y) for x, y in zip(xi, sh)]))
            self.add(Dot(c2p(d["xi_nodes"][a], 1), color=[BLUE, PURPLE, ORANGE][k], radius=0.07))
        self.add(M("Each: 1 at its own node, 0 at the others.", 15, MUTED)
                 .move_to([-4.7, -3.62, 0]))
        # ---- right: the bar ----------------------------------------------------------------
        xs = np.array(bar["x"])
        xl, ul = np.array(lin["x"]), np.array(lin["u"])
        c2p, ax = make_plot_axes((-1.85, 0.35), 3.9, 1.85, (0, 3), (0, 5), [0, 1, 1.5, 2, 3], [0, 2, 4],
                                 ["0", "1", "1.5", "2", "3"], ["0", "2", "4"], y_label="u")
        self.add(ax, M("<b>Displacement</b> u(x)", 17, INK).next_to(ax, UP, buff=0.12))
        self.add(VMobject(color=ORANGE, stroke_width=7, stroke_opacity=0.55)
                 .set_points_as_corners([c2p(x, u) for x, u in zip(xs, bar["u"])]))
        self.add(plot_curve(c2p, lambda x: 3 * x - x * x / 2, (0, 3), INK, 2.4, dashed=True, num_dashes=30))
        self.add(VMobject(color=BLUE, stroke_width=3.4).set_points_as_corners([c2p(x, u) for x, u in zip(xl, ul)]))
        for x, u in zip(xl, ul):
            self.add(Dot(c2p(x, u), color=BLUE, radius=0.065))
        for x, u in zip(bar["x_nodes"], bar["u_nodes"]):
            self.add(Square(0.15, color=ORANGE, fill_opacity=1, stroke_width=0).move_to(c2p(x, u)))
        c2p, ax = make_plot_axes((-1.85, -2.75), 3.9, 1.85, (0, 3), (0, 3.4), [0, 1, 1.5, 2, 3], [0, 1, 2, 3],
                                 ["0", "1", "1.5", "2", "3"], ["0", "1", "2", "3"], x_label="x", y_label="N")
        self.add(ax, M("<b>Axial force</b> N = EA u′", 17, INK).next_to(ax, UP, buff=0.12))
        self.add(VMobject(color=ORANGE, stroke_width=7, stroke_opacity=0.55)
                 .set_points_as_corners([c2p(x, n) for x, n in zip(xs, bar["N"])]))
        self.add(plot_curve(c2p, lambda x: 3 - x, (0, 3), INK, 2.4, dashed=True, num_dashes=30))
        for e in range(3):
            n = (ul[e + 1] - ul[e]) / (xl[e + 1] - xl[e])
            self.add(Line(c2p(xl[e], n), c2p(xl[e + 1], n), color=BLUE, stroke_width=3.4))
        # ---- legend and reading ---------------------------------------------------------
        pc = (4.85, -0.55)
        self.add(rounded_panel(pc, 4.2, 5.6))
        leg = VGroup(
            legend_row("exact: u = 3x − x²/2", INK, dashed=True, font_size=14),
            legend_row("3 linear elements (4 nodes)", BLUE, font_size=14),
            VGroup(Line(LEFT * 0.21, RIGHT * 0.21, color=ORANGE, stroke_width=7, stroke_opacity=0.55),
                   M("1 quadratic element (3 nodes)", 14, INK)).arrange(RIGHT, buff=0.18),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        notes = VGroup(
            M("<b>Linear</b>: u<sub>h</sub> is exact at the", 14, BLUE),
            M("nodes but straight between them;", 14, BLUE),
            M("N<sub>h</sub> is one constant per element.", 14, BLUE),
            M("<b>Quadratic</b>: u<sub>h</sub> is a parabola and", 14, ORANGE),
            M("N<sub>h</sub> a sloped line, so both match", 14, ORANGE),
            M("the exact solution everywhere,", 14, ORANGE),
            M("with fewer nodes.", 14, ORANGE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        VGroup(leg, notes).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([pc[0], pc[1], 0])
        self.add(leg, notes)


def _q9_shapes(s, t):
    l = lambda x: (x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2)   # nodes at −1, 0, 1
    a, b = l(s), l(t)
    return {(i, j): a[i] * b[j] for i in range(3) for j in range(3)}


class ParametricKinds(Scene):
    """Iso-, sub- and superparametric elements: geometry nodes vs field nodes."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Geometry and displacement need not use the same shape functions",
                        "Squares: geometry nodes (they define x(ξ)).  Dots: displacement nodes (they carry u)."))
        # a 2 × 2 element whose right edge bulges outwards (its mid-node moved right)
        X9 = {(i, j): np.array([1.0 * i, 1.0 * j]) for i in range(3) for j in range(3)}
        X9[(2, 1)] = np.array([2.45, 1.0])
        X9[(1, 1)] = np.array([1.12, 1.0])
        corners = {(i, j): X9[(i, j)] for i in (0, 2) for j in (0, 2)}

        def map9(s, t):
            N = _q9_shapes(s, t)
            return sum(N[k] * X9[k] for k in N)

        def map4(s, t):
            return sum(((1 + (1 if i else -1) * s) * (1 + (1 if j else -1) * t) / 4) * corners[(i, j)]
                       for i in (0, 2) for j in (0, 2))

        kinds = [
            ("Isoparametric", "geometry: 9 nodes, quadratic\ndisplacement: 9 nodes, quadratic",
             map9, "all9", "all9", "same functions: edges may curve", GREEN,
             "linear fields u = α + βx + γy\nare represented exactly", GREEN),
            ("Subparametric", "geometry: 4 corners, bilinear\ndisplacement: 9 nodes, quadratic",
             map4, "corners", "all9", "lower-degree geometry: straight edges", BLUE,
             "linear fields u = α + βx + γy\nare represented exactly", GREEN),
            ("Superparametric", "geometry: 9 nodes, quadratic\ndisplacement: 4 corners, bilinear",
             map9, "all9", "corners", "higher-degree geometry: curved edges", PURPLE,
             "u = x is a parabola in ξ, which a\nbilinear field cannot represent", ROSE),
        ]
        ts = np.linspace(-1, 1, 41)
        for k, (title, spec, mp, geo, fld, tag, tagc, verdict, vc) in enumerate(kinds):
            cx = -4.6 + 4.6 * k
            sc, off = 1.05, np.array([cx - 1.2, -1.55])
            P = lambda s, t: np.array([*(off + sc * mp(s, t)), 0])
            self.add(rounded_panel((cx, -0.35), 4.35, 6.1))
            self.add(M(f"<b>{title}</b>", 20, tagc).move_to([cx, 2.35, 0]))
            self.add(VGroup(*[M(line, 15, MUTED) for line in spec.split("\n")]).arrange(DOWN, buff=0.06)
                     .move_to([cx, 1.75, 0]))
            outline = [P(s, -1) for s in ts] + [P(1, t) for t in ts] + [P(s, 1) for s in ts[::-1]] + \
                      [P(-1, t) for t in ts[::-1]]
            self.add(Polygon(*outline, color=INK, stroke_width=3, fill_color="#DBEAFE", fill_opacity=0.6))
            for c in (-0.5, 0, 0.5):
                self.add(VMobject(color=GRID, stroke_width=1.6).set_points_as_corners([P(c, t) for t in ts]))
                self.add(VMobject(color=GRID, stroke_width=1.6).set_points_as_corners([P(s, c) for s in ts]))
            ref = {(i, j): (i - 1.0, j - 1.0) for i in range(3) for j in range(3)}
            gkeys = list(ref) if geo == "all9" else [(0, 0), (2, 0), (2, 2), (0, 2)]
            fkeys = list(ref) if fld == "all9" else [(0, 0), (2, 0), (2, 2), (0, 2)]
            for key in gkeys:
                p = off + sc * X9[key] if geo == "all9" else off + sc * corners[key]
                self.add(Square(0.24, color=INK, stroke_width=2.4).move_to([*p, 0]))
            for key in fkeys:
                self.add(Dot(P(*ref[key]), color=ORANGE, radius=0.075))
            self.add(M(tag, 15, tagc).move_to([cx, -2.25, 0]))
            self.add(VGroup(*[M(line, 15, vc) for line in verdict.split("\n")]).arrange(DOWN, buff=0.05)
                     .move_to([cx, -2.9, 0]))


class StressJumps(Scene):
    """Axial force of the bar with q = x on the mesh {0, 1, 3}: linear vs quadratic (Ferrite.jl)."""

    def construct(self):
        self.camera.background_color = BG
        J = _load("higherorder.json")["jumps"]
        self.add(header("The stress jumps between elements, for every element degree",
                        "Bar with load q(x) = x, fixed at x = 0, free at x = 3, two elements: [0, 1] and [1, 3].  "
                        "Exact force N = (9 − x²)/2 (dashed)"))
        Nex = lambda x: (9 - x * x) / 2
        for k, (p, title, col) in enumerate((("1", "Linear elements", BLUE), ("2", "Quadratic elements", ORANGE))):
            ox = -5.95 + 6.75 * k
            c2p, ax = make_plot_axes((ox, -2.55), 5.3, 3.0, (0, 3), (0, 5), [0, 1, 2, 3], [0, 1, 2, 3, 4, 5],
                                     x_label="x", y_label="N")
            self.add(ax, M(f"<b>{title}</b>", 19, col).move_to([ox + 2.65, 2.05, 0]))
            self.add(plot_curve(c2p, Nex, (0, 3), INK, 2.4, dashed=True, num_dashes=40))
            for xn in (1.0,):
                self.add(DashedLine(c2p(xn, 0), c2p(xn, 5), color=GRID, stroke_width=1.6, dash_length=0.06))
            els = J[p]["elements"]
            for E in els:
                self.add(VMobject(color=col, stroke_width=4.2).set_points_as_corners(
                    [c2p(x, n) for x, n in zip(E["x"], E["N"])]))
            if p == "1":
                for E in els:
                    xl, xr = E["x"][0], E["x"][-1]
                    self.add(Polygon(*([c2p(xl, E["mean"])] + [c2p(x, Nex(x)) for x in np.linspace(xl, xr, 40)]
                                       + [c2p(xr, E["mean"])]), stroke_width=0, fill_color=col, fill_opacity=0.12))
                a, b = els[0]["N"][-1], els[1]["N"][0]
                self.add(Line(c2p(1, b), c2p(1, a), color=ROSE, stroke_width=5))
                self.add(on_bg(M(f"jump {a - b:.2f}", 16, ROSE)).next_to(c2p(1, (a + b) / 2), LEFT, buff=0.12))
                notes = ["N<sub>h</sub> is constant: the average of N", "over the element (equal shaded areas",
                         "above and below the step)."]
            else:
                for E in els:
                    for x, n in zip(E["gauss_x"], E["gauss_N"]):
                        self.add(Dot(c2p(x, n), color=GREEN, radius=0.085))
                a, b = els[0]["N"][-1], els[1]["N"][0]
                self.add(Line(c2p(1, a), c2p(1, b), color=ROSE, stroke_width=5))
                self.add(on_bg(M(f"jump {b - a:.2f}", 16, ROSE)).next_to(c2p(1, b), UR, buff=0.1))
                end = els[1]["N"][-1]
                self.add(Line(c2p(3, 0), c2p(3, end), color=ROSE, stroke_width=5))
                lab = M(f"N<sub>h</sub>(3) = {end:.2f}, not 0", 16, ROSE).move_to(c2p(1.75, 0.55))
                self.add(lab, arrow(lab.get_right() + RIGHT * 0.08, c2p(2.96, end / 2), color=ROSE, stroke_width=3))
                notes = ["N<sub>h</sub> is linear in each element: much closer,",
                         "exact at the 2 Gauss points (green), but",
                         "it still jumps at x = 1 and misses N(3) = 0."]
            self.add(VGroup(*[M(t, 16, INK) for t in notes]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
                     .move_to([ox + 2.65, 1.2, 0]))
        self.add(M("Both: nodal displacements exact; the average of N<sub>h</sub> over each element is exact "
                   "(4.33 on [0, 1], 2.33 on [1, 3]).", 16, MUTED).move_to([0, -3.55, 0]))
