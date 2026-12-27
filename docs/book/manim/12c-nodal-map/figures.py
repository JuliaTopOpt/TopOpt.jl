"""Static Manim figures for Chapter 19, "Level-Set Method: Nodal Parameterization"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def H_b(t, b):
    return 0.5 * (1.0 + np.tanh(np.asarray(t) / b))


def H_b_prime(t, b):
    th = np.tanh(np.asarray(t) / b)
    return (1.0 / (2.0 * b)) * (1.0 - th**2)


def bilinear_gauss(corner_vals, b):
    """Return (alpha_e, local_pts, phi_q, Hq) for one bilinear cell."""
    g = 1.0 / np.sqrt(3.0)
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    pts, vals = [], []
    for xi, eta in [(-g, -g), (g, -g), (g, g), (-g, g)]:
        N = np.array(
            [
                0.25 * (1 - xi) * (1 - eta),
                0.25 * (1 + xi) * (1 - eta),
                0.25 * (1 + xi) * (1 + eta),
                0.25 * (1 - xi) * (1 + eta),
            ]
        )
        pts.append((xi, eta))
        vals.append(float(N @ corner_vals))
    Hq = H_b(np.array(vals), b)
    alpha = float(np.sum(weights * Hq))
    return alpha, pts, np.array(vals), Hq


# ---------------------------------------------------------------------------
# 1. Quadrature Heaviside map on one element
# ---------------------------------------------------------------------------


class NodalQuadratureMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Quadrature maps nodal values to area fractions",
            "Bilinear interpolation at four Gauss points; H<sub>b</sub> averages the solid indicator",
        )

        panel = rounded_panel([0, -0.35, 0], 9.8, 4.7)

        xc, yc, side = -1.95, -0.55, 2.30
        half = side / 2
        BL = np.array([xc - half, yc - half, 0])
        BR = np.array([xc + half, yc - half, 0])
        TR = np.array([xc + half, yc + half, 0])
        TL = np.array([xc - half, yc + half, 0])
        corner_vals = np.array([-0.9, -0.6, 0.3, 0.8])  # BL, BR, TR, TL: same cell as the cut-cell figure
        b_demo = 0.5  # b = h/2 for a unit cell
        alpha_q, gpts, phiq, Hq = bilinear_gauss(corner_vals, b_demo)

        s_left = 0.9 / (0.9 + 0.8)
        s_right = 0.6 / (0.6 + 0.3)
        left_cut = BL + s_left * (TL - BL)
        right_cut = BR + s_right * (TR - BR)
        solid_poly = Polygon(left_cut, right_cut, TR, TL, fill_color="#DBEAFE", fill_opacity=1, stroke_width=0)
        void_poly = Polygon(BL, BR, right_cut, left_cut, fill_color="#FEF3C7", fill_opacity=1, stroke_width=0)
        cell_border = Polygon(BL, BR, TR, TL, fill_opacity=0, stroke_color=INK, stroke_width=2.8)
        zero_line = Line(left_cut, right_cut, color=ROSE, stroke_width=4.4)
        gamma_lab = M("Γ", 22, ROSE, BOLD).move_to([right_cut[0] + 0.24, right_cut[1] + 0.02, 0])
        alpha_geo = 1 - (s_left + s_right) / 2

        node_dots = VGroup(
            *[
                Dot(p, radius=0.085, color=BLUE if v > 0 else AMBER)
                for p, v in zip([BL, BR, TR, TL], corner_vals)
            ]
        )
        val_labels = VGroup(
            M("−0.9", 20, AMBER, BOLD).next_to(BL, DOWN + LEFT, buff=0.12),
            M("−0.6", 20, AMBER, BOLD).next_to(BR, DOWN + RIGHT, buff=0.12),
            M("+0.3", 20, BLUE, BOLD).next_to(TR, UP + RIGHT, buff=0.12),
            M("+0.8", 20, BLUE, BOLD).next_to(TL, UP + LEFT, buff=0.12),
        )
        q_dots = VGroup()
        for (xi, eta), hq in zip(gpts, Hq):
            qx = xc + xi * half
            qy = yc + eta * half
            color = interpolate_color(ManimColor("#B45309"), ManimColor("#2563EB"), float(hq))
            dot = Dot([qx, qy, 0], radius=0.115, color=color)
            dot.set_stroke(color=BG, width=2.4)
            q_dots.add(dot)
        xq_lab = M("x<sub>q</sub>", 18, INK, BOLD).next_to(q_dots[3], UP, buff=0.09)
        q_vals = VGroup(*[
            M(f"{hq:.2f}", 16, INK).next_to(q_dots[k], RIGHT if gpts[k][0] < 0 else LEFT, buff=0.08)
            for k, hq in enumerate(Hq)
        ])

        formula = VGroup(
            M("α<sub>e</sub> = Σ<sub>q</sub> w<sub>q</sub> H<sub>b</sub>(φ<sub>h</sub>(x<sub>q</sub>))", 24, INK, BOLD),
            M("H<sub>b</sub>(t) = ½ (1 + tanh(t / b))", 19, MUTED),
            M("4 Gauss points, w<sub>q</sub> = 1/4, b = h/2", 17, MUTED),
            M(f"quadrature α<sub>e</sub> = {alpha_q:.3f}", 20, BLUE, BOLD),
            M(f"geometric (marching squares) α<sub>e</sub> = {alpha_geo:.3f}", 17, ROSE),
            M("corners: nodal φ<sub>a</sub>;  blue region: φ<sub>h</sub> &gt; 0", 16, MUTED),
            M("dots: Gauss points labelled with H<sub>b</sub>", 16, MUTED),
        ).arrange(DOWN, buff=0.2)
        formula.move_to([2.15, -0.40, 0])

        self.add(
            head,
            panel,
            void_poly,
            solid_poly,
            cell_border,
            zero_line,
            gamma_lab,
            node_dots,
            val_labels,
            q_dots,
            q_vals,
            formula,
        )


# ---------------------------------------------------------------------------
# 2. Interface width controls H_b and H_b'
# ---------------------------------------------------------------------------


class BandwidthSharpLimit(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The interface width b sets the diffuse transition",
            "Smaller b sharpens H<sub>b</sub> and concentrates H′<sub>b</sub> near the interface",
        )

        panel = rounded_panel([0, -0.35, 0], 8.8, 4.7)

        c2p_top, axes_top = make_plot_axes(
            origin=(-2.70, 0.55),
            width=5.40,
            height=0.95,
            xlim=(-1.0, 1.0),
            ylim=(-0.08, 1.10),
            xticks=[-1.0, 0.0, 1.0],
            yticks=[0.0, 0.5, 1.0],
            xtick_labels=[None, None, None],
            ytick_labels=["0", "0.5", "1"],
            y_label="H<sub>b</sub>(t)",
            tick_font=14,
            label_font=17,
            y_label_buff=0.78,
        )
        sharp_l = Line(c2p_top(-1, 0), c2p_top(0, 0), color=INK, stroke_width=3.4)
        sharp_v = DashedLine(c2p_top(0, 0), c2p_top(0, 1), color=INK, stroke_width=2.0, dash_length=0.06)
        sharp_r = Line(c2p_top(0, 1), c2p_top(1, 1), color=INK, stroke_width=3.4)
        hb_small = plot_curve(c2p_top, lambda t: H_b(t, 0.12), (-1, 1), ROSE, stroke_width=4.0)
        hb_large = plot_curve(c2p_top, lambda t: H_b(t, 0.35), (-1, 1), TEAL, stroke_width=4.0)
        leg = legend_block(
            [
                legend_row(T("sharp step", 14.5, INK), INK, sample_width=0.34),
                legend_row(M("b = 0.12", 14.5, INK), ROSE, sample_width=0.34),
                legend_row(M("b = 0.35", 14.5, INK), TEAL, sample_width=0.34),
            ],
            center=c2p_top(-0.60, 0.74),
            buff=0.07,
        )

        c2p_bot, axes_bot = make_plot_axes(
            origin=(-2.70, -1.40),
            width=5.40,
            height=1.15,
            xlim=(-1.0, 1.0),
            ylim=(0.0, 4.5),
            xticks=[-1.0, 0.0, 1.0],
            xtick_labels=["−1", "0", "1"],
            yticks=[0.0, 2.0, 4.0],
            ytick_labels=["0", "2", "4"],
            x_label="signed-distance coordinate t",
            y_label="H<sub>b</sub>′(t)",
            tick_font=14,
            label_font=17,
            x_label_buff=0.46,
            y_label_buff=0.78,
        )
        hbp_small = plot_curve(c2p_bot, lambda t: H_b_prime(t, 0.12), (-1, 1), ROSE, stroke_width=4.0)
        hbp_large = plot_curve(c2p_bot, lambda t: H_b_prime(t, 0.35), (-1, 1), TEAL, stroke_width=4.0)

        self.add(
            head,
            panel,
            axes_top,
            sharp_l,
            sharp_v,
            sharp_r,
            hb_small,
            hb_large,
            leg,
            axes_bot,
            hbp_small,
            hbp_large,
        )


# ---------------------------------------------------------------------------
# 3. Reverse-mode pullback scatters element cotangents to a shared node
# ---------------------------------------------------------------------------


class ReverseModePullback(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Reverse-mode pullback scatters to shared nodes",
            "Each element cotangent contributes through H<sub>b</sub>′ and shape-function weights",
        )

        panel = rounded_panel([0, -0.35, 0], 9.8, 4.7)

        # 2x2 block of cells around a shared node.
        xc, yc, h = -1.95, -0.55, 1.45
        xs = [xc - h, xc, xc + h]
        ys = [yc - h, yc, yc + h]
        cells = VGroup()
        fills = ["#EFF6FF", "#FFF7ED", "#FFF7ED", "#EFF6FF"]
        idx = 0
        for iy in range(2):
            for ix in range(2):
                rect = Rectangle(
                    width=h,
                    height=h,
                    fill_color=fills[idx],
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.8,
                ).move_to([xs[ix] + h / 2, ys[iy] + h / 2, 0])
                cells.add(rect)
                idx += 1

        node_dots = VGroup()
        for x in xs:
            for y in ys:
                if abs(x - xc) < 1e-6 and abs(y - yc) < 1e-6:
                    continue
                node_dots.add(Dot([x, y, 0], radius=0.060, color=MUTED))

        cell_centers = [
            np.array([xs[0] + h / 2, ys[1] + h / 2, 0]),
            np.array([xs[1] + h / 2, ys[1] + h / 2, 0]),
            np.array([xs[0] + h / 2, ys[0] + h / 2, 0]),
            np.array([xs[1] + h / 2, ys[0] + h / 2, 0]),
        ]
        cell_labels = VGroup()
        for k, center in enumerate(cell_centers):
            cell_labels.add(M(f"ᾱ<sub>{k + 1}</sub>", 26, INK, BOLD).move_to(center))

        node_pt = np.array([xc, yc, 0])
        arrows = VGroup()
        for center in cell_centers:
            direction = node_pt - center
            direction = direction / np.linalg.norm(direction)
            start = center + direction * 0.45
            end = node_pt - direction * 0.20
            arrows.add(arrow(start, end, color=TEAL, stroke_width=3.2, tip_length=0.13))
        central_node = Dot(node_pt, radius=0.115, color=ORANGE)
        central_node.set_stroke(color=BG, width=2.4)
        node_lab = T("a", 22, ORANGE, BOLD).move_to([xc + 0.42, yc, 0])

        notes = VGroup(
            M("g<sub>φ</sub> = A<sup>T</sup> g<sub>α</sub>", 34, INK, BOLD),
            T("element cotangents add at node a", 19, MUTED),
        ).arrange(DOWN, buff=0.28)
        notes.move_to([2.35, -0.25, 0])

        self.add(
            head,
            panel,
            cells,
            node_dots,
            cell_labels,
            arrows,
            central_node,
            node_lab,
            notes,
        )


# ---------------------------------------------------------------------------
# Computed figures added for the learner review
# ---------------------------------------------------------------------------

GQ = 0.5 / np.sqrt(3.0)  # Gauss offsets from the cell centre in units of h


def alpha_shift(x0, b):
    """Area fraction of a unit cell for the straight interface phi = x0 - x
    (solid to the left of x = x0) with four Gauss points."""
    xq = np.array([0.5 - GQ, 0.5 + GQ])
    return float(np.mean(H_b(x0 - xq, b)))


class GaussStaircase(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The interface width must be resolved by the four Gauss points",
            "A straight interface φ = x₀ − x slides across one cell of width h; solid lies to the left of x₀",
        )
        bs = [(0.01, INK, "b → 0 (b = 0.01h)"), (0.25, ROSE, "b = h/4"), (0.5, BLUE, "b = h/2 (default)"), (2.0, TEAL, "b = 2h")]
        lp = rounded_panel([-3.55, -0.5, 0], 6.75, 5.5)
        rp = rounded_panel([3.55, -0.5, 0], 6.75, 5.5)
        # left: H_b across the cell with the Gauss sample locations, interface at x0 = 0.35
        x0 = 0.35
        c2p, ax = make_plot_axes(origin=(-5.95, -1.4), width=5.15, height=2.75, xlim=(-0.5, 1.5), ylim=(0, 1.05),
                                 xticks=[-0.5, 0, 0.5, 1, 1.5], yticks=[0, 0.5, 1], x_label="x / h",
                                 y_label="H<sub>b</sub>(x₀ − x)", tick_font=13, label_font=15, x_label_buff=0.42, y_label_buff=0.7)
        g = VGroup(ax)
        g.add(Rectangle(width=c2p(1, 0)[0] - c2p(0, 0)[0], height=2.75, fill_color="#F1F5F9", fill_opacity=1,
                        stroke_width=0).move_to((c2p(0, 0) + c2p(1, 1.05)) / 2))
        g.add(ax.copy())
        for xq in (0.5 - GQ, 0.5 + GQ):
            g.add(DashedLine(c2p(xq, 0), c2p(xq, 1.05), color=AXIS, stroke_width=1.5, dash_length=0.06))
        for b, col, lab in bs[1:]:
            g.add(plot_curve(c2p, lambda x, b=b: H_b(x0 - x, b), (-0.5, 1.5), col, stroke_width=3.2))
            for xq in (0.5 - GQ, 0.5 + GQ):
                g.add(Dot(c2p(xq, H_b(x0 - xq, b)), radius=0.06, color=col))
        g.add(DashedLine(c2p(x0, 0), c2p(x0, 1.05), color=ROSE, stroke_width=1.2, dash_length=0.04))
        g.add(M("x₀", 14, ROSE).move_to(c2p(x0, 1.12)))
        g.add(T("cell", 13, MUTED).move_to(c2p(0.5, 0.06)))
        g.add(M("Gauss points at x = h/2 ± h/(2√3)", 14, MUTED).move_to([-3.55, -2.5, 0]))
        g.add(T("What the Gauss points see (x₀ = 0.35h)", 18, INK, BOLD).move_to([-3.55, 1.9, 0]))
        # right: alpha vs x0
        c2q, ax2 = make_plot_axes(origin=(1.05, -1.4), width=5.3, height=2.75, xlim=(-0.25, 1.25), ylim=(0, 1.05),
                                  xticks=[0, 0.5, 1], yticks=[0, 0.25, 0.5, 0.75, 1], x_label="interface position x₀ / h",
                                  y_label="α<sub>e</sub>", tick_font=13, label_font=15, x_label_buff=0.42, y_label_buff=0.55)
        r = VGroup(ax2)
        r.add(VMobject().set_points_as_corners([c2q(-0.25, 0), c2q(0, 0), c2q(1, 1), c2q(1.25, 1)]).set_stroke(PURPLE, 6, opacity=0.35))
        errs = {}
        xx = np.linspace(-0.25, 1.25, 601)
        for b, col, lab in bs:
            a = [alpha_shift(x, b) for x in xx]
            r.add(VMobject().set_points_as_corners([c2q(x, y) for x, y in zip(xx, a)]).set_stroke(col, 3))
            inside = (xx >= 0) & (xx <= 1)
            errs[b] = max(abs(np.array(a)[inside] - xx[inside]))
        r.add(M("α<sub>e</sub> as the interface slides", 18, INK, BOLD).move_to([3.55, 1.9, 0]))
        short = {0.01: "b = 0.01h", 0.25: "b = h/4", 0.5: "b = h/2", 2.0: "b = 2h"}
        rows = [legend_row("x₀/h (geometric)", PURPLE, font_size=16)]
        rows += [legend_row(f"{short[b]}: {errs[b]:.2f}", col, font_size=16) for b, col, lab in bs]
        rows.append(M("numbers: max error", 16, MUTED))
        cols = VGroup(*[VGroup(*rows[i:i + 3]).arrange(DOWN, aligned_edge=LEFT, buff=0.08) for i in (0, 3)])
        r.add(cols.arrange(RIGHT, aligned_edge=UP, buff=0.6).move_to([3.55, -2.62, 0]))  # under the axes, inside the panel
        notes = VGroup(
            M("As b → 0, α<sub>e</sub> becomes a staircase (values 0, ½, 1; an oblique interface can also give ¼, ¾) with zero slope between jumps.", 14, MUTED),
            M("b = 2h is smooth but far from the geometric fraction: the interface is spread over several cells.", 14, MUTED),
        ).arrange(DOWN, buff=0.08).move_to([0, -3.58, 0])
        self.add(head, lp, rp, g, r, notes)


class ScaleAndProjection(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Only φ/b matters; H_b maps geometry, not density",
            "Left: one zero contour, two scalings. Right: H<sub>b</sub> next to the density projections of the filters chapter",
        )
        lp = rounded_panel([-3.55, -0.65, 0], 6.85, 5.8)
        rp = rounded_panel([3.55, -0.65, 0], 6.85, 5.8)
        b = 0.5
        c2p, ax = make_plot_axes(origin=(-5.95, -2.1), width=5.15, height=2.55, xlim=(-3, 3), ylim=(0, 1.05),
                                 xticks=[-3, -2, -1, 0, 1, 2, 3], yticks=[0, 0.5, 1], x_label="x (cells), interface at x = 0",
                                 y_label="H<sub>b</sub>(φ)", tick_font=13, label_font=15, x_label_buff=0.42, y_label_buff=0.7)
        L = VGroup(ax, T("Same Γ, φ = −x versus φ = −3x, b = h/2", 17, INK, BOLD).move_to([-3.55, 1.9, 0]))
        L.add(plot_curve(c2p, lambda x: H_b(-x, b), (-3, 3), BLUE, 3.4))
        L.add(plot_curve(c2p, lambda x: H_b(-3 * x, b), (-3, 3), ROSE, 3.4))
        w1 = 2 * b * np.arctanh(0.8)
        L.add(VGroup(legend_row(f"φ = −x: 10–90 % width {w1:.2f} cells", BLUE),
                     legend_row(f"φ = −3x: 10–90 % width {w1 / 3:.2f} cells", ROSE)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([-3.4, 1.05, 0]))
        L.add(M("Scaling the nodal values by 3 sharpens the interface by 3 without", 13, MUTED).move_to([-3.55, -2.95, 0]))
        L.add(M("moving it: a hidden degree of freedom (flattening φ creates gray).", 13, MUTED).move_to([-3.55, -3.25, 0]))
        c2q, ax2 = make_plot_axes(origin=(0.95, -2.1), width=5.4, height=2.4, xlim=(0, 1), ylim=(0, 1.05),
                                  xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1], x_label="input ρ (density) or ½ + t (signed distance)",
                                  y_label="output", tick_font=13, label_font=15, x_label_buff=0.42, y_label_buff=0.7)
        R = VGroup(ax2, M("H<sub>b</sub> versus density projections (β = 8)", 17, INK, BOLD).move_to([3.55, 1.9, 0]))
        beta, eta = 8.0, 0.5
        guest = lambda r: 1 - np.exp(-beta * r) + r * np.exp(-beta)
        wls = lambda r: (np.tanh(beta * eta) + np.tanh(beta * (r - eta))) / (np.tanh(beta * eta) + np.tanh(beta * (1 - eta)))
        R.add(plot_curve(c2q, guest, (0, 1), AMBER, 3.2))
        R.add(plot_curve(c2q, wls, (0, 1), TEAL, 3.2))
        R.add(plot_curve(c2q, lambda r: H_b(r - 0.5, 1 / beta), (0, 1), BLUE, 3.0, dashed=True, num_dashes=30))
        R.add(VGroup(legend_row("Guest: 1 − e<sup>−βρ</sup> + ρe<sup>−β</sup>", AMBER), legend_row("tanh projection, η = ½", TEAL),
                     legend_row("H<sub>b</sub>(ρ − ½), b = 1/β (lies on the tanh curve)", BLUE, dashed=True)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([3.55, 0.95, 0]))
        R.add(M("Same tanh shape, different job: H<sub>b</sub> turns a signed distance into", 13, MUTED).move_to([3.55, -2.95, 0]))
        R.add(M("an area fraction; projections push a filtered density toward 0 or 1.", 13, MUTED).move_to([3.55, -3.25, 0]))
        self.add(head, lp, rp, L, R)


def patch_alpha(phi, b):
    """2 x 2 patch of unit cells, nodal phi (3 x 3, row 0 bottom); returns 2 x 2 alpha (row 0 bottom)."""
    out = np.zeros((2, 2))
    for j in range(2):
        for i in range(2):
            cv = np.array([phi[j, i], phi[j, i + 1], phi[j + 1, i + 1], phi[j + 1, i]])
            out[j, i] = bilinear_gauss(cv, b)[0]
    return out


class PullbackNumbers(Scene):
    def construct(self):
        self.camera.background_color = BG
        b = 0.5
        phi = np.array([[0.9, 0.5, 0.1], [0.6, 0.2, -0.3], [0.3, -0.2, -0.7]])  # row 0 bottom
        abar = np.array([[-1.2, -0.8], [-0.5, -0.3]])  # dJ/dalpha_e (compliance-like, negative)
        a0 = patch_alpha(phi, b)
        eps = 1e-6
        ph = phi.copy(); ph[1, 1] += eps
        A_col = (patch_alpha(ph, b) - a0) / eps  # d alpha_e / d phi_centre (finite difference)
        # analytic column from the quadrature rule
        g = 1 / np.sqrt(3)
        A_an = np.zeros((2, 2))
        for j in range(2):
            for i in range(2):
                cv = np.array([phi[j, i], phi[j, i + 1], phi[j + 1, i + 1], phi[j + 1, i]])
                # local index of the centre node in this cell
                loc = {(0, 0): 2, (0, 1): 3, (1, 0): 1, (1, 1): 0}[(j, i)]
                s = 0.0
                for xi, et in [(-g, -g), (g, -g), (g, g), (-g, g)]:
                    N = np.array([(1 - xi) * (1 - et), (1 + xi) * (1 - et), (1 + xi) * (1 + et), (1 - xi) * (1 + et)]) / 4
                    s += 0.25 * H_b_prime(N @ cv, b) * N[loc]
                A_an[j, i] = s
        g_c = float((abar * A_an).sum())
        Jf = lambda p: float((abar * patch_alpha(p, b)).sum())
        g_fd = (Jf(ph) - Jf(phi)) / eps
        head = header(
            "Forward and reverse through the nodal map, with numbers",
            "2 × 2 cells sharing the centre node a, b = h/2; J is linear in α with cotangents ᾱ<sub>e</sub> = ∂J/∂α<sub>e</sub>",
        )
        out = VGroup()
        sz = 1.6
        for k, (ttl, sub) in enumerate([("Forward: nudge φ<sub>a</sub>", "column a of A: ∂α<sub>e</sub>/∂φ<sub>a</sub>"),
                                        ("Reverse: gather the cotangents", "g<sub>a</sub> = Σ<sub>e</sub> ᾱ<sub>e</sub> ∂α<sub>e</sub>/∂φ<sub>a</sub>")]):
            cx = -3.6 + 7.2 * k
            out.add(rounded_panel([cx, -0.45, 0], 6.6, 5.3))
            out.add(M(ttl, 18, INK, BOLD).move_to([cx, 1.95, 0]))
            out.add(M(sub, 16, MUTED).move_to([cx, 1.6, 0]))
            org = np.array([cx - sz, -2.2, 0])
            P = lambda i, j, org=org: org + np.array([i * sz, j * sz, 0])
            for j in range(2):
                for i in range(2):
                    sq = Square(side_length=sz, stroke_color=INK, stroke_width=1.5, fill_color=interpolate_color(ManimColor("#FEF3C7"), ManimColor("#BFDBFE"), a0[j, i]), fill_opacity=1).move_to(P(i + 0.5, j + 0.5))
                    out.add(sq)
                    if k == 0:
                        out.add(M(f"α = {a0[j, i]:.3f}", 16, INK).move_to(P(i + 0.5, j + 0.72)))
                        out.add(VGroup(M("∂α/∂φ<sub>a</sub>", 16, BLUE, BOLD), M(f"= {A_an[j, i]:.3f}", 16, BLUE, BOLD)).arrange(DOWN, buff=0.05).move_to(P(i + 0.5, j + 0.36)))
                    else:
                        far = 0.66 if j == 1 else 0.34  # keep the text on the side away from the centre node
                        out.add(M(f"ᾱ = {abar[j, i]:+.1f}", 16, ROSE, BOLD).move_to(P(i + 0.5, j + far + 0.13)))
                        out.add(M(f"× {A_an[j, i]:.3f}", 16, INK).move_to(P(i + 0.5, j + far - 0.13)))
                        c = P(i + 0.5, j + 0.5)
                        # arrow tips stop short of the node so the "a" and nodal-value labels stay clear
                        out.add(arrow(c + 0.2 * (P(1, 1) - c), P(1, 1) + 0.45 * (c - P(1, 1)) / np.linalg.norm(c - P(1, 1)), color=TEAL, stroke_width=3, tip_length=0.1))
            for j in range(3):
                for i in range(3):
                    out.add(T(f"{phi[j, i]:+.1f}", 16, BLUE if phi[j, i] > 0 else AMBER, BOLD).move_to(P(i, j) + np.array([-0.3 if i < 2 else 0.3, -0.18 if j < 2 else 0.18, 0])))
            out.add(Dot(P(1, 1), radius=0.09, color=ORANGE))
            out.add(T("a", 16, ORANGE, BOLD).move_to(P(1, 1) + np.array([0.18, 0.18, 0])))
        out.add(VGroup(M(f"Σ<sub>e</sub> ∂α<sub>e</sub>/∂φ<sub>a</sub> = {A_an.sum():.3f}", 16, INK),
                       M(f"finite-difference check: max error {abs(A_col - A_an).max():.1e}", 16, MUTED)).arrange(DOWN, buff=0.05).move_to([-3.6, -2.8, 0]))
        out.add(VGroup(M(f"g<sub>a</sub> = {g_c:.4f}", 16, TEAL, BOLD), M(f"finite difference of J: {g_fd:.4f}", 16, MUTED)).arrange(DOWN, buff=0.05).move_to([3.6, -2.8, 0]))
        notes = VGroup(
            M("Numbers at the grid nodes: nodal values φ (blue +, amber −). Cell colour: α (amber 0 → blue 1).", 16, MUTED),
            M("Reverse mode never forms A: it multiplies each cell's cotangent by its local entry and adds the products at the node.", 16, MUTED),
        ).arrange(DOWN, buff=0.06).move_to([0, -3.6, 0])
        self.add(head, out, notes)


class CoareaStrip(Scene):
    def construct(self):
        self.camera.background_color = BG
        a, c = 1.6, 0.9
        f = lambda X, Y: 1 - (X / a) ** 2 - (Y / c) ** 2
        th = np.linspace(0, 2 * np.pi, 20000, endpoint=False)  # closed curve: no repeated endpoint

        def contour(t):  # the level set {φ = t}, sampled
            return a * np.sqrt(1 - t) * np.cos(th), c * np.sqrt(1 - t) * np.sin(th)

        def enclosed(x, y):  # shoelace area of a closed polygon
            return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

        dt_num = 0.01
        strip_area = (enclosed(*contour(0.0)) - enclosed(*contour(dt_num))) / dt_num
        px, py = contour(0.0)
        ds = np.hypot(np.roll(px, -1) - px, np.roll(py, -1) - py)
        grad = np.hypot(2 * px / a ** 2, 2 * py / c ** 2)
        line_int = float((ds / grad).sum())
        perim = float(ds.sum())
        head = header(
            "Coarea formula: area = length × thickness",
            "The strip {t &lt; φ &lt; t + dt} is thin where φ is steep and thick where it is flat; its thickness is dt / |∇φ|",
        )
        S = 1.75
        org = np.array([-3.0, -0.25, 0])
        to_s = lambda x, y: org + np.array([x * S, y * S, 0])
        g = VGroup()
        tt = np.linspace(0, 2 * np.pi, 300)
        dt = 0.18
        for k, t in enumerate([0.0, dt]):
            s = np.sqrt(1 - t)
            g.add(VMobject().set_points_as_corners([to_s(a * s * np.cos(u), c * s * np.sin(u)) for u in tt]).set_stroke(ROSE if t == 0 else INK, 3 if t == 0 else 2))
        outer = [to_s(a * np.cos(u), c * np.sin(u)) for u in tt]
        inner = [to_s(a * np.sqrt(1 - dt) * np.cos(u), c * np.sqrt(1 - dt) * np.sin(u)) for u in tt[::-1]]
        g.add(Polygon(*(outer + inner), fill_color=ORANGE, fill_opacity=0.35, stroke_width=0))
        for u, lab in [(0.0, "flat side: thick"), (np.pi / 2, "steep side: thin")]:
            p0 = to_s(a * np.cos(u), c * np.sin(u))
            g.add(Dot(p0, radius=0.05, color=INK))
            gx, gy = 2 * a * np.cos(u) / a ** 2, 2 * c * np.sin(u) / c ** 2
            if u == 0:
                lm = VGroup(M(f"{lab},", 14, INK), M(f"|∇φ| = {np.hypot(gx, gy):.2f}", 14, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
                g.add(lm.next_to(p0, RIGHT, buff=0.15))
            else:
                g.add(M(f"{lab}, |∇φ| = {np.hypot(gx, gy):.2f}", 14, INK).move_to(p0 + np.array([0, 0.35, 0])))
        g.add(M("φ = 1 − x²/1.6² − y²/0.9²  (not a signed distance)", 15, MUTED).move_to([-2.6, -2.25, 0]))
        g.add(M(f"Γ = {{φ = 0}} (red), φ = {dt} (black); strip shaded", 14, MUTED).move_to([-2.6, -2.6, 0]))
        rp = rounded_panel([4.45, -0.4, 0], 4.7, 4.4)
        box = VGroup(
            T("Numerical check (dt = 0.01)", 17, INK, BOLD),
            M(f"strip area / dt = {strip_area:.4f}", 16, ORANGE, BOLD),
            M(f"∫<sub>Γ</sub> ds / |∇φ| = {line_int:.4f}", 16, ROSE, BOLD),
            M(f"perimeter ∫<sub>Γ</sub> ds = {perim:.4f}", 15, MUTED),
            M("so ∫ g δ(φ) dx = ∫<sub>Γ</sub> g / |∇φ| ds;", 15, INK),
            M("for a signed distance |∇φ| = 1 and the", 15, INK),
            M("strip measure is the arc length.", 15, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.45, -0.4, 0])
        self.add(head, g, rp, box)


class OneDNodalMap(Scene):
    """The whole nodal map in 1D: nodal values -> piecewise-linear phi_h -> H_b -> Gauss samples -> alpha_e."""

    def construct(self):
        self.camera.background_color = BG
        b = 0.5
        nodes = np.arange(9, dtype=float)
        phi = np.array([-1.6, -0.9, -0.2, 0.45, 1.3, 1.0, 0.35, -0.3, -1.1])
        xq_loc = np.array([0.5 - GQ, 0.5 + GQ])
        head = header(
            "The nodal map in one dimension",
            "Nodal values φ<sub>a</sub> → piecewise-linear φ<sub>h</sub> → H<sub>b</sub>(φ<sub>h</sub>) → two Gauss samples per cell → α<sub>e</sub>; b = h/2",
        )
        c2p, ax = make_plot_axes(origin=(-6.0, 0.05), width=11.5, height=2.2, xlim=(0, 8), ylim=(-1.8, 1.6),
                                 xticks=list(range(9)), yticks=[-1, 0, 1], y_label="φ", tick_font=12, label_font=16, y_label_buff=0.45)
        g = VGroup(ax, DashedLine(c2p(0, 0), c2p(8, 0), color=AXIS, stroke_width=1.2, dash_length=0.06))
        g.add(VMobject().set_points_as_corners([c2p(x, y) for x, y in zip(nodes, phi)]).set_stroke(INK, 3))
        for x, y in zip(nodes, phi):
            g.add(Dot(c2p(x, y), radius=0.07, color=BLUE if y > 0 else AMBER))
        c2q, ax2 = make_plot_axes(origin=(-6.0, -3.0), width=11.5, height=2.1, xlim=(0, 8), ylim=(0, 1.05),
                                  xticks=list(range(9)), yticks=[0, 0.5, 1], x_label="x / h", y_label="H<sub>b</sub>, α<sub>e</sub>",
                                  tick_font=12, label_font=16, x_label_buff=0.4, y_label_buff=0.75)
        g.add(ax2)
        xx = np.linspace(0, 8, 801)
        ph = np.interp(xx, nodes, phi)
        alphas = []
        for e in range(8):
            xq = e + xq_loc
            hq = H_b(np.interp(xq, nodes, phi), b)
            al = hq.mean()
            alphas.append(al)
            g.add(Rectangle(width=c2q(1, 0)[0] - c2q(0, 0)[0] - 0.04, height=c2q(0, al)[1] - c2q(0, 0)[1], fill_color="#BFDBFE",
                            fill_opacity=0.8, stroke_width=0).move_to((c2q(e, 0) + c2q(e + 1, al)) / 2))
            # tall bars: value near the bar bottom, clear of the H_b curve; short bars: value above the bar
            g.add(T(f"{al:.2f}", 13, BLUE, BOLD).move_to(c2q(e + 0.5, 0.1 if al > 0.3 else al + 0.12)))
            for x, h in zip(xq, hq):
                g.add(Dot(c2q(x, h), radius=0.055, color=ROSE))
        g.add(VMobject().set_points_as_corners([c2q(x, y) for x, y in zip(xx, H_b(ph, b))]).set_stroke(ROSE, 2.5))
        g.add(VGroup(VGroup(Dot(radius=0.07, color=BLUE), M("φ<sub>a</sub> &gt; 0", 16, INK), Dot(radius=0.07, color=AMBER), M("φ<sub>a</sub> &lt; 0", 16, INK)).arrange(RIGHT, buff=0.12),
                     legend_row("H<sub>b</sub>(φ<sub>h</sub>(x)), dots: Gauss samples", ROSE, font_size=16),
                     legend_row("α<sub>e</sub> = mean of the two samples (bars)", "#93C5FD", font_size=16)).arrange(RIGHT, buff=0.6).move_to([0, -0.55, 0]))
        notes = M("Only cells within a few b of a zero crossing have 0 &lt; α<sub>e</sub> &lt; 1, and only their nodes receive a sizeable gradient.", 14, MUTED).move_to([0, -3.85, 0])
        self.add(head, g, notes)


class ExtensionSketches(Scene):
    """Schematic sketches of the literature extensions (not implemented in TopOpt.jl)."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Geometry behind the level-set extensions (schematic)",
            "Manufacturing constraints and multi-phase level sets from the literature; not implemented in TopOpt.jl",
        )
        out = VGroup()
        cs = [(-4.7, 0.55), (0.0, 0.55), (4.7, 0.55), (-2.35, -2.55), (2.35, -2.55)]
        titles = ["maximum thickness", "minimum thickness", "minimum member distance", "molding direction", "multi-phase: 2 level sets, 4 phases"]
        for (cx, cy), t in zip(cs, titles):
            out.add(rounded_panel([cx, cy, 0], 4.45, 2.85))
            out.add(T(t, 16, INK, BOLD).move_to([cx, cy + 1.15, 0]))
        # max thickness: thick blob, skeleton, inscribed circle
        cx, cy = cs[0]
        blob = RoundedRectangle(width=3.2, height=1.5, corner_radius=0.7, fill_color="#BFDBFE", fill_opacity=1, stroke_color=INK, stroke_width=2).move_to([cx, cy - 0.15, 0])
        out.add(blob, Line([cx - 0.85, cy - 0.15, 0], [cx + 0.85, cy - 0.15, 0], color=PURPLE, stroke_width=3))
        out.add(Circle(radius=0.75, color=ROSE, stroke_width=2.5).move_to([cx + 0.85, cy - 0.15, 0]))
        out.add(M("2 max d<sub>Ω</sub> &gt; t<sub>max</sub>", 14, ROSE).move_to([cx, cy - 1.15, 0]))
        # min thickness: thin bar
        cx, cy = cs[1]
        out.add(Polygon([cx - 1.6, cy - 0.6, 0], [cx - 0.3, cy - 0.05, 0], [cx + 0.3, cy - 0.05, 0], [cx + 1.6, cy - 0.6, 0],
                        [cx + 1.6, cy + 0.3, 0], [cx + 0.3, cy + 0.05, 0], [cx - 0.3, cy + 0.05, 0], [cx - 1.6, cy + 0.3, 0],
                        fill_color="#BFDBFE", fill_opacity=1, stroke_color=INK, stroke_width=2))
        out.add(Circle(radius=0.12, color=ROSE, stroke_width=2.5).move_to([cx, cy, 0]))
        out.add(M("thin neck: skeleton value d<sub>Ω</sub> &lt; t<sub>min</sub>/2", 14, ROSE).move_to([cx, cy - 1.15, 0]))
        # min member distance: two members close
        cx, cy = cs[2]
        out.add(RoundedRectangle(width=1.2, height=1.6, corner_radius=0.3, fill_color="#BFDBFE", fill_opacity=1, stroke_color=INK, stroke_width=2).move_to([cx - 0.8, cy - 0.15, 0]))
        out.add(RoundedRectangle(width=1.2, height=1.6, corner_radius=0.3, fill_color="#BFDBFE", fill_opacity=1, stroke_color=INK, stroke_width=2).move_to([cx + 0.75, cy - 0.15, 0]))
        out.add(DoubleArrow([cx - 0.2, cy - 0.15, 0], [cx + 0.15, cy - 0.15, 0], buff=0, color=ROSE, stroke_width=2.5, tip_length=0.1))
        out.add(M("gap: void-side d<sub>Ω</sub> &lt; ℓ<sub>min</sub>/2", 14, ROSE).move_to([cx, cy - 1.15, 0]))
        # molding: undercut shadow
        cx, cy = cs[3]
        shape = Polygon([cx - 1.5, cy - 0.7, 0], [cx + 1.5, cy - 0.7, 0], [cx + 1.5, cy - 0.1, 0], [cx + 0.6, cy - 0.1, 0], [cx + 0.6, cy + 0.5, 0],
                        [cx - 0.2, cy + 0.5, 0], [cx - 0.2, cy + 0.15, 0], [cx - 0.9, cy + 0.15, 0], [cx - 0.9, cy - 0.1, 0], [cx - 1.5, cy - 0.1, 0],
                        fill_color="#BFDBFE", fill_opacity=1, stroke_color=INK, stroke_width=2)
        out.add(shape)
        out.add(Polygon([cx - 0.9, cy - 0.1, 0], [cx - 0.2, cy - 0.1, 0], [cx - 0.2, cy + 0.15, 0], [cx - 0.9, cy + 0.15, 0], fill_color=ROSE, fill_opacity=0.25, stroke_width=0))
        out.add(arrow([cx + 1.9, cy - 0.5, 0], [cx + 1.9, cy + 0.6, 0], color=TEAL, stroke_width=3))
        out.add(M("mold pull d", 13, TEAL).move_to([cx + 1.35, cy + 0.8, 0]))  # inside the card
        out.add(M("undercut (red): n·d &lt; 0\non a face hidden from d", 14, ROSE).move_to([cx, cy - 1.12, 0]))
        # multi-phase Vese-Chan
        cx, cy = cs[4]
        c1 = Circle(radius=0.7, fill_color="#BFDBFE", fill_opacity=0.7, stroke_color=BLUE, stroke_width=2.5).move_to([cx - 0.35, cy - 0.15, 0])
        c2 = Circle(radius=0.7, fill_color="#FDE68A", fill_opacity=0.7, stroke_color=AMBER, stroke_width=2.5).move_to([cx + 0.35, cy - 0.15, 0])
        out.add(c1, c2)
        out.add(M("φ₁ &gt; 0", 12, BLUE).move_to([cx - 0.62, cy + 0.72, 0]), M("φ₂ &gt; 0", 12, AMBER).move_to([cx + 0.62, cy + 0.72, 0]),
                M("both", 12, INK).move_to([cx, cy - 0.15, 0]), M("neither", 12, MUTED).move_to([cx + 1.6, cy + 0.5, 0]))
        out.add(M("sign pairs (±, ±) give\n2<sup>n</sup> phases from n fields", 14, INK).move_to([cx, cy - 1.12, 0]))
        self.add(head, out)
