"""Static Manim figures for Chapter 12c, "Level-Set Method: Nodal Parameterization"."""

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
        corner_vals = np.array([0.8, 0.3, -0.4, -0.6])
        b_demo = 0.55
        _, gpts, _, Hq = bilinear_gauss(corner_vals, b_demo)

        s_left = 0.8 / (0.8 - (-0.6))
        s_right = 0.3 / (0.3 - (-0.4))
        left_cut = BL + s_left * (TL - BL)
        right_cut = BR + s_right * (TR - BR)
        solid_poly = Polygon(BL, BR, right_cut, left_cut, fill_color="#DBEAFE", fill_opacity=1, stroke_width=0)
        cell_border = Polygon(BL, BR, TR, TL, fill_opacity=0, stroke_color=INK, stroke_width=2.8)
        zero_line = Line(left_cut, right_cut, color=ROSE, stroke_width=4.4)
        gamma_lab = M("Γ", 22, ROSE, BOLD).move_to([right_cut[0] + 0.24, right_cut[1] + 0.02, 0])

        node_dots = VGroup(
            *[
                Dot(p, radius=0.085, color=BLUE if v > 0 else AMBER)
                for p, v in zip([BL, BR, TR, TL], corner_vals)
            ]
        )
        val_labels = VGroup(
            M("+0.8", 20, BLUE, BOLD).next_to(BL, DOWN + LEFT, buff=0.12),
            M("+0.3", 20, BLUE, BOLD).next_to(BR, DOWN + RIGHT, buff=0.12),
            M("−0.4", 20, AMBER, BOLD).next_to(TR, UP + RIGHT, buff=0.12),
            M("−0.6", 20, AMBER, BOLD).next_to(TL, UP + LEFT, buff=0.12),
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

        formula = VGroup(
            M("α<sub>e</sub> = Σ<sub>q</sub> w<sub>q</sub> H<sub>b</sub>(φ<sub>h</sub>(x<sub>q</sub>))", 24, INK, BOLD),
            M("H<sub>b</sub>(t) = ½ (1 + tanh(t / b))", 19, MUTED),
            M("4 Gauss points, w<sub>q</sub> = 1/4", 17, MUTED),
        ).arrange(DOWN, buff=0.22)
        formula.move_to([2.15, -0.20, 0])

        self.add(
            head,
            panel,
            solid_poly,
            cell_border,
            zero_line,
            gamma_lab,
            node_dots,
            val_labels,
            q_dots,
            xq_lab,
            formula,
        )


# ---------------------------------------------------------------------------
# 2. Bandwidth controls H_b and H_b'
# ---------------------------------------------------------------------------


class BandwidthSharpLimit(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Bandwidth sets the diffuse interface width",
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
