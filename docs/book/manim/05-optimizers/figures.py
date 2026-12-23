"""Static Manim figures for Chapter 9, "Optimizers: Problems and Optimality"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def wedge_polygon(center, radius, a0_deg, a1_deg, color, opacity):
    angles = np.linspace(np.deg2rad(a0_deg), np.deg2rad(a1_deg), 48)
    pts = [[center[0], center[1], 0]]
    pts.extend([[center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), 0] for a in angles])
    return Polygon(*pts, fill_color=color, fill_opacity=opacity, stroke_width=0)


def wedge_rays(center, radius, a0_deg, a1_deg, color, width=3.0):
    rays = VGroup()
    for a in (a0_deg, a1_deg):
        rad = np.deg2rad(a)
        end = [center[0] + radius * np.cos(rad), center[1] + radius * np.sin(rad), 0]
        rays.add(Line([center[0], center[1], 0], end, color=color, stroke_width=width))
    return rays


# ---------------------------------------------------------------------------
# 1. Cone, dual cone, and polar cone
# ---------------------------------------------------------------------------


class ConesDuality(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "A cone, its dual, and its polar",
            "The sign of y<sup>T</sup>x over K determines K* and K° = −K*",
        )

        center = [-3.40, -0.25, 0]
        radius = 2.35
        a_k = 18.0
        k_star0, k_star1 = a_k - 90.0, 90.0 - a_k
        k_pol0, k_pol1 = k_star0 + 180.0, k_star1 + 180.0

        fills = VGroup(
            wedge_polygon(center, radius, k_star0, k_star1, TEAL, 0.10),
            wedge_polygon(center, radius, k_pol0, k_pol1, PURPLE, 0.16),
            wedge_polygon(center, radius, -a_k, a_k, BLUE, 0.28),
        )
        rays = VGroup(
            wedge_rays(center, radius, k_star0, k_star1, TEAL, 2.8),
            wedge_rays(center, radius, k_pol0, k_pol1, PURPLE, 2.8),
            wedge_rays(center, radius, -a_k, a_k, BLUE, 3.0),
        )
        axes = VGroup(
            Line(
                [center[0] - 2.70, center[1], 0],
                [center[0] + 2.70, center[1], 0],
                color=GRID,
                stroke_width=1.3,
            ),
            Line(
                [center[0], center[1] - 2.55, 0],
                [center[0], center[1] + 2.55, 0],
                color=GRID,
                stroke_width=1.3,
            ),
        )
        origin = Dot([center[0], center[1], 0], radius=0.065, color=INK)

        def at_polar(r, angle_deg):
            a = np.deg2rad(angle_deg)
            return [center[0] + r * np.cos(a), center[1] + r * np.sin(a), 0]

        lab_k = M("K", 27, BLUE, BOLD).move_to(at_polar(1.50, 0))
        lab_kstar = M("K*", 27, TEAL, BOLD).move_to(at_polar(1.35, 48))
        lab_kpol = M("K°", 27, PURPLE, BOLD).move_to(at_polar(1.40, 180))

        def legend_item(y, label, desc, color):
            swatch = Line([1.30, y, 0], [1.85, y, 0], color=color, stroke_width=4.5)
            txt = M(f"<b>{label}</b>   {desc}", 19, INK).next_to(swatch, RIGHT, buff=0.18)
            return VGroup(swatch, txt)

        legend = legend_block(
            [
                legend_item(0.62, "K", "closed under θ ≥ 0 scaling", BLUE),
                legend_item(-0.18, "K*", "y<sup>T</sup>x ≥ 0 on K", TEAL),
                legend_item(-0.98, "K° = −K*", "y<sup>T</sup>x ≤ 0 on K", PURPLE),
            ],
            center=[3.75, -0.17, 0],
            buff=0.34,
        )

        self.add(head, fills, axes, rays, origin, lab_k, lab_kstar, lab_kpol, legend)


# ---------------------------------------------------------------------------
# 2. KKT geometry with one active constraint
# ---------------------------------------------------------------------------


class KKTGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "KKT stationarity at an active constraint",
            "At a regular minimum, −∇f₀ lies in the normal cone of the active constraint",
        )

        c2p, axes = make_plot_axes(
            origin=(-6.00, -2.25),
            width=5.00,
            height=4.15,
            xlim=(-1.80, 3.00),
            ylim=(-1.60, 2.40),
            xticks=[],
            yticks=[],
            x_label="x<sub>1</sub>",
            y_label="x<sub>2</sub>",
            label_font=18,
            y_label_buff=0.52,
        )

        R = 1.15
        center_obj = np.array([1.45, 0.72])
        norm_c = np.linalg.norm(center_obj)
        d = center_obj / norm_c
        x_star = R * d

        # Feasible disk g1(x) = ||x||^2 - R^2 <= 0.
        disk_pts = [
            c2p(R * np.cos(a), R * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 100, endpoint=False)
        ]
        feasible = Polygon(*disk_pts, fill_color=BLUE, fill_opacity=0.08, stroke_width=0)
        boundary = ParametricFunction(
            lambda t: c2p(R * np.cos(t), R * np.sin(t)),
            t_range=[0, 2 * np.pi],
            color=BLUE,
            stroke_width=3.2,
        )

        # Objective contours f0(x) = ||x - c||^2.
        d_min = norm_c - R
        contours = VGroup()
        for rad in [d_min, d_min + 0.45, d_min + 0.90]:
            contours.add(
                ParametricFunction(
                    lambda t, r=rad: c2p(center_obj[0] + r * np.cos(t), center_obj[1] + r * np.sin(t)),
                    t_range=[0, 2 * np.pi],
                    color=AMBER_HL,
                    stroke_width=2.2,
                )
            )

        feasible_lab = VGroup(
            T("feasible set", 15, BLUE, BOLD),
            M("g<sub>1</sub>(x) ≤ 0", 15, BLUE),
        ).arrange(DOWN, buff=0.04).move_to(c2p(-0.42, 0.05))
        boundary_lab = M("g<sub>1</sub>(x) = 0", 16, BLUE, BOLD).move_to(c2p(1.28, -0.93))
        contour_lab = T("f₀ contours", 16, AMBER, BOLD).move_to(c2p(-0.72, 2.12))

        x_star_pt = c2p(x_star[0], x_star[1])
        x_dot = Dot(x_star_pt, radius=0.075, color=INK).set_stroke(BG, width=1.5)
        x_lab = T("x*", 16, INK, BOLD).move_to(c2p(0.92, 0.16))

        grad_out_end = c2p(*(x_star + 0.50 * d))
        grad_in_end = c2p(*(x_star - 0.50 * d))
        grad_out = arrow(x_star_pt, grad_out_end, color=ORANGE, stroke_width=4.2, tip_length=0.14)
        grad_in = arrow(x_star_pt, grad_in_end, color=PURPLE, stroke_width=4.2, tip_length=0.14)
        grad_out_lab = M("λ∇g<sub>1</sub>", 16, ORANGE, BOLD).move_to(c2p(1.45, 0.96))
        grad_in_lab = M("∇f<sub>0</sub>", 16, PURPLE, BOLD).move_to(c2p(0.35, -0.55))

        # Right panel: stationarity only.
        panel = rounded_panel([3.72, -0.35, 0], 6.30, 4.90)
        ptitle = T("Stationarity", 23, INK, BOLD).move_to([3.72, 0.45, 0])
        equation = M("∇f<sub>0</sub>(x*) + λ∇g<sub>1</sub>(x*) = 0", 22, INK, BOLD).move_to(
            [3.72, -0.35, 0]
        )
        condition = M("λ &gt; 0,     g<sub>1</sub>(x*) = 0", 19, MUTED).move_to([3.72, -1.15, 0])

        self.add(
            head,
            axes,
            feasible,
            boundary,
            contours,
            feasible_lab,
            boundary_lab,
            contour_lab,
            grad_out,
            grad_in,
            x_dot,
            x_lab,
            grad_out_lab,
            grad_in_lab,
            panel,
            ptitle,
            equation,
            condition,
        )


# ---------------------------------------------------------------------------
# 3. Worked one-dimensional duality example
# ---------------------------------------------------------------------------


class DualityExample(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Weak and strong duality on a one-dimensional problem",
            "For min x² subject to x ≥ 1, every λ ≥ 0 gives a lower bound and λ* = 2 closes the gap",
        )

        ltitle = T("Primal problem", 23, INK, BOLD).move_to([-3.60, 2.05, 0])
        lformula = M("min x<sup>2</sup>   subject to   1 − x ≤ 0", 18, ORANGE, BOLD).move_to(
            [-3.60, 1.62, 0]
        )
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.95, -2.55),
            width=4.65,
            height=3.95,
            xlim=(-0.15, 1.75),
            ylim=(0, 2.40),
            xticks=[0, 0.5, 1.0, 1.5],
            yticks=[0, 1, 2],
            xtick_labels=["0", "0.5", "1", "1.5"],
            ytick_labels=["0", "1", "2"],
            x_label="x",
            y_label="f₀(x)",
            label_font=17,
            tick_font=14,
            x_label_buff=0.50,
            y_label_buff=0.74,
        )

        feasible_l = Polygon(
            c2p_l(1.0, 0),
            c2p_l(1.75, 0),
            c2p_l(1.75, 2.40),
            c2p_l(1.0, 2.40),
            fill_color=BLUE,
            fill_opacity=0.09,
            stroke_width=0,
        )
        primal_curve = plot_curve(c2p_l, lambda x: x * x, (0, 1.55), ORANGE, stroke_width=4.4)
        boundary_l = Line(c2p_l(1.0, 0), c2p_l(1.0, 2.40), color=BLUE, stroke_width=2.8)
        boundary_l_lab = T("x = 1", 16, BLUE, BOLD).move_to(c2p_l(1.10, 2.13), aligned_edge=LEFT)
        opt_l = Dot(c2p_l(1.0, 1.0), radius=0.075, color=INK).set_stroke(BG, width=1.4)
        opt_l_lab = M("x* = 1,  f₀* = 1", 16, INK, BOLD).move_to(c2p_l(1.40, 0.62))

        rtitle = T("Dual function", 23, INK, BOLD).move_to([3.65, 2.05, 0])
        rformula = M("d(λ) = λ − λ<sup>2</sup>/4", 18, PURPLE, BOLD).move_to([3.65, 1.62, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.00, -2.55),
            width=4.65,
            height=3.95,
            xlim=(0, 3.0),
            ylim=(0, 1.40),
            xticks=[0, 1, 2, 3],
            yticks=[0, 0.5, 1.0],
            xtick_labels=["0", "1", "2", "3"],
            ytick_labels=["0", "0.5", "1"],
            x_label="multiplier λ",
            y_label="dual value d(λ)",
            label_font=17,
            tick_font=14,
            x_label_buff=0.50,
            y_label_buff=0.82,
        )
        dual_curve = plot_curve(c2p_r, lambda lam: lam - lam * lam / 4, (0, 3.0), PURPLE, stroke_width=4.4)
        primal_level = dashed_segment(c2p_r, 0, 1.0, 3.0, 1.0, color=BLUE)
        primal_level_lab = M("primal optimum f₀* = 1", 16, BLUE, BOLD).move_to(c2p_r(2.48, 1.17))

        lam_star = Dot(c2p_r(2.0, 1.0), radius=0.08, color=BLUE).set_stroke(BG, width=1.2)
        lam_star_lab = M("λ* = 2,  d = 1", 16, BLUE, BOLD).move_to(c2p_r(2.20, 0.60))

        lam_one = Dot(c2p_r(1.0, 0.75), radius=0.07, color=ROSE).set_stroke(BG, width=1.2)
        lam_one_lab = M("d(1) = 0.75", 16, ROSE, BOLD).move_to(c2p_r(1.47, 0.45))
        gap_line = dashed_segment(c2p_r, 1.0, 0.75, 1.0, 1.0, color=ROSE)
        gap_lab = T("gap 0.25", 15, ROSE, BOLD).move_to(c2p_r(1.38, 0.74), aligned_edge=LEFT)

        self.add(
            head,
            ltitle,
            lformula,
            rtitle,
            rformula,
            axes_l,
            axes_r,
            feasible_l,
            primal_curve,
            boundary_l,
            boundary_l_lab,
            opt_l,
            opt_l_lab,
            dual_curve,
            primal_level,
            primal_level_lab,
            gap_line,
            gap_lab,
            lam_one,
            lam_one_lab,
            lam_star,
            lam_star_lab,
        )


# ---------------------------------------------------------------------------
# 4. Epigraph and slack-variable reformulations
# ---------------------------------------------------------------------------


class Reformulations(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Reformulations change the algorithm-facing form",
            "Epigraph and slack variables keep the minimizers while simplifying constraints",
        )

        left_panel = rounded_panel([-3.55, -0.30, 0], 6.55, 4.95)
        right_panel = rounded_panel([3.55, -0.30, 0], 6.55, 4.95)

        ltitle = T("Epigraph variable", 22, INK, BOLD).move_to([-3.55, 1.66, 0])
        lformula = M("min<sub>x,t</sub> t   subject to   f<sub>0</sub>(x) ≤ t", 18, INK, BOLD).move_to(
            [-3.55, 1.18, 0]
        )
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.85, -2.10),
            width=4.55,
            height=2.75,
            xlim=(-0.15, 2.15),
            ylim=(-0.20, 2.40),
            xticks=[0, 1, 2],
            yticks=[0, 1, 2],
            xtick_labels=["0", "1", "2"],
            ytick_labels=["0", "1", "2"],
            x_label="x",
            y_label="t",
            label_font=17,
            tick_font=14,
            x_label_buff=0.45,
            y_label_buff=0.62,
        )

        def f0(x):
            return 0.5 * (x - 1.1) ** 2 + 0.35

        xs_curve = np.linspace(-0.05, 2.10, 80)
        epi_pts = [c2p_l(x, f0(x)) for x in xs_curve]
        epi_pts.extend([c2p_l(2.10, 2.40), c2p_l(-0.05, 2.40)])
        epigraph = Polygon(*epi_pts, fill_color=BLUE, fill_opacity=0.10, stroke_width=0)
        curve_l = plot_curve(c2p_l, f0, (-0.05, 2.10), ORANGE, stroke_width=4.0)
        curve_lab = M("f<sub>0</sub>(x)", 16, ORANGE, BOLD).move_to(c2p_l(1.85, 1.30))
        epi_lab = M("t ≥ f<sub>0</sub>(x)", 18, BLUE, BOLD).move_to(c2p_l(0.78, 1.78))

        min_dot = Dot(c2p_l(1.1, f0(1.1)), radius=0.07, color=INK).set_stroke(BG, width=1.2)
        min_lab = T("smallest t", 15, INK, BOLD).move_to(c2p_l(1.55, 0.12))

        rtitle = T("Slack variable", 22, INK, BOLD).move_to([3.55, 1.66, 0])
        rformula = M("g<sub>i</sub>(x) + s<sub>i</sub> = 0,   s<sub>i</sub> ≥ 0", 18, INK, BOLD).move_to(
            [3.55, 1.18, 0]
        )
        c2p_r, axes_r = make_plot_axes(
            origin=(1.20, -2.10),
            width=4.55,
            height=2.75,
            xlim=(0.0, 2.20),
            ylim=(-0.80, 1.40),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[-0.5, 0.0, 0.5, 1.0],
            xtick_labels=["0", "0.5", "1", "1.5", "2"],
            ytick_labels=["−0.5", "0", "0.5", "1"],
            x_label="x",
            y_label="g<sub>i</sub>(x)",
            label_font=17,
            tick_font=14,
            x_label_buff=0.45,
            y_label_buff=0.70,
        )

        def gfun(x):
            return 0.8 * (x - 1.1) ** 2 - 0.55

        root = 1.1 - np.sqrt(0.55 / 0.8)
        root2 = 1.1 + np.sqrt(0.55 / 0.8)
        xs_feas = np.linspace(root, root2, 70)
        slack_pts = [c2p_r(x, gfun(x)) for x in xs_feas]
        slack_pts.extend([c2p_r(root2, 0.0), c2p_r(root, 0.0)])
        slack_region = Polygon(*slack_pts, fill_color=BLUE, fill_opacity=0.14, stroke_width=0)
        zero_line = Line(c2p_r(0, 0), c2p_r(2.2, 0), color=INK, stroke_width=2.2)
        zero_lab = M("g<sub>i</sub> = 0", 15, INK, BOLD).move_to(c2p_r(1.88, 0.18))
        curve_r = plot_curve(c2p_r, gfun, (0, 2.2), BLUE, stroke_width=4.0)
        curve_r_lab = M("g<sub>i</sub>(x)", 16, BLUE, BOLD).move_to(c2p_r(0.42, 0.74))

        xp = 1.5
        gp = gfun(xp)
        point_r = Dot(c2p_r(xp, gp), radius=0.065, color=ORANGE).set_stroke(BG, width=1.0)
        slack_arrow = arrow(c2p_r(xp, gp), c2p_r(xp, 0.0), color=ORANGE, stroke_width=3.6, tip_length=0.13)
        slack_lab = M("s<sub>i</sub>", 19, ORANGE, BOLD).move_to(c2p_r(1.66, -0.20))

        self.add(
            head,
            left_panel,
            right_panel,
            ltitle,
            lformula,
            rtitle,
            rformula,
            axes_l,
            axes_r,
            epigraph,
            curve_l,
            curve_lab,
            epi_lab,
            min_dot,
            min_lab,
            slack_region,
            zero_line,
            zero_lab,
            curve_r,
            curve_r_lab,
            slack_arrow,
            point_r,
            slack_lab,
        )


# ---------------------------------------------------------------------------
# Computed: the KKT conditions of minimum compliance (OC view)
# ---------------------------------------------------------------------------


class UniformEnergyDensity(Scene):
    def construct(self):
        import simp88

        self.camera.background_color = BG
        nelx, nely = 90, 30
        _, _, info = simp88.simp(nelx, nely, volfrac=0.5, maxit=400, tol=0.001, return_info=True)
        H, Hs = simp88._filter_matrix(nelx, nely, 1.5)
        dv = H @ (1 / Hs)
        Bv = -info["dc"] / dv / info["lam"]
        x = info["x"].reshape(nelx, nely).T
        B = Bv.reshape(nelx, nely).T
        self.add(header("Gray elements sit exactly at the KKT balance",
                        "B<sub>e</sub> = −(∂c/∂x<sub>e</sub>) / (λ v<sub>e</sub>) on a converged cantilever (computed)"))
        w = 6.6
        # left: design
        lo = np.array([0xF8, 0xFA, 0xFC], float); hi = np.array([0x1E, 0x29, 0x3B], float)
        rgb = lo + np.clip(x, 0, 1)[:, :, None] * (hi - lo)
        im1 = ImageMobject(np.kron(rgb, np.ones((8, 8, 1))).astype(np.uint8)).set_width(w).move_to([-3.55, 0.6, 0])
        # right: log10(B) clipped to [-1, 1], blue < 1 < orange
        t = np.clip(np.log10(np.maximum(B, 1e-12)), -1, 1)
        blue = np.array([0x25, 0x63, 0xEB], float); white = np.array([0xF1, 0xF5, 0xF9], float); orange = np.array([0xEA, 0x58, 0x0C], float)
        rgb2 = np.where(t[:, :, None] < 0, white + (-t)[:, :, None] * (blue - white), white + t[:, :, None] * (orange - white))
        im2 = ImageMobject(np.kron(rgb2, np.ones((8, 8, 1))).astype(np.uint8)).set_width(w).move_to([3.55, 0.6, 0])
        for im in (im1, im2):
            self.add(im, Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.6).move_to(im.get_center()))
        self.add(M("design x", 22, INK).next_to(im1, DOWN, buff=0.2))
        self.add(M("marginal value B<sub>e</sub>", 22, INK).next_to(im2, DOWN, buff=0.2))
        rows = VGroup(
            M("<span foreground='#EA580C'>■</span>  B &gt; 1 at solid elements: want more, held by x ≤ 1", 20, INK),
            M("<span foreground='#CBD5E1'>■</span>  B = 1 at gray elements: the KKT balance", 20, INK),
            M("<span foreground='#2563EB'>■</span>  B &lt; 1 at void elements: not worth their volume", 20, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([0, -2.55, 0])
        self.add(rows)
