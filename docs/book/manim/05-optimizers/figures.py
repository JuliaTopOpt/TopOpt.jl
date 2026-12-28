"""Static Manim figures for Chapter 10, "Optimizers: Problems and Optimality"."""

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

        lab_k = M("K", 27, BLUE, BOLD).move_to(at_polar(1.95, 0))
        lab_kstar = M("K*", 27, TEAL, BOLD).move_to(at_polar(1.85, 52))
        lab_kpol = M("K°", 27, PURPLE, BOLD).move_to(at_polar(1.40, 180))
        # Each edge of K* is perpendicular to an edge of K: right-angle mark for one pair.
        def ra_mark(a1, a2, r=0.32, color=INK):
            u1 = np.array(at_polar(r, a1)) - np.array(center)
            u2 = np.array(at_polar(r, a2)) - np.array(center)
            c = np.array(center)
            return VMobject(stroke_color=color, stroke_width=2.2).set_points_as_corners([c + u1, c + u1 + u2, c + u2])
        marks = VGroup(ra_mark(-a_k, k_star1, 0.5, TEAL))
        # A sample pair: x in K, y in K*, at an angle below 90°, so yᵀx > 0.
        ax_, ay_ = 6.0, 44.0
        vx = Arrow(center, at_polar(1.45, ax_), buff=0, color=INK, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        vy = Arrow(center, at_polar(1.3, ay_), buff=0, color=INK, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        arc = Arc(radius=1.02, start_angle=np.deg2rad(ax_), angle=np.deg2rad(ay_ - ax_), arc_center=center, color=INK, stroke_width=2)
        lab_x = M("x", 20, INK).move_to(at_polar(1.62, ax_ - 3))
        lab_y = M("y", 20, INK).move_to(at_polar(1.48, ay_ + 3))
        lab_ang = M("38°", 15, INK).move_to(at_polar(1.2, 25))
        sample = VGroup(marks, vx, vy, arc, lab_x, lab_y, lab_ang)

        def legend_item(y, label, desc, color):
            swatch = Line([1.30, y, 0], [1.85, y, 0], color=color, stroke_width=4.5)
            txt = M(f"<b>{label}</b>   {desc}", 19, INK).next_to(swatch, RIGHT, buff=0.18)
            return VGroup(swatch, txt)

        legend = legend_block(
            [
                legend_item(0.62, "K", "closed under θ ≥ 0 scaling", BLUE),
                legend_item(-0.18, "K*", "y<sup>T</sup>x ≥ 0 on K", TEAL),
                legend_item(-0.98, "K° = −K*", "y<sup>T</sup>x ≤ 0 on K", PURPLE),
                M("y<sup>T</sup>x ≥ 0 means the angle between x and y is at most 90°", 15, MUTED),
                M("(the sample pair: 38°). K* is every y within 90° of all of K,", 15, MUTED),
                M("so each edge of K* is an edge of K turned by 90° (right-angle mark).", 15, MUTED),
                M("Here K is narrow, so K* is wide and contains K.", 15, MUTED),
            ],
            center=[3.45, -0.17, 0],
            buff=0.3,
        )

        self.add(head, fills, axes, rays, sample, origin, lab_k, lab_kstar, lab_kpol, legend)


# ---------------------------------------------------------------------------
# 2. KKT geometry with one active constraint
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
            y_label="J(x)",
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
        opt_l_lab = M("x* = 1,  J* = 1", 16, INK, BOLD).move_to(c2p_l(0.62, 1.35))
        opt_l_arrow = arrow(opt_l_lab.get_bottom() + DOWN * 0.05 + RIGHT * 0.4, c2p_l(0.98, 1.04), color=INK, stroke_width=2, tip_length=0.1)
        feas_lab = M("feasible: x ≥ 1", 15, BLUE).move_to(c2p_l(1.4, 0.25))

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
        primal_level_lab = M("primal optimum J* = 1", 15, BLUE).move_to(c2p_r(0.62, 1.1))

        lam_star = Dot(c2p_r(2.0, 1.0), radius=0.08, color=BLUE).set_stroke(BG, width=1.2)
        lam_star_lab = M("λ* = 2: d(λ*) = J* = 1, no gap", 15, BLUE, BOLD).move_to(c2p_r(2.15, 1.3))
        lam_star_arrow = arrow(lam_star_lab.get_bottom() + DOWN * 0.04, c2p_r(2.0, 1.05), color=BLUE, stroke_width=2, tip_length=0.1)

        lam_one = Dot(c2p_r(1.0, 0.75), radius=0.07, color=ROSE).set_stroke(BG, width=1.2)
        lam_one_lab = VGroup(M("λ = 1: d(1) = 0.75,", 15, ROSE, BOLD), M("a valid lower bound", 15, ROSE, BOLD)).arrange(DOWN, buff=0.04).move_to(c2p_r(2.0, 0.55))
        lam_one_arrow = arrow(lam_one_lab.get_left() + LEFT * 0.04, c2p_r(1.04, 0.72), color=ROSE, stroke_width=2, tip_length=0.1)
        gap_line = dashed_segment(c2p_r, 1.0, 0.75, 1.0, 1.0, color=ROSE)
        gap_lab = VGroup(M("0.25 short", 14, ROSE), M("of J*", 14, ROSE)).arrange(DOWN, buff=0.03).move_to(c2p_r(0.62, 0.86))
        below_lab = M("every d(λ) ≤ J*: weak duality", 14, MUTED).move_to(c2p_r(2.25, 0.2))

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
            opt_l_arrow,
            lam_star_arrow,
            lam_one_arrow,
            feas_lab,
            below_lab,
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
            "An epigraph variable and slack variables keep the minimizers while simplifying the constraints",
        )

        left_panel = rounded_panel([-3.55, -0.30, 0], 6.55, 4.95)
        right_panel = rounded_panel([3.55, -0.30, 0], 6.55, 4.95)

        ltitle = T("Epigraph of a maximum (minimax)", 22, INK, BOLD).move_to([-3.55, 1.66, 0])
        lformula = M("min<sub>x,t</sub> t   s.t.   f<sub>1</sub>(x) ≤ t,  f<sub>2</sub>(x) ≤ t", 18, INK, BOLD).move_to(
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

        def fa(x):
            return 0.9 * (x - 1.45) ** 2 + 0.3

        def fb(x):
            return 0.7 * (x - 0.55) ** 2 + 0.45

        def f0(x):
            return np.maximum(fa(x), fb(x))

        xs_k = np.linspace(0.5, 1.5, 20001)
        xk = xs_k[np.argmin(np.abs(fa(xs_k) - fb(xs_k)))]

        xs_curve = np.linspace(-0.05, 2.10, 80)
        epi_pts = [c2p_l(x, f0(x)) for x in xs_curve]
        epi_pts.extend([c2p_l(2.10, 2.40), c2p_l(-0.05, 2.40)])
        epigraph = Polygon(*epi_pts, fill_color=BLUE, fill_opacity=0.10, stroke_width=0)
        curve_l = VGroup(plot_curve(c2p_l, f0, (-0.05, 2.10), INK, stroke_width=7.0),
                         plot_curve(c2p_l, fa, (-0.05, 2.10), ORANGE, stroke_width=3.0, dashed=True),
                         plot_curve(c2p_l, fb, (-0.05, 2.10), PURPLE, stroke_width=3.0, dashed=True))
        curve_lab = VGroup(M("f<sub>1</sub>", 17, ORANGE, BOLD).move_to(c2p_l(1.45, 0.08)),
                           M("f<sub>2</sub>", 17, PURPLE, BOLD).move_to(c2p_l(0.55, 0.22)),
                           VGroup(M("Thick black: max(f<sub>1</sub>, f<sub>2</sub>), kinked where f<sub>1</sub> = f<sub>2</sub>.", 15, INK),
                                  M("Shaded: all (x, t) with t above both curves. Its lowest point", 15, INK),
                                  M("(dot) is the kink: the minimax solution, now a smooth problem.", 15, INK)).arrange(DOWN, buff=0.06).move_to([-3.55, -3.35, 0]))
        epi_lab = M("t ≥ max(f<sub>1</sub>, f<sub>2</sub>)", 18, BLUE, BOLD).move_to(c2p_l(1.0, 2.05))

        min_dot = Dot(c2p_l(xk, f0(xk)), radius=0.07, color=INK).set_stroke(BG, width=1.2)
        min_lab = VGroup()

        rtitle = T("Slack variable", 22, INK, BOLD).move_to([3.55, 1.66, 0])
        rformula = M("g<sub>i</sub>(x) + s<sub>i</sub> = 0,   s<sub>i</sub> ≥ 0", 18, INK, BOLD).move_to(
            [3.55, 1.18, 0]
        )
        c2p_r, axes_r = make_plot_axes(
            origin=(1.30, -2.10),
            width=4.45,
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
        slack_lab = M("s<sub>i</sub>", 19, ORANGE, BOLD).move_to(c2p_r(1.62, -0.2))
        feas_bar = Line(c2p_r(root, -0.72), c2p_r(root2, -0.72), color=BLUE, stroke_width=6)
        feas_lab = VGroup()
        slack_note = VGroup(M("Blue bar: the feasible x, where g<sub>i</sub>(x) ≤ 0. There the slack", 15, INK),
                            M("s<sub>i</sub> = −g<sub>i</sub>(x) ≥ 0 is the distance up to the wall g<sub>i</sub> = 0,", 15, INK),
                            M("and the inequality becomes an equation plus a bound.", 15, INK)).arrange(DOWN, buff=0.06).move_to([3.55, -3.35, 0])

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
            feas_bar,
            feas_lab,
            slack_note,
        )


# ---------------------------------------------------------------------------
# Computed: the KKT conditions of minimum compliance (OC view)
# ---------------------------------------------------------------------------


class UniformEnergyDensity(Scene):
    def construct(self):
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        nelx, nely = 90, 30
        _, _, info = topopt_simp.simp(nelx, nely, volfrac=0.5, maxit=400, tol=0.001, return_info=True)
        P = topopt_simp.filter_matrix(nelx, nely, 1.5)   # the run's density filter (TopOpt.jl)
        dv = P.T @ np.ones(nelx * nely)
        Bv = -info["dc"] / dv / info["lam"]
        x = info["x"].reshape(nelx, nely).T
        B = Bv.reshape(nelx, nely).T
        self.add(header("Gray elements sit exactly at the KKT balance",
                        "B<sub>e</sub> = −(∂c/∂x<sub>e</sub>) / (λ v<sub>e</sub>) on a converged cantilever (computed)"))
        w = 6.2
        # left: design
        lo = np.array([0xF8, 0xFA, 0xFC], float); hi = np.array([0x1E, 0x29, 0x3B], float)
        rgb = lo + np.clip(x, 0, 1)[:, :, None] * (hi - lo)
        im1 = ImageMobject(np.kron(rgb, np.ones((8, 8, 1))).astype(np.uint8)).set_width(w).move_to([-3.45, 0.75, 0])
        # right: log10(B) clipped to [-1, 1], blue < 1 < orange
        t = np.clip(np.log10(np.maximum(B, 1e-12)), -1, 1)
        blue = np.array([0x25, 0x63, 0xEB], float); white = np.array([0xF1, 0xF5, 0xF9], float); orange = np.array([0xEA, 0x58, 0x0C], float)
        rgb2 = np.where(t[:, :, None] < 0, white + (-t)[:, :, None] * (blue - white), white + t[:, :, None] * (orange - white))
        im2 = ImageMobject(np.kron(rgb2, np.ones((8, 8, 1))).astype(np.uint8)).set_width(w).move_to([3.5, 0.75, 0])
        for im in (im1, im2):
            self.add(im, Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.6).move_to(im.get_center()))
        self.add(M("design x", 22, INK).next_to(im1, DOWN, buff=0.2))
        self.add(M("marginal value B<sub>e</sub>", 22, INK).next_to(im2, DOWN, buff=0.2))
        from tex_labels import to_latex  # typeset all three rows by TeX, so B looks the same in each

        # colour scale for B (log), same mapping as the image
        tt = np.linspace(-1, 1, 200)[None, :]
        strip = np.where(tt[:, :, None] < 0, white + (-tt)[:, :, None] * (blue - white), white + tt[:, :, None] * (orange - white))
        cb = ImageMobject(np.kron(strip, np.ones((8, 1, 1))).astype(np.uint8)).stretch_to_fit_width(3.2).stretch_to_fit_height(0.16)
        cb.move_to([3.9, -1.3, 0])
        self.add(cb, Rectangle(width=3.2, height=0.16, color=AXIS, stroke_width=1).move_to(cb))
        for v, lab in ((-1, "≤ 0.1"), (0, "1"), (1, "≥ 10")):
            self.add(M(lab, 14, MUTED).next_to(cb.get_left() + RIGHT * 1.6 * (v + 1), DOWN, buff=0.1))
        self.add(M("B<sub>e</sub> (log scale)", 14, MUTED).next_to(cb, LEFT, buff=0.15))
        # supports and load on the design
        L_, R_ = im1.get_left(), im1.get_right()
        self.add(Line(L_ + UP * w / 6, L_ + DOWN * w / 6, color=INK, stroke_width=6).shift(LEFT * 0.06))
        self.add(arrow(R_ + RIGHT * 0.05 + UP * 0.0 + UP * 0.75, R_ + RIGHT * 0.05, color=ORANGE, stroke_width=4, tip_length=0.14).shift(DOWN * 0.0))
        self.add(M("clamped", 14, MUTED).next_to(L_ + UP * w / 6, UP, buff=0.08), M("load", 14, ORANGE).next_to(R_ + UP * 0.75, UP, buff=0.05))
        gray = (x > 0.05) & (x < 0.95)
        rows = VGroup(*[TL(to_latex(row), 20, INK) for row in (
            "<span foreground='#EA580C'>■</span>  B &gt; 1 at solid elements: want more, held by x ≤ 1",
            "<span foreground='#CBD5E1'>■</span>  B = 1 at gray elements: the KKT balance",
            "<span foreground='#2563EB'>■</span>  B &lt; 1 at void elements: not worth their volume",
        )]).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -2.45, 0])
        self.add(rows)
        self.add(VGroup(
            M("B<sub>e</sub> is the compliance reduction an element buys per unit of volume, priced by the multiplier λ.", 15, MUTED),
            M(f"Only {gray.sum()} of {gray.size} elements are gray (0.05 &lt; x &lt; 0.95), and there B<sub>e</sub> lies in [{B[gray].min():.2f}, {B[gray].max():.2f}].", 15, MUTED),
        ).arrange(DOWN, buff=0.07).move_to([0, -3.5, 0]))


# ---------------------------------------------------------------------------
# New computed figures (geometry and small solves done exactly in NumPy)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotkit import colorbar, field_image, polyline  # noqa: E402


def clip_poly(poly, a, b):
    """Clip polygon (list of 2-D points) to the half-plane a.x <= b."""
    out = []
    n = len(poly)
    for i in range(n):
        P, Q = np.asarray(poly[i]), np.asarray(poly[(i + 1) % n])
        fp, fq = a @ P - b, a @ Q - b
        if fp <= 0:
            out.append(P)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append(P + t * (Q - P))
    return out


def mini_panel(center, size, lim):
    """A square data window: returns c2p and its frame."""
    (x0, x1), (y0, y1) = lim
    cx, cy = center

    def c2p(x, y):
        return np.array([cx - size / 2 + (x - x0) / (x1 - x0) * size, cy - size / 2 + (y - y0) / (y1 - y0) * size, 0.0])

    frame = Rectangle(width=size, height=size, stroke_color=GRID, stroke_width=1.2).move_to([cx, cy, 0])
    return c2p, frame


def ellipse_levels(c2p, a, Q, levels, color=GRID, width=1.6, clip=None):
    out = VGroup()
    w, V = np.linalg.eigh(Q)
    t = np.linspace(0, 2 * np.pi, 160)
    for lv in levels:
        pts = []
        for tt in t:
            z = V @ (np.sqrt(lv / w) * np.array([np.cos(tt), np.sin(tt)]))
            p = a + z
            if clip is None or (clip[0][0] <= p[0] <= clip[0][1] and clip[1][0] <= p[1] <= clip[1][1]):
                pts.append(c2p(*p))
            else:
                if len(pts) > 1:
                    out.add(VMobject(stroke_color=color, stroke_width=width).set_points_smoothly(pts))
                pts = []
        if len(pts) > 1:
            out.add(VMobject(stroke_color=color, stroke_width=width).set_points_smoothly(pts))
    return out


def vec(c2p, p, d, color, scale=0.35, width=4, opacity=1.0):
    s = c2p(*p); e = c2p(*(np.asarray(p) + scale * np.asarray(d)))
    a = Arrow(s, e, buff=0, color=color, stroke_width=width, tip_length=0.14, max_tip_length_to_length_ratio=0.35)
    a.set_opacity(opacity)
    return a


class KKTGeometry(Scene):
    """Four KKT situations computed exactly for f0 = (x-a)^T Q (x-a)."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("The KKT conditions as a balance of gradients",
                        "J = (x − a)<sup>T</sup>Q(x − a) with Q = diag(1, 2); linear constraints g<sub>i</sub>(x) = n<sub>i</sub><sup>T</sup>x − b<sub>i</sub> ≤ 0 (computed)"))
        Q = np.diag([1.0, 2.0])
        lim = ((-1.5, 1.5), (-1.5, 1.5))
        size = 3.0
        xs = [-5.25, -1.75, 1.75, 5.25]
        y0 = 0.65
        box = [np.array(p) for p in ((-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5))]
        n1 = np.array([1.0, 1.0]) / np.sqrt(2); n2 = np.array([1.0, -0.35]); n2 /= np.linalg.norm(n2)
        n3 = np.array([-0.3, 1.0]); n3 /= np.linalg.norm(n3)
        cases = [
            ("interior minimum", np.array([-0.3, -0.2]), [(n1, 0.8)], None),
            ("one active constraint", np.array([1.0, 0.9]), [(n1, 0.5)], None),
            ("corner: two active", np.array([0.9, 0.95]), [(n2, 0.0), (n3, 0.1)], None),
            ("not a KKT point", np.array([1.2, -0.2]), [(n2, 0.0), (n3, 0.1)], "probe"),
        ]
        notes = []
        for (title, a, cons, mode), cx in zip(cases, xs):
            c2p, frame = mini_panel((cx, y0), size, lim)
            poly = box
            for n, b in cons:
                poly = clip_poly(poly, n, b)
            self.add(Polygon(*[c2p(*p) for p in poly], fill_color=BLUE, fill_opacity=0.09, stroke_width=0))
            # optimum: solve the QP exactly by enumerating active sets
            best = None
            for S in ([], [0], [1], [0, 1]):
                S = [i for i in S if i < len(cons)]
                N = np.array([cons[i][0] for i in S]).reshape(len(S), 2)
                bb = np.array([cons[i][1] for i in S])
                KKT = np.block([[2 * Q, N.T], [N, np.zeros((len(S), len(S)))]]) if S else 2 * Q
                rhs = np.r_[2 * Q @ a, bb] if S else 2 * Q @ a
                sol = np.linalg.solve(KKT, rhs)
                x, lam = sol[:2], -sol[2:] if S else np.zeros(0)
                lam = -lam if S else lam
                feas = all(n @ x <= b + 1e-9 for n, b in cons)
                if feas and np.all(lam >= -1e-12):
                    val = (x - a) @ Q @ (x - a)
                    if best is None or val < best[0]:
                        best = (val, x, S, lam)
            _, xopt, S, lam = best
            lv0 = (xopt - a) @ Q @ (xopt - a)
            levels = [lv0 * s for s in (0.15, 0.45)] + [lv0] + [lv0 * s for s in (1.8, 3.2)] if lv0 > 1e-9 else [0.08, 0.3, 0.7, 1.3]
            self.add(ellipse_levels(c2p, a, Q, levels, clip=lim))
            for i, (n, b) in enumerate(cons):
                # draw the line n.x = b inside the box
                d = np.array([-n[1], n[0]]); p0 = n * b
                seg = [p0 + t * d for t in np.linspace(-4, 4, 400)]
                seg = [p for p in seg if -1.5 <= p[0] <= 1.5 and -1.5 <= p[1] <= 1.5]
                self.add(Line(c2p(*seg[0]), c2p(*seg[-1]), color=INK, stroke_width=2.4))
            self.add(Dot(c2p(*a), radius=0.045, color=MUTED))
            if mode is None:
                p = xopt
                gf = -2 * Q @ (p - a)
                self.add(Dot(c2p(*p), radius=0.07, color=INK))
                if np.linalg.norm(gf) > 1e-9:
                    self.add(vec(c2p, p, gf / np.linalg.norm(gf), ORANGE, 0.85))
                blues = []
                for i, (n, b) in enumerate(cons):
                    active = i in S
                    if active:
                        li = lam[S.index(i)]
                        L_ = 0.85 * li / np.linalg.norm(gf) * np.linalg.norm(n)
                        self.add(vec(c2p, p, -n, BLUE, L_))
                        blues.append(-n / np.linalg.norm(n) * L_)
                    else:
                        q = n * b - 0.35 * np.array([-n[1], n[0]])
                        self.add(vec(c2p, q, -n, BLUE, 0.6, opacity=0.3))
                if len(blues) == 2:
                    # parallelogram: the two reactions add up to exactly −(−∇J)
                    b1, b2 = blues
                    for q0, q1 in ((p + b1, p + b1 + b2), (p + b2, p + b1 + b2)):
                        self.add(DashedLine(c2p(*q0), c2p(*q1), color=BLUE, stroke_width=1.8, dash_length=0.06))
                    self.add(DashedLine(c2p(*p), c2p(*(p + b1 + b2)), color=BLUE, stroke_width=2.4, dash_length=0.08))
                if not S:
                    notes.append(("−∇J = 0, λ<sub>1</sub> = 0", "wall not touched: no push", ""))
                elif len(S) == 1:
                    notes.append((f"−∇J = λ<sub>1</sub>∇g<sub>1</sub>, λ<sub>1</sub> = {lam[0]:.2f}", "contour tangent to the wall;", "the two arrows cancel"))
                else:
                    notes.append((f"λ<sub>1</sub> = {lam[0]:.2f}, λ<sub>2</sub> = {lam[1]:.2f} ≥ 0", "dashed: the two reactions add up", "to exactly cancel −∇J"))
            else:
                # a point on wall 1 (not the corner): -grad f0 is outside the normal cone
                n, b = cons[0]
                d = np.array([-n[1], n[0]])
                N2 = np.array([cons[0][0], cons[1][0]]); corner = np.linalg.solve(N2, [cons[0][1], cons[1][1]])
                p = corner + 0.9 * d
                if cons[1][0] @ p > cons[1][1]:
                    p = corner - 0.9 * d
                gf = -2 * Q @ (p - a)
                self.add(Dot(c2p(*p), radius=0.07, color=ROSE))
                self.add(vec(c2p, p, gf / np.linalg.norm(gf), ORANGE, 0.85))
                self.add(vec(c2p, p, -n, BLUE, 0.6))
                t = d if gf @ d > 0 else -d
                self.add(vec(c2p, p, t, GREEN, 0.7, width=5))
                notes.append(("−∇J not a multiple of ∇g<sub>1</sub>:", "no push from the wall cancels it;", "green: a feasible downhill move"))
            self.add(frame)
            self.add(M(title, 19, INK, BOLD).move_to([cx, y0 + size / 2 + 0.3, 0]))
        for (l1, l2, l3), cx in zip(notes, xs):
            self.add(M(l1, 16, INK).move_to([cx, y0 - size / 2 - 0.3, 0]))
            self.add(M(l2, 13, MUTED).move_to([cx, y0 - size / 2 - 0.6, 0]))
            if l3:
                self.add(M(l3, 13, MUTED).move_to([cx, y0 - size / 2 - 0.86, 0]))
        leg1 = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.45, color=ORANGE, stroke_width=4), M("−∇J: the pull downhill", 15)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.45, color=BLUE, stroke_width=4), M("−λ<sub>i</sub>∇g<sub>i</sub>: push of wall i (faded: inactive wall, λ = 0)", 15)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.22, fill_color=BLUE, fill_opacity=0.15, stroke_width=0), M("feasible set", 15)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.5)
        leg2 = VGroup(
            VGroup(Dot(radius=0.06, color=INK), M("minimizer", 15)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.06, color=ROSE), M("a point that is not a minimizer", 15)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.045, color=MUTED), M("unconstrained minimum a", 15)).arrange(RIGHT, buff=0.12),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=GRID, stroke_width=2), M("contours of J", 15)).arrange(RIGHT, buff=0.12),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=INK, stroke_width=2.4), M("walls g<sub>i</sub> = 0", 15)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.4)
        self.add(VGroup(leg1, leg2).arrange(DOWN, buff=0.18).move_to([0, -2.75, 0]))
        self.add(M("At a KKT point the pull −∇J is cancelled by pushes −λ<sub>i</sub>∇g<sub>i</sub> (λ<sub>i</sub> ≥ 0) of the walls it touches; a wall can push but never pull.", 16, INK).move_to([0, -3.55, 0]))


class CQFailures(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("When the KKT conditions fail at a true minimizer",
                        "constraint qualifications fail: the active gradients cannot balance −∇J"))
        size = 3.4
        xs = [-4.4, 0.0, 4.4]
        y0 = 0.25
        # (a) min x s.t. x^2 <= 0
        c2p, fr = mini_panel((xs[0], y0), size, ((-1.2, 1.2), (-1.2, 1.2)))
        self.add(fr, Line(c2p(-1.2, 0), c2p(1.2, 0), color=AXIS, stroke_width=2))
        self.add(Dot(c2p(0, 0), radius=0.09, color=BLUE))
        self.add(vec(c2p, (0, 0), (-1, 0), ORANGE, 0.8))
        self.add(M("feasible set {0}", 15, BLUE).move_to(c2p(0, 0.35)))
        self.add(M("∇g<sub>1</sub>(0) = 0: no push", 15, MUTED).move_to(c2p(0.4, -0.8)))
        self.add(M("−∇J = −1", 15, ORANGE).move_to(c2p(-0.5, -0.3)), M("x", 16, INK).move_to(c2p(1.08, 0.14)))
        # (b) two tangent discs, min x2
        c2p, fr = mini_panel((xs[1], y0), size, ((-2.2, 2.2), (-2.2, 2.2)))
        t = np.linspace(0, 2 * np.pi, 120)
        for cx_ in (-1, 1):
            self.add(Polygon(*[c2p(cx_ + np.cos(a), np.sin(a)) for a in t], fill_color=BLUE, fill_opacity=0.08, stroke_color=INK, stroke_width=2))
        self.add(fr, Dot(c2p(0, 0), radius=0.08, color=INK))
        self.add(vec(c2p, (0, 0), (-1, 0), BLUE, 0.9), vec(c2p, (0, 0), (1, 0), BLUE, 0.9))
        self.add(vec(c2p, (0, 0), (0, -1), ORANGE, 0.9))
        # g1: left disc, g2: right disc; each gradient points out of its own disc
        self.add(M("∇g<sub>2</sub>", 15, BLUE).move_to(c2p(-0.75, 0.32)), M("∇g<sub>1</sub>", 15, BLUE).move_to(c2p(0.75, 0.32)))
        self.add(M("g<sub>1</sub> ≤ 0", 15, INK).move_to(c2p(-1, -0.6)), M("g<sub>2</sub> ≤ 0", 15, INK).move_to(c2p(1, -0.6)))
        self.add(M("−∇J", 15, ORANGE).move_to(c2p(0.5, -1.1)))
        # (c) cusp: min -x1, x2 <= (1-x1)^3, x2 >= 0
        c2p, fr = mini_panel((xs[2], y0), size, ((-0.2, 1.4), (-0.6, 1.0)))
        xx = np.linspace(-0.2, 1.0, 80)
        pts = [c2p(x, min((1 - x) ** 3, 1.0)) for x in xx] + [c2p(1.0, 0.0), c2p(-0.2, 0.0)]
        self.add(Polygon(*pts, fill_color=BLUE, fill_opacity=0.10, stroke_width=0))
        self.add(polyline(c2p, xx, np.minimum((1 - xx) ** 3, 1.0), INK, 2.4), Line(c2p(-0.2, 0), c2p(1.4, 0), color=INK, stroke_width=2.4))
        self.add(fr, Dot(c2p(1, 0), radius=0.08, color=INK))
        self.add(vec(c2p, (1, 0), (0, 1), BLUE, 0.5), vec(c2p, (1, 0), (0, -1), BLUE, 0.5), vec(c2p, (1, 0), (1, 0), ORANGE, 0.3))
        self.add(M("x* = (1, 0)", 15, INK).move_to(c2p(0.72, -0.25)))
        self.add(M("∇g<sub>1</sub>", 15, BLUE).move_to(c2p(1.14, 0.42)), M("∇g<sub>2</sub>", 15, BLUE).move_to(c2p(1.14, -0.42)),
                 M("−∇J", 15, ORANGE).move_to(c2p(1.22, 0.1)))
        self.add(M("g<sub>1</sub> = x<sub>2</sub> − (1 − x<sub>1</sub>)³ ≤ 0", 14, INK).move_to(c2p(0.75, 0.85)),
                 M("g<sub>2</sub> = −x<sub>2</sub> ≤ 0", 14, INK).move_to(c2p(0.75, 0.68)))
        titles = ["min x  s.t.  x² ≤ 0", "min x<sub>2</sub>  s.t. two tangent discs", "min −x<sub>1</sub>: a cusp (Kuhn–Tucker)"]
        notes = [["only one feasible point, gradient zero:", "1 + λ·0 = 0 has no solution"],
                 ["feasible set: only the touching point;", "∇g<sub>1</sub>, ∇g<sub>2</sub> parallel, −∇J ⟂ both"],
                 ["active gradients (0, 1) and (0, −1)", "cannot produce −∇J = (1, 0)"]]
        for x, t_, (n1, n2) in zip(xs, titles, notes):
            self.add(M(t_, 18, INK, BOLD).move_to([x, y0 + size / 2 + 0.3, 0]))
            self.add(M(n1, 15, INK).move_to([x, y0 - size / 2 - 0.3, 0]), M(n2, 15, INK).move_to([x, y0 - size / 2 - 0.6, 0]))
        self.add(VGroup(
            M("LICQ: the active gradients are linearly independent.  MFCQ: some direction strictly decreases every active constraint.", 15, MUTED),
            M("Both fail in all three: the minimizer exists, but no multipliers λ ≥ 0 make −∇J = Σ λ<sub>i</sub>∇g<sub>i</sub>.", 17, INK),
        ).arrange(DOWN, buff=0.12).move_to([0, -3.1, 0]))


class DualityGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Duality in pictures",
                        "the saddle of the Lagrangian, and 𝒢 = {(g(x), J(x))} with its best supporting line (computed)"))
        # (a) Lagrangian contours with saddle at (1, 2)
        c2p, ax = make_plot_axes((-6.35, -1.8), 3.7, 3.7, (-0.5, 2.5), (0, 4), [0, 1, 2], [0, 2, 4], x_label="x", y_label="λ", tick_font=13, label_font=16, y_label_buff=0.42)
        self.add(ax)
        L = lambda x, l: x ** 2 + l * (1 - x)
        X, Lm = np.meshgrid(np.linspace(-0.5, 2.5, 241), np.linspace(0, 4, 241))
        Z = L(X, Lm)
        img = field_image(np.flipud(Z), 3.7, (c2p(1.0, 2.0)[0], c2p(1.0, 2.0)[1]), cmap="div", vmax=None, frame=False)
        # diverging around the saddle value 1
        img = field_image(np.flipud(np.tanh(Z - 1)), 3.7, (c2p(1.0, 2.0)[0], c2p(1.0, 2.0)[1]), cmap="div", vmax=1, frame=False, scale=1)
        self.add(img)
        self.add(ax)
        xs = np.linspace(-0.5, 2.5, 100)
        self.add(polyline(c2p, xs, np.full_like(xs, 2.0), INK, 2.4, dashed=True))
        ls = np.linspace(0, 4, 100)
        self.add(polyline(c2p, np.full_like(ls, 1.0), ls, INK, 2.4, dashed=True))
        self.add(Dot(c2p(1, 2), radius=0.08, color=INK))
        self.add(M("saddle (1, 2)", 15, INK).move_to(c2p(1.75, 2.35)))
        self.add(M("L(x, λ) = x² + λ(1 − x)", 16, INK).move_to([-4.5, 2.25, 0]))
        self.add(M("min in x along λ = 2,  max in λ along x = 1", 14, MUTED).move_to([-4.5, -2.7, 0]))
        self.add(M("orange: L &gt; 1,  blue: L &lt; 1", 14, MUTED).move_to([-4.5, -2.98, 0]))

        def gset_panel(origin, xx, gfun, ffun, glim, flim, title, sub):
            c2p, ax = make_plot_axes(origin, 3.4, 3.7, glim, flim, [glim[0], 0, glim[1]], [0, flim[1]],
                                     xtick_labels=[f"{glim[0]:g}", "0", f"{glim[1]:g}"], ytick_labels=["0", f"{flim[1]:g}"],
                                     x_label="g(x)", y_label="J(x)", tick_font=13, label_font=16, y_label_buff=0.5)
            self.add(ax)
            G = gfun(xx); F = ffun(xx)
            ok = (G >= glim[0]) & (G <= glim[1]) & (F >= flim[0]) & (F <= flim[1])
            self.add(polyline(c2p, G[ok], F[ok], GRID, 4))
            feas = ok & (G <= 0)
            self.add(polyline(c2p, G[feas], F[feas], BLUE, 4.5))
            self.add(DashedLine(c2p(0, flim[0]), c2p(0, flim[1]), color=MUTED, stroke_width=1.6))
            # best supporting line: maximize d(lambda) = min (F + lam G)
            lams = np.linspace(0, 10, 20001)
            dvals = np.array([np.min(F + l * G) for l in lams])
            k = np.argmax(dvals); lam, dstar = lams[k], dvals[k]
            kf = np.flatnonzero(G <= 0)[np.argmin(F[G <= 0])]
            gstar, fstar = G[kf], F[kf]                  # best feasible point of 𝒢
            gg = np.linspace(glim[0], glim[1], 400)
            ff = dstar - lam * gg
            okl = (ff >= flim[0]) & (ff <= flim[1])
            self.add(polyline(c2p, gg[okl], ff[okl], ORANGE, 3))
            # where the line rests on 𝒢: local minima of F + λG within round-off of d*
            Lv = F + lam * G
            loc = np.flatnonzero((Lv[1:-1] <= Lv[:-2]) & (Lv[1:-1] <= Lv[2:]) & (Lv[1:-1] - dstar < 1e-3 * (flim[1] - flim[0]))) + 1
            touches = [(G[i], F[i]) for i in loc]
            if abs(fstar - dstar) < 0.05 * (flim[1] - flim[0]):
                self.add(M("J* = d*", 15, INK).next_to(c2p(0, fstar), LEFT, buff=0.16))
                self.add(Dot(c2p(0, dstar), radius=0.08, color=BLUE))
            else:
                # J* is the height of the lowest blue point; carry it to g = 0 to compare with d*
                self.add(DashedLine(c2p(gstar, fstar), c2p(0, fstar), color=BLUE, stroke_width=2, dash_length=0.06))
                self.add(Dot(c2p(gstar, fstar), radius=0.08, color=BLUE))
                lab = M("lowest feasible point", 13, BLUE).move_to(c2p(gstar + 0.3 * (glim[1] - glim[0]), flim[1] - 0.12 * (flim[1] - flim[0])))
                self.add(lab, arrow(lab.get_bottom() + DOWN * 0.05, c2p(gstar, fstar) + UP * 0.12, color=BLUE, stroke_width=2, tip_length=0.1))
                for gt, ft in touches:
                    self.add(Dot(c2p(gt, ft), radius=0.06, color=ORANGE, fill_opacity=0).set_stroke(ORANGE, 2.5))
                self.add(M("J*", 15, BLUE).next_to(c2p(0, fstar), RIGHT, buff=0.12),
                         M("d*", 15, ORANGE).next_to(c2p(0, dstar), RIGHT, buff=0.12))
                self.add(Dot(c2p(0, dstar), radius=0.08, color=ORANGE), Dot(c2p(0, fstar), radius=0.07, color=WHITE).set_stroke(BLUE, 2.5))
            self.add(M(title, 16, INK).move_to([origin[0] + 1.7, 2.25, 0]))
            self.add(M(sub.format(lam=lam, d=dstar, f=fstar), 14, MUTED).move_to([origin[0] + 1.7, -2.7, 0]))
            return c2p, lam, dstar, fstar

        xx = np.linspace(-0.6, 2.6, 3201)
        gset_panel((-1.75, -1.8), xx, lambda x: 1 - x, lambda x: x ** 2, (-1.5, 1.5), (-0.5, 4),
                   "convex: J = x², g = 1 − x", "λ* = {lam:.2f}: d* = J* = {f:.3f}, no gap")
        xx = np.linspace(-1.25, 1.25, 4000)
        f2 = lambda x: x ** 4 - x ** 2 + 0.2 * x
        c2p, lam, ds, fs = gset_panel((2.7, -1.8), xx, lambda x: -x, f2, (-1.3, 1.3), (-0.45, 0.3),
                                       "nonconvex: J = x⁴ − x² + 0.2x, g = −x", "λ* = {lam:.2f}: d* = {d:.3f} &lt; J* = {f:.3f}")
        br = Brace(Line(c2p(0, ds), c2p(0, fs)), RIGHT, buff=0.42, color=ROSE)
        self.add(br, M("gap", 15, ROSE).next_to(br, RIGHT, buff=0.08))
        self.add(VGroup(
            M("Each x gives one point (g(x), J(x)); blue is the feasible part (g ≤ 0), and J* is the height of its lowest point.", 14, INK),
            M("Orange: the highest line J + λg = d with all of 𝒢 above it; its height at g = 0 is the dual value d*. Open circles: where it rests on 𝒢.", 14, INK),
            M("Right: the line also rests on an infeasible dip (g > 0), which holds d* below J*.", 14, INK),
        ).arrange(DOWN, buff=0.07).move_to([0, -3.58, 0]))


class ConvexNonconvex(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalization makes the design problem nonconvex",
                        "two bars in parallel carry one load, k = ρ<sub>1</sub><sup>p</sup> + 0.8 ρ<sub>2</sub><sup>p</sup>, compliance c = 1/k, volume ρ<sub>1</sub> + ρ<sub>2</sub> = 1 (computed)"))
        c2p, ax = make_plot_axes((-6.2, -2.2), 4.2, 4.2, (0, 1), (0, 1), [0, 0.5, 1], [0, 0.5, 1], x_label="ρ<sub>1</sub>", y_label="ρ<sub>2</sub>", tick_font=13, label_font=16, y_label_buff=0.7)
        R1, R2 = np.meshgrid(np.linspace(0.02, 1, 160), np.linspace(0.02, 1, 160))
        C = 1 / (R1 ** 3 + 0.8 * R2 ** 3)
        img = field_image(np.flipud(np.log10(C)), 4.2, (c2p(0.5, 0.5)[0], c2p(0.5, 0.5)[1]), vmin=0, vmax=3, frame=False, scale=1)
        self.add(img, ax)
        self.add(Line(c2p(0, 1), c2p(1, 0), color=ORANGE, stroke_width=4))
        self.add(M("ρ<sub>1</sub> + ρ<sub>2</sub> = 1", 16, ORANGE).move_to(c2p(0.66, 0.5)))
        self.add(Dot(c2p(0, 1), radius=0.08, color=ORANGE), Dot(c2p(1, 0), radius=0.08, color=ORANGE))
        self.add(M("t = 0 (only bar 2)", 14, ORANGE).next_to(c2p(0, 1), RIGHT, buff=0.2).shift(DOWN * 0.18),
                 M("t = 1 (only bar 1)", 14, ORANGE).next_to(c2p(1, 0), UP, buff=0.3).shift(LEFT * 1.35))
        self.add(arrow(c2p(0.3, 0.86), c2p(0.48, 0.68), color=ORANGE, stroke_width=3, tip_length=0.12))
        self.add(M("t grows", 13, ORANGE).move_to(c2p(0.5, 0.86)))
        self.add(colorbar((-4.1, 2.3), 2.4, "1", "1000", title="compliance c for p = 3 (log scale; dark = flexible)", size=14))
        c2p2, ax2 = make_plot_axes((0.2, -2.2), 5.6, 4.2, (0, 1), (0.9, 4.7), [0, 0.5, 1], [1, 2, 3, 4], x_label="t = ρ<sub>1</sub> along the orange line (ρ<sub>2</sub> = 1 − t)", y_label="compliance c", tick_font=13, label_font=16)
        self.add(ax2)
        t = np.linspace(0, 1, 400)
        for p, col in ((1, BLUE), (3, ROSE)):
            c = 1 / (t ** p + 0.8 * (1 - t) ** p)
            self.add(polyline(c2p2, t, np.minimum(c, 4.7), col, 4))
        self.add(Dot(c2p2(0, 1.25), radius=0.08, color=ROSE), Dot(c2p2(1, 1.0), radius=0.08, color=ROSE))
        lm = VGroup(M("local min", 14, ROSE), M("c = 1.25", 14, ROSE), M("(only bar 2)", 14, ROSE)).arrange(DOWN, buff=0.03).move_to(c2p2(0.1, 3.5))
        gm = VGroup(M("global min", 14, ROSE), M("c = 1", 14, ROSE), M("(only bar 1)", 14, ROSE)).arrange(DOWN, buff=0.03).move_to(c2p2(0.9, 3.5))
        self.add(lm, gm, arrow(lm.get_bottom() + DOWN * 0.05, c2p2(0.01, 1.33), color=ROSE, stroke_width=2, tip_length=0.1),
                 arrow(gm.get_bottom() + DOWN * 0.05, c2p2(0.99, 1.08), color=ROSE, stroke_width=2, tip_length=0.1))
        self.add(M("p = 3", 16, ROSE).move_to(c2p2(0.62, 4.3)))
        self.add(DashedLine(c2p2(0, 1.25), c2p2(1, 1.0), color=INK, stroke_width=2, dash_length=0.08))
        self.add(M("p = 1: convex, one minimum at t = 1", 14, BLUE).move_to(c2p2(0.5, 1.42)))
        self.add(M("dashed: chord joining the two ends", 13, INK).move_to(c2p2(0.5, 1.75)))
        self.add(VGroup(
            M("A convex curve never rises above the straight line joining two of its points; the p = 3 curve does, so it is nonconvex.", 15, INK),
            M("From t = 0 every feasible move raises c, so a gradient method started there stops in the worse design.", 15, INK),
            M("SIMP trades convexity for nearly 0/1 answers.", 15, INK),
        ).arrange(DOWN, buff=0.07).move_to([0, -3.55, 0]))


import opt_data as OD  # noqa: E402


def zoo_background(c2p, lim, levels=(0.15, 0.5, 1.0, 1.7, 2.6, 3.7)):
    g = VGroup()
    t = np.linspace(0, np.pi / 2, 100)
    r = np.sqrt(2)
    pts = [c2p(0, 0)] + [c2p(r * np.cos(a), r * np.sin(a)) for a in t]
    g.add(Polygon(*pts, fill_color=BLUE, fill_opacity=0.08, stroke_width=0))
    g.add(VMobject(stroke_color=INK, stroke_width=2.2).set_points_smoothly([c2p(r * np.cos(a), r * np.sin(a)) for a in t]))
    g.add(ellipse_levels(c2p, OD.A2, np.diag(OD.WT), levels, clip=lim))
    g.add(Dot(c2p(*OD.A2), radius=0.04, color=MUTED))
    return g


def path_mob(c2p, P, color, width=3.0, r=0.05):
    g = VGroup(VMobject(stroke_color=color, stroke_width=width).set_points_as_corners([c2p(*p) for p in P]))
    for p in P:
        g.add(Dot(c2p(*p), radius=r, color=color))
    return g


class OptimizerZoo(Scene):
    def construct(self):
        self.camera.background_color = BG
        xs_, lam_ = OD.solution()
        self.add(header("Five optimizers on one problem",
                        "min (x₁ − 1.8)² + 2(x₂ − 1.6)²  s.t.  x₁² + x₂² ≤ 2,  0 ≤ x ≤ 2, from x⁰ = (0.25, 0.3) (computed)"))
        lim = ((0, 2), (0, 2))
        size = 2.35
        cols = [-5.45, -2.72, 0.0, 2.72, 5.45]
        sqp = OD.sqp()
        mma = np.array([h["x"] for h in OD.mma2d(12)])
        bar, mus = OD.barrier()
        cen = OD.central_path(np.geomspace(3, 1e-4, 40))
        al, lams = OD.auglag(r=2.0, outer=8)
        pen = OD.penalty()
        err = [np.linalg.norm(p - xs_) for p in mma]
        k5 = next(i for i, e in enumerate(err) if e < 1e-3)
        specs = [
            ("SQP (ℓ₁ merit)", sqp, PURPLE, ["exact Hessian;", f"{len(sqp) - 1} steps to 10⁻⁸"]),
            ("MMA87", mma, BLUE, ["convex model per step;", f"error < 10⁻³ after {k5}"]),
            ("log-barrier IPM", bar, TEAL, ["μ ← 0.3μ;", "dashed: central path"]),
            ("augmented Lagrangian", al, ORANGE, ["fixed r = 2", ""]),
            ("quadratic penalty", pen, ROSE, ["r = 1 … 1000", ""]),
        ]
        cy = 1.2
        size = 2.0
        for (title, P, col, note), cx in zip(specs, cols):
            c2p, fr = mini_panel((cx, cy), size, lim)
            self.add(zoo_background(c2p, lim))
            if col == TEAL:
                self.add(DashedVMobject(VMobject(stroke_color=TEAL, stroke_width=2.2).set_points_smoothly([c2p(*p) for p in cen]), num_dashes=24))
            self.add(path_mob(c2p, P, col))
            self.add(Dot(c2p(*xs_), radius=0.06, color=INK), fr)
            self.add(M(title, 16, INK, BOLD).move_to([cx, cy + size / 2 + 0.22, 0]))
            nt = VGroup(*[M(t or " ", 14, MUTED) for t in note]).arrange(DOWN, buff=0.04)
            self.add(nt.next_to([cx, cy - size / 2, 0], DOWN, buff=0.08))
        key = VGroup(
            VGroup(Square(0.2, fill_color=BLUE, fill_opacity=0.15, stroke_width=0), M("feasible set g ≤ 0", 14, MUTED)).arrange(RIGHT, buff=0.1),
            VGroup(Dot(radius=0.06, color=INK), M("optimum x*", 14, MUTED)).arrange(RIGHT, buff=0.1),
            VGroup(Dot(radius=0.045, color=MUTED), M("unconstrained minimum", 14, MUTED)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=GRID, stroke_width=2), M("objective contours", 14, MUTED)).arrange(RIGHT, buff=0.1),
            M("lower-left dot: start x⁰", 14, MUTED),
        ).arrange(RIGHT, buff=0.4).move_to([0, -0.92, 0])
        self.add(key)
        # Which side of the constraint each method travels on: g(x_k) per iteration,
        # on a signed logarithmic axis (linear within ±10⁻⁴).
        T = lambda g: np.sign(g) * np.log10(1 + np.abs(g) / 1e-4)
        kmax = 14
        c2g, axg = make_plot_axes((-5.6, -3.2), 7.2, 1.95, (0, kmax), (-4.4, 4.0), [0, 2, 4, 6, 8, 10, 12, 14],
                                  [T(-1e-1), T(-1e-3), 0, T(1e-3), T(1e-1)], None,
                                  ["−10⁻¹", "−10⁻³", "0", "10⁻³", "10⁻¹"], x_label="iteration k", y_label="g(xₖ)",
                                  tick_font=12, label_font=14)
        self.add(Rectangle(width=c2g(kmax, 0)[0] - c2g(0, 0)[0], height=c2g(0, 0)[1] - c2g(0, -4.4)[1],
                           fill_color=BLUE, fill_opacity=0.08, stroke_width=0).move_to((c2g(0, 0) + c2g(kmax, -4.4)) / 2))
        self.add(axg, DashedLine(c2g(0, 0), c2g(kmax, 0), color=INK, stroke_width=1.6))
        self.add(M("outside: infeasible", 13, ROSE).next_to(c2g(kmax, 3.6), LEFT, buff=0.05),
                 M("inside: feasible", 13, BLUE).next_to(c2g(kmax, -3.9), LEFT, buff=0.05))
        for (title, P, col, _) in specs:
            gk = np.array([OD.g(p) for p in P])[: kmax + 1]
            kk = np.arange(len(gk))
            self.add(polyline(c2g, kk, T(gk), col, 2.6))
            for k_, t_ in zip(kk, T(gk)):
                self.add(Dot(c2g(k_, t_), radius=0.04, color=col))
        txt = VGroup(
            M("Plot: g(xₖ) at each iterate, colours as above;", 14, MUTED),
            M("signed log scale, linear within ±10⁻⁴.", 14, MUTED),
            M(f"All five reach x* = ({xs_[0]:.4f}, {xs_[1]:.4f}),", 14, INK),
            M(f"multiplier λ* = {lam_:.4f}.", 14, INK),
            M("MMA and the barrier stay inside;", 14, INK),
            M("SQP overshoots once (k = 2);", 14, INK),
            M("AL and the penalty come from outside.", 14, INK),
            M(f"AL recovers λ = {lams[-1]:.4f} at fixed r;", 14, INK),
            M(f"the penalty still has g = {OD.g(pen[-1]):.1e}", 14, INK),
            M("at r = 1000.", 14, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([4.6, -2.5, 0])
        self.add(txt)


class DualitySweep(Scene):
    """Sweep the multiplier in min x^2 s.t. x >= 1."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Sweeping the multiplier λ: the dual bound rises to J*",
                        "min x² s.t. 1 − x ≤ 0:  L(x, λ) = x² + λ(1 − x),  x(λ) = λ/2,  d(λ) = λ − λ²/4"))
        c2p, ax = make_plot_axes((-5.8, -2.4), 5.3, 4.3, (-1, 2.5), (-1, 4), [-1, 0, 1, 2], [0, 1, 2, 3, 4], x_label="x", y_label="L(x, λ)")
        c2q, ax2 = make_plot_axes((0.9, -2.4), 5.3, 4.3, (0, 4), (-1, 1.5), [0, 1, 2, 3, 4], [-1, 0, 1], x_label="λ", y_label="d(λ)")
        self.add(ax, ax2)
        self.add(polyline(c2p, np.linspace(-1, 2.0, 100), np.linspace(-1, 2.0, 100) ** 2, GRID, 2.4, dashed=True))
        feas = Rectangle(width=c2p(2.5, 0)[0] - c2p(1, 0)[0], height=4.3, fill_color=BLUE, fill_opacity=0.07, stroke_width=0)
        feas.move_to([(c2p(1, 0)[0] + c2p(2.5, 0)[0]) / 2, -2.4 + 2.15, 0])
        self.add(feas, M("feasible x ≥ 1", 15, BLUE).move_to(c2p(1.75, 3.7)), M("x²", 15, MUTED).move_to(c2p(-0.75, 0.95)))
        self.add(DashedLine(c2q(0, 1), c2q(4, 1), color=INK, stroke_width=1.8), M("J* = 1", 15, INK).move_to(c2q(3.5, 1.2)))
        lt = ValueTracker(0.0)
        xs = np.linspace(-1, 2.5, 200)
        def _lcurve():
            yy = xs ** 2 + lt.get_value() * (1 - xs)
            m = yy <= 4
            return polyline(c2p, xs[m], yy[m], ORANGE, 4)
        curve = always_redraw(_lcurve)
        dotL = always_redraw(lambda: Dot(c2p(lt.get_value() / 2, lt.get_value() - lt.get_value() ** 2 / 4), radius=0.08, color=ORANGE))
        ls = np.linspace(0, 4, 300)
        trace = always_redraw(lambda: polyline(c2q, ls[ls <= lt.get_value() + 1e-9], (ls - ls ** 2 / 4)[ls <= lt.get_value() + 1e-9], ORANGE, 4) if lt.get_value() > 0.02 else Dot(c2q(0, 0), radius=0.05, color=ORANGE))
        dotd = always_redraw(lambda: Dot(c2q(lt.get_value(), lt.get_value() - lt.get_value() ** 2 / 4), radius=0.08, color=ORANGE))
        lab = always_redraw(lambda: M(f"λ = {lt.get_value():.2f}:  x(λ) = {lt.get_value() / 2:.2f},  d(λ) = {lt.get_value() - lt.get_value() ** 2 / 4:.3f}", 19, INK).move_to([0, 2.3, 0]))
        self.add(curve, dotL, trace, dotd, lab)
        self.add(VGroup(M("orange: L(x, λ) for the current λ", 14, ORANGE), M("dot: its lowest point (x(λ), d(λ))", 14, ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.04).move_to(c2p(0.75, -0.55)))
        self.add(VGroup(M("dot: d(λ) = min<sub>x</sub> L(x, λ)", 14, ORANGE), M("line: d traced so far", 14, ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.04).move_to(c2q(2.0, -0.6)))
        self.wait(0.5)
        self.play(lt.animate.set_value(1.0), run_time=2.5, rate_func=linear)
        note1 = M("λ = 1: x(λ) = 0.5 is infeasible, yet d = 0.75 ≤ J* is a valid lower bound", 16, MUTED).move_to([0, -3.6, 0])
        lab.suspend_updating()  # readout is static while the note changes
        self.play(FadeIn(note1), run_time=0.6); self.wait(3.5)
        lab.resume_updating()
        self.play(lt.animate.set_value(2.0), run_time=2.5, rate_func=linear)
        note2 = M("λ* = 2: the minimizer of L is x = 1, feasible, and d(λ*) = J* = 1: no duality gap", 16, BLUE).move_to([0, -3.6, 0])
        lab.suspend_updating()  # readout is static while the note changes
        self.play(FadeOut(note1), FadeIn(note2), run_time=0.6); self.wait(4.0)
        lab.resume_updating()
        self.play(lt.animate.set_value(3.6), run_time=2.5, rate_func=linear)
        note3 = M("too high a price pushes x past the bound and the bound weakens again", 16, MUTED).move_to([0, -3.6, 0])
        lab.suspend_updating()  # readout is static while the note changes
        self.play(FadeOut(note2), FadeIn(note3), run_time=0.6); self.wait(3.2)
        lab.resume_updating()
        self.play(lt.animate.set_value(2.0), run_time=1.6)
        lab.suspend_updating()  # readout is static while the note changes
        self.play(FadeOut(note3), FadeIn(note2.copy()), run_time=0.6)
        lab.resume_updating()
        self.wait(4.0)


class StandardCones(ThreeDScene):
    def construct(self):
        self.camera.background_color = BG
        self.set_camera_orientation(phi=68 * DEGREES, theta=-60 * DEGREES, zoom=0.95)
        title = header("Three cones used in optimization",
                       "nonnegative orthant, second-order (ice-cream) cone, and the cone of positive semidefinite 2 × 2 matrices")
        self.add_fixed_in_frame_mobjects(title)
        sh = [np.array([-5.6, 0, 0]), np.array([0, 0, 0]), np.array([5.6, 0, 0])]
        # rotate offsets into the camera plane: use the camera's right vector
        right = np.array([np.cos(-60 * DEGREES + PI / 2), np.sin(-60 * DEGREES + PI / 2), 0])
        offs = [k * 4.9 * right - 1.0 * OUT for k in (-1, 0, 0.8)]
        L = 1.6
        # orthant: three quarter-planes
        o = offs[0]
        faces = VGroup(
            Polygon(o, o + [L, 0, 0], o + [L, L, 0], o + [0, L, 0]),
            Polygon(o, o + [L, 0, 0], o + [L, 0, L], o + [0, 0, L]),
            Polygon(o, o + [0, L, 0], o + [0, L, L], o + [0, 0, L]),
        ).set_fill(BLUE, 0.25).set_stroke(BLUE, 1.5)
        axes = VGroup(*[Line(o, o + 1.25 * L * e, color=INK, stroke_width=2) for e in (RIGHT, UP, OUT)])
        self.add(faces, axes)
        axlab = []
        for e, t in zip((RIGHT, UP, OUT), ("x₁", "x₂", "x₃")):
            axlab.append(M(t, 18, INK).move_to(o + 1.42 * L * e))
        # second-order cone t >= ||y||, axis along z
        o = offs[1]
        soc = Surface(lambda u, v: o + np.array([u * np.cos(v), u * np.sin(v), u]), u_range=[0, L], v_range=[0, 2 * PI],
                      resolution=(10, 32), fill_color=TEAL, fill_opacity=0.35, stroke_color=TEAL, stroke_width=0.6, checkerboard_colors=False)
        self.add(soc, Line(o, o + [0, 0, 1.3 * L], color=INK, stroke_width=2))
        self.add(DashedLine(o + [0, 0, L], o + [L, 0, L], color=INK, stroke_width=1.6))
        axlab += [M("t", 18, INK).move_to(o + [0, 0, 1.45 * L]), M("‖y‖", 15, INK).move_to(o + [0.55 * L, 0, 1.12 * L])]
        # PSD cone: a, b, c with u=(a+c)/2 >= sqrt(((a-c)/2)^2 + b^2); plot coordinates (a, b, c) -> (x=a, y=b, z=c)
        o = offs[2]

        def psd(u, v):
            s = u  # (a+c)/2 = s, radius s
            a = s + s * np.cos(v); c = s - s * np.cos(v); b = s * np.sin(v)
            return o + 0.58 * np.array([a, b, c])
        pc = Surface(psd, u_range=[0, L], v_range=[0, 2 * PI], resolution=(10, 32), fill_color=PURPLE, fill_opacity=0.35,
                     stroke_color=PURPLE, stroke_width=0.6, checkerboard_colors=False)
        ax3 = VGroup(*[Line(o, o + 0.58 * 2.4 * L * e, color=INK, stroke_width=2) for e in (RIGHT, UP, OUT)])
        self.add(pc, ax3)
        for e, t in zip((RIGHT, UP, OUT), ("a", "b", "c")):
            axlab.append(M(t, 18, INK).move_to(o + 0.58 * 2.6 * L * e))
        self.add_fixed_orientation_mobjects(*axlab)
        labs = VGroup(
            M("ℝ³₊: every coordinate ≥ 0", 18, BLUE).move_to([-4.2, -2.4, 0]),
            M("‖y‖ ≤ t", 18, TEAL).move_to([0, -2.4, 0]),
            M("a ≥ 0, c ≥ 0, ac ≥ b²", 18, PURPLE).move_to([4.7, -2.4, 0]),
            M("i.e. [[a, b], [b, c]] ⪰ 0; axis a = c, b = 0", 15, MUTED).move_to([4.7, -2.8, 0]),
            M("height t at least the radius ‖y‖", 15, MUTED).move_to([0, -2.8, 0]),
            M("the corner bounded by three quarter-planes", 15, MUTED).move_to([-4.2, -2.8, 0]),
            M("All three are self-dual (K* = K). The PSD cone is a second-order cone in disguise for 2 × 2 matrices;", 16, INK).move_to([0, -3.25, 0]),
            M("for larger matrices it is the feasible set of the buckling constraint S(x) ⪰ 0.", 16, INK).move_to([0, -3.6, 0]),
        )
        self.add_fixed_in_frame_mobjects(labs)


class ScalingRuns(Scene):
    """Same MMA87 run with four objective scalings (TopOpt.jl data in ../05b-gradient-sqp-mma/data)."""

    def construct(self):
        import json
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05b-gradient-sqp-mma"))
        import runs_data as RD
        self.camera.background_color = BG
        head = header("Objective scaling changes when MMA stops",
                      "60 × 20 cantilever, V = 0.4: the same problem in different units (computed with TopOpt.jl MMA87, KKT tol 10⁻⁴)")
        head[1].scale_to_fit_width(min(head[1].width, 13.4))  # keep the subtitle off the image edges
        self.add(head)
        E_SI = 210e9
        runs = [("mma87", "E = 1 (c₀ = 1654)", BLUE, 1.0),
                ("norm", "objective divided by c₀ (starts at 1)", TEAL, 1.0),
                ("x1000", "objective × 1000", PURPLE, 1.0),
                ("si", "E = 210·10⁹ (c₀ = 7.9·10⁻⁹)", ROSE, E_SI)]
        c2p, ax = make_plot_axes((-6.1, -2.7), 7.2, 4.8, (0, 3), (np.log10(280), np.log10(1800)), [0, 1, 2, np.log10(300)],
                                 [np.log10(v) for v in (300, 500, 1000, 1600)], xtick_labels=["1", "10", "100", ""],
                                 ytick_labels=["300", "500", "1000", "1600"], x_label="iteration + 1 (log)",
                                 y_label="compliance in E = 1 units (log)")
        self.add(ax)
        rows = []
        for name, lab, col, fac in runs:
            r = RD.run(name)
            c = r["c"] * fac
            self.add(polyline(c2p, np.log10(r["k"] + 1), np.log10(c), col, 3.0, dashed=(name == "x1000")))
            self.add(Dot(c2p(np.log10(r["k"][-1] + 1), np.log10(c[-1])), radius=0.07, color=col))
            stop_lab = {"si": ("stops after 3 its", RIGHT, 0.15, 0.0), "norm": ("stops: 40 its", UP, 0.15, 0.0),
                        "mma87": ("220 its", UP, 0.15, -0.45), "x1000": ("cap: 300 its", UP, 0.45, 0.35)}[name]
            self.add(M(stop_lab[0], 14, col).next_to(c2p(np.log10(r["k"][-1] + 1), np.log10(c[-1])), stop_lab[1], buff=stop_lab[2]).shift(RIGHT * stop_lab[3]))
            rows.append(legend_row(f"{lab}: {int(r['k'][-1])} its, c = {c[-1]:.1f}", col, dashed=(name == "x1000"), font_size=15))
        rows.append(M("The curves overlap; only the stopping point (dot) differs.", 14, MUTED))
        self.add(legend_block(rows, (3.9, 1.0), buff=0.12))
        txt = VGroup(
            M("With E = 210·10⁹ the KKT residual starts at 9·10⁻⁴", 16, INK),
            M("and drops below the 10⁻⁴ tolerance at once:", 16, INK),
            M("the run 'converges' at c = 736 with volume 0.38,", 16, INK),
            M("2.5 times worse than the true optimum.", 16, INK),
            M("Dividing by c₀ makes the tolerance act on a quantity", 16, MUTED),
            M("of order one; ×1000 makes it so strict that the run", 16, MUTED),
            M("hits the 300-iteration cap.", 16, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([3.9, -1.75, 0])
        self.add(txt)


class ShadowPrice(Scene):
    """C*(V) from TopOpt.jl runs (88-line OC update) and the OC multiplier as its slope (shadow.json)."""

    def construct(self):
        import json
        self.camera.background_color = BG
        d = json.load(open(Path(__file__).resolve().parent / "shadow.json"))
        V = np.array(sorted(float(k) for k in d))
        C = np.array([d[str(v)]["c"] if str(v) in d else d[f"{v}"]["c"] for v in V])
        L = np.array([d[str(v)]["lam"] * d[str(v)]["N"] for v in V])
        self.add(header("The volume multiplier is the slope of C*(V)",
                        "90 × 30 cantilever, TopOpt.jl SIMP + OC (p = 3, r = 1.5), solved separately at each volume fraction (computed)"))
        c2p, ax = make_plot_axes((-5.9, -2.55), 6.3, 4.8, (0.28, 0.62), (140, 400), [0.3, 0.4, 0.5, 0.6], [150, 200, 250, 300, 350, 400],
                                 x_label="volume fraction V", y_label="optimal compliance C*(V)")
        self.add(ax)
        self.add(polyline(c2p, V, C, BLUE, 3))
        for v, c, l in zip(V, C, L):
            dv = min(0.018, 0.9 * (400 - c) / l)  # keep the tangent inside the axes
            self.add(Line(c2p(v - dv, c + l * dv), c2p(v + dv, c - l * dv), color=ORANGE, stroke_width=2.4))
            self.add(Dot(c2p(v, c), radius=0.06, color=BLUE))
        for v in (0.3, 0.4, 0.6):
            i = list(V).index(v)
            lab = M(f"λ = {L[i]:.0f}", 14, ORANGE)
            if v == 0.3:
                lab.next_to(c2p(v, C[i]), RIGHT, buff=0.5).shift(DOWN * 0.3)
            elif v == 0.4:
                lab.next_to(c2p(v, C[i]), RIGHT, buff=0.55).shift(UP * 0.1)
            else:
                lab.next_to(c2p(v, C[i]), UP, buff=0.2)
            self.add(lab)
        self.add(legend_block([legend_row("C*(V): one SIMP solve per point", BLUE, font_size=15),
                               legend_row("tangent of slope −λ, λ = OC multiplier × N", ORANGE, font_size=15),
                               M("(N = 2700 elements; the constraint bounds the mean density)", 13, MUTED)], (-1.45, 1.95)))
        i4 = list(V).index(0.4); i41 = list(V).index(0.41)
        pred = -L[i4] * 0.01; obs = C[i41] - C[i4]; avg = -0.5 * (L[i4] + L[i41]) * 0.01
        lo_c, hi_c = C[i41] - 3, C[i4] + 2
        self.add(Rectangle(width=abs(c2p(0.415, 0)[0] - c2p(0.395, 0)[0]), height=abs(c2p(0, hi_c)[1] - c2p(0, lo_c)[1]),
                           color=INK, stroke_width=1.4).move_to((c2p(0.395, lo_c) + c2p(0.415, hi_c)) / 2))
        z2p, zax = make_plot_axes((1.6, -1.25), 4.6, 2.85, (0.398, 0.412), (lo_c, hi_c), [0.40, 0.41], [C[i41], C[i4]],
                                  xtick_labels=["0.40", "0.41"], ytick_labels=[f"{C[i41]:.1f}", f"{C[i4]:.1f}"],
                                  x_label="V (zoom)", y_label="C*", tick_font=13, label_font=14)
        self.add(zax, M("zoom of the boxed region", 14, MUTED).move_to([3.9, 1.85, 0]))
        self.add(Line(z2p(0.40, C[i4]), z2p(0.41, C[i41]), color=BLUE, stroke_width=3))
        self.add(Line(z2p(0.40, C[i4]), z2p(0.41, C[i4] + pred), color=ORANGE, stroke_width=3))
        self.add(Dot(z2p(0.40, C[i4]), radius=0.07, color=BLUE), Dot(z2p(0.41, C[i41]), radius=0.07, color=BLUE),
                 Dot(z2p(0.41, C[i4] + pred), radius=0.07, color=ORANGE))
        self.add(M(f"tangent from 0.40: Δc = {pred:.2f}", 14, ORANGE).move_to(z2p(0.4045, C[i41] - 0.9)))
        self.add(M(f"re-solve at 0.41: Δc = {obs:.2f}", 14, BLUE).move_to(z2p(0.4075, C[i4] - 1.2)))
        lines = [M(f"Averaging λ(0.40) and λ(0.41) predicts {avg:.2f}.", 14, INK),
                 M("C*(V) is convex here, so the tangent", 14, MUTED),
                 M("slightly overestimates the gain.", 14, MUTED),
                 M("Most runs stop at the 400-iteration cap.", 14, MUTED)]
        self.add(VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([3.9, -2.75, 0]))
        self.add(M("Each extra percent of material lowers the optimal compliance by about λ/100, and λ falls as V grows.", 16, INK).move_to([0, -3.65, 0]))
