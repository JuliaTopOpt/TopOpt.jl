"""Manim figures for Chapter 5, "The Standard Problem"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Density and level-set representations
# ---------------------------------------------------------------------------


class Representations(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Three ways to represent a material layout")

        centers = [-4.45, 0.0, 4.45]
        titles = ["Density + SIMP", "Sharp level set", "Nodal level-set map"]
        subtitles = [
            "one density ρ<sub>e</sub> per element",
            "zero contour Γ = {φ = 0}",
            "nodal values φ<sub>a</sub> → smooth map",
        ]

        spacing = 0.47
        cell_size = 0.40
        a_ell, b_ell = 1.36, 0.66
        rows, cols = 4, 7
        grid_cy = -0.52

        panel_groups = VGroup()
        for idx, (xc, title, subtitle) in enumerate(zip(centers, titles, subtitles)):
            group = VGroup()
            group.add(rounded_panel([xc, -0.18, 0], 4.15, 4.05))
            group.add(T(title, 24, INK, BOLD).move_to([xc, 1.42, 0]))
            group.add(M(subtitle, 18, MUTED).move_to([xc, 0.98, 0]))

            def frac_inside(px, py):
                return ((px - xc) / a_ell) ** 2 + ((py - grid_cy) / b_ell) ** 2 <= 1.0

            if idx in (0, 1):
                values = np.zeros((rows, cols))
                n_sub = 10
                for r in range(rows):
                    for c in range(cols):
                        cx = xc + (c - 3) * spacing
                        cy = grid_cy + (1.5 - r) * spacing
                        cnt = 0
                        for sy in np.linspace(-cell_size / 2, cell_size / 2, n_sub):
                            for sx in np.linspace(-cell_size / 2, cell_size / 2, n_sub):
                                if frac_inside(cx + sx, cy + sy):
                                    cnt += 1
                        values[r, c] = cnt / n_sub**2
                group.add(cell_squares(values, [xc, grid_cy], cell_size, spacing, stroke_width=1.1))
                if idx == 1:
                    boundary = ParametricFunction(
                        lambda t: np.array([xc + a_ell * np.cos(t), grid_cy + b_ell * np.sin(t), 0]),
                        t_range=[0, 2 * np.pi],
                        color=INK,
                        stroke_width=3.2,
                    )
                    group.add(boundary)
            else:
                smooth = np.zeros((rows, cols))
                for r in range(rows):
                    for c in range(cols):
                        cx = xc + (c - 3) * spacing
                        cy = grid_cy + (1.5 - r) * spacing
                        phi = 1.0 - ((cx - xc) / (a_ell * 1.05)) ** 2 - ((cy - grid_cy) / (b_ell * 1.05)) ** 2
                        smooth[r, c] = 0.5 * (1 + np.tanh(phi / 0.23))
                group.add(cell_squares(smooth, [xc, grid_cy], cell_size, spacing, stroke_width=1.0))
                zero = ParametricFunction(
                    lambda t: np.array([xc + a_ell * np.cos(t), grid_cy + b_ell * np.sin(t), 0]),
                    t_range=[0, 2 * np.pi],
                    color=INK,
                    stroke_width=2.2,
                )
                group.add(DashedVMobject(zero, num_dashes=30, dashed_ratio=0.55, color=INK))
                nodes = VGroup()
                for r in range(rows + 1):
                    for c in range(cols + 1):
                        nx = xc + (c - 3.5) * spacing
                        ny = grid_cy + (2.0 - r) * spacing
                        phi_geom = 1.0 - ((nx - xc) / (a_ell * 1.05)) ** 2 - ((ny - grid_cy) / (b_ell * 1.05)) ** 2
                        if phi_geom > 0:
                            dot = Dot([nx, ny, 0], radius=0.047, color=BLUE).set_stroke(BG, width=1.2)
                        else:
                            dot = Dot([nx, ny, 0], radius=0.047, color=BG).set_stroke(ORANGE, width=2.0)
                        nodes.add(dot)
                group.add(nodes)

            panel_groups.add(group)

        # 1-D profiles along the horizontal centre line of each panel
        profiles = VGroup()
        for idx, xc in enumerate(centers):
            c2p, ax = make_plot_axes(origin=(xc - 1.75, -3.55), width=3.5, height=0.9, xlim=(-1.65, 1.65),
                                     ylim=(0, 1), xticks=[], yticks=[0, 1], tick_font=12)
            profiles.add(ax)
            if idx == 0:
                pts = []
                for c in range(cols):
                    cxm = (c - 3) * spacing
                    inside = np.mean([abs(cxm + sx) <= a_ell for sx in np.linspace(-spacing / 2, spacing / 2, 41)])
                    pts += [c2p(cxm - spacing / 2, inside), c2p(cxm + spacing / 2, inside)]
                profiles.add(VMobject().set_points_as_corners(pts).set_stroke(INK, 3))
                lab = "staircase: one value per element"
            elif idx == 1:
                profiles.add(VMobject().set_points_as_corners([c2p(-1.65, 0), c2p(-a_ell, 0), c2p(-a_ell, 1), c2p(a_ell, 1),
                                                               c2p(a_ell, 0), c2p(1.65, 0)]).set_stroke(INK, 3))
                lab = "sharp step at φ = 0"
            else:
                profiles.add(plot_curve(c2p, lambda t: 0.5 * (1 + np.tanh((1 - (t / (a_ell * 1.05)) ** 2) / 0.23)),
                                        (-1.65, 1.65), INK, stroke_width=3))
                lab = "smooth tanh ramp of width ~ b"
            profiles.add(T(lab, 14, MUTED).move_to([xc, -2.38, 0]))

        self.add(head, panel_groups, profiles)


# ---------------------------------------------------------------------------
# 2. Sizing, shape, and topology optimization
# ---------------------------------------------------------------------------


class SizingShapeTopology(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Sizing, shape, and topology optimization")

        centers = [-4.55, 0.0, 4.55]
        titles = ["Sizing", "Shape", "Topology"]
        panel_groups = VGroup()
        for xc, title in zip(centers, titles):
            group = VGroup()
            group.add(rounded_panel([xc, -0.30, 0], 4.15, 4.55))
            group.add(T(title, 26, INK, BOLD).move_to([xc, 1.45, 0]))
            panel_groups.add(group)

        beam_center_y = -0.55

        # Panel 1: sizing (variable beam thickness).
        sizing = VGroup()
        fixed_x = centers[0] - 1.45
        sizing.add(
            Line([fixed_x, beam_center_y - 0.55, 0], [fixed_x, beam_center_y + 0.55, 0], color=INK, stroke_width=5)
        )
        for yy in np.linspace(beam_center_y - 0.45, beam_center_y + 0.45, 5):
            sizing.add(Line([fixed_x, yy, 0], [fixed_x - 0.18, yy - 0.13, 0], color=INK, stroke_width=2.5))
        sizing.add(
            Rectangle(
                width=2.55,
                height=0.36,
                fill_color="#CBD5E1",
                fill_opacity=1,
                stroke_color=INK,
                stroke_width=2.2,
            ).move_to([centers[0] - 0.05, beam_center_y, 0])
        )
        sizing.add(
            DashedVMobject(
                Rectangle(width=2.55, height=0.66, stroke_color=BLUE, stroke_width=2.2, fill_opacity=0).move_to(
                    [centers[0] - 0.05, beam_center_y, 0]
                ),
                num_dashes=28,
                dashed_ratio=0.55,
                color=BLUE,
            )
        )
        dim_x = centers[0] + 0.78
        sizing.add(
            Line([dim_x, beam_center_y - 0.33, 0], [dim_x, beam_center_y + 0.33, 0], color=BLUE, stroke_width=2.5)
        )
        sizing.add(
            arrow(
                [dim_x, beam_center_y + 0.12, 0],
                [dim_x, beam_center_y + 0.33, 0],
                color=BLUE,
                stroke_width=3,
                tip_length=0.11,
            )
        )
        sizing.add(
            arrow(
                [dim_x, beam_center_y - 0.12, 0],
                [dim_x, beam_center_y - 0.33, 0],
                color=BLUE,
                stroke_width=3,
                tip_length=0.11,
            )
        )
        sizing.add(M("thickness  t", 19, BLUE, BOLD).move_to([centers[0] - 0.35, beam_center_y + 0.70, 0]))
        self.add(sizing)

        # Panel 2: shape (existing hole and outer boundary move).
        shape = VGroup()
        xc2 = centers[1]
        outer = RoundedRectangle(
            width=2.75,
            height=1.15,
            corner_radius=0.22,
            fill_color="#CBD5E1",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([xc2, beam_center_y, 0])
        hole = Circle(radius=0.27, fill_color=PANEL, fill_opacity=1, stroke_color=INK, stroke_width=2.2).move_to(
            [xc2 - 0.3, beam_center_y, 0]
        )
        shape.add(outer, hole)
        shape.add(
            DashedVMobject(
                RoundedRectangle(
                    width=2.95,
                    height=1.31,
                    corner_radius=0.27,
                    fill_opacity=0,
                    stroke_color=BLUE,
                    stroke_width=2.0,
                ).move_to([xc2 + 0.08, beam_center_y - 0.05, 0]),
                num_dashes=32,
                dashed_ratio=0.55,
                color=BLUE,
            )
        )
        for sx, sy, ex, ey in [
            (xc2 - 1.45, beam_center_y + 0.25, xc2 - 1.63, beam_center_y + 0.29),
            (xc2, beam_center_y + 0.62, xc2, beam_center_y + 0.79),
            (xc2 + 1.46, beam_center_y - 0.2, xc2 + 1.64, beam_center_y - 0.23),
        ]:
            shape.add(arrow([sx, sy, 0], [ex, ey, 0], color=BLUE, stroke_width=3.5, tip_length=0.12))
        self.add(shape)

        # Panel 3: topology (new hole nucleates; void regions merge/split).
        topo = VGroup()
        xc3 = centers[2]
        plate = RoundedRectangle(
            width=2.75,
            height=1.15,
            corner_radius=0.22,
            fill_color="#CBD5E1",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([xc3, beam_center_y, 0])
        hole1 = Circle(radius=0.22, fill_color=PANEL, fill_opacity=1, stroke_color=INK, stroke_width=2.0).move_to(
            [xc3 - 0.65, beam_center_y + 0.12, 0]
        )
        hole2 = Ellipse(
            width=0.56,
            height=0.30,
            fill_color=PANEL,
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.0,
        ).move_to([xc3 + 0.55, beam_center_y - 0.18, 0])
        new_hole = DashedVMobject(
            Circle(radius=0.17, fill_opacity=0, stroke_color=ORANGE, stroke_width=2.6).move_to(
                [xc3 + 0.02, beam_center_y + 0.28, 0]
            ),
            num_dashes=14,
            dashed_ratio=0.55,
            color=ORANGE,
        )
        plus = M("+", 24, ORANGE, BOLD).move_to([xc3 + 0.02, beam_center_y + 0.28, 0])
        topo.add(plate, hole1, hole2, new_hole, plus)
        topo.add(
            arrow(
                [xc3 + 0.02, beam_center_y + 0.82, 0],
                [xc3 + 0.02, beam_center_y + 0.50, 0],
                color=ORANGE,
                stroke_width=3.2,
                tip_length=0.11,
            )
        )
        topo.add(M("new hole", 19, ORANGE, BOLD).move_to([xc3 + 0.02, beam_center_y + 1.04, 0]))
        self.add(topo)

        genus = VGroup(
            T("holes: 0, and it stays 0", 16, MUTED).move_to([centers[0], -1.95, 0]),
            T("holes: 1, and it stays 1", 16, MUTED).move_to([centers[1], -1.95, 0]),
            T("holes: 2 → 3 (the count can change)", 16, ORANGE, BOLD).move_to([centers[2], -1.95, 0]),
        )
        self.add(head, panel_groups, sizing, shape, topo, genus)


# ---------------------------------------------------------------------------
# 3. Standard problem and the compliance-volume trade-off
# ---------------------------------------------------------------------------


class StandardProblemTradeoff(Scene):
    def construct(self):
        import problem_data as pd

        self.camera.background_color = BG
        runs = pd.pareto()
        self.add(header("Two questions, one computed trade-off curve",
                        "Half-MBB 90×30, p = 3, filter r<sub>min</sub> = 1.5: optimal compliance C*(V) at ten volume fractions"))
        vs = np.array([r["v"] for r in runs])
        cs = np.array([r["c"] for r in runs])
        c2p, ax = make_plot_axes(origin=(-5.4, -3.0), width=10.2, height=3.6, xlim=(0.1, 0.65),
                                 ylim=(0, 50 * np.ceil(cs.max() / 50)), xticks=[0.15, 0.25, 0.35, 0.45, 0.55, 0.65],
                                 yticks=list(range(0, int(50 * np.ceil(cs.max() / 50)) + 1, 200)),
                                 x_label="volume fraction V", y_label="compliance C*", tick_font=14, label_font=18,
                                 y_label_buff=0.85)
        self.add(ax)
        k = 5  # V = 0.4
        Vs, Cs = vs[k], cs[k]
        self.add(Polygon(c2p(0.1, 0), c2p(Vs, 0), c2p(Vs, ax_top := 50 * np.ceil(cs.max() / 50)), c2p(0.1, ax_top),
                         fill_color=BLUE, fill_opacity=0.06, stroke_width=0))
        self.add(Polygon(c2p(0.1, 0), c2p(0.65, 0), c2p(0.65, Cs), c2p(0.1, Cs), fill_color=PURPLE,
                         fill_opacity=0.06, stroke_width=0))
        self.add(VMobject().set_points_smoothly([c2p(v, c) for v, c in zip(vs, cs)]).set_stroke(ORANGE, 4))
        for v, c in zip(vs, cs):
            self.add(Dot(c2p(v, c), color=ORANGE, radius=0.06))
        self.add(dashed_segment(c2p, Vs, 0, Vs, Cs, BLUE), dashed_segment(c2p, 0.1, Cs, Vs, Cs, PURPLE))
        self.add(Dot(c2p(Vs, Cs), color=INK, radius=0.1))
        self.add(M(f"min C s.t. V ≤ {Vs:g}  →  C* = {Cs:.0f}", 16, BLUE, BOLD).move_to(c2p(0.42, 0.62 * ax_top),
                                                                                     aligned_edge=LEFT))
        self.add(M(f"min V s.t. C ≤ {Cs:.0f}  →  V = {Vs:g}", 16, PURPLE, BOLD).move_to(c2p(0.42, 0.5 * ax_top),
                                                                                       aligned_edge=LEFT))
        # thumbnails
        tw = 1.55
        for i in (0, 2, 5, 7, 9):
            r = runs[i]
            pos = c2p(r["v"], r["c"])
            cx = c2p(r["v"], 0)[0]
            self.add(_img(r["x"], tw, (cx, 1.45), scale=3))
            self.add(Rectangle(width=tw, height=tw / 3, color=AXIS, stroke_width=1).move_to([cx, 1.45, 0]))
            self.add(T(f"V = {r['v']:g}", 13, MUTED).move_to([cx, 2.0, 0]))
            self.add(DashedLine([cx, 1.45 - tw / 6, 0], pos + UP * 0.08, color=GRID, stroke_width=1.2,
                                dash_length=0.05))


# ---------------------------------------------------------------------------
# 4. Nested versus simultaneous formulations (animation)
# ---------------------------------------------------------------------------


class NestedVsSimultaneous(Scene):
    def construct(self):
        import problem_data as pd

        self.camera.background_color = BG
        mu = pd.MU
        nand = pd.nand_path()
        sand = pd.sand_path()
        self.add(header("Nested versus simultaneous: where the iterates live",
                        f"One spring, k(ρ) = ρ, unit load, volume price μ = {mu:g}: minimize u + μρ with equilibrium ρu = 1"))
        c2p, ax = make_plot_axes(origin=(-6.0, -3.1), width=7.0, height=5.4, xlim=(0, 1), ylim=(0, 7),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 2, 4, 6], x_label="design ρ",
                                 y_label="displacement u", tick_font=14, label_font=18, y_label_buff=0.55)
        self.add(ax)
        # objective level lines u + mu rho = const
        for cst in (2, 3, 4, 5, 6, 7, 8):
            pts = [(r, cst - mu * r) for r in np.linspace(0, 1, 50) if 0 <= cst - mu * r <= 7]
            if len(pts) > 1:
                self.add(Line(c2p(*pts[0]), c2p(*pts[-1]), color=GRID, stroke_width=1.3))
        self.add(plot_curve(c2p, lambda r: 1 / r, (1 / 7, 1), INK, stroke_width=4))
        self.add(on_bg(T("equilibrium ρu = 1 (feasible set)", 15, INK, BOLD).move_to(c2p(0.83, 2.0))))
        self.add(on_bg(T("gray lines: u + μρ = const", 13, MUTED).move_to(c2p(0.78, 6.6))))
        opt = Dot(c2p(0.5, 2.0), color=GREEN, radius=0.1)
        self.add(on_bg(T("optimum (0.5, 2)", 14, GREEN, BOLD).next_to(opt, UR, buff=0.08)), opt)
        # zoom: empty interior
        zc = c2p(0.25, 4.0)
        self.add(Circle(radius=0.38, color=MUTED, stroke_width=1.8).move_to(zc))
        self.add(on_bg(T("every disk around a feasible\npoint leaves the curve:\nno interior to stay inside", 12, MUTED)
                 .next_to(zc, RIGHT, buff=0.45).shift(UP * 0.35)))
        # text side
        side = VGroup(
            M("<b>NAND</b> (blue): u = u(ρ) is solved every step,", 16, BLUE),
            M("so every iterate is on the curve; only ρ is a variable.", 16, BLUE),
            M("<b>SAND</b> (orange): ρ and u are both variables;", 16, ORANGE),
            M("iterates cut through the plane and reach the", 16, ORANGE),
            M("curve only as the method converges.", 16, ORANGE),
            M("160×40 cantilever: NAND has 6 400 variables,", 16, INK),
            M("SAND 6 400 + 13 202 = 19 602.", 16, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.15, 0.1, 0])
        self.add(side)
        n_dot = Dot(c2p(*nand[0]), color=BLUE, radius=0.08)
        s_dot = Dot(c2p(*sand[0]), color=ORANGE, radius=0.08)
        n_tr = TracedPath(n_dot.get_center, stroke_color=BLUE, stroke_width=3)
        s_tr = TracedPath(s_dot.get_center, stroke_color=ORANGE, stroke_width=3)
        self.add(n_tr, s_tr, n_dot, s_dot)
        self.wait(3.0)  # the side panel has about 60 words
        steps = max(len(nand), len(sand) // 8)
        for i in range(1, steps):
            anims = []
            if i < len(nand):
                r0, r1 = nand[i - 1][0], nand[i][0]
                anims.append(UpdateFromAlphaFunc(
                    n_dot, lambda m, a, r0=r0, r1=r1: m.move_to(c2p(r0 + (r1 - r0) * a, 1 / (r0 + (r1 - r0) * a)))))
            j = min(len(sand) - 1, 8 * i)
            anims.append(s_dot.animate.move_to(c2p(*sand[j])))
            self.play(*anims, run_time=0.22, rate_func=linear)
        self.play(s_dot.animate.move_to(c2p(*sand[-1])), run_time=0.4)
        self.wait(6)


# ---------------------------------------------------------------------------
# 5. Fixed regions, excluded domains, and masks
# ---------------------------------------------------------------------------


class FixedRegionsMasks(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Fixed regions and masks play different roles")

        rows, cols = 6, 10
        cell_size = 0.50
        spacing = 0.56
        gcx, gcy = -2.75, -0.20
        kinds = np.array([["free"] * cols for _ in range(rows)], dtype=object)
        kinds[2:4, 0:2] = "solid"
        kinds[1:3, 4:6] = "void"
        kinds[0:2, 8:10] = "masked"

        grid = VGroup()
        for r in range(rows):
            for c in range(cols):
                x = gcx + (c - 4.5) * spacing
                y = gcy + (2.5 - r) * spacing
                kind = kinds[r, c]
                if kind == "free":
                    sq = Square(
                        side_length=cell_size,
                        fill_color="#EFF6FF",
                        fill_opacity=1,
                        stroke_color="#93C5FD",
                        stroke_width=1.3,
                    ).move_to([x, y, 0])
                    grid.add(sq)
                elif kind == "solid":
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color=INK,
                            fill_opacity=1,
                            stroke_color=INK,
                            stroke_width=1.3,
                        ).move_to([x, y, 0])
                    )
                    grid.add(T("1", 20, BG, BOLD).move_to([x, y, 0]))
                elif kind == "void":
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color="#FFFFFF",
                            fill_opacity=1,
                            stroke_color=INK,
                            stroke_width=1.8,
                        ).move_to([x, y, 0])
                    )
                    grid.add(T("0", 20, INK, BOLD).move_to([x, y, 0]))
                else:
                    grid.add(
                        Square(
                            side_length=cell_size,
                            fill_color="#E2E8F0",
                            fill_opacity=1,
                            stroke_color=MUTED,
                            stroke_width=1.5,
                        ).move_to([x, y, 0])
                    )
                    half = cell_size / 2 - 0.055
                    for p1, p2 in [
                        ([x - half, y - half, 0], [x + half, y + half, 0]),
                        ([x - half, y + half, 0], [x + half, y - half, 0]),
                    ]:
                        grid.add(Line(p1, p2, color=MUTED, stroke_width=1.3))

        panel = rounded_panel([3.95, -0.20, 0], 5.65, 4.65)
        legend = VGroup()

        def swatch(kind, x, y):
            if kind == "free":
                return Square(
                    side_length=0.42,
                    fill_color="#EFF6FF",
                    fill_opacity=1,
                    stroke_color="#93C5FD",
                    stroke_width=1.5,
                ).move_to([x, y, 0])
            if kind == "solid":
                return VGroup(
                    Square(side_length=0.42, fill_color=INK, fill_opacity=1, stroke_color=INK, stroke_width=1.2),
                    T("1", 17, BG, BOLD),
                ).arrange(ORIGIN).move_to([x, y, 0])
            if kind == "void":
                return VGroup(
                    Square(side_length=0.42, fill_color="#FFFFFF", fill_opacity=1, stroke_color=INK, stroke_width=1.6),
                    T("0", 17, INK, BOLD),
                ).arrange(ORIGIN).move_to([x, y, 0])
            sq = Square(
                side_length=0.42,
                fill_color="#E2E8F0",
                fill_opacity=1,
                stroke_color=MUTED,
                stroke_width=1.4,
            ).move_to([x, y, 0])
            half = 0.42 / 2 - 0.045
            return VGroup(
                sq,
                Line([x - half, y - half, 0], [x + half, y + half, 0], color=MUTED, stroke_width=1.2),
                Line([x - half, y + half, 0], [x + half, y - half, 0], color=MUTED, stroke_width=1.2),
            )

        rows_legend = [
            ("free", "Free design cell"),
            ("solid", "Fixed solid  (ρ = 1)"),
            ("void", "Fixed void  (ρ = 0)"),
            ("masked", "Masked out"),
        ]
        ys = [1.28, 0.38, -0.52, -1.42]
        for y, (kind, label) in zip(ys, rows_legend):
            legend.add(swatch(kind, 1.95, y))
            legend.add(M(label, 21, INK, BOLD).move_to([2.95, y, 0], aligned_edge=LEFT))

        self.add(head, panel, grid, legend)


# ---------------------------------------------------------------------------
# 6. Boundary conditions, loads, and benchmark problems
# ---------------------------------------------------------------------------


def _draw_hatches_x(edge_x, y0, y1, side=-1, n=5):
    g = VGroup(Line([edge_x, y0, 0], [edge_x, y1, 0], color=INK, stroke_width=5))
    for yy in np.linspace(y0 + 0.08, y1 - 0.08, n):
        g.add(Line([edge_x, yy, 0], [edge_x + side * 0.19, yy - 0.13, 0], color=INK, stroke_width=2.3))
    return g


def _draw_hatches_y(edge_y, x0, x1, n=5):
    g = VGroup(Line([x0, edge_y, 0], [x1, edge_y, 0], color=INK, stroke_width=5))
    for xx in np.linspace(x0 + 0.08, x1 - 0.08, n):
        g.add(Line([xx, edge_y, 0], [xx - 0.13, edge_y + 0.18, 0], color=INK, stroke_width=2.3))
    return g


def _mesh_rect(center, width, height, cols=8, rows=3):
    g = VGroup(
        Rectangle(
            width=width,
            height=height,
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.2,
        ).move_to([center[0], center[1], 0])
    )
    for i in range(1, cols):
        x = center[0] - width / 2 + i * width / cols
        g.add(Line([x, center[1] - height / 2, 0], [x, center[1] + height / 2, 0], color="#D5DCE6", stroke_width=1.0))
    for j in range(1, rows):
        y = center[1] - height / 2 + j * height / rows
        g.add(
            Line([center[0] - width / 2, y, 0], [center[0] + width / 2, y, 0], color="#D5DCE6", stroke_width=1.0)
        )
    return g


def _benchmark_panel(xc, title, content):
    yc = -0.35
    g = VGroup()
    g.add(rounded_panel([xc, yc, 0], 6.35, 4.55))
    g.add(T(title, 23, INK, BOLD).move_to([xc, 1.48, 0]))
    content.scale(1.4)
    content.shift([xc, yc + 0.05, 0])
    g.add(content)
    return g


def _cantilever_schematic():
    c = VGroup()
    dom_y = -0.08
    c.add(_mesh_rect([0, dom_y], 3.4, 1.15))
    c.add(_draw_hatches_x(-1.7, dom_y - 0.575, dom_y + 0.575, side=-1))
    c.add(arrow([1.7, 0.44, 0], [1.7, dom_y, 0], color=ORANGE, stroke_width=5, tip_length=0.16))
    c.add(Dot([1.7, dom_y, 0], radius=0.05, color=ORANGE))
    c.add(T("F", 20, ORANGE, BOLD).move_to([1.92, 0.24, 0]))
    return c


def _halfmbb_schematic():
    """Full MBB beam (top) with its symmetry line, and the modeled half (bottom)."""
    c = VGroup()
    # full beam
    fy, fh = 0.36, 0.45
    full = Rectangle(width=3.4, height=fh, fill_color="#EEF2F7", fill_opacity=1, stroke_color=MUTED,
                     stroke_width=2).move_to([0, fy, 0])
    c.add(full)
    c.add(DashedLine([0, fy - 0.4, 0], [0, fy + 0.4, 0], color=BLUE, stroke_width=2.5, dash_length=0.06))
    c.add(arrow([0, fy + 0.55, 0], [0, fy + fh / 2 + 0.01, 0], color=ORANGE, stroke_width=4, tip_length=0.12))
    c.add(T("2F", 14, ORANGE, BOLD).move_to([0.22, fy + 0.46, 0]))
    for xx in (-1.7, 1.7):
        c.add(Triangle(color=INK, stroke_width=2, fill_opacity=0).scale(0.09).move_to([xx, fy - fh / 2 - 0.07, 0]))
    c.add(T("symmetry line", 12, BLUE).move_to([0.68, fy - 0.36, 0]))
    # modeled half, well below the full beam so the supports and the load do not touch it
    dom_y, dh = -0.9, 0.7
    c.add(_mesh_rect([0, dom_y], 3.4, dh))
    c.add(Line([-1.7, dom_y - dh / 2, 0], [-1.7, dom_y + dh / 2, 0], color=BLUE, stroke_width=5))
    for yy in np.linspace(dom_y - 0.26, dom_y + 0.26, 4):
        c.add(Line([-1.7, yy, 0], [-1.92, yy, 0], color=BLUE, stroke_width=2.2))
        c.add(Circle(radius=0.06, color=BLUE, fill_opacity=0, stroke_width=1.9).move_to([-1.76, yy, 0]))
    c.add(Circle(radius=0.07, color=BLUE, fill_opacity=0, stroke_width=2.1).move_to([1.7, dom_y - dh / 2 - 0.07, 0]))
    c.add(Line([1.50, dom_y - dh / 2 - 0.15, 0], [1.90, dom_y - dh / 2 - 0.15, 0], color=BLUE, stroke_width=2.5))
    c.add(arrow([-1.7, dom_y + dh / 2 + 0.28, 0], [-1.7, dom_y + dh / 2 + 0.02, 0], color=ORANGE, stroke_width=4.5,
                tip_length=0.12))
    c.add(T("F", 15, ORANGE, BOLD).move_to([-1.52, dom_y + dh / 2 + 0.2, 0]))
    c.add(T("modeled half: rollers give uₓ = 0 on the symmetry line", 11, BLUE).move_to([-0.05, dom_y - 0.68, 0]))
    return c


class BenchmarksCantileverMBB(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Point-load cantilever and HalfMBB")
        p1 = _benchmark_panel(-3.48, "Point-load cantilever", _cantilever_schematic())
        p2 = _benchmark_panel(3.48, "HalfMBB: half of a symmetric beam", _halfmbb_schematic())
        self.add(head, p1, p2)


def _lbeam_schematic():
    c = VGroup()
    dom_y = -0.08
    x0, x1, xm = -1.7, 1.7, 0.0
    yb, ym, yt = dom_y - 0.575, dom_y, dom_y + 0.575
    c.add(
        Polygon(
            [x0, yb, 0],
            [x1, yb, 0],
            [x1, ym, 0],
            [xm, ym, 0],
            [xm, yt, 0],
            [x0, yt, 0],
            fill_color="#EEF2F7",
            fill_opacity=1,
            stroke_color=MUTED,
            stroke_width=2.4,
        )
    )
    c.add(Line([x0, yt, 0], [xm, yt, 0], color=INK, stroke_width=5))
    for xx in np.linspace(x0 + 0.1, xm - 0.1, 4):
        c.add(Line([xx, yt, 0], [xx - 0.13, yt + 0.18, 0], color=INK, stroke_width=2.3))
    load_y = (yb + ym) / 2
    c.add(arrow([x1, ym + 0.32, 0], [x1, load_y + 0.04, 0], color=ORANGE, stroke_width=5, tip_length=0.16))
    c.add(Dot([x1, load_y, 0], radius=0.05, color=ORANGE))
    c.add(T("F", 20, ORANGE, BOLD).move_to([x1 + 0.23, ym + 0.24, 0]))
    return c


def _tiebeam_schematic():
    c = VGroup()
    beam_w, beam_h = 3.4, 0.44
    beam_cy = -0.14
    c.add(Rectangle(width=beam_w, height=beam_h, fill_color="#EEF2F7", fill_opacity=1, stroke_color=MUTED,
                    stroke_width=2.2).move_to([0, beam_cy, 0]))
    block_x, block_w, block_h = 1.52, 0.20, 0.52
    block_bottom = beam_cy + beam_h / 2
    c.add(Rectangle(width=block_w, height=block_h, fill_color="#EEF2F7", fill_opacity=1, stroke_color=MUTED,
                    stroke_width=2.2).move_to([block_x, block_bottom + block_h / 2, 0]))
    c.add(_draw_hatches_x(-beam_w / 2, beam_cy - beam_h / 2, beam_cy + beam_h / 2, side=-1, n=4))
    for yy in np.linspace(beam_cy - 0.14, beam_cy + 0.14, 3):
        c.add(arrow([beam_w / 2 + 0.32, yy, 0], [beam_w / 2 + 0.02, yy, 0], color=ORANGE, stroke_width=3.0, tip_length=0.10))
    for xx in [block_x - 0.05, block_x + 0.05]:
        c.add(arrow([xx, beam_cy - beam_h / 2, 0], [xx, beam_cy - beam_h / 2 - 0.27, 0], color=ORANGE,
                    stroke_width=3.2, tip_length=0.09))
    c.add(VGroup(*[T(t, 10, ORANGE, BOLD) for t in ("pressure", "2F", "(pushes in)")])
          .arrange(DOWN, buff=0.03).move_to([beam_w / 2 + 0.27, beam_cy + 0.55, 0]))
    c.add(T("pressure −F (pulls out)", 10, ORANGE, BOLD).move_to([block_x - 0.27, beam_cy - beam_h / 2 - 0.47, 0]))
    c.add(T("fixed", 11, INK).move_to([-beam_w / 2 + 0.1, beam_cy + 0.34, 0]))
    top = block_bottom + block_h
    for xx in (block_x - 0.07, block_x + 0.07):
        c.add(Circle(radius=0.035, color=INK, stroke_width=1.6).move_to([xx, top + 0.035, 0]))
    c.add(Line([block_x - 0.16, top + 0.075, 0], [block_x + 0.16, top + 0.075, 0], color=INK, stroke_width=2))
    c.add(M("roller: u<sub>y</sub> = 0", 10, INK).move_to([block_x - 0.75, top + 0.06, 0]))
    c.add(T("32 × 3 beam + 1 × 4 column", 11, MUTED).move_to([-0.75, beam_cy - 0.5, 0]))
    return c


class BenchmarksLBeamTieBeam(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("L-beam and tie-beam")
        p3 = _benchmark_panel(-3.48, "L-beam", _lbeam_schematic())
        p4 = _benchmark_panel(3.48, "Tie-beam", _tiebeam_schematic())
        self.add(head, p3, p4)


# ---------------------------------------------------------------------------
# Computed SIMP run: a cantilever evolving from uniform gray to a truss
# ---------------------------------------------------------------------------


def density_image(x, scale=8):
    """RGB image of a density array (row 0 = top), light = void, dark = solid."""
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


class CantileverEvolution(Scene):
    def construct(self):
        import simp88
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        snaps, comps = topopt_simp.simp(90, 30, volfrac=0.5, penal=3.0, rmin=1.5,
                                   maxit=120, record_every=1)
        n_it = len(comps)
        self.add(header("A computed SIMP run",
                        "TopOpt.jl: cantilever, 90×30 elements, 50% material, p = 3, density filter, OC update"))
        width = 8.4
        img_center = np.array([0, 0.95, 0])

        def img_for(k):
            im = density_image(snaps[k][1])
            im.set_width(width).move_to(img_center)
            return im

        im = img_for(0)
        frame = Rectangle(width=width, height=width / 3, color=AXIS, stroke_width=2).move_to(img_center)
        # clamp hatches and load arrow
        left = img_center[0] - width / 2
        hatch = VGroup(*[Line([left, img_center[1] - width / 6 + i * width / 3 / 6, 0],
                              [left - 0.22, img_center[1] - width / 6 + i * width / 3 / 6 - 0.18, 0],
                              color=INK, stroke_width=2) for i in range(1, 7)])
        right = img_center[0] + width / 2
        arrow = Arrow([right + 0.35, img_center[1] + 0.9, 0], [right + 0.35, img_center[1] + 0.02, 0],
                      color=ROSE, buff=0, stroke_width=5, max_tip_length_to_length_ratio=0.25)
        fl = M("F", 22, ROSE).next_to(arrow, RIGHT, buff=0.1)

        c0 = comps[0]
        ymax = float(np.ceil(c0 / 100.0) * 100)
        c2p, axes = make_plot_axes(origin=(-4.2, -3.25), width=8.4, height=1.55,
                                   xlim=(0, n_it), ylim=(0, ymax),
                                   xticks=[0, n_it // 2, n_it], yticks=[0, ymax],
                                   x_label="iteration", y_label="c",
                                   x_label_buff=0.42, y_label_buff=0.55)
        it_label = T(f"iteration 1   compliance {comps[0]:.0f}", 20, MUTED).move_to([0, -1.2, 0])
        self.add(im, frame, hatch, arrow, fl, axes, it_label)
        self.wait(1.0)

        curve = VMobject(color=BLUE, stroke_width=4)
        pts = [c2p(1, comps[0])]
        curve.set_points_as_corners([pts[0], pts[0]])
        self.add(curve)
        for k in range(1, len(snaps)):
            it = snaps[k][0]
            new = img_for(k)
            self.remove(im)
            im = new
            self.add(im)
            self.bring_to_front(frame)
            pts = [c2p(i + 1, comps[i]) for i in range(it)]
            curve.set_points_as_corners(pts if len(pts) > 1 else pts * 2)
            new_label = T(f"iteration {it}   compliance {comps[it - 1]:.0f}", 20, MUTED).move_to(it_label)
            self.remove(it_label)
            it_label = new_label
            self.add(it_label)
            self.wait(1 / 15 if it < 40 else 1 / 30)
        self.wait(4.0)


class TwoSpringNonconvexity(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalization makes the even split the worst design",
                        "Two parallel springs k<sub>i</sub> = ρ<sub>i</sub><sup>p</sup>, unit force, ρ<sub>1</sub> + ρ<sub>2</sub> = 1"))
        c2p, axes = make_plot_axes(origin=(-4.6, -2.9), width=7.6, height=4.6,
                                   xlim=(0, 1), ylim=(0, 4.5),
                                   xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 1, 2, 3, 4],
                                   x_label="ρ<sub>1</sub>  (ρ<sub>2</sub> = 1 − ρ<sub>1</sub>)",
                                   y_label="compliance c")
        self.add(axes)
        rows = []
        for p, col in [(1, TEAL), (2, BLUE), (3, ROSE)]:
            f = lambda r, p=p: 1.0 / (r ** p + (1 - r) ** p)
            self.add(plot_curve(c2p, f, (0.0, 1.0), col))
            rows.append((f"p = {p}", col))
        self.add(legend_block([legend_row(lab, col) for lab, col in rows], center=[4.0, 1.4, 0]))
        notes = VGroup(
            M("p = 1: every split is equally good", 19, TEAL),
            M("p = 3: the binary designs win;", 19, ROSE),
            M("two competing local minima", 19, ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.4, -0.6, 0])
        self.add(notes)
        for r in (0.0, 1.0):
            self.add(Dot(c2p(r, 1.0), color=ROSE, radius=0.08))


def _img(x, width, center, scale=6):
    x = np.asarray(x, float)
    lo, hi = np.array([0xF8, 0xFA, 0xFC], float), np.array([0x1E, 0x29, 0x3B], float)
    rgb = lo + np.clip(np.nan_to_num(x, nan=0.0), 0, 1)[:, :, None] * (hi - lo)
    if np.isnan(x).any():
        rgb[np.isnan(x)] = [255, 255, 255]
    im = ImageMobject(np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return im.set_width(width).move_to([center[0], center[1], 0])


class BenchmarkGallery(Scene):
    def construct(self):
        import json

        self.camera.background_color = BG
        data = json.load(open(Path(__file__).resolve().parent / "data" / "benchmark_gallery.json"))
        self.add(header("Reference results computed with TopOpt.jl",
                        "MMA87, p = 1 → 2 → 3, x<sub>min</sub> = 10<sup>−3</sup>, volume fraction 0.5, plane strain, E = 1, ν = 0.3, unit load"))
        spots = {"cantilever": (-3.55, 1.25, 6.0), "halfmbb": (3.55, 1.25, 4.6), "lbeam": (-3.55, -1.95, 2.55),
                 "tiebeam": (3.55, -1.75, 6.0)}
        titles = {"cantilever": "PointLoadCantilever 160×40", "halfmbb": "HalfMBB 120×40",
                  "lbeam": "LBeam (default 100×100 L)", "tiebeam": "TieBeam (no filter)"}
        for r in data:
            x = np.array(r["x"])
            y = np.array(r["y"])
            rho = np.array(r["rho"])
            ix = np.floor(x).astype(int)
            iy = np.floor(y).astype(int)
            nx, ny = ix.max() + 1, iy.max() + 1
            im = np.full((ny, nx), np.nan)
            im[ny - 1 - iy, ix] = rho
            cx, cy, w = spots[r["name"]]
            h = w * ny / nx
            self.add(_img(im, w, (cx, cy), scale=max(1, 600 // nx)))
            filt = f"filter r<sub>min</sub> = {r['rmin']:g}" if r["rmin"] > 0 else "no filter"
            self.add(M(f"<b>{titles[r['name']]}</b>", 17, INK).move_to([cx, cy + h / 2 + 0.25, 0]))
            self.add(M(f"c = {r['compliance']:.4g},  {filt},  grayness {100 * r['grayness']:.0f}%", 14, MUTED)
                     .move_to([cx, cy - h / 2 - 0.22, 0]))


class ForwardBackwardLoop(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("One iteration: a forward pass and a backward pass",
                        "Top: compute the objective. Bottom: carry its gradient back to the design. Grey tags name the chapter."))
        fw = [("x", "design", "Problem"), ("ρ̃ = Px", "filter", "Filters"), ("ρ̂ = Π(ρ̃)", "projection", "Filters"),
              ("K = Σ g(ρ̂ₑ)Kₑ", "interpolation", "Material"), ("Ku = f", "FE solve", "FEA"),
              ("c = fᵀu", "objective", "Problem")]
        bw = [("x̄ = Pᵀ ρ̃̄", "", "Filters"), ("ρ̃̄ = Π′ ⊙ ρ̂̄", "", "Filters"),
              ("ρ̂̄ₑ = −g′ uₑᵀKₑuₑ", "", "Sensitivities"), ("λ = u", "adjoint solve", "Sensitivities"),
              ("c̄ = 1", "seed", "Sensitivities")]
        xs = np.linspace(-5.75, 5.75, 6)
        bx = 1.85
        yf, yb = 1.2, -1.35
        boxes_f = []
        for x, (main, sub, ch) in zip(xs, fw):
            r = RoundedRectangle(width=bx, height=1.05, corner_radius=0.12, fill_color="#EFF6FF", fill_opacity=1,
                                 stroke_color=BLUE, stroke_width=2).move_to([x, yf, 0])
            self.add(r, T(main, 19, INK, BOLD).move_to([x, yf + 0.16, 0]), T(sub, 14, MUTED).move_to([x, yf - 0.24, 0]))
            self.add(T(ch, 13, AXIS).move_to([x, yf + 0.72, 0]))
            boxes_f.append(r)
        for a, b in zip(boxes_f[:-1], boxes_f[1:]):
            self.add(arrow(a.get_right(), b.get_left(), color=BLUE, stroke_width=3.5, tip_length=0.12))
        bxs = xs[[0, 1, 2, 3, 5]]
        bxs[3] = (xs[3] + xs[4]) / 2 + 0.5
        boxes_b = []
        for x, (main, sub, ch) in zip(bxs, bw):
            r = RoundedRectangle(width=bx + 0.25, height=1.05, corner_radius=0.12, fill_color=AMBER_BG,
                                 fill_opacity=1, stroke_color=ORANGE, stroke_width=2).move_to([x, yb, 0])
            self.add(r, T(main, 17, INK, BOLD).move_to([x, yb + (0.16 if sub else 0), 0]))
            if sub:
                self.add(T(sub, 14, MUTED).move_to([x, yb - 0.24, 0]))
            self.add(T(ch, 13, AXIS).move_to([x, yb - 0.72, 0]))
            boxes_b.append(r)
        for a, b in zip(boxes_b[::-1][:-1], boxes_b[::-1][1:]):
            self.add(arrow(a.get_left(), b.get_right(), color=ORANGE, stroke_width=3.5, tip_length=0.12))
        self.add(arrow(boxes_f[-1].get_bottom(), boxes_b[-1].get_top(), color=MUTED, stroke_width=3, tip_length=0.12))
        # optimizer closes the loop
        p0 = boxes_b[0].get_bottom() + DOWN * 0.45
        self.add(Line(boxes_b[0].get_left(), boxes_b[0].get_left() + LEFT * 0.25, color=PURPLE, stroke_width=3))
        start = boxes_b[0].get_left() + LEFT * 0.25
        self.add(Line(start, [start[0], yf, 0], color=PURPLE, stroke_width=3))
        self.add(arrow([start[0], yf, 0], boxes_f[0].get_left(), color=PURPLE, stroke_width=3, tip_length=0.12))
        self.add(T("optimizer update (Optimizers)", 15, PURPLE, BOLD).rotate(PI / 2).move_to([start[0] - 0.22, 0, 0]))
        self.add(T("forward pass", 17, BLUE, BOLD).move_to([0, 2.25, 0]))
        self.add(T("backward pass (reverse-mode AD / adjoint)", 17, ORANGE, BOLD).move_to([-1.0, -2.55, 0]))
        self.add(M("a bar marks a cotangent: ρ̂̄ = ∂c/∂ρ̂.  For compliance the adjoint vector equals u, so no extra solve is needed.",
                   15, MUTED).move_to([0, -3.35, 0]))


class TwoSpringSweep(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalization makes the even split the worst design",
                        "Two parallel springs k<sub>i</sub> = ρ<sub>i</sub><sup>p</sup> share a unit force: c = 1/(ρ<sub>1</sub><sup>p</sup> + ρ<sub>2</sub><sup>p</sup>)"))
        tr = ValueTracker(1.0)
        # left: c along the volume line rho1 + rho2 = 1
        c2p, ax = make_plot_axes(origin=(-6.2, -2.5), width=5.4, height=4.3, xlim=(0, 1), ylim=(0, 4.2),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 1, 2, 3, 4],
                                 x_label="ρ<sub>1</sub>   (ρ<sub>2</sub> = 1 − ρ<sub>1</sub>)", y_label="compliance c",
                                 tick_font=14, label_font=18, y_label_buff=0.6)
        self.add(ax, T("along the volume line", 19, INK, BOLD).move_to([-3.5, 2.2, 0]))
        cfun = lambda r, p: 1 / (r ** p + (1 - r) ** p)
        self.add(always_redraw(lambda: plot_curve(c2p, lambda r: cfun(r, tr.get_value()), (0, 1), ROSE)))
        self.add(always_redraw(lambda: VGroup(Dot(c2p(0, 1), color=INK, radius=0.08), Dot(c2p(1, 1), color=INK, radius=0.08),
                                              Dot(c2p(0.5, cfun(0.5, tr.get_value())), color=ROSE, radius=0.08))))
        # right: map over (rho1, rho2)
        n = 90
        g = (np.arange(n) + 0.5) / n
        R1, R2 = np.meshgrid(g, g[::-1])
        w = 4.3
        ctr = np.array([3.4, -0.4, 0])

        def heat():
            p = tr.get_value()
            c = np.log10(1 / (R1 ** p + R2 ** p))
            t = np.clip((c - (-0.4)) / (2.5 + 0.4), 0, 1)
            lo, hi = np.array([0xEF, 0xF6, 0xFF], float), np.array([0x1E, 0x29, 0x3B], float)
            rgb = lo + t[:, :, None] * (hi - lo)
            im = ImageMobject(np.kron(rgb, np.ones((4, 4, 1))).astype(np.uint8)).set_width(w).move_to(ctr)
            return im

        self.add(always_redraw(heat))
        x0, y0 = ctr[0] - w / 2, ctr[1] - w / 2
        self.add(Rectangle(width=w, height=w, color=AXIS, stroke_width=1.5).move_to(ctr))
        self.add(Line([x0, y0 + w, 0], [x0 + w, y0, 0], color=ORANGE, stroke_width=4))
        self.add(T("ρ₁ + ρ₂ = 1", 16, ORANGE, BOLD).move_to([x0 + 0.72 * w, y0 + 0.42 * w, 0]).rotate(-PI / 4))
        self.add(T("ρ₁", 16, INK).move_to([ctr[0], y0 - 0.28, 0]), T("ρ₂", 16, INK).move_to([x0 - 0.28, ctr[1], 0]))
        self.add(T("0", 13, MUTED).move_to([x0, y0 - 0.2, 0]), T("1", 13, MUTED).move_to([x0 + w, y0 - 0.2, 0]),
                 T("1", 13, MUTED).move_to([x0 - 0.15, y0 + w, 0]))
        self.add(T("log compliance over (ρ₁, ρ₂): dark = flexible", 17, INK, BOLD).move_to([ctr[0], 2.2, 0]))
        self.add(always_redraw(lambda: M(f"p = {tr.get_value():.2f}", 26, ROSE, BOLD).move_to([-1.75, 1.45, 0])))
        self.wait(2)
        self.play(tr.animate.set_value(3.0), run_time=7, rate_func=linear)
        self.add(M("p = 1: every split is equally good.     p = 3: the two binary designs win; they are two competing local minima.",
                   15, INK).move_to([0, -3.72, 0]))
        self.wait(7.5)  # about 22 words of conclusion


class Microstructures(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("What a gray density stands for (schematic)",
                        "Homogenization designs a microstructure at each point; SIMP replaces it by a formula"))
        xs = [-4.6, 0.0, 4.6]
        titles = ["cell with a rectangular hole", "rank-2 laminate", "SIMP: a uniform gray"]
        subs = ["hole size a × b and angle θ\nare the design variables",
                "layers of layers; optimal for\ncompliance in the homogenization theory",
                "one number ρ; stiffness ρᵖE₀\nis a fitted law, no geometry"]
        for x, t, s in zip(xs, titles, subs):
            self.add(rounded_panel([x, -0.15, 0], 4.2, 4.6), T(t, 19, INK, BOLD).move_to([x, 1.75, 0]),
                     T(s, 14, MUTED).move_to([x, -1.85, 0]))
        sq = 2.2
        # cell with hole: 3x3 periodic tiling, highlight one cell
        for i in range(3):
            for j in range(3):
                cx = xs[0] + (i - 1) * sq / 3
                cy = 0.2 + (j - 1) * sq / 3
                self.add(Square(side_length=sq / 3, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to([cx, cy, 0]))
                self.add(Rectangle(width=sq / 3 * 0.62, height=sq / 3 * 0.4, fill_color=PANEL, fill_opacity=1,
                                   stroke_width=0).move_to([cx, cy, 0]))
        self.add(Square(side_length=sq / 3, color=ORANGE, stroke_width=3).move_to([xs[0], 0.2, 0]))
        # rank-2 laminate: coarse horizontal layers, the solid layers made of fine vertical layers
        x0 = xs[1]
        nl = 4
        for k in range(nl):
            y = 0.2 - sq / 2 + (k + 0.5) * sq / nl
            if k % 2 == 0:
                for m in range(10):
                    xx = x0 - sq / 2 + (m + 0.5) * sq / 10
                    self.add(Rectangle(width=sq / 10 * (0.7 if m % 2 == 0 else 0.3), height=sq / nl,
                                       fill_color="#1E293B" if m % 2 == 0 else PANEL, fill_opacity=1,
                                       stroke_width=0).move_to([xx, y, 0]))
            else:
                self.add(Rectangle(width=sq, height=sq / nl * 0.85, fill_color="#334155", fill_opacity=1,
                                   stroke_width=0).move_to([x0, y, 0]))
        self.add(Square(side_length=sq, color=AXIS, stroke_width=1.5).move_to([x0, 0.2, 0]))
        # SIMP gray
        self.add(Square(side_length=sq, fill_color=density_color(0.5), fill_opacity=1, stroke_color=AXIS,
                        stroke_width=1.5).move_to([xs[2], 0.2, 0]))
        self.add(T("ρ = 0.5", 22, BG, BOLD).move_to([xs[2], 0.2, 0]))
        self.add(M("SIMP with p ≥ 3 stays below what such composites can achieve (see the Hashin–Shtrikman test in "
                   "From Density to Stiffness)", 15, INK).move_to([0, -3.2, 0]))


class WellPosedness(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Five ways a model can be ill-posed (schematic)",
                        "Check these before optimizing; the optimizer will exploit every one of them"))
        pos = [(-4.6, 1.0), (0.0, 1.0), (4.6, 1.0), (-2.3, -2.0), (2.3, -2.0)]
        titles = ["one-node hinge", "disconnected island", "load on removable material",
                  "point load: stress singularity", "budget below the fixed solid"]
        notes = ["the FE model passes force through\none shared node; a real part has\na connection of zero width",
                 "a solid piece held only by void\nstiffness: compliance grows like 1/x_min",
                 "if the cells under the load may\nbecome void, the load has no path",
                 "stress near a point load grows\nwith mesh refinement",
                 "fixed solid cells already use more\nvolume than V* allows"]
        cs = 0.42
        for (x, y), t, nt in zip(pos, titles, notes):
            self.add(rounded_panel([x, y - 0.1, 0], 4.25, 2.8), T(t, 17, INK, BOLD).move_to([x, y + 1.0, 0]),
                     T(nt, 13, MUTED).move_to([x, y - 1.0, 0]))
        # hinge
        x, y = pos[0]
        self.add(Square(side_length=cs * 1.6, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to([x - 0.4, y + 0.3, 0]))
        self.add(Square(side_length=cs * 1.6, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to(
            [x - 0.4 + cs * 1.6, y + 0.3 - cs * 1.6, 0]))
        self.add(Dot([x - 0.4 + cs * 0.8, y + 0.3 - cs * 0.8, 0], color=ROSE, radius=0.08))
        self.add(Circle(radius=0.22, color=ROSE, stroke_width=2).move_to([x - 0.4 + cs * 0.8, y + 0.3 - cs * 0.8, 0]))
        self.add(T("shared node", 12, ROSE).move_to([x + 1.05, y + 0.25, 0]))
        # island
        x, y = pos[1]
        self.add(Rectangle(width=2.6, height=1.0, fill_color="#E2E8F0", fill_opacity=1, stroke_width=0).move_to([x, y, 0]))
        self.add(Square(side_length=0.5, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to([x + 0.4, y, 0]))
        self.add(Rectangle(width=0.5, height=1.0, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to([x - 1.05, y, 0]))
        self.add(arrow([x + 0.4, y + 0.55, 0], [x + 0.4, y + 0.18, 0], color=ORANGE, stroke_width=4, tip_length=0.1))
        # load on removable
        x, y = pos[2]
        self.add(Rectangle(width=2.6, height=1.0, fill_color=PANEL, fill_opacity=1, stroke_color=GRID).move_to([x, y, 0]))
        for k in range(5):
            self.add(Square(side_length=0.2, fill_color="#94A3B8", fill_opacity=1, stroke_width=0).move_to(
                [x + 1.2, y + 0.4 - 0.2 * k, 0]))
        self.add(arrow([x + 1.2, y + 0.75, 0], [x + 1.2, y + 0.52, 0], color=ORANGE, stroke_width=4, tip_length=0.1))
        self.add(T("free cells", 12, MUTED).move_to([x + 0.45, y + 0.25, 0]))
        # point load singularity: contour rings
        x, y = pos[3]
        self.add(Rectangle(width=2.6, height=1.0, fill_color="#E2E8F0", fill_opacity=1, stroke_width=0).move_to([x, y, 0]))
        for k, r in enumerate([0.12, 0.25, 0.4]):
            self.add(Arc(radius=r, start_angle=PI, angle=PI, color=[ROSE, ORANGE, AMBER][k], stroke_width=3)
                     .move_to([x, y + 0.5 - r / 2, 0]))
        self.add(arrow([x, y + 0.85, 0], [x, y + 0.52, 0], color=ORANGE, stroke_width=4, tip_length=0.1))
        # budget
        x, y = pos[4]
        self.add(Rectangle(width=2.6, height=1.0, fill_color=PANEL, fill_opacity=1, stroke_color=GRID).move_to([x, y, 0]))
        self.add(Rectangle(width=1.6, height=1.0, fill_color="#1E293B", fill_opacity=1, stroke_width=0).move_to([x - 0.5, y, 0]))
        self.add(T("fixed solid 62%", 13, BG, BOLD).move_to([x - 0.5, y, 0]))
        self.add(T("V* = 50%", 14, ROSE, BOLD).move_to([x + 0.85, y, 0]))


class Enumeration(Scene):
    def construct(self):
        import problem_data as pd

        self.camera.background_color = BG
        e = pd.enumerate_designs()
        cs, vols = e["cs"], e["vols"]
        self.add(header("All 4096 solid–void designs of a 4×3 cantilever",
                        "Computed; void cells keep x<sub>min</sub> = 10<sup>−3</sup>, so a design that drops the load costs a huge compliance"))
        lc = np.log10(cs)
        c2p, ax = make_plot_axes(origin=(-5.8, -3.0), width=7.4, height=5.2, xlim=(-0.5, 12.5), ylim=(0, 6.5),
                                 xticks=list(range(0, 13, 2)), yticks=[0, 1, 2, 3, 4, 5, 6],
                                 ytick_labels=["1", "10", "10²", "10³", "10⁴", "10⁵", "10⁶"],
                                 x_label="number of solid elements (volume)", y_label="compliance",
                                 tick_font=14, label_font=18, y_label_buff=0.7)
        self.add(ax)
        rng = np.random.default_rng(1)
        dots = VGroup()
        for v, l in zip(vols, lc):
            dots.add(Dot(c2p(v + rng.uniform(-0.28, 0.28), min(l, 6.45)), radius=0.022, color=AXIS, fill_opacity=0.45))
        self.add(dots)
        best = [(k, np.log10(e["best"][k][0])) for k in range(13)]
        self.add(VMobject().set_points_as_corners([c2p(k, min(l, 6.45)) for k, l in best]).set_stroke(ORANGE, 3.5))
        for k, l in best:
            self.add(Dot(c2p(k, min(l, 6.45)), color=ORANGE, radius=0.06))
        rel = e["relaxed"]
        for k, d in rel.items():
            self.add(Dot(c2p(k, np.log10(d[3.0]["c"])), color=BLUE, radius=0.07))
            self.add(Square(side_length=0.14, color=PURPLE, stroke_width=2.5).move_to(c2p(k, np.log10(d[1.0]["c"]))))
        self.add(legend_block([legend_row("best binary design per volume (Pareto front)", ORANGE, font_size=15),
                               legend_row("relaxed SIMP p = 3 (blue dots)", BLUE, font_size=15),
                               legend_row("relaxed p = 1 (purple squares): a lower bound", PURPLE, font_size=15)],
                              center=[3.9, 2.0, 0], buff=0.1))
        # table for k = 6
        k = 6
        d = rel[k]
        tbl = VGroup(
            T(f"half the material (6 of 12 solid):", 16, INK, BOLD),
            T(f"best of the {int((vols == k).sum())} binary designs: c = {e['best'][k][0]:.2f}", 15, ORANGE),
            T(f"relaxed p = 1 (convex): c = {d[1.0]['c']:.2f}", 15, PURPLE),
            T(f"relaxed p = 3: c = {d[3.0]['c']:.2f}", 15, BLUE),
            T(f"p = 3 rounded to 6 solid cells: c = {d[3.0]['rounded']:.1f}", 15, BLUE),
            T(f"(with 8 solid cells, rounding finds the optimum {rel[8][3.0]['rounded']:.2f})", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([4.0, -0.4, 0])
        self.add(tbl)
        # thumbnails: best binary and p=3 relaxed for k = 6
        def thumb(xflat, cx, cy, label):
            im = np.asarray(xflat).reshape(pd.ENX, pd.ENY).T
            self.add(_img(im, 1.2, (cx, cy), scale=20),
                     Rectangle(width=1.2, height=0.9, color=AXIS, stroke_width=1).move_to([cx, cy, 0]),
                     T(label, 13, MUTED).move_to([cx, cy - 0.65, 0]))
        thumb(e["best"][k][1], 2.6, -2.55, "best binary")
        thumb(d[3.0]["x"], 4.2, -2.55, "relaxed p = 3")
        thumb(d[1.0]["x"], 5.8, -2.55, "relaxed p = 1")


class NestedVsSimultaneousStatic(Scene):
    """Both iterate paths of NestedVsSimultaneous drawn in full, as one diagram."""

    def construct(self):
        import problem_data as pd

        self.camera.background_color = BG
        mu = pd.MU
        nand = pd.nand_path()
        sand = pd.sand_path()
        self.add(header("Nested versus simultaneous: where the iterates live",
                        f"One spring, k(ρ) = ρ, unit load, volume price μ = {mu:g}: minimize u + μρ with equilibrium ρu = 1"))
        c2p, ax = make_plot_axes(origin=(-6.4, -3.2), width=6.3, height=5.5, xlim=(0, 1), ylim=(0, 7),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 2, 4, 6], x_label="design ρ",
                                 y_label="displacement u", tick_font=18, label_font=20, y_label_buff=0.6)
        self.add(ax)
        for cst in (2, 3, 4, 5, 6, 7, 8):
            pts = [(r, cst - mu * r) for r in np.linspace(0, 1, 50) if 0 <= cst - mu * r <= 7]
            if len(pts) > 1:
                self.add(Line(c2p(*pts[0]), c2p(*pts[-1]), color=GRID, stroke_width=1.3))
        self.add(plot_curve(c2p, lambda r: 1 / r, (1 / 7, 1), INK, stroke_width=4))
        # NAND: every iterate on the curve
        r_a, r_b = nand[0][0], nand[-1][0]
        self.add(plot_curve(c2p, lambda r: 1 / r, (min(r_a, r_b), max(r_a, r_b)), BLUE, stroke_width=6))
        self.add(*[Dot(c2p(r, 1 / r), color=BLUE, radius=0.07) for r, _ in nand])
        # SAND: the iterates cut through the plane
        self.add(VMobject(stroke_color=ORANGE, stroke_width=3.5).set_points_as_corners([c2p(*q) for q in sand]))
        self.add(*[Dot(c2p(*q), color=ORANGE, radius=0.05) for q in sand[::8]], Dot(c2p(*sand[0]), color=ORANGE, radius=0.08))
        self.add(on_bg(T("start", 18, MUTED).next_to(c2p(*sand[0]), DOWN, buff=0.12)),
                 on_bg(T("start", 18, MUTED).next_to(c2p(*nand[0]), RIGHT, buff=0.15)))
        self.add(on_bg(T("equilibrium ρu = 1", 19, INK, BOLD).move_to(c2p(0.82, 2.05))))
        self.add(on_bg(T("gray lines: u + μρ = const", 17, MUTED).move_to(c2p(0.74, 6.6))))
        opt = Dot(c2p(0.5, 2.0), color=GREEN, radius=0.1)
        self.add(on_bg(T("optimum (0.5, 2)", 19, GREEN, BOLD).next_to(opt, UR, buff=0.1).shift(UP * 0.15)), opt)
        zc = c2p(0.25, 4.0)
        self.add(Circle(radius=0.36, color=MUTED, stroke_width=1.8).move_to(zc))
        self.add(on_bg(T("every disk around a\nfeasible point leaves\nthe curve: no interior", 17, MUTED)
                 .next_to(zc, RIGHT, buff=0.35).shift(UP * 0.45)))
        side = VGroup(
            M("<b>NAND</b> (blue): u = u(ρ) is solved", 19, BLUE),
            M("every step, so every iterate is on", 19, BLUE),
            M("the curve; only ρ is a variable.", 19, BLUE),
            M("<b>SAND</b> (orange): ρ and u are both", 19, ORANGE),
            M("variables; iterates cut through the", 19, ORANGE),
            M("plane and reach the curve only as", 19, ORANGE),
            M("the method converges.", 19, ORANGE),
            M("160×40 cantilever: NAND has 6 400", 19, INK),
            M("variables, SAND 6 400 + 13 202 = 19 602.", 19, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        side.move_to([3.85, -0.2, 0])
        self.add(side)
