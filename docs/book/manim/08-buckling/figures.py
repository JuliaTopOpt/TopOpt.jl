"""Static Manim figures for Chapter 11, "Buckling Constraints"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Stability as a margin on K + c K_sigma
# ---------------------------------------------------------------------------


class StabilityMargin(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Stability margin at a design load factor",
            "the smallest eigenvalue of S(c) = K + c K<sub>σ</sub> must stay nonnegative",
        )

        panel = rounded_panel([0, -0.35, 0], 11.6, 4.55)
        c2p, axes = make_plot_axes(
            origin=(-4.65, -1.95),
            width=9.30,
            height=2.90,
            xlim=(0, 6),
            ylim=(-1.5, 3.0),
            xticks=[0, 1, 2, 3, 4, 5, 6],
            yticks=[-1, 0, 1, 2, 3],
            x_label="load factor  c",
            y_label="eigenvalue of S(c)",
            tick_font=15,
            label_font=18,
            x_label_buff=0.44,
            y_label_buff=0.75,
        )

        unstable = Rectangle(
            width=c2p(6, 0)[0] - c2p(0, 0)[0],
            height=c2p(0, 0)[1] - c2p(0, -1.5)[1],
            fill_color=ROSE,
            fill_opacity=0.08,
            stroke_width=0,
        ).move_to([(c2p(0, 0)[0] + c2p(6, 0)[0]) / 2, (c2p(0, 0)[1] + c2p(0, -1.5)[1]) / 2, 0])
        zero_line = Line(c2p(0, 0), c2p(6, 0), color=INK, stroke_width=2.2)

        lam = lambda c: 1.75 - 0.50 * c
        curve = plot_curve(c2p, lam, (0, 6), BLUE, stroke_width=4.2)
        curve_lab = M("λ<sub>min</sub>(c)", 17, BLUE, BOLD).move_to(c2p(0.58, 2.10))

        # Design load c = 1 and required margin c = 5.
        m1 = dashed_segment(c2p, 1, -1.5, 1, 2.05, color=BLUE)
        d1 = Dot(c2p(1, lam(1)), color=BLUE, radius=0.075)
        t1 = M("design load c = 1", 17, BLUE, BOLD).move_to(c2p(1.56, 2.35))

        m5 = dashed_segment(c2p, 5, -1.5, 5, 2.05, color=PURPLE)
        d5 = Dot(c2p(5, lam(5)), color=PURPLE, radius=0.075)
        t5 = M("required margin c = 5", 17, PURPLE, BOLD).move_to(c2p(4.28, 2.35))

        c_cr = 3.5
        dcr = Dot(c2p(c_cr, 0), color=ORANGE, radius=0.085)
        tcr = M("λ<sub>cr</sub>", 18, ORANGE, BOLD).move_to(c2p(c_cr, 0.42))

        stable_lab = T("stable", 17, GREEN, BOLD).move_to(c2p(2.35, 1.35))
        unstable_lab = T("unstable", 17, ROSE, BOLD).move_to(c2p(1.80, -1.15))

        self.add(
            head,
            panel,
            axes,
            unstable,
            zero_line,
            curve,
            curve_lab,
            m1,
            d1,
            t1,
            m5,
            d5,
            t5,
            dcr,
            tcr,
            stable_lab,
            unstable_lab,
        )


# ---------------------------------------------------------------------------
# 2. Geometric stiffness of a bar
# ---------------------------------------------------------------------------


class GeometricStiffness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Compression softens a bar; tension stiffens it",
            "elastic stiffness acts along the bar; geometric stiffness is transverse and proportional to N",
        )

        panels = VGroup(
            rounded_panel([-3.15, -0.10, 0], 5.90, 3.90),
            rounded_panel([3.15, -0.10, 0], 5.90, 3.90),
        )

        def bar_sketch(xc, mode_color, compressed):
            g = VGroup()
            xL, xR, yC = xc - 1.85, xc + 1.25, -0.55
            bar = Rectangle(
                width=xR - xL,
                height=0.20,
                fill_color="#CBD5E1",
                fill_opacity=1,
                stroke_color=INK,
                stroke_width=2.0,
            ).move_to([(xL + xR) / 2, yC, 0])
            g.add(bar)
            g.add(Line([xL, yC - 0.42, 0], [xL, yC + 0.42, 0], color=INK, stroke_width=4.5))
            for yy in np.linspace(yC - 0.32, yC + 0.32, 4):
                g.add(Line([xL, yy, 0], [xL - 0.15, yy - 0.11, 0], color=INK, stroke_width=2.0))
            xs = np.linspace(xL, xR, 55)
            amp = 0.42 if compressed else 0.14
            pts = [np.array([x, yC + amp * np.sin(np.pi * (x - xL) / (xR - xL)), 0]) for x in xs]
            mode = VMobject().set_points_smoothly(pts)
            mode.set_stroke(mode_color, width=3.2)
            g.add(DashedVMobject(mode, num_dashes=34, dashed_ratio=0.55, color=mode_color))
            if compressed:
                g.add(arrow([xR + 0.55, yC, 0], [xR + 0.06, yC, 0], color=ORANGE, stroke_width=4.0, tip_length=0.13))
                g.add(M("N", 17, ORANGE, BOLD).move_to([xR + 0.40, yC + 0.34, 0]))
            else:
                g.add(arrow([xR, yC, 0], [xR + 0.55, yC, 0], color=TEAL, stroke_width=4.0, tip_length=0.13))
                g.add(M("N", 17, TEAL, BOLD).move_to([xR + 0.40, yC + 0.34, 0]))
            return g

        lt = T("Compression", 21, INK, BOLD).move_to([-3.15, 1.48, 0])
        ls = M("N &lt; 0: K<sub>σ</sub> negative", 17, ORANGE, BOLD).move_to([-3.15, 1.12, 0])

        rt = T("Tension", 21, INK, BOLD).move_to([3.15, 1.48, 0])
        rs = M("N &gt; 0: K<sub>σ</sub> positive", 17, TEAL, BOLD).move_to([3.15, 1.12, 0])

        self.add(
            head,
            panels,
            lt,
            ls,
            bar_sketch(-3.15, BLUE, True),
            rt,
            rs,
            bar_sketch(3.15, TEAL, False),
        )


# ---------------------------------------------------------------------------
# 3. SDP barrier versus eigenvalue aggregation
# ---------------------------------------------------------------------------


class SDPvsEigenvalueAggregation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two routes to enforce a stable stiffness matrix",
            "aggregate the few lowest eigenvalues, or use a barrier over the full matrix",
        )

        lpanel = rounded_panel([-3.45, -0.35, 0], 6.25, 4.55)
        rpanel = rounded_panel([3.45, -0.35, 0], 6.25, 4.55)
        ltitle = T("Eigenvalue aggregation", 21, INK, BOLD).move_to([-3.45, 1.55, 0])

        c2p_l, axes_l = make_plot_axes(
            origin=(-5.95, -1.75),
            width=4.95,
            height=2.45,
            xlim=(-0.35, 2.05),
            ylim=(0, 5.6),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[],
            x_label="eigenvalue  λ",
            y_label=None,
            tick_font=14.5,
            label_font=17,
            x_label_buff=0.42,
        )
        evals = [0.28, 0.66, 1.02, 1.42, 1.86]
        forb_l = Rectangle(
            width=c2p_l(0, 0)[0] - c2p_l(-0.35, 0)[0],
            height=c2p_l(0, 5.1)[1] - c2p_l(0, 0.55)[1],
            fill_color=ROSE,
            fill_opacity=0.08,
            stroke_width=0,
        ).move_to(
            [(c2p_l(-0.35, 0)[0] + c2p_l(0, 0)[0]) / 2, (c2p_l(0, 5.1)[1] + c2p_l(0, 0.55)[1]) / 2, 0]
        )
        zero_v = Line(c2p_l(0, 0.55), c2p_l(0, 5.25), color=INK, stroke_width=2.0)
        stems = VGroup()
        for idx, ev in enumerate(evals):
            yy = 4.65 - idx * 0.88
            stems.add(Line(c2p_l(0, yy), c2p_l(ev, yy), color=BLUE if idx > 0 else ORANGE, stroke_width=3.2))
            stems.add(Dot(c2p_l(ev, yy), radius=0.07, color=BLUE if idx > 0 else ORANGE))
        unstable_l = T("unstable", 14.5, ROSE, BOLD).move_to(c2p_l(-0.17, 2.65)).rotate(PI / 2)
        margin_line = dashed_segment(c2p_l, 0.14, 0.55, 0.14, 5.15, color=ORANGE)
        margin_bar = Line(c2p_l(0, 5.35), c2p_l(0.14, 5.35), color=ORANGE, stroke_width=4.5)
        margin_lab = M("KS bias", 16, ORANGE, BOLD).move_to(c2p_l(0.64, 5.22))

        rtitle = T("SDP barrier", 21, INK, BOLD).move_to([3.45, 1.55, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(0.85, -1.75),
            width=4.95,
            height=2.45,
            xlim=(0, 1.15),
            ylim=(0, 4.0),
            xticks=[0, 0.25, 0.5, 0.75, 1.0],
            yticks=[0, 1, 2, 3, 4],
            x_label="smallest eigenvalue  λ<sub>min</sub>(S)",
            y_label="barrier  B",
            tick_font=14.5,
            label_font=17,
            x_label_buff=0.42,
            y_label_buff=0.74,
        )
        b1 = plot_curve(c2p_r, lambda t: -0.9 * np.log(np.maximum(t, 0.04)) + 0.7, (0.04, 1.15), BLUE, stroke_width=4.0)

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            axes_l,
            forb_l,
            zero_v,
            stems,
            unstable_l,
            margin_line,
            margin_bar,
            margin_lab,
            rtitle,
            axes_r,
            b1,
        )


# ---------------------------------------------------------------------------
# 4. Sources of spurious eigenmodes (animation)
# ---------------------------------------------------------------------------


def _block_matrix(cx, cy, label, accent, diag, top, big=True):
    g = VGroup()
    size = 0.60 if big else 0.50
    g.add(
        Rectangle(width=size, height=size, fill_color=top, fill_opacity=1, stroke_color=INK, stroke_width=1.4).move_to(
            [cx - size / 2, cy + size / 2, 0]
        )
    )
    g.add(
        Rectangle(width=size, height=size, fill_color="#FFFFFF", fill_opacity=1, stroke_color=GRID, stroke_width=1.1).move_to(
            [cx + size / 2, cy + size / 2, 0]
        )
    )
    g.add(
        Rectangle(width=size, height=size, fill_color="#FFFFFF", fill_opacity=1, stroke_color=GRID, stroke_width=1.1).move_to(
            [cx - size / 2, cy - size / 2, 0]
        )
    )
    g.add(
        Rectangle(
            width=size,
            height=size,
            fill_color="#EFF6FF" if accent != AXIS else "#FFFFFF",
            fill_opacity=1,
            stroke_color=accent,
            stroke_width=1.6,
        ).move_to([cx + size / 2, cy - size / 2, 0])
    )
    g.add(Line([cx, cy - size, 0], [cx, cy + size, 0], color=INK, stroke_width=2.0))
    g.add(Line([cx - size, cy, 0], [cx + size, cy, 0], color=INK, stroke_width=2.0))
    g.add(M(diag, 13, accent, BOLD).move_to([cx + size / 2, cy - size / 2, 0]))
    g.add(M(label, 17, accent, BOLD).move_to([cx, cy + size + 0.30, 0]))
    return g


class SpuriousEigenmodes(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Spurious low eigenvalues are not buckling modes",
            "inspect the mode before trusting a small eigenvalue of S",
        )
        self.play(FadeIn(head), run_time=0.6)

        def side_text(lines, x=0.95, y=-0.25):
            return VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([x, y, 0], aligned_edge=LEFT)

        # Act 1: missing supports / rigid-body modes.
        a1 = VGroup()
        a1.add(T("1 · Missing supports", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        c1 = np.array([-2.25, -0.35, 0])
        a1.add(
            Rectangle(width=2.55, height=0.38, fill_color="#CBD5E1", fill_opacity=1, stroke_color=INK, stroke_width=2.2).move_to(c1)
        )
        a1.add(Dot(c1, radius=0.055, color=MUTED))
        a1.add(arrow(c1 + np.array([-0.95, 0.62, 0]), c1 + np.array([0.35, 0.62, 0]), color=BLUE, stroke_width=3.2, tip_length=0.12))
        a1.add(
            Arc(radius=0.72, start_angle=0.25, angle=1.45, color=ORANGE, stroke_width=3.2).move_arc_center_to(c1)
        )
        a1.add(
            side_text(
                [
                    T("Rigid-body motion has no strain energy.", 20, INK),
                    T("K is singular: S has a zero mode at every c.", 20, INK),
                ]
            )
        )
        self.play(FadeIn(a1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: disconnected island.
        a2 = VGroup()
        a2.add(T("2 · Disconnected island or mechanism", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        xw, yw = -3.35, 0.10
        a2.add(Line([xw, yw - 0.48, 0], [xw, yw + 0.38, 0], color=INK, stroke_width=4.5))
        for yy in np.linspace(yw - 0.36, yw + 0.28, 3):
            a2.add(Line([xw, yy, 0], [xw - 0.17, yy - 0.11, 0], color=INK, stroke_width=2.0))
        a2.add(
            Rectangle(width=1.15, height=0.50, fill_color="#CBD5E1", fill_opacity=1, stroke_color=INK, stroke_width=2.0).move_to(
                [xw + 0.63, yw - 0.02, 0]
            )
        )
        island = Rectangle(width=0.78, height=0.72, fill_color="#FEF3C7", fill_opacity=1, stroke_color=AMBER, stroke_width=2.4).move_to(
            [-1.55, yw - 0.05, 0]
        )
        a2.add(island)
        a2.add(Circle(radius=0.56, color=AMBER, stroke_width=2.0, fill_opacity=0).move_to(island.get_center()))
        a2.add(
            side_text(
                [
                    T("A floating piece or hinge has", 20, INK),
                    T("a persistent near-zero mode.", 20, INK),
                ]
            )
        )
        self.play(FadeOut(a1), run_time=0.35)
        self.play(FadeIn(a2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.0)

        # Act 3: low-density bridge.
        a3 = VGroup()
        a3.add(T("3 · Void floor and low-density bridge", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        cell, gap = 0.34, 0.40
        grid = VGroup()
        for r in range(3):
            for c in range(6):
                cx = -2.25 + (c - 2.5) * gap
                cy = -0.15 + (1 - r) * gap
                if c in (0, 1) or c in (4, 5):
                    col, stroke, sw = "#CBD5E1", INK, 1.6
                else:
                    col, stroke, sw = "#FEF3C7", AMBER, 1.4
                grid.add(
                    Square(side_length=cell, fill_color=col, fill_opacity=1, stroke_color=stroke, stroke_width=sw).move_to(
                        [cx, cy, 0]
                    )
                )
        a3.add(grid)
        a3.add(M("x<sub>min</sub>", 16, AMBER, BOLD).move_to([-2.25, -0.98, 0]))
        a3.add(
            side_text(
                [
                    T("The mode localizes in low-density cells.", 20, INK),
                    M("Its eigenvalue scales with x<sub>min</sub>.", 20, INK),
                ]
            )
        )
        self.play(FadeOut(a2), run_time=0.35)
        self.play(FadeIn(a3, shift=UP * 0.05), run_time=0.45)
        self.wait(2.0)

        # Act 4: inconsistent boundary conditions on K and K_sigma.
        a4 = VGroup()
        a4.add(T("4 · Mismatched boundary conditions", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        a4.add(_block_matrix(-3.25, -0.10, "K", BLUE, "m<sub>K</sub>", "#CBD5E1"))
        a4.add(_block_matrix(-1.55, -0.10, "K<sub>σ</sub>", AXIS, "0", "#E2E8F0"))
        a4.add(
            side_text(
                [
                    T("Same free DOFs: mean-diagonal on K,", 18, INK),
                    M("zero-diagonal on K<sub>σ</sub>.", 18, INK),
                ],
                x=0.25,
            )
        )
        self.play(FadeOut(a3), run_time=0.35)
        self.play(FadeIn(a4, shift=UP * 0.05), run_time=0.45)
        self.wait(2.2)

        # Act 5: diagnostic summary.
        a5 = VGroup()
        a5.add(T("5 · Diagnose by inspecting the mode", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        a5.add(
            VGroup(
                T("Visualize the first eigenpairs.", 26, INK),
                M("Check mesh, filter, and x<sub>min</sub> dependence.", 26, INK),
                T("Verify supports, connectivity, and boundary conditions.", 26, INK),
            ).arrange(DOWN, buff=0.28).move_to([0, -0.25, 0])
        )
        self.play(FadeOut(a4), run_time=0.35)
        self.play(FadeIn(a5, shift=UP * 0.05), run_time=0.45)
        self.wait(4.0)
