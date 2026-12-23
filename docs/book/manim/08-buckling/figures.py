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
    """Computed eigenvalues of S(c) = K + c K_sigma for a 2x2 example, and the pencil view."""

    def construct(self):
        self.camera.background_color = BG
        K = np.array([[2.0, 0.5], [0.5, 1.2]])
        Ks = np.array([[-0.21558547, 0.16767758], [0.16767758, -0.07186182]])
        head = header(
            "Stability margin at a required load factor",
            "Computed for a 2 × 2 example: S(c) = K + c K<sub>σ</sub> must stay positive semidefinite",
        )
        lp = rounded_panel([-2.2, -0.45, 0], 9.0, 4.9)
        c2p, ax = make_plot_axes(origin=(-6.0, -2.15), width=7.4, height=3.5, xlim=(0, 6), ylim=(-1, 2.5),
                                 xticks=[0, 1, 2, 3, 4, 5, 6], yticks=[-1, 0, 1, 2], x_label="load factor c",
                                 y_label="eigenvalues of S(c)", label_font=16, tick_font=13, x_label_buff=0.45, y_label_buff=0.5)
        unst = Polygon(c2p(0, 0), c2p(6, 0), c2p(6, -1), c2p(0, -1), stroke_width=0, fill_color="#FCE7EF", fill_opacity=0.8)
        zero = Line(c2p(0, 0), c2p(6, 0), color=INK, stroke_width=1.6)
        lmin = lambda c: np.linalg.eigvalsh(K + c * Ks)[0]
        lmax = lambda c: np.linalg.eigvalsh(K + c * Ks)[1]
        cur_min = plot_curve(c2p, lambda c: max(-1, lmin(c)), (0, 6), BLUE, stroke_width=4)
        cur_max = plot_curve(c2p, lmax, (0, 6), AXIS, stroke_width=2.6, dashed=True)
        chord = DashedLine(c2p(0, lmin(0)), c2p(6, lmin(6)), color=BLUE, stroke_width=1.4, dash_length=0.05, stroke_opacity=0.6)
        lcr = 3.5
        dots = VGroup(Dot(c2p(lcr, 0), color=ORANGE, radius=0.08), Dot(c2p(3, lmin(3)), color=GREEN, radius=0.08), Dot(c2p(5, lmin(5)), color=ROSE, radius=0.08))
        labs = VGroup(
            M("λ<sub>min</sub>(c): concave, lies above its chord", 14, BLUE, BOLD).move_to(c2p(1.7, 1.35)),
            T("larger eigenvalue", 13, MUTED).move_to(c2p(1.2, 2.4)),
            M("λ<sub>cr</sub> = 3.5", 15, ORANGE, BOLD).next_to(c2p(lcr, 0), UR, buff=0.08),
            T("required c = 3: margin 0.15, feasible", 13, GREEN, BOLD).next_to(c2p(3, lmin(3)), UL, buff=0.1),
            T("c = 5 would violate it", 13, ROSE, BOLD).next_to(c2p(5, lmin(5)), DOWN, buff=0.1),
            T("unstable", 15, ROSE).move_to(c2p(1.0, -0.6)),
        )
        rp = rounded_panel([4.75, -0.45, 0], 4.5, 4.9)
        rt = VGroup(T("Generalized eigenvalues", 16, INK, BOLD), M("K φ = −λ K<sub>σ</sub> φ", 15, INK)).arrange(DOWN, buff=0.1).move_to([4.75, 1.45, 0])
        ws = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(-Ks, K))))
        nl = NumberLine(x_range=[-6, 6, 2], length=3.8, color=AXIS, include_numbers=False).move_to([4.75, 0.2, 0])
        g = VGroup(nl)
        for v in [-6, -4, -2, 0, 2, 4, 6]:
            g.add(T(f"{v}", 12, MUTED).next_to(nl.n2p(v), DOWN, buff=0.12))
        g.add(Dot(nl.n2p(3.5), color=ORANGE, radius=0.09), M("λ<sub>cr</sub> = 3.5", 14, ORANGE, BOLD).next_to(nl.n2p(3.5), UP, buff=0.12))
        g.add(Arrow(nl.n2p(-4.2), nl.n2p(-5.95), buff=0, color=MUTED, stroke_width=3, max_tip_length_to_length_ratio=0.3))
        g.add(T(f"other root ≈ {ws[0]:.0f} (off scale)", 12, MUTED).next_to(nl.n2p(-4.2), UP, buff=0.12))
        txt = VGroup(
            T("λ_cr is the smallest positive one.", 14, INK),
            M("For c ≥ 0:  S(c) ⪰ 0  ⇔  c ≤ λ<sub>cr</sub>", 14, INK, BOLD),
            T("Same fact, two pictures: the SDP", 13, MUTED),
            T("constraint and the eigenvalue bound.", 13, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([4.75, -1.65, 0])
        self.add(head, lp, unst, ax, zero, chord, cur_max, cur_min, dots, labs, rp, rt, g, txt)


# ---------------------------------------------------------------------------
# 2. Geometric stiffness of a bar
# ---------------------------------------------------------------------------


class GeometricStiffness(Scene):
    """A pinned truss bar rotated by theta: the axial force acts as a lateral spring N/L."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Geometric stiffness of a pinned bar",
            "Rotate the bar by θ: the axial force N tilts with it and pushes the node sideways by about Nθ",
        )
        out = VGroup()
        L = 3.6
        th = 0.30
        for cx, kind, col in [(-3.55, "c", ORANGE), (3.55, "t", TEAL)]:
            out.add(rounded_panel([cx, -0.45, 0], 6.65, 4.9))
            title = "Compression, N < 0" if kind == "c" else "Tension, N > 0"
            out.add(T(title, 19, col, BOLD).move_to([cx, 1.65, 0]))
            A = np.array([cx - 2.3, -1.0, 0])
            B0 = A + np.array([L, 0, 0])
            B = A + L * np.array([np.cos(th), np.sin(th), 0])
            # pin support
            out.add(Polygon(A, A + [-0.25, -0.35, 0], A + [0.25, -0.35, 0], color=INK, stroke_width=2, fill_color=PANEL, fill_opacity=1))
            out.add(Line(A + [-0.4, -0.35, 0], A + [0.4, -0.35, 0], color=INK, stroke_width=2))
            out.add(DashedLine(A, B0, color=AXIS, stroke_width=2, dash_length=0.08))
            out.add(Line(A, B, color=INK, stroke_width=7))
            out.add(Dot(A, color=INK, radius=0.07), Dot(B, color=INK, radius=0.08))
            out.add(Arc(radius=1.1, start_angle=0, angle=th, arc_center=A, color=MUTED, stroke_width=2))
            out.add(T("θ", 17, MUTED).move_to(A + [1.35, 0.17, 0]))
            e = (B - A) / L
            n = np.array([-e[1], e[0], 0])
            if kind == "c":
                f_dir = e          # bar pushes the node away from A
            else:
                f_dir = -e         # bar pulls the node toward A
            F = 1.6 * f_dir
            out.add(Arrow(B, B + F, buff=0, color=col, stroke_width=5, max_tip_length_to_length_ratio=0.18))
            out.add(T("bar force on node", 13, col).next_to(B + F if kind == "c" else B, UP, buff=0.12))
            lat = np.array([0, F[1], 0])
            q = B + np.array([F[0], 0, 0])
            out.add(DashedLine(B, B + np.array([F[0], 0, 0]), color=AXIS, stroke_width=1.6, dash_length=0.06))
            out.add(Arrow(q, q + lat, buff=0, color=PURPLE, stroke_width=4.5, max_tip_length_to_length_ratio=0.35))
            if kind == "c":
                lab = VGroup(M("lateral ≈ |N|θ, away from the", 14, PURPLE, BOLD), M("straight line: destabilizing", 14, PURPLE, BOLD))
            else:
                lab = VGroup(M("lateral ≈ Nθ, back toward the", 14, PURPLE, BOLD), M("straight line: restoring", 14, PURPLE, BOLD))
            lab.arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([cx + 1.2, -1.9, 0])
            out.add(lab)
        foot = M("Lateral displacement v = Lθ gives a lateral force −(N/L) v:  K<sub>σ</sub> = (N/L)(I − γγᵀ), negative stiffness in compression", 15, INK).move_to([0, -3.25, 0])
        self.add(head, out, foot)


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
