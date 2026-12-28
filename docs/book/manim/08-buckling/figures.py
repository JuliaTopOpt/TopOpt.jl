"""Static Manim figures for Chapter 24, "Buckling Constraints"."""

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
        lp = rounded_panel([-2.35, -0.45, 0], 8.6, 4.9)
        c2p, ax = make_plot_axes(origin=(-5.95, -2.15), width=7.15, height=3.5, xlim=(0, 6), ylim=(-1, 2.5),
                                 xticks=[0, 1, 2, 3, 4, 5, 6], yticks=[-1, 0, 1, 2], x_label="load factor c",
                                 y_label="eigenvalues of S(c)", label_font=16, tick_font=13, x_label_buff=0.45, y_label_buff=0.5)
        unst = Polygon(c2p(0, 0), c2p(6, 0), c2p(6, -1), c2p(0, -1), stroke_width=0, fill_color="#FCE7EF", fill_opacity=0.8)
        zero = Line(c2p(0, 0), c2p(6, 0), color=INK, stroke_width=1.6)
        lmin = lambda c: np.linalg.eigvalsh(K + c * Ks)[0]
        lmax = lambda c: np.linalg.eigvalsh(K + c * Ks)[1]
        cur_min = plot_curve(c2p, lambda c: max(-1, lmin(c)), (0, 6), BLUE, stroke_width=4)
        cur_max = plot_curve(c2p, lmax, (0, 6), AXIS, stroke_width=2.6, dashed=True)
        chord = DashedLine(c2p(0, lmin(0)), c2p(6, lmin(6)), color=INK, stroke_width=1.6, dash_length=0.06)
        lcr = 3.5
        dots = VGroup(Dot(c2p(lcr, 0), color=ORANGE, radius=0.08), Dot(c2p(3, lmin(3)), color=GREEN, radius=0.08), Dot(c2p(5, lmin(5)), color=ROSE, radius=0.08))
        labs = VGroup(
            M("λ<sub>min</sub>(c): concave, above the black dashed chord\n(by at most 0.056 here: nearly straight)", 14, BLUE, BOLD).move_to(c2p(2.3, 1.4)),
            T("larger eigenvalue", 13, MUTED).move_to(c2p(1.2, 2.4)),
            M("λ<sub>cr</sub> = 3.5", 15, ORANGE, BOLD).next_to(c2p(lcr, 0), DL, buff=0.08),
            T("required c = 3: margin 0.15, feasible", 13, GREEN, BOLD).next_to(c2p(3, lmin(3)), UR, buff=0.12),
            T("c = 5 would violate it", 13, ROSE, BOLD).next_to(c2p(5, lmin(5)), DL, buff=0.1),
            T("unstable", 15, ROSE).move_to(c2p(1.0, -0.6)),
        )
        rp = rounded_panel([4.55, -0.45, 0], 4.6, 4.9)
        rt = VGroup(T("Generalized eigenvalues", 16, INK, BOLD), M("K φ = −λ K<sub>σ</sub> φ", 15, INK)).arrange(DOWN, buff=0.1).move_to([4.55, 1.45, 0])
        ws = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(-Ks, K))))
        nl = NumberLine(x_range=[-6, 6, 2], length=3.8, color=AXIS, include_numbers=False).move_to([4.55, 0.2, 0])
        g = VGroup(nl)
        for v in [-6, -4, -2, 0, 2, 4, 6]:
            g.add(T(f"{v}", 12, MUTED).next_to(nl.n2p(v), DOWN, buff=0.12))
        g.add(Dot(nl.n2p(3.5), color=ORANGE, radius=0.09), M("λ<sub>cr</sub> = 3.5", 14, ORANGE, BOLD).next_to(nl.n2p(3.5), UP, buff=0.12))
        g.add(Arrow(nl.n2p(-4.2), nl.n2p(-5.95), buff=0, color=MUTED, stroke_width=3, max_tip_length_to_length_ratio=0.3))
        g.add(T(f"other root ≈ {ws[0]:.0f}\n(off scale)", 12, MUTED).next_to(nl.n2p(-4.0), UP, buff=0.12))
        txt = VGroup(
            T("λ_cr is the smallest positive one.", 14, INK),
            M("For c ≥ 0:  S(c) ⪰ 0  ⇔  c ≤ λ<sub>cr</sub>", 14, INK, BOLD),
            T("Same fact, two pictures: the SDP", 13, MUTED),
            T("constraint and the eigenvalue bound.", 13, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([4.55, -1.65, 0])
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
        foot = M("Lateral displacement v = Lθ gives a lateral force −(N/L) v:  K<sub>σ,e</sub> = (N/L) b bᵀ, negative stiffness in compression", 15, INK).move_to([0, -3.25, 0])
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
            x_label_buff=0.5,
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
            x_label_buff=0.5,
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
            *[TL(rf"$\lambda_{i + 1}$", 16, BLUE if i > 0 else ORANGE).next_to(c2p_l(ev, 4.65 - i * 0.88), RIGHT, buff=0.1)
              for i, ev in enumerate(evals)],
            TL(r"dashed: smooth KS aggregate, a bit below $\lambda_1$", 16, MUTED).move_to([-3.45, 1.1, 0]),
            TL(r"$B=-\log\det S$ grows without bound", 16, MUTED).move_to(c2p_r(0.62, 3.5)),
            TL(r"as $S$ approaches singular", 16, MUTED).move_to(c2p_r(0.62, 3.05)),
        )


# ---------------------------------------------------------------------------
# 4. Sources of spurious eigenmodes (animation)
# ---------------------------------------------------------------------------


def _block_matrix(cx, cy, label, accent, diag, top, big=True):
    g = VGroup()
    size = 0.80 if big else 0.50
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
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.5)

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
        a1.add(T("translation", 14, BLUE).move_to(c1 + np.array([-0.55, 0.95, 0])),
               T("rotation", 14, ORANGE).move_to(c1 + np.array([1.45, 0.8, 0])),
               T("no supports", 14, MUTED).move_to(c1 + np.array([0, -0.5, 0])))
        a1.add(
            side_text(
                [
                    T("Rigid-body motion has no strain energy.", 20, INK),
                    T("K is singular: S has a zero mode at every c.", 20, INK),
                ]
            )
        )
        self.play(FadeIn(a1, shift=UP * 0.05), run_time=0.8)
        self.wait(5.0)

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
        a2.add(T("clamped", 14, MUTED).move_to([xw + 0.5, yw - 0.78, 0]), T("island", 14, AMBER).move_to([-1.55, yw + 0.82, 0]))
        a2.add(Circle(radius=0.56, color=AMBER, stroke_width=2.0, fill_opacity=0).move_to(island.get_center()))
        a2.add(
            side_text(
                [
                    T("A floating piece or hinge has", 20, INK),
                    T("a persistent near-zero mode.", 20, INK),
                ]
            )
        )
        self.play(FadeOut(a1), run_time=0.5)
        self.play(FadeIn(a2, shift=UP * 0.05), run_time=0.8)
        self.wait(5.0)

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
        a3.add(T("solid", 14, MUTED).move_to([-3.05, 0.62, 0]), T("solid", 14, MUTED).move_to([-1.45, 0.62, 0]))
        a3.add(
            side_text(
                [
                    T("The mode localizes in low-density cells.", 20, INK),
                    M("Its eigenvalue scales with x<sub>min</sub>.", 20, INK),
                ]
            )
        )
        self.play(FadeOut(a2), run_time=0.5)
        self.play(FadeIn(a3, shift=UP * 0.05), run_time=0.8)
        self.wait(5.0)

        # Act 4: inconsistent boundary conditions on K and K_sigma.
        a4 = VGroup()
        a4.add(T("4 · Mismatched boundary conditions", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        a4.add(_block_matrix(-3.25, -0.10, "K", BLUE, "m<sub>K</sub>", "#CBD5E1"))
        a4.add(_block_matrix(-1.35, -0.10, "K<sub>σ</sub>", AXIS, "0", "#E2E8F0"))
        a4.add(M("free", 13, MUTED).move_to([-4.62, 0.30, 0]), M("fixed", 13, MUTED).move_to([-4.62, -0.50, 0]))
        a4.add(
            side_text(
                [
                    M("Fixed DOFs: diagonal m<sub>K</sub> on K, 0 on K<sub>σ</sub>,", 18, INK),
                    M("so they can never buckle. Give K<sub>σ</sub> a nonzero", 18, INK),
                    T("diagonal there and a fake eigenvalue appears.", 18, INK),
                ],
                x=0.25,
            )
        )
        self.play(FadeOut(a3), run_time=0.5)
        self.play(FadeIn(a4, shift=UP * 0.05), run_time=0.8)
        self.wait(5.0)

        # Act 5: diagnostic summary.
        a5 = VGroup()
        a5.add(T("5 · Diagnose by inspecting the mode", 27, BLUE, BOLD).move_to([0, 2.02, 0]))
        a5.add(
            VGroup(
                T("Visualize the first eigenpairs.", 26, INK),
                M("Check mesh, filter, and x<sub>min</sub> dependence.", 26, INK),
                T("Verify supports, connectivity, and boundary conditions.", 26, INK),
            ).arrange(DOWN, buff=0.28).move_to([0, 0.55, 0])
        )
        self.play(FadeOut(a4), run_time=0.5)
        self.play(FadeIn(a5, shift=UP * 0.05), run_time=0.8)
        self.wait(7.0)


# ===========================================================================
# Computed figures (data from buckling_data.py)
# ===========================================================================

import buckling_data as bd
import scipy.sparse.linalg as spla


def _toggle():
    t = bd.toggle()
    lam, phi = bd.critical(t["K"], t["Ks"])
    return t, lam, phi


def _truss_drawing(t, center, scale, mode=None, amp=0.0, color=INK, mode_color=ROSE):
    """Draw the toggle truss; optionally the apex displaced by amp*mode."""
    cx, cy = center
    P = lambda p: np.array([cx + scale * p[0], cy + scale * p[1], 0])
    g = VGroup()
    apex = t["apex"]
    for s in t["sup"]:
        g.add(Line(P(s), P(apex), color=GRID if mode is not None else color, stroke_width=5))
        g.add(Triangle(color=INK, fill_color=INK, fill_opacity=1).scale(0.08).move_to(P(s) + DOWN * 0.09))
    if mode is not None:
        ap2 = apex + amp * mode
        for s in t["sup"]:
            g.add(Line(P(s), P(ap2), color=mode_color, stroke_width=5))
        g.add(Dot(P(ap2), radius=0.06, color=mode_color))
    g.add(Dot(P(apex), radius=0.06, color=INK))
    return g


class BucklingEnergyLandscape(ThreeDScene):
    """Animation: the energy bowl 1/2 du^T S(c) du flattens and becomes a saddle."""

    def construct(self):
        self.camera.background_color = BG
        t, lam, phi = _toggle()
        K, Ks = t["K"], t["Ks"]
        sc = 1.0 / np.linalg.eigvalsh(K).max()
        self.set_camera_orientation(phi=62 * DEGREES, theta=-50 * DEGREES, zoom=0.78)
        ct = ValueTracker(0.0)   # c / lambda_cr, drives the surface (right)
        cs = ValueTracker(0.0)   # the same load factor for the side panel (left), updated after the surface stops

        # Plot over a rectangle aligned with the critical mode phi and its normal psi;
        # the psi extent is shortened so both directions rise equally at c = 0
        # (the stiff direction is about 7x stiffer, which otherwise gives a narrow trough).
        ph = np.asarray(phi, float) / np.linalg.norm(phi)
        ps = np.array([-ph[1], ph[0]])
        bmax = 1.6 * np.sqrt((ph @ K @ ph) / (ps @ K @ ps))

        def surf():
            S = (K + ct.get_value() * lam * Ks) * sc

            def pt(a, b):
                d = a * ph + b * ps
                return np.array([d[0], d[1], 3.0 * 0.5 * (d @ S @ d)])
            s = Surface(pt, u_range=[-1.6, 1.6], v_range=[-bmax, bmax], resolution=(18, 10),
                        fill_opacity=0.85, stroke_width=0.4, stroke_color=WHITE)
            s.set_fill_by_value(axes=self.ax, colorscale=[(BLUE, -0.5), ("#E2E8F0", 0.0), (ORANGE, 0.5)], axis=2)
            return s

        self.ax = ThreeDAxes(x_range=[-1.6, 1.6], y_range=[-1.6, 1.6], z_range=[-0.8, 1.2], x_length=4.2,
                             y_length=4.2, z_length=2.6, axis_config={"color": AXIS, "stroke_width": 1.5})
        self.ax.shift(RIGHT * 2.3 + DOWN * 1.3)
        s = always_redraw(lambda: surf().shift(RIGHT * 2.3 + DOWN * 1.3).scale(4.2 / 3.2, about_point=RIGHT * 2.3 + DOWN * 1.3))
        crit = Line3D(start=np.array([*(-1.5 * phi), 0]), end=np.array([*(1.5 * phi), 0]), color=ROSE, thickness=0.015)
        crit.scale(4.2 / 3.2, about_point=ORIGIN).shift(RIGHT * 2.3 + DOWN * 1.3)

        title = header("Buckling is the energy bowl turning into a saddle",
                       "two-bar truss, 2 free DOFs: ½ δuᵀ (K + c K<sub>σ</sub>) δu over the apex perturbation δu (computed)")
        self.add_fixed_in_frame_mobjects(title)

        def side():
            c = cs.get_value()
            w = np.linalg.eigvalsh((K + c * lam * Ks) * sc)
            state = "bowl: positive definite, stable" if w[0] > 1e-3 else (
                "flat valley: singular, critical" if w[0] > -1e-3 else "saddle: indefinite, unstable")
            col = GREEN if w[0] > 1e-3 else (AMBER if w[0] > -1e-3 else ROSE)
            g = VGroup(
                M(f"c / λ<sub>cr</sub> = {c:.2f}", 22, INK, BOLD),
                M(f"eigenvalues of S/‖K‖:  {w[0]:+.3f},  {w[1]:+.3f}", 17, INK),
                M(state, 18, col, BOLD),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([-4.3, 1.2, 0])
            truss = _truss_drawing(t, (-4.6, -1.5), 1.35, mode=phi, amp=0.25 * min(1.0, c), color=INK)
            lab = M("red line: critical mode φ; vertical scale ×3,\nplotted over a strip that is narrow in the stiff direction", 13, ROSE).move_to([-4.3, -2.6, 0])
            return VGroup(g, truss, lab)

        sd_ = always_redraw(side)
        self.add_fixed_in_frame_mobjects(sd_)
        key = M("floor axes: apex perturbation (δu<sub>x</sub>, δu<sub>y</sub>); height: energy ½δuᵀSδu\n"
                "<span foreground='#EA580C'>orange: energy rises</span> (stable),  "
                "<span foreground='#2563EB'>blue: energy falls</span> (unstable)", 13, INK).move_to([2.6, -3.45, 0])
        self.add_fixed_in_frame_mobjects(key)
        self.add(self.ax, s, crit)
        self.wait(3.0)
        # one region at a time: the surface changes, then the panel and truss on the left catch up
        self.play(ct.animate.set_value(1.0), run_time=5, rate_func=linear)
        self.play(cs.animate.set_value(1.0), run_time=1.5)
        self.wait(3.0)
        self.play(ct.animate.set_value(1.6), run_time=3.0, rate_func=linear)
        self.play(cs.animate.set_value(1.6), run_time=1.0)
        self.wait(1.5)
        self.begin_ambient_camera_rotation(rate=-0.14)  # turn away from the truss drawing
        self.wait(3)
        self.stop_ambient_camera_rotation()
        self.wait(3.0)


class ToggleStability(Scene):
    def construct(self):
        self.camera.background_color = BG
        t, lam, phi = _toggle()
        K, Ks = t["K"], t["Ks"]
        self.add(header("Eigenvalues of S(c) versus the critical load factor",
                        "asymmetric two-bar truss under a unit downward apex load (computed)"))
        self.add(rounded_panel([-2.85, -0.45, 0], 7.4, 5.7), rounded_panel([3.9, -0.45, 0], 5.6, 5.7))
        cs = np.linspace(0, 1.6 * lam, 120)
        ws = np.array([np.linalg.eigvalsh(K + c * Ks) for c in cs])
        ymin, ymax = np.floor(ws.min() * 10) / 10, np.ceil(ws.max() * 10) / 10
        c2p, axes = make_plot_axes(origin=(-5.7, -2.6), width=5.75, height=4.3, xlim=(0, 1.6 * lam), ylim=(ymin, ymax),
                                   xticks=[0, 0.5 * lam, lam, 1.5 * lam], xtick_labels=["0", "0.5λ<sub>cr</sub>", "λ<sub>cr</sub>", "1.5λ<sub>cr</sub>"],
                                   yticks=list(np.round(np.arange(ymin, ymax + 1e-9, 0.2), 1)),
                                   x_label="load factor  c", y_label="eigenvalues θ<sub>i</sub> of S(c)",
                                   tick_font=13, label_font=16, x_label_buff=0.45, y_label_buff=0.65)
        self.add(axes, dashed_segment(c2p, 0, 0, 1.6 * lam, 0, color=INK))
        for k, col in [(0, ROSE), (1, BLUE)]:
            self.add(VMobject(color=col, stroke_width=4).set_points_smoothly([c2p(c, w[k]) for c, w in zip(cs, ws)]))
        self.add(Dot(c2p(lam, 0), radius=0.07, color=ROSE))
        self.add(M(f"θ<sub>min</sub> = 0 at c = λ<sub>cr</sub> = {lam:.3f}", 15, ROSE, BOLD).move_to(c2p(1.05 * lam, 0.09)).shift(RIGHT * 0.6))
        self.add(M("θ<sub>min</sub>(c): concave as a minimum of affine\nfunctions of c (nearly straight here)", 14, ROSE).move_to(c2p(0.45 * lam, ws[0, 0] + 0.12)).shift(RIGHT * 0.6))
        self.add(M("θ<sub>max</sub>", 15, BLUE, BOLD).move_to(c2p(1.45 * lam, ws[-1, 1] + 0.06 * (ymax - ymin))))
        # right: modes
        w1, V1 = np.linalg.eigh(K + 1.0 * 0.5 * lam * Ks)
        v = V1[:, 0] * np.sign(V1[1, 0] * phi[1] + V1[0, 0] * phi[0] + 1e-12)
        ang = np.degrees(np.arccos(abs(v @ phi)))
        self.add(T("Mode shapes", 19, INK, BOLD).move_to([3.9, 1.95, 0]))
        center = (3.6, -1.55)
        self.add(_truss_drawing(t, center, 1.6))
        apex = np.array([center[0] + 1.6 * t["apex"][0], center[1] + 1.6 * t["apex"][1], 0])
        self.add(arrow(apex, apex + 1.3 * np.array([*phi, 0]), color=ROSE, stroke_width=5, tip_length=0.16))
        self.add(arrow(apex, apex + 1.3 * np.array([*v, 0]), color=PURPLE, stroke_width=4, tip_length=0.15))
        self.add(M("critical mode φ", 15, ROSE, BOLD).move_to(apex + 1.3 * np.array([*phi, 0]) + np.array([1.05, 0.1, 0])))
        self.add(M("lowest eigenvector\nof S(0.5 λ<sub>cr</sub>)", 14, PURPLE, BOLD).next_to(apex + 0.75 * np.array([*v, 0]), RIGHT, buff=0.3))
        self.add(VGroup(
            M(f"angle between them: {ang:.1f}°", 15, INK),
            M("small for this 2-DOF truss, but nonzero: S(c)'s", 14, MUTED),
            M("eigenvectors equal φ only at c = λ<sub>cr</sub>", 14, MUTED),
            M(f"bar forces N = {t['N'][0]:.2f}, {t['N'][1]:.2f} (compression)", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([3.9, -2.62, 0]))


class EigenvalueCrossing(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The smallest eigenvalue has a kink",
                        "S(x) = diag(1 + x, 1 − x): two eigenvalue branches cross at x = 0"))
        self.add(rounded_panel([-3.45, -0.45, 0], 6.5, 5.7), rounded_panel([3.45, -0.45, 0], 6.5, 5.7))
        self.add(M("λ<sub>min</sub> and its smooth KS lower bound", 18, INK, BOLD).move_to([-3.45, 1.95, 0]))
        c2p, axes = make_plot_axes(origin=(-5.9, -2.2), width=5.1, height=3.6, xlim=(-1, 1), ylim=(0, 2),
                                   xticks=[-1, -0.5, 0, 0.5, 1], yticks=[0, 0.5, 1, 1.5, 2],
                                   x_label="design parameter  x", y_label="eigenvalue",
                                   tick_font=13, label_font=16, x_label_buff=0.45, y_label_buff=0.55)
        self.add(axes)
        self.add(plot_curve(c2p, lambda x: 1 + x, (-1, 1), BLUE, stroke_width=3, dashed=True))
        self.add(plot_curve(c2p, lambda x: 1 - x, (-1, 1), PURPLE, stroke_width=3, dashed=True))
        self.add(plot_curve(c2p, lambda x: 1 - abs(x), (-1, 1), INK, stroke_width=5))
        for gam, col in [(5, ORANGE), (20, TEAL)]:
            f = lambda x, g=gam: -np.log(np.exp(-g * (1 + x)) + np.exp(-g * (1 - x))) / g
            self.add(plot_curve(c2p, f, (-1, 1), col, stroke_width=3.5))
        self.add(M("λ<sub>1</sub> = 1 + x", 14, BLUE).move_to(c2p(0.8, 1.42)))
        self.add(M("λ<sub>2</sub> = 1 − x", 14, PURPLE).move_to(c2p(-0.68, 1.22)))
        self.add(M("λ<sub>min</sub> = 1 − |x|:\nslope jumps −1 ↔ +1", 14, INK, BOLD).move_to(c2p(0.0, 1.72)))
        self.add(legend_block([legend_row(M("KS, γ = 5", 14, INK), ORANGE), legend_row(M("KS, γ = 20", 14, INK), TEAL)],
                              c2p(0.0, 0.3)))
        self.add(M("−γ<sup>−1</sup> log Σ e<sup>−γλ<sub>i</sub></sup>: smooth, ≤ λ<sub>min</sub> by at most log 2/γ", 13, MUTED)
                 .move_to([-3.45, -3.05, 0]))

        self.add(T("Barrier: minimize −x − μ log det S", 18, INK, BOLD).move_to([3.45, 1.95, 0]))
        c2q, axq = make_plot_axes(origin=(0.9, -1.85), width=5.2, height=3.25, xlim=(-1, 1), ylim=(-1.2, 2.0),
                                  xticks=[-1, -0.5, 0, 0.5, 1], yticks=[-1, 0, 1, 2],
                                  x_label="x  (S ≻ 0 for |x| &lt; 1)", y_label="objective + barrier",
                                  tick_font=13, label_font=16, x_label_buff=0.45, y_label_buff=0.5)
        self.add(axq)
        cols = [BLUE, PURPLE, ORANGE, TEAL]
        for mu, col in zip([1.0, 0.3, 0.1, 0.03], cols):
            f = lambda x, m=mu: -x - m * (np.log(1 + x) + np.log(1 - x))
            xs = np.linspace(-0.995, 0.999, 300)
            pts = [c2q(x, f(x)) for x in xs if -1.2 <= f(x) <= 2.0]
            self.add(VMobject(color=col, stroke_width=3.5).set_points_smoothly(pts))
            xstar = -mu + np.sqrt(mu * mu + 1)
            self.add(Dot(c2q(xstar, f(xstar)), radius=0.06, color=col))
        self.add(DashedLine(c2q(1, -1.2), c2q(1, 2.0), color=ROSE, stroke_width=2))
        self.add(M("PSD boundary x = 1", 13, ROSE).next_to(c2q(1, 2.0), UP, buff=0.08).align_to(c2q(1, 2.0) + RIGHT * 0.1, RIGHT))
        self.add(legend_block([legend_row(M(f"μ = {m}", 13, INK), c) for m, c in zip([1, 0.3, 0.1, 0.03], cols)],
                              c2q(0.3, 1.45)))
        self.add(M("minimizer x*(μ) = −μ + √(μ² + 1) → 1 as μ → 0:\nthe iterates approach the boundary without crossing it",
                   12, MUTED).move_to([3.45, -2.93, 0]))


class PSDCone(ThreeDScene):
    def construct(self):
        self.camera.background_color = BG
        t, lam, phi = _toggle()
        K, Ks = t["K"], t["Ks"]
        self.set_camera_orientation(phi=68 * DEGREES, theta=-35 * DEGREES, zoom=0.9)
        s = 1.0 / np.linalg.eigvalsh(K).max() * 2.2
        # coordinates: X = (a + c)/2 (cone axis), Y = (a - c)/2, Z = b ; PSD <=> X >= sqrt(Y^2 + Z^2)
        cone = Surface(lambda r, th: np.array([r * np.cos(th), r * np.sin(th), r]),
                       u_range=[0, 2.4], v_range=[0, 2 * np.pi], resolution=(12, 36),
                       fill_color=BLUE, fill_opacity=0.25, stroke_color=BLUE, stroke_width=0.6, checkerboard_colors=False)
        # map (Y, Z, X) -> scene (x, y, z) with the cone axis vertical
        ax = ThreeDAxes(x_range=[-2.5, 2.5], y_range=[-2.5, 2.5], z_range=[0, 2.6], x_length=5, y_length=5, z_length=2.6,
                        axis_config={"color": AXIS, "stroke_width": 1.2})

        def coord(Mt):
            a, b, c = Mt[0, 0], Mt[0, 1], Mt[1, 1]
            return np.array([(a - c) / 2, b, (a + c) / 2]) * s

        line_pts = [coord(K + cc * lam * Ks) for cc in np.linspace(0, 1.8, 40)]
        path = VMobject(color=ORANGE, stroke_width=5).set_points_as_corners(line_pts)
        p0 = Dot3D(coord(K), radius=0.07, color=GREEN)
        pc = Dot3D(coord(K + lam * Ks), radius=0.08, color=ROSE)
        p1 = Dot3D(coord(K + 1.8 * lam * Ks), radius=0.06, color=ORANGE)
        self.add(ax, cone, path, p0, pc, p1)
        title = header("The PSD cone of 2 × 2 symmetric matrices",
                       "[[a, b], [b, c]] ⪰ 0  ⇔  a, c ≥ 0 and ac ≥ b²: an ice-cream cone (computed line for the two-bar truss)")
        leg = VGroup(
            M("axes: ((a − c)/2, b) horizontal, (a + c)/2 up", 15, MUTED),
            M("● K (c = 0): inside the cone", 16, GREEN, BOLD),
            M("orange: the affine line K + c K<sub>σ</sub>", 16, ORANGE, BOLD),
            M(f"● pierces the surface at c = λ<sub>cr</sub> = {lam:.4f}", 16, ROSE, BOLD),
            M("beyond: outside the cone, S indefinite", 16, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-4.4, -1.6, 0])
        self.add_fixed_in_frame_mobjects(title, leg)


import json  # noqa: E402

DATA = Path(__file__).resolve().parent / "julia_out"  # TopOpt.jl results (buckling_topopt.jl)


def _json(name):
    d = json.loads((DATA / name).read_text())
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()}


def _column_data():
    return _json("column.json")


def _void_data():
    return _json("void.json")


def cached(name, fn):
    return fn()


def _mesh_mob(xy, en, center, scale, disp=None, amp=0.0, fill=None, stroke=GRID, sw=0.6):
    g = VGroup()
    P = xy if disp is None else xy + amp * disp.reshape(-1, 2)
    cx, cy = center
    for k, e in enumerate(en):
        pts = [np.array([cx + scale * P[i, 0], cy + scale * P[i, 1], 0]) for i in e]
        col = fill(k) if fill else "#E2E8F0"
        g.add(Polygon(*pts, stroke_color=stroke, stroke_width=sw, fill_color=col, fill_opacity=1))
    return g


class Q4ColumnCheck(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("column", _column_data)
        rows = d["rows"]
        self.add(header("Verifying continuum buckling: a Q4 cantilever column",
                        "length 10, width 1, clamped base, unit compressive load on the top (plane stress, computed)"))
        self.add(rounded_panel([-4.3, -0.45, 0], 3.6, 5.8), rounded_panel([2.0, -0.45, 0], 8.4, 5.8))
        xy, mode, en = d["xy"], d["mode"], d["en"]
        m = mode.reshape(-1, 2)
        amp = 1.2 / np.abs(m[:, 0]).max()
        self.add(_mesh_mob(xy, en, (-4.45, -3.0), 0.48, disp=mode, amp=amp, fill=lambda k: "#BFDBFE",
                           stroke="#60A5FA", sw=0.3))
        self.add(_mesh_mob(xy, en, (-4.45, -3.0), 0.48, fill=lambda k: "#F1F5F9", stroke=GRID, sw=0.2).set_opacity(0.35))
        self.add(M("first mode, 2 × 20 mesh", 14, BLUE).move_to([-4.3, 2.05, 0]))
        self.add(Line([-4.75, -3.0, 0], [-3.95, -3.0, 0], color=INK, stroke_width=5))
        c2p, axes = make_plot_axes(origin=(-1.4, -2.4), width=3.6, height=3.7, xlim=(0, 3), ylim=(0.9, 1.5),
                                   xticks=[0, 1, 2, 3], xtick_labels=["1", "2", "4", "8"],
                                   yticks=[0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
                                   x_label="elements across the width", y_label="λ<sub>cr</sub> / Euler",
                                   tick_font=13, label_font=16, x_label_buff=0.45, y_label_buff=0.6)
        self.add(axes, dashed_segment(c2p, 0, 1.0, 3, 1.0, color=INK))
        r = rows[:, 1] / rows[:, 2]
        self.add(VMobject(color=ORANGE, stroke_width=4).set_points_as_corners([c2p(i, v) for i, v in enumerate(r)]))
        for i, v in enumerate(r):
            self.add(Dot(c2p(i, v), radius=0.06, color=ORANGE), T(f"{v:.3f}", 13, ORANGE).move_to(c2p(i + 0.05, v + 0.045) if i == 3 else c2p(i + 0.22, v + 0.03)))
        self.add(M("Euler π²EI/(4L²)", 14, INK).move_to(c2p(2.2, 0.95)))
        self.add(VGroup(
            T("What it shows", 16, INK, BOLD),
            M("K<sub>σ</sub> from the Gauss-point stress", 13, INK),
            M("reproduces Euler's cantilever", 13, INK),
            M("load as the mesh is refined.", 13, INK),
            M("Coarse Q4 meshes are too stiff", 13, INK),
            M("in bending (shear locking), so", 13, INK),
            M(f"λ<sub>cr</sub> converges from above:", 13, INK),
            M(f"{r[0]:.2f} → {r[-1]:.3f}; with 8 elements", 13, INK),
            M(f"across the width, {100 * (r[-1] - 1):.1f}% error.", 13, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to([4.45, -0.1, 0]))


class SpuriousVoidModes(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = cached("void", _void_data)
        rho, xy, en = d["rho"], d["xy"], d["en"]
        self.add(header("A spurious buckling mode in void material, computed",
                        "40 × 30 Q4 design, x<sub>min</sub> = 10<sup>−3</sup>, p = 3, uniform load on the top, base clamped"))
        r = rho.ravel()
        dens = lambda k: density_color(0.12 + 0.88 * r[k])
        sc = 0.095   # mesh plus the drawn mode shape stays inside each card
        for cx, title, key, col in [(-4.5, "design ρ", None, INK),
                                    (0.0, "mode 1, K<sub>σ</sub> scaled like K", "same", ROSE),
                                    (4.5, "mode 1, K<sub>σ</sub> = 0 where ρ &lt; 0.1", "cut", TEAL)]:
            self.add(rounded_panel([cx, 0.0, 0], 4.3, 4.6))
            self.add(M(title, 16, col, BOLD).move_to([cx, 2.0, 0]))
            if key is None:
                self.add(_mesh_mob(xy, en, (cx - 1.9, -1.5), sc, fill=dens, stroke=GRID, sw=0.2))
                self.add(M("solid plate on two columns;\nthin void gap above a pedestal", 13, MUTED).move_to([cx, -2.0, 0]))
                continue
            mode = d[f"{key}_mode"].reshape(-1, 2)
            mag = np.linalg.norm(mode, axis=1)
            emag = mag[en].mean(axis=1)
            emag = emag / emag.max()
            amp = 2.0 / np.abs(mode).max()
            fill = lambda k, e=emag: interpolate_color(ManimColor("#F8FAFC"), ManimColor(col), float(e[k]))
            self.add(_mesh_mob(xy, en, (cx - 1.9, -1.5), sc, disp=mode.ravel(), amp=amp, fill=fill, stroke=GRID, sw=0.2))
            lam = d[f"{key}_lam"][0]
            ef = d[f"{key}_efrac"][0]
            self.add(M(f"λ<sub>cr</sub> = {lam:.3f};  {100 * ef:.1f}% of modal energy\nin elements with ρ &lt; 0.5",
                       13, col).move_to([cx, -2.0, 0]))
        tab = d["tab"]
        rows = "    ".join(f"x<sub>min</sub> = {xm:.0e}: {a:.3f} / {b:.3f}" for xm, a, b in tab)
        self.add(M("first λ<sub>cr</sub>, default / threshold:   " + rows, 14, INK).move_to([0, -2.85, 0]))
        self.add(M("The void mode does not go away as x<sub>min</sub> shrinks: its load factor falls and approaches a finite limit.",
                   14, MUTED).move_to([0, -3.3, 0]))


class LoadDisplacementPaths(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("What linearized buckling does not see",
                        "equilibrium paths of three one-degree-of-freedom models (computed from their exact equations)"))
        specs = [
            (-4.65, "stable symmetric", "rigid bar, rotational spring",
             lambda th, th0: (th - th0) / np.sin(th), (0.0, 1.4), (0.8, 2.0)),
            (0.0, "unstable symmetric", "rigid bar, horizontal spring at top",
             lambda th, th0: np.cos(th) * (1 - np.sin(th0) / np.sin(th)), (0.0, 1.2), (0.0, 1.2)),
        ]
        for cx, ttl, sub, Pf, xl, yl in specs:
            self.add(rounded_panel([cx, -0.4, 0], 4.45, 5.6))
            self.add(T(ttl, 17, INK, BOLD).move_to([cx, 1.95, 0]), M(sub, 13, MUTED).move_to([cx, 1.62, 0]))
            c2p, axes = make_plot_axes(origin=(cx - 1.4, -2.4), width=3.35, height=3.4, xlim=xl, ylim=(0, yl[1]),
                                       xticks=[0, 0.5, 1.0], yticks=[0, 0.5, 1.0, 1.5, 2.0][: int(yl[1] / 0.5) + 1],
                                       x_label="rotation θ", y_label="P / P<sub>cr</sub>", tick_font=12, label_font=14,
                                       x_label_buff=0.42, y_label_buff=0.55)
            self.add(axes, dashed_segment(c2p, xl[0], 1.0, xl[1], 1.0, color=INK))
            self.add(Line(c2p(0, 0), c2p(0, min(yl[1], 1.0)), color=BLUE, stroke_width=4))
            ths = np.linspace(1e-3, xl[1], 200)
            perf = [c2p(t, Pf(t, 0.0)) for t in ths if 0 <= Pf(t, 0.0) <= yl[1]]
            self.add(VMobject(color=BLUE, stroke_width=4).set_points_smoothly(perf))
            imp_th = np.linspace(0.051, xl[1], 300)
            imp = [(t, Pf(t, 0.05)) for t in imp_th]
            imp = [c2p(t, p) for t, p in imp if 0 <= p <= yl[1]]
            self.add(VMobject(color=ORANGE, stroke_width=4).set_points_smoothly(imp))
            if "unstable" in ttl:
                pk = max(Pf(t, 0.05) for t in imp_th)
                tpk = imp_th[np.argmax([Pf(t, 0.05) for t in imp_th])]
                self.add(Dot(c2p(tpk, pk), radius=0.06, color=ROSE))
                self.add(M(f"limit point {pk:.2f} P<sub>cr</sub>\n(knock-down)", 13, ROSE).move_to(c2p(0.45, 0.35)))
        # snap-through: shallow two-bar arch, vertical load vs deflection w (h = 0.1, EA = 1, span 2)
        cx = 4.65
        self.add(rounded_panel([cx, -0.4, 0], 4.45, 5.6))
        self.add(T("snap-through", 17, INK, BOLD).move_to([cx, 1.95, 0]), M("shallow two-bar arch, apex load", 13, MUTED).move_to([cx, 1.62, 0]))
        h = 0.1
        L0 = np.hypot(1, h)
        ws = np.linspace(0, 2 * h, 300)
        P = np.array([2 * (L0 - np.hypot(1, h - w)) / L0 * (h - w) / np.hypot(1, h - w) for w in ws])
        Pm = P.max()
        # linearized buckling estimate at the undeformed state for this arch (vertical mode)
        c2p, axes = make_plot_axes(origin=(cx - 1.4, -2.4), width=3.35, height=3.4, xlim=(0, 2), ylim=(-1.1, 1.3),
                                   xticks=[0, 1, 2], yticks=[-1, 0, 1], x_label="apex deflection w / h",
                                   y_label="P / P<sub>max</sub>", tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.55)
        self.add(axes, dashed_segment(c2p, 0, 0, 2, 0, color=GRID))
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_smoothly([c2p(w / h, p / Pm) for w, p in zip(ws, P)]))
        i = np.argmax(P)
        self.add(Dot(c2p(ws[i] / h, 1.0), radius=0.06, color=ROSE))
        self.add(arrow(c2p(ws[i] / h, 1.0), c2p(1.93, 1.0), color=ROSE, stroke_width=3, tip_length=0.12))
        self.add(M("limit point: snaps\nto the inverted state", 13, ROSE).move_to(c2p(1.5, 0.62)))
        self.add(legend_block([legend_row(M("perfect structure", 14, INK), BLUE),
                               legend_row(M("imperfection θ<sub>0</sub> = 0.05", 14, INK), ORANGE),
                               legend_row(M("linear buckling load P<sub>cr</sub>", 14, INK), INK, dashed=True)],
                              [-2.3, -3.45, 0]).arrange(RIGHT, buff=0.5).move_to([0, -3.45, 0]))
        self.add(M("The linear eigenvalue gives only the bifurcation load P<sub>cr</sub>; imperfections and limit points decide the real capacity.", 14, MUTED).move_to([0, -3.85, 0]))


class LOBPCGLadder(Scene):
    def construct(self):
        self.camera.background_color = BG
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import lobpcg
        d = _column_data()  # K and Kσ of the 2 × 20 column on the free DOFs, from TopOpt.jl
        S = csr_matrix(d["K"] + 0.5 * float(d["lam"]) * d["Ks"])
        exact = np.sort(np.linalg.eigvalsh(S.toarray()))[:4]
        rng = np.random.default_rng(1)
        X = rng.standard_normal((S.shape[0], 4))
        diag = S.diagonal()
        Minv = spla.LinearOperator(S.shape, matvec=lambda x: x / diag if x.ndim == 1 else x / diag[:, None], dtype=float)
        _, _, hist, _ = lobpcg(S, X, M=Minv, largest=False, tol=1e-12, maxiter=60,
                               retLambdaHistory=True, retResidualNormsHistory=True)
        H = np.array(hist)
        self.add(header("LOBPCG: Ritz values descend to the eigenvalues",
                        "4 lowest eigenvalues of S = K + 0.5 λ<sub>cr</sub> K<sub>σ</sub>, Q4 column (2 × 20), Jacobi preconditioner (computed)"))
        self.add(rounded_panel([0, -0.45, 0], 12.8, 5.7))
        it = np.arange(len(H))
        ymax = 0.3; ymin = float(np.log10(exact.min())) - 0.3
        c2p, axes = make_plot_axes(origin=(-5.2, -2.6), width=7.5, height=4.3, xlim=(0, len(H) - 1),
                                   ylim=(ymin, ymax), xticks=list(range(0, len(H), 10)),
                                   yticks=[v for v in range(int(np.floor(ymin)) + 1, int(np.floor(ymax)) + 1)],
                                   ytick_labels=[("1" if v == 0 else "10" + str(v).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")))
                                                 for v in range(int(np.floor(ymin)) + 1, int(np.floor(ymax)) + 1)],
                                   x_label="iteration", y_label="Ritz value θ<sub>i</sub> (log)", tick_font=13, label_font=16)
        self.add(axes)
        cols = [ROSE, ORANGE, BLUE, TEAL]
        for k in range(4):
            self.add(VMobject(color=cols[k], stroke_width=3.5).set_points_as_corners(
                [c2p(i, np.log10(max(H[i, k], 10 ** ymin))) for i in it]))
            self.add(dashed_segment(c2p, 0, np.log10(exact[k]), len(H) - 1, np.log10(exact[k]), color=cols[k]))
        xe = len(H) - 1
        self.add(M("λ<sub>1</sub>", 15, cols[0]).next_to(c2p(xe, np.log10(exact[0])), RIGHT, buff=0.1),
                 M("λ<sub>2</sub>", 15, cols[1]).next_to(c2p(xe, np.log10(exact[1])), RIGHT, buff=0.1),
                 M(f"λ<sub>3</sub> ≈ λ<sub>4</sub> (curves overlap)", 14, cols[3]).next_to(c2p(xe, np.log10(exact[3])), RIGHT, buff=0.1))
        self.add(VGroup(M("solid: Ritz values per iteration", 14, INK), M("dashed: exact eigenvalues", 14, INK), M("(dense solver)", 14, INK),
                        M("iteration limit 60; the lowest value", 14, MUTED),
                        M("converges last, after a plateau,", 14, MUTED),
                        M("near iteration 50", 14, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.3, 1.4, 0]))


class FiberGeometricStiffness(Scene):
    """Schematic: a pre-stressed fiber that rotates by theta is stretched at
    second order by theta^2/2, so the stress does work sigma theta^2/2."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Where the continuum geometric stiffness comes from",
                        "a material fiber carrying stress σ rotates by θ (schematic; the strain values are exact)"))
        self.add(rounded_panel([-3.3, -0.45, 0], 6.4, 5.7), rounded_panel([3.3, -0.45, 0], 6.4, 5.7))
        self.add(T("rotation stretches the fiber at second order", 15, INK, BOLD).move_to([-3.3, 1.95, 0]))
        o = np.array([-5.6, -1.2, 0])
        L, th = 4.0, 0.42
        self.add(Line(o, o + RIGHT * L, color=MUTED, stroke_width=6))
        self.add(Line(o + RIGHT * L, o + RIGHT * L + UP * L * th, color=ORANGE, stroke_width=3))
        tip = o + L * np.array([1, th, 0])
        self.add(Line(o, tip, color=BLUE, stroke_width=6))
        self.add(Dot(o, radius=0.07, color=INK))
        self.add(Arc(radius=1.3, start_angle=0, angle=np.arctan(th), arc_center=o, color=INK, stroke_width=2))
        self.add(M("θ", 16, INK).move_to(o + 1.55 * np.array([np.cos(th / 2), np.sin(th / 2), 0])))
        self.add(M("L", 15, MUTED).move_to(o + RIGHT * L / 2 + DOWN * 0.3))
        self.add(M("u<sub>2</sub> = θ x", 15, ORANGE).next_to(o + RIGHT * L + UP * L * th / 2, RIGHT, buff=0.1))
        for p, d in ((o, LEFT), (tip, np.array([1, th, 0]) / np.hypot(1, th))):
            self.add(arrow(p, p + 0.7 * d, color=ROSE, stroke_width=3.5, tip_length=0.13))
        self.add(M("σ", 16, ROSE, BOLD).move_to(tip + np.array([0.75, 0.55, 0])))
        self.add(VGroup(
            M("new length L√(1 + θ²) ≈ L(1 + θ²/2)", 14, INK),
            M("Green strain E<sub>11</sub> = u<sub>1,1</sub> + ½(u<sub>1,1</sub>² + u<sub>2,1</sub>²) = θ²/2", 14, INK),
            M("work of the existing stress: σ θ²/2 per unit volume", 14, ROSE, BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.3, -2.45, 0]))
        self.add(T("same term for every displacement component", 15, INK, BOLD).move_to([3.3, 1.95, 0]))
        self.add(VGroup(
            M("The nonlinear part of the Green strain is", 14, INK),
            M("½ ∂<sub>i</sub>u<sub>a</sub> ∂<sub>j</sub>u<sub>a</sub>   (sum over a = 1, 2)", 15, INK, BOLD),
            M("so the stress σ<sub>ij</sub> does the work", 14, INK),
            M("½ σ<sub>ij</sub> ∂<sub>i</sub>u<sub>a</sub> ∂<sub>j</sub>u<sub>a</sub>", 15, INK, BOLD),
            M("Each component u<sub>a</sub> enters with the same weight σ<sub>ij</sub>", 14, INK),
            M("and components never mix (δ<sub>ab</sub>). With u<sub>a</sub> = Σ N<sub>A</sub>u<sub>Aa</sub>:", 14, INK),
            M("K<sub>σ,(A,a),(B,b)</sub> = ∫ ∂<sub>i</sub>N<sub>A</sub> σ<sub>ij</sub> ∂<sub>j</sub>N<sub>B</sub> dΩ · δ<sub>ab</sub>", 16, BLUE, BOLD),
            M("i.e. K<sub>σ</sub> = H ⊗ I<sub>2</sub> with H = ∫ ∇Nᵀ σ ∇N dΩ", 14, INK),
            M("compression (σ &lt; 0) makes the work negative: softening", 14, ROSE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([3.3, -0.55, 0]))


def _bcspec():
    return _json("bcspec.json")


class BCSpectrum(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _bcspec()
        full, red, mK = d["full"], d["red"], d["mK"]
        self.add(header("Boundary conditions add artificial eigenvalues",
                        f"clamped 4 × 12 Q4 column, S = K + cK<sub>σ</sub> at c = 0.5 λ<sub>cr</sub>; meandiag on K, zerodiag on K<sub>σ</sub> (computed)"))
        self.add(rounded_panel([0, -0.45, 0], 13.2, 5.7))
        lo, hi = -4, 1
        c2p, ax = make_plot_axes(origin=(-5.6, -2.3), width=6.9, height=3.9, xlim=(0, len(full) + 1), ylim=(lo, hi),
                                 xticks=[1, 40, 80, 120], yticks=[-4, -3, -2, -1, 0, 1],
                                 ytick_labels=["10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1", "10"],
                                 x_label="eigenvalue index (sorted)", y_label="eigenvalue of S",
                                 tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.7)
        self.add(ax)
        art = np.isclose(full, mK, rtol=1e-9)
        for i, v in enumerate(full):
            self.add(Dot(c2p(i + 1, np.log10(v)), radius=0.045, color=ROSE if art[i] else "#94A3B8"))
        pos = np.where(~art)[0]
        for i, v in zip(pos, red):
            self.add(Circle(radius=0.07, color=BLUE, stroke_width=1.5).move_to(c2p(i + 1, np.log10(v))))
        self.add(DashedLine(c2p(0, np.log10(mK)), c2p(len(full) + 1, np.log10(mK)), color=ROSE, stroke_width=1.5))
        self.add(M(f"m<sub>K</sub> = mean |K<sub>ii</sub>| = {mK:.3f}", 13, ROSE).move_to(c2p(25, np.log10(mK) + 0.25)))
        self.add(legend_block([legend_row(M(f"full matrix, {len(full)} DOFs", 13, INK), "#94A3B8"),
                               legend_row(M(f"of which artificial (= m<sub>K</sub>): {int(art.sum())}", 13, INK), ROSE),
                               legend_row(M(f"reduced free-DOF matrix, {len(red)} DOFs (circles)", 13, INK), BLUE)], [4.0, 1.3, 0]))
        self.add(VGroup(
            M(f"The {d['nfixed']} clamped DOFs add exactly {int(art.sum())}", 13, INK),
            M("eigenvalues equal to m<sub>K</sub>; all others", 13, INK),
            M("coincide. They sit inside the physical", 13, INK),
            M("spectrum, so size cannot reveal them.", 13, INK),
            M(f"log det S<sub>full</sub> − log det S<sub>red</sub> = {d['logdet_full'] - d['logdet_red']:.3f}", 13, BLUE, BOLD),
            M(f"= {d['nfixed']} · log m<sub>K</sub>: a design-dependent", 13, BLUE),
            M("term in a full-matrix log-det barrier.", 13, BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.0, -1.3, 0]))


class SpuriousEigenmodesStatic(Storyboard, SpuriousEigenmodes):
    story_cols = 2
    story_font_floor = 26
