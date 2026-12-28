"""Static figures for "Mathematical Background" (primer.qmd).

Every curve is computed from the matrices and functions named in the figure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def to_scene(center, scale):
    cx, cy = center

    def f(v):
        return np.array([cx + scale * v[0], cy + scale * v[1], 0.0])

    return f


def clipped_polylines(pts, half, color, width=3.0, center=(0, 0), scale=1.0):
    """Polylines through data points `pts` (N x 2), keeping only |x|,|y| <= half."""
    f = to_scene(center, scale)
    inside = (np.abs(pts[:, 0]) <= half) & (np.abs(pts[:, 1]) <= half)
    out = VGroup()
    run = []
    for p, ok in zip(pts, inside):
        if ok:
            run.append(f(p))
        elif len(run) > 1:
            out.add(VMobject(color=color, stroke_width=width).set_points_as_corners(run))
            run = []
        else:
            run = []
    if len(run) > 1:
        out.add(VMobject(color=color, stroke_width=width).set_points_as_corners(run))
    return out


def vec_arrow(f, v, color, width=5):
    return arrow(f((0, 0)), f(v), color=color, stroke_width=width, tip_length=0.16)


def frame_box(center, half, scale):
    s = 2 * half * scale
    return Square(side_length=s, stroke_color=PANEL_STROKE, stroke_width=1.5, fill_color=PANEL,
                  fill_opacity=1).move_to([center[0], center[1], 0])


class QuadraticForms(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Quadratic forms: bowl, trough, saddle",
                        "Contours of v<sup>T</sup>Av for three symmetric 2×2 matrices with the same eigenvectors (rotated 30°)"))
        Q = rot(30)
        e1, e2 = Q[:, 0], Q[:, 1]
        cases = [
            ((3.0, 1.0), "Positive definite", "λ = 3 and 1: every v ≠ 0 stores energy",
             "a supported structure"),
            ((2.0, 0.0), "Positive semidefinite", "λ = 2 and 0: zero along e<sub>2</sub>",
             "no supports: rigid-body motion is free"),
            ((2.0, -1.0), "Indefinite", "λ = 2 and −1: both signs occur",
             "past the buckling load"),
        ]
        half, scale = 2.0, 1.0
        xs = [-4.65, 0.0, 4.65]
        levels = [0.5, 1.5, 3.0, 5.0]
        t = np.linspace(0, 2 * np.pi, 400)
        s = np.linspace(-3.0, 3.0, 400)
        for (l1, l2), title, sub, note, cx in [(c[0], c[1], c[2], c[3], x) for c, x in zip(cases, xs)]:
            center = (cx, 0.15)
            f = to_scene(center, scale)
            self.add(frame_box(center, half, scale))
            for c in levels:
                col = interpolate_color(ManimColor("#93C5FD"), ManimColor(BLUE), c / 5)
                if l2 > 0:
                    pts = np.outer(np.sqrt(c / l1) * np.cos(t), e1) + np.outer(np.sqrt(c / l2) * np.sin(t), e2)
                    self.add(clipped_polylines(pts, half, col, 3, center, scale))
                elif l2 == 0:
                    for sign in (1, -1):
                        pts = np.outer(np.full_like(s, sign * np.sqrt(c / l1)), e1) + np.outer(s, e2)
                        self.add(clipped_polylines(pts, half, col, 3, center, scale))
                else:
                    for sign in (1, -1):
                        pts = (np.outer(sign * np.sqrt(c / l1) * np.cosh(s), e1)
                               + np.outer(np.sqrt(c / -l2) * np.sinh(s), e2))
                        self.add(clipped_polylines(pts, half, col, 3, center, scale))
                        colm = interpolate_color(ManimColor("#FDBA74"), ManimColor(ORANGE), c / 5)
                        pts = (np.outer(np.sqrt(c / l1) * np.sinh(s), e1)
                               + np.outer(sign * np.sqrt(c / -l2) * np.cosh(s), e2))
                        self.add(clipped_polylines(pts, half, colm, 3, center, scale))
            if l2 < 0:
                r = np.linspace(-3, 3, 50)
                for d in (np.sqrt(-l2) * e1 + np.sqrt(l1) * e2, np.sqrt(-l2) * e1 - np.sqrt(l1) * e2):
                    d = d / np.linalg.norm(d)
                    pts = np.outer(r, d)
                    seg = clipped_polylines(pts, half, MUTED, 1.6, center, scale)
                    for m in seg:
                        self.add(DashedVMobject(m, num_dashes=18, dashed_ratio=0.5))
            if l2 == 0:
                pts = np.outer(s, e2)
                for m in clipped_polylines(pts, half, MUTED, 1.6, center, scale):
                    self.add(DashedVMobject(m, num_dashes=18, dashed_ratio=0.5))
            self.add(vec_arrow(f, 1.3 * e1, INK, 4.5), vec_arrow(f, 1.3 * e2, INK, 4.5))
            self.add(M("e<sub>1</sub>", 18).move_to(f(1.58 * e1)), M("e<sub>2</sub>", 18).move_to(f(1.6 * e2)))
            self.add(T(title, 21, INK, BOLD).move_to([cx, -2.25, 0]))
            self.add(M(sub, 16, MUTED).move_to([cx, -2.62, 0]))
            self.add(M("<i>" + note + "</i>", 16, MUTED).move_to([cx, -2.95, 0]))
        leg = VGroup(legend_row("v<sup>T</sup>Av = 0.5, 1.5, 3, 5", BLUE, font_size=16),
                     legend_row("v<sup>T</sup>Av = −0.5, …, −5", ORANGE, font_size=16),
                     legend_row("zero level", MUTED, dashed=True, font_size=16)).arrange(RIGHT, buff=0.6)
        leg.move_to([0, -3.55, 0])
        self.add(leg)


class EigenEllipse(Scene):
    def construct(self):
        self.camera.background_color = BG
        Q = rot(25)
        lam = np.array([2.5, 0.8])
        A = Q @ np.diag(lam) @ Q.T
        self.add(header("Eigenvalues are stretch factors",
                        "A = [[2.21, 0.65], [0.65, 1.09]] maps the unit circle to an ellipse; its eigenvalues are 2.5 and 0.8"))
        center, scale, half = (-3.7, -0.45), 0.95, 2.7
        f = to_scene(center, scale)
        self.add(frame_box(center, half, scale))
        t = np.linspace(0, 2 * np.pi, 300)
        circ = np.stack([np.cos(t), np.sin(t)], 1)
        self.add(DashedVMobject(VMobject(color=MUTED, stroke_width=2.2).set_points_as_corners([f(p) for p in circ]),
                                num_dashes=50, dashed_ratio=0.5))
        ell = circ @ A.T
        self.add(VMobject(color=INK, stroke_width=3.4).set_points_as_corners([f(p) for p in ell]))
        e1, e2 = Q[:, 0], Q[:, 1]
        self.add(vec_arrow(f, lam[0] * e1, BLUE, 6), vec_arrow(f, lam[1] * e2, ORANGE, 6))
        self.add(M("Ae<sub>1</sub> = 2.5 e<sub>1</sub>", 18, BLUE).move_to(f(lam[0] * e1 + np.array([-0.4, 0.38]))))
        self.add(M("Ae<sub>2</sub> = 0.8 e<sub>2</sub>", 18, ORANGE).move_to(f(lam[1] * e2 + np.array([-0.95, 0.3]))))
        v = np.array([np.cos(np.deg2rad(-35)), np.sin(np.deg2rad(-35))])
        Av = A @ v
        self.add(vec_arrow(f, v, TEAL, 4), vec_arrow(f, Av, PURPLE, 4))
        self.add(M("v", 18, TEAL).move_to(f(1.1 * v + np.array([-0.1, -0.22]))),
                 M("Av", 18, PURPLE).move_to(f(Av + np.array([0.35, -0.1]))))
        self.add(M("A general v is turned as well as stretched;\nan eigenvector is only stretched.", 16, MUTED)
                 .move_to([center[0], -3.6, 0]))
        self.add(M("dashed: unit circle", 16, MUTED).move_to(f(np.array([-1.55, -2.35]))),
                 M("solid: its image under A", 16, INK).move_to(f(np.array([1.2, -2.35]))))

        th = np.linspace(0, np.pi, 300)
        R = np.array([np.array([np.cos(a), np.sin(a)]) @ A @ np.array([np.cos(a), np.sin(a)]) for a in th])
        c2p, ax = make_plot_axes((0.9, -2.3), 5.4, 4.3, (0, 180), (0, 3), [0, 45, 90, 135, 180], [0, 0.8, 1.5, 2.5, 3],
                                 ["0°", "45°", "90°", "135°", "180°"], ["0", "0.8", "1.5", "2.5", "3"],
                                 x_label="direction θ of v = (cos θ, sin θ)", y_label="R(v) = v<sup>T</sup>Av / v<sup>T</sup>v")
        self.add(ax)
        for y, col, lab in [(2.5, BLUE, "λ<sub>max</sub> = 2.5"), (0.8, ORANGE, "λ<sub>min</sub> = 0.8")]:
            self.add(dashed_segment(c2p, 0, y, 180, y, col))
            self.add(M(lab, 17, col).move_to(c2p(158, y) + np.array([0, 0.26 if y > 2 else -0.26, 0])))
        self.add(VMobject(color=INK, stroke_width=3.6).set_points_as_corners(
            [c2p(np.rad2deg(a), r) for a, r in zip(th, R)]))
        self.add(Dot(c2p(25, 2.5), color=BLUE, radius=0.07), Dot(c2p(115, 0.8), color=ORANGE, radius=0.07))
        self.add(M("e<sub>1</sub> at 25°", 16, BLUE).move_to(c2p(25, 2.5) + np.array([0.15, 0.3, 0])))
        self.add(M("e<sub>2</sub> at 115°", 16, ORANGE).move_to(c2p(115, 0.8) + np.array([0, -0.3, 0])))
        self.add(M("R(v) is stationary exactly at the eigenvectors;\n"
                   "κ(A) = 2.5 / 0.8 = 3.1 is the ratio of its extremes.", 16, MUTED).move_to([3.6, -3.55, 0]))


class SVDGeometry(Scene):
    def construct(self):
        self.camera.background_color = BG
        F = np.array([[1.3, 0.9], [-0.2, 0.7]])
        U, S, Vt = np.linalg.svd(F)
        if np.linalg.det(U) < 0:
            U[:, 1] *= -1
            Vt[1, :] *= -1
        assert np.allclose(U @ np.diag(S) @ Vt, F)
        self.add(header("The SVD: rotate, stretch, rotate",
                        f"F = [[1.3, 0.9], [−0.2, 0.7]] = U S V<sup>T</sup> with σ<sub>1</sub> = {S[0]:.2f}, "
                        f"σ<sub>2</sub> = {S[1]:.2f}"))
        v1, v2 = Vt[0], Vt[1]
        maps = [np.eye(2), Vt, np.diag(S) @ Vt, F]
        titles = ["x on the unit circle", "V<sup>T</sup>x: rotate", "S V<sup>T</sup>x: stretch the axes",
                  "U S V<sup>T</sup>x = Fx: rotate"]
        subs = ["v<sub>1</sub>, v<sub>2</sub>: right singular vectors", "v<sub>1</sub> → e<sub>1</sub>, v<sub>2</sub> → e<sub>2</sub>",
                f"by σ<sub>1</sub> = {S[0]:.2f} and σ<sub>2</sub> = {S[1]:.2f}",
                "σ<sub>1</sub>u<sub>1</sub>, σ<sub>2</sub>u<sub>2</sub>: semi-axes"]
        t = np.linspace(0, 2 * np.pi, 300)
        circ = np.stack([np.cos(t), np.sin(t)], 1)
        mark = np.array([np.cos(np.deg2rad(160)), np.sin(np.deg2rad(160))])
        xs = [-5.4, -1.8, 1.8, 5.4]
        half, scale = 1.75, 0.92
        for i, (Mx, cx) in enumerate(zip(maps, xs)):
            center = (cx, 0.3)
            f = to_scene(center, scale)
            self.add(frame_box(center, half, scale))
            pts = circ @ Mx.T
            shape = VMobject(color=INK, stroke_width=3.2, fill_color="#DBEAFE", fill_opacity=0.6)
            shape.set_points_as_corners([f(p) for p in pts])
            self.add(shape)
            self.add(vec_arrow(f, Mx @ v1, BLUE, 5), vec_arrow(f, Mx @ v2, ORANGE, 5))
            self.add(Dot(f(Mx @ mark), color=ROSE, radius=0.08))
            self.add(M(titles[i], 18, INK, BOLD).move_to([cx, -1.65, 0]))
            self.add(M(subs[i], 15, MUTED).move_to([cx, -2.0, 0]))
            if i < 3:
                self.add(arrow([cx + 1.62, 0.3, 0], [cx + 1.98, 0.3, 0], MUTED, 3, 0.12))
        self.add(legend_block([legend_row("image of v<sub>1</sub>", BLUE, font_size=16),
                               legend_row("image of v<sub>2</sub>", ORANGE, font_size=16)], (-3.6, -2.9)))
        self.add(M("● a marked point, to follow the rotation", 16, ROSE).move_to([1.2, -2.75, 0]))
        self.add(M("The singular values are the square roots of the eigenvalues of F<sup>T</sup>F; "
                   "for a symmetric positive-definite matrix they are its eigenvalues.", 16, MUTED).move_to([0, -3.45, 0]))


class NormBalls(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("p-norms: unit balls and the road to the maximum",
                        "Left: the set ‖v‖<sub>p</sub> ≤ 1 in 2D.  Right: ‖v‖<sub>p</sub> for five element stresses as p grows"))
        center, scale, half = (-3.6, -0.3), 1.45, 1.45
        f = to_scene(center, scale)
        self.add(frame_box(center, half, scale))
        self.add(Line(f((-1.35, 0)), f((1.35, 0)), color=GRID, stroke_width=1.5),
                 Line(f((0, -1.35)), f((0, 1.35)), color=GRID, stroke_width=1.5))
        self.add(M("v<sub>1</sub>", 16, MUTED).next_to(f((1.35, 0)), DOWN, buff=0.08),
                 M("v<sub>2</sub>", 16, MUTED).next_to(f((0, 1.35)), LEFT, buff=0.08),
                 T("1", 16, MUTED).move_to(f((1.0, 0)) + np.array([0.12, -0.2, 0])),
                 T("1", 16, MUTED).move_to(f((0, 1.0)) + np.array([-0.2, 0.12, 0])))
        t = np.linspace(0, 2 * np.pi, 600)
        rows = []
        for p, col in [(1, ROSE), (2, BLUE), (4, TEAL), (np.inf, ORANGE)]:
            c, s = np.cos(t), np.sin(t)
            if np.isinf(p):
                n = np.maximum(np.abs(c), np.abs(s))
            else:
                n = (np.abs(c) ** p + np.abs(s) ** p) ** (1 / p)
            pts = np.stack([c / n, s / n], 1)
            self.add(VMobject(color=col, stroke_width=3.6).set_points_as_corners([f(q) for q in pts]))
            rows.append(legend_row("p = ∞" if np.isinf(p) else f"p = {p}", col, font_size=17))
        self.add(legend_block(rows, (-3.6, -3.2)).arrange(RIGHT, buff=0.4).move_to([-3.6, -3.25, 0]))

        sig = np.array([1.0, 0.9, 0.7, 0.5, 0.3])
        ps = np.linspace(1, 30, 300)
        vals = [(np.sum(sig ** p)) ** (1 / p) for p in ps]
        c2p, ax = make_plot_axes((1.0, -2.4), 5.4, 4.4, (1, 30), (0, 3.5), [1, 5, 10, 20, 30], [0, 1, 2, 3],
                                 x_label="exponent p", y_label="‖σ‖<sub>p</sub>")
        self.add(ax)
        self.add(dashed_segment(c2p, 1, 1, 30, 1, ORANGE))
        self.add(M("max σ<sub>i</sub> = 1", 17, ORANGE).move_to(c2p(24, 1) + np.array([0, -0.3, 0])))
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners([c2p(p, v) for p, v in zip(ps, vals)]))
        for p in (1, 8, 30):
            v = (np.sum(sig ** p)) ** (1 / p)
            self.add(Dot(c2p(p, v), color=BLUE, radius=0.06))
            self.add(T(f"{v:.2f}", 16, BLUE).move_to(c2p(p, v) + np.array([0.3 if p < 30 else -0.05, 0.28, 0])))
        self.add(VGroup(
            M("For $\\sigma = (1,\\ 0.9,\\ 0.7,\\ 0.5,\\ 0.3)$: $\\|\\sigma\\|_p \\ge \\max_i \\sigma_i$ for every $p$,", 16, MUTED),
            M("so a p-norm stress aggregate overestimates the peak.", 16, MUTED),
        ).arrange(DOWN, buff=0.1).move_to([3.7, -3.45, 0]))


class Convexity(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Convex and nonconvex functions",
                        "Convex: every chord lies above the graph, so any local minimum is global"))
        f1 = lambda x: 0.5 * x ** 2 + 0.4
        f2 = lambda x: 0.35 * x ** 4 - 1.1 * x ** 2 + 0.3 * x + 1.9
        for cx, func, title, a, b, ok in [(-3.6, f1, "Convex: f(x) = x²/2 + 0.4", -1.6, 1.0, True),
                                         (3.6, f2, "Nonconvex: two local minima", -1.6, 0.85, False)]:
            c2p, ax = make_plot_axes((cx - 2.35, -2.2), 5.0, 4.2, (-2.2, 2.2), (0, 3.5), [-2, -1, 0, 1, 2], [0, 1, 2, 3],
                                     x_label="x", y_label="f(x)")
            self.add(ax)
            self.add(plot_curve(c2p, func, (-2.2, 2.2) if ok else (-2.05, 1.95), INK))
            chord = Line(c2p(a, func(a)), c2p(b, func(b)), color=GREEN if ok else ROSE, stroke_width=3.6)
            self.add(chord, Dot(c2p(a, func(a)), color=chord.get_color(), radius=0.07),
                     Dot(c2p(b, func(b)), color=chord.get_color(), radius=0.07))
            self.add(T(title, 20, INK, BOLD).move_to([cx, 2.3, 0]))
            if ok:
                self.add(Dot(c2p(0, func(0)), color=BLUE, radius=0.08))
                self.add(M("unique minimum", 16, BLUE).move_to(c2p(0, func(0)) + np.array([0, -0.32, 0])))
                self.add(M("chord above the graph", 16, GREEN).move_to(c2p(-0.3, 2.1)))
            else:
                xs = np.linspace(-2, 2, 4001)
                ys = func(xs)
                mins = [i for i in range(1, len(xs) - 1) if ys[i] < ys[i - 1] and ys[i] < ys[i + 1]]
                gi = min(mins, key=lambda i: ys[i])
                for i in mins:
                    col = BLUE if i == gi else AMBER
                    lab = "global minimum" if i == gi else "local minimum"
                    self.add(Dot(c2p(xs[i], ys[i]), color=col, radius=0.08))
                    self.add(M(lab, 16, col).move_to(c2p(xs[i], ys[i]) + np.array([0, -0.32, 0])))
                self.add(M("the graph rises above\nthe red chord here", 15, ROSE).move_to(c2p(0.15, 2.45)))
        self.add(M("A descent method started near the right-hand minimum stops there: "
                   "the reason SIMP results depend on the starting design.", 16, MUTED).move_to([0, -3.45, 0]))


class DivergenceTheorem(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The divergence theorem",
                        "Field q = (x, y)/2 has ∇·q = 1 everywhere, so the outflow through the boundary equals the area"))
        center, scale = (-3.3, -0.45), 1.15
        f = to_scene(center, scale)
        th = np.linspace(0, 2 * np.pi, 721)
        r = 1.6 + 0.3 * np.cos(3 * th) + 0.12 * np.sin(2 * th)
        bd = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        region = VMobject(color=INK, stroke_width=3, fill_color="#EFF6FF", fill_opacity=1)
        region.set_points_as_corners([f(p) for p in bd])
        self.add(region)
        q = lambda p: 0.5 * np.asarray(p)
        for x in np.arange(-2.5, 2.6, 0.5):
            for y in np.arange(-2.5, 2.6, 0.5):
                p = np.array([x, y])
                if np.hypot(x, y) < 0.2 or np.hypot(x, y) > 2.7 or not (-3.7 < f(1.2 * p)[1] < 2.45):
                    continue
                self.add(arrow(f(p), f(p + 0.4 * q(p)), "#94A3B8", 2.2, 0.09))
        for k in range(0, 720, 48):
            p = bd[k]
            dp = bd[k + 1] - bd[k - 1]
            n = np.array([dp[1], -dp[0]])
            n /= np.linalg.norm(n)
            flux = q(p) @ n
            self.add(arrow(f(p), f(p + 0.55 * n), ORANGE, 3.6, 0.12))
            self.add(Dot(f(p), color=interpolate_color(ManimColor("#FED7AA"), ManimColor(ROSE), min(flux / 1.1, 1)),
                         radius=0.07))
        # numerical check
        x, y = bd[:-1, 0], bd[:-1, 1]
        dx, dy = np.diff(bd[:, 0]), np.diff(bd[:, 1])
        area = 0.5 * np.sum(x * dy - y * dx)
        xm, ym = 0.5 * (bd[:-1, 0] + bd[1:, 0]), 0.5 * (bd[:-1, 1] + bd[1:, 1])
        flux = np.sum(0.5 * xm * dy - 0.5 * ym * dx)
        panel_c = (3.85, 0.35)
        self.add(rounded_panel(panel_c, 5.4, 4.4))
        lines = VGroup(
            M(r"$\int_\Omega \nabla\cdot q\,d\Omega = \int_{\partial\Omega} q\cdot n\,ds$", 22, INK, BOLD),
            M("produced inside  =  flowing out", 18, MUTED),
            M(f"left: 1 × area = {area:.3f}", 19, BLUE),
            M(f"right: Σ q·n Δs = {flux:.3f}", 19, ORANGE),
            M("n: <b>outward</b> unit normal (orange)", 17, INK),
            M("dots: local outflow q·n, darker = more", 17, INK),
            M("gray: the field q", 17, MUTED),
        ).arrange(DOWN, buff=0.22).move_to([panel_c[0], panel_c[1], 0])
        self.add(lines)
        self.add(M("With q = v k∇T the same identity is integration\n"
                   "by parts; its boundary term is where Neumann\n"
                   "conditions enter the weak form.", 16, MUTED)
                 .move_to([3.85, -2.85, 0]))
