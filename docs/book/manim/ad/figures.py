"""Static figures for "Automatic Differentiation" (ad.qmd).

The gradient-check figure is computed: it differentiates the compliance of a
20 x 10 SIMP cantilever (NumPy reference in ../simp88.py) with the adjoint
formula and compares it with finite differences.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def node(center, lines, width=2.5, height=1.25, fill=PANEL, stroke=PANEL_STROKE):
    bg = rounded_panel(center, width, height, fill=fill, stroke=stroke, radius=0.16)
    txt = VGroup(*lines).arrange(DOWN, buff=0.1).move_to([center[0], center[1], 0])
    return VGroup(bg, txt)


class ComputationalGraph(Scene):
    def construct(self):
        self.camera.background_color = BG
        x = 2.0
        a, b = x ** 2, np.sin(x)
        fval = a * b
        fbar = 1.0
        abar, bbar = b * fbar, a * fbar
        xa, xb = 2 * x * abar, np.cos(x) * bbar
        xbar = xa + xb
        self.add(header("Forward and reverse mode on the same function",
                        "f(x) = x² sin x at x = 2. "
                        "<span foreground='#2563EB'>Blue: values, left to right.</span> "
                        "<span foreground='#EA580C'>Orange: cotangents, right to left.</span>"))
        px, pa, pb, pf = (-5.0, 0.2), (-0.6, 1.8), (-0.6, -1.4), (4.2, 0.2)
        nx = node(px, [M("x", 24, INK, BOLD), M("x = 2", 18, BLUE), M(f"x̄ = {xbar:.4f}", 18, ORANGE, BOLD)],
                  width=2.5, height=1.45, fill=AMBER_BG, stroke=AMBER_STROKE)
        na = node(pa, [M("a = x²", 22, INK, BOLD), M(f"a = {a:.4f}", 18, BLUE), M(f"ā = ∂f/∂a = {abar:.4f}", 18, ORANGE)],
                  width=3.0, height=1.45)
        nb = node(pb, [M("b = sin x", 22, INK, BOLD), M(f"b = {b:.4f}", 18, BLUE), M(f"b̄ = ∂f/∂b = {bbar:.4f}", 18, ORANGE)],
                  width=3.0, height=1.45)
        nf = node(pf, [M("f = a·b", 22, INK, BOLD), M(f"f = {fval:.4f}", 18, BLUE), M("f̄ = 1  (seed)", 18, ORANGE)],
                  width=2.7, height=1.45)
        self.add(nx, na, nb, nf)

        def edge(p, q, shift, color, label, lpos):
            p = np.array([p[0], p[1], 0]) + shift
            q = np.array([q[0], q[1], 0]) + shift
            ar = arrow(p, q, color, 4, 0.16)
            self.add(ar, M(label, 16, color).move_to(ar.point_from_proportion(0.5) + lpos))

        # forward edges (blue) and reverse edges (orange), each with its local partial
        up, dn = np.array([0, 0.14, 0]), np.array([0, -0.14, 0])
        edge((-3.75, 0.65), (-2.1, 1.7), up, BLUE, "square", np.array([-0.35, 0.3, 0]))
        edge((-2.1, 1.5), (-3.75, 0.45), dn, ORANGE, f"× ∂a/∂x = 2x = {2 * x:.0f}", np.array([0.75, -0.42, 0]))
        edge((-3.75, -0.25), (-2.1, -1.3), dn, BLUE, "sin", np.array([-0.4, -0.3, 0]))
        edge((-2.1, -1.1), (-3.75, -0.05), up, ORANGE, f"× ∂b/∂x = cos x = {np.cos(x):.4f}", np.array([1.05, 0.42, 0]))
        edge((0.9, 1.7), (2.85, 0.65), up, BLUE, "multiply", np.array([0.3, 0.3, 0]))
        edge((2.85, 0.45), (0.9, 1.5), dn, ORANGE, f"× ∂f/∂a = b = {b:.4f}", np.array([-0.45, -0.45, 0]))
        edge((0.9, -1.3), (2.85, -0.25), dn, BLUE, "multiply", np.array([0.3, -0.3, 0]))
        edge((2.85, -0.05), (0.9, -1.1), up, ORANGE, f"× ∂f/∂b = a = {a:.0f}", np.array([-0.35, 0.45, 0]))

        box_c = (0, -3.05)
        self.add(rounded_panel(box_c, 12.6, 1.25, fill=AMBER_BG, stroke=AMBER_STROKE))
        self.add(VGroup(
            M(f"x feeds two operations, so its cotangent is the <b>sum</b> of both paths:  "
              f"x̄ = 2x·ā + cos x·b̄ = {xa:.4f} + ({xb:.4f}) = <b>{xbar:.4f}</b>", 17, INK),
            M("Forward mode with a dual number gives the same 1.9726. With many inputs, one reverse sweep "
              "gives ∂f/∂x<sub>i</sub> for all of them.", 15, MUTED),
        ).arrange(DOWN, buff=0.12).move_to([box_c[0], box_c[1], 0]))


def jac_grid(center, m, n, size, hl_col=None, hl_row=None, color=BLUE):
    g = VGroup()
    cx, cy = center
    for i in range(m):
        for j in range(n):
            on = (hl_col is not None and j == hl_col) or (hl_row is not None and i == hl_row)
            sq = Square(side_length=size, stroke_color=GRID, stroke_width=1.2,
                        fill_color=color if on else PANEL, fill_opacity=0.85 if on else 1)
            sq.move_to([cx + (j - (n - 1) / 2) * size, cy + ((m - 1) / 2 - i) * size, 0])
            g.add(sq)
    return g


class JacobianColumnsRows(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Which mode fills the Jacobian faster?",
                        "J = ∂y/∂x is m × n. Here m = 3 outputs and n = 14 inputs."))
        m, n, s = 3, 14, 0.36
        for cy, kind, color, hl, title, sub in [
            (1.15, "fwd", BLUE, dict(hl_col=4), "Forward mode: one column per pass",
             "seed a direction ẋ = e<sub>j</sub>, get J ẋ (a JVP).  n = 14 passes for the full J."),
            (-1.65, "rev", ORANGE, dict(hl_row=0), "Reverse mode: one row per pass",
             "seed a cotangent ȳ = e<sub>i</sub>, get J<sup>T</sup>ȳ (a VJP).  m = 3 passes for the full J."),
        ]:
            grid = jac_grid((-1.2, cy), m, n, s, color=color, **hl)
            self.add(grid)
            self.add(M("J", 26, INK, BOLD).next_to(grid, LEFT, buff=0.3))
            self.add(M(f"<b>{title}</b>", 20, color).move_to([-1.2, cy + 1.0, 0]))
            self.add(M(sub, 16, MUTED).move_to([-1.2, cy - 0.85, 0]))
        pc = (4.85, -0.25)
        self.add(rounded_panel(pc, 3.6, 4.6, fill=GREEN_BG, stroke=GREEN_STROKE))
        self.add(VGroup(
            M("<b>Topology optimization</b>", 19, GREEN),
            M("m = 1 to 3 responses", 17, INK),
            M("(compliance, volume, …)", 15, MUTED),
            M("n = 10⁴ to 10⁶ densities", 17, INK),
            M("forward: n passes", 17, BLUE),
            M("reverse: m passes", 17, ORANGE),
            M("→ reverse mode,", 17, INK, BOLD),
            M("i.e. the adjoint method", 17, INK, BOLD),
        ).arrange(DOWN, buff=0.16).move_to([pc[0], pc[1], 0]))
        self.add(M("Forward mode wins when inputs are few: the scalar penalty g(ρ) (one input), "
                   "or a constitutive law at one quadrature point.", 16, MUTED)
                 .move_to([0, -3.55, 0]))


def gradient_check_data():
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from simp88 import element_stiffness, _edof, _filter_matrix, cantilever_bc

    nelx, nely, p, emin = 20, 10, 3.0, 1e-9
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(F.size), fixed)
    H, Hs = _filter_matrix(nelx, nely, 1.5)

    def comp(x):
        xp = (H @ x) / Hs
        E = emin + xp ** p * (1 - emin)
        K = sp.coo_matrix(((KE.ravel()[None] * E[:, None]).ravel(), (iK, jK)), shape=(F.size,) * 2).tocsc()
        U = np.zeros(F.size)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof])
        dc = -p * (1 - emin) * xp ** (p - 1) * ce
        return float((E * ce).sum()), H.T @ (dc / Hs)

    rng = np.random.default_rng(1)
    x = 0.3 + 0.4 * rng.random(nelx * nely)
    d = rng.standard_normal(x.size)
    d /= np.linalg.norm(d)
    c, g = comp(x)
    exact = g @ d
    hs = 10.0 ** -np.arange(1, 12.01, 0.5)
    cen, fwd = [], []
    for h in hs:
        cp, cm = comp(x + h * d)[0], comp(x - h * d)[0]
        cen.append(abs((cp - cm) / (2 * h) - exact) / abs(exact))
        fwd.append(abs((cp - c) / h - exact) / abs(exact))
    return hs, np.array(cen), np.array(fwd), c, exact


class GradientCheck(Scene):
    def construct(self):
        self.camera.background_color = BG
        hs, cen, fwd, c, exact = gradient_check_data()
        self.add(header("A gradient check on a real compliance",
                        f"20×10 SIMP cantilever, random densities, random unit direction d.  "
                        f"Adjoint: ∇c·d = {exact:.4f}"))
        lx = lambda h: np.log10(h)
        ly = lambda e: np.log10(max(e, 1e-16))
        c2p, ax = make_plot_axes((-5.6, -2.55), 8.0, 4.9, (-12, -1), (-10, 1),
                                 list(range(-12, 0)), list(range(-10, 1, 2)),
                                 [f"1e{k}" if k % 2 == 0 else None for k in range(-12, 0)],
                                 [f"1e{k}" for k in range(-10, 1, 2)],
                                 x_label="step h", y_label="relative error", y_label_buff=0.95)
        self.add(ax)
        for err, col in [(fwd, ORANGE), (cen, BLUE)]:
            pts = [c2p(lx(h), ly(e)) for h, e in zip(hs, err)]
            self.add(VMobject(color=col, stroke_width=3.6).set_points_as_corners(pts))
            for q in pts:
                self.add(Dot(q, color=col, radius=0.05))
        # slope guides anchored on the data
        def guide(h0, e0, slope, h1, label, off):
            p0 = c2p(lx(h0), ly(e0))
            p1 = c2p(lx(h1), ly(e0) + slope * (lx(h1) - lx(h0)))
            seg = DashedLine(p0, p1, color=MUTED, stroke_width=2, dash_length=0.08)
            lab = M(label, 16, MUTED).move_to((p0 + p1) / 2 + off)
            self.add(seg, VGroup(BackgroundRectangle(lab, color=BG, fill_opacity=0.9, buff=0.04), lab).set_z_index(5))
        guide(1e-1, cen[0] * 3, 2, 1e-3, "slope 2", np.array([0.62, -0.32, 0]))
        guide(1e-1, fwd[0] * 3, 1, 1e-4, "slope 1", np.array([-0.3, 0.42, 0]))
        i9 = int(np.argmin(np.abs(hs - 1e-9)))
        guide(1e-7, cen[i9 - 4] * 0.3, -1, 1e-11, "slope −1", np.array([-0.5, -0.42, 0]))
        ib = int(np.argmin(cen))
        pb = c2p(lx(hs[ib]), ly(cen[ib]))
        self.add(Circle(radius=0.16, color=GREEN, stroke_width=3).move_to(pb))
        self.add(M(f"best central: {cen[ib]:.0e} at h = {hs[ib]:.0e}", 16, GREEN).move_to(pb + np.array([0.3, -0.42, 0])))
        self.add(legend_block([legend_row("central (J(x+hd) − J(x−hd)) / 2h", BLUE, font_size=16),
                               legend_row("forward (J(x+hd) − J(x)) / h", ORANGE, font_size=16)], (-1.2, 2.2)))
        pc = (5.0, -0.3)
        self.add(rounded_panel(pc, 3.7, 5.2))
        self.add(VGroup(
            M("<b>Reading the V</b>", 19),
            M("right arm: truncation", 16, INK), M("error ∝ h² (central) or h", 15, MUTED),
            M("left arm: round-off", 16, INK), M("error ∝ noise / h", 15, MUTED),
            M("the noise in J comes from the", 16, INK), M("sparse solve: about 200 ε<sub>mach</sub>", 15, MUTED),
            M("(read off the left arm)", 15, MUTED),
            M("so the best h is ≈ 1e-4 here,", 16, GREEN), M("not ε<sub>mach</sub><sup>1/3</sup> ≈ 6e-6", 16, GREEN),
            M("a bug shows as a floor", 16, ROSE), M("at 1e-3 or worse for all h", 15, ROSE),
        ).arrange(DOWN, buff=0.1).move_to([pc[0], pc[1], 0]))
