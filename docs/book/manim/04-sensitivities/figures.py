"""Static figures and one looping animation for Chapter 8, "Sensitivities"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def flow_box(center, lines, width, height, fill=PANEL, stroke=PANEL_STROKE, radius=0.14):
    bg = rounded_panel(center, width, height, fill=fill, stroke=stroke, radius=radius)
    txt = VGroup(*lines).arrange(DOWN, buff=0.08).move_to(center)
    return VGroup(bg, txt)


def matrix_block(center, width, height, cols, rows, fill="#EFF6FF", stroke="#93C5FD", col_fills=None):
    g = VGroup()
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=fill,
        fill_opacity=1,
        stroke_color=stroke,
        stroke_width=1.8,
    ).move_to([center[0], center[1], 0])
    g.add(rect)
    if col_fills is not None:
        cw = width / cols
        for c, col in enumerate(col_fills):
            g.add(
                Rectangle(
                    width=cw,
                    height=height,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([center[0] - width / 2 + (c + 0.5) * cw, center[1], 0])
            )
    for c in range(1, cols):
        x = center[0] - width / 2 + c * width / cols
        g.add(Line([x, center[1] - height / 2, 0], [x, center[1] + height / 2, 0], color=stroke, stroke_width=1.0))
    for r in range(1, rows):
        y = center[1] - height / 2 + r * height / rows
        g.add(Line([center[0] - width / 2, y, 0], [center[0] + width / 2, y, 0], color=stroke, stroke_width=1.0))
    return g


# ---------------------------------------------------------------------------
# 2. Finite differences versus the adjoint method
# ---------------------------------------------------------------------------


class AdjointWorkflow(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three ways to get dJ/dρ: cost in linear solves",
            "n design variables, m responses (objective and constraints); one forward solve K u = f is always needed",
        )
        specs = [
            (-4.75, "Finite differences", ORANGE, ["perturb each ρₑ by h and re-solve", "one-sided: 1 + n solves in total", "central: 1 + 2n solves in total", "approximate (truncation and roundoff)"], "∝ n, inexact"),
            (0.0, "Direct (forward) sensitivities", PURPLE, ["for each ρₑ solve", "K (du/dρₑ) = −(∂K/∂ρₑ) u", "1 + n solves in total, same K", "exact; good when n is small"], "∝ n, exact"),
            (4.75, "Adjoint", BLUE, ["for each response solve", "Kᵀλ = ∂J/∂u", "1 + m solves in total", "compliance: λ = u, no extra solve"], "∝ m, exact"),
        ]
        out = VGroup()
        for cx, t, col, lines, cost in specs:
            out.add(rounded_panel([cx, -0.45, 0], 4.5, 4.9))
            out.add(T(t, 18, col, BOLD).move_to([cx, 1.6, 0]))
            body = VGroup(*[T(l, 15, INK if i % 2 else MUTED) for i, l in enumerate(lines)]).arrange(DOWN, buff=0.28).move_to([cx, -0.15, 0])
            out.add(body)
            box = RoundedRectangle(width=3.0, height=0.6, corner_radius=0.12, stroke_color=col, fill_color=PANEL, fill_opacity=1).move_to([cx, -2.2, 0])
            out.add(box, T(cost, 17, col, BOLD).move_to(box))
        foot = T("Topology optimization has n ~ 10⁴–10⁷ and m ~ 1–10: the adjoint method is the only practical choice.", 15, INK).move_to([0, -3.25, 0])
        self.add(head, out, foot)



# ---------------------------------------------------------------------------
# Computed figures (TopOpt.jl data from sens_topopt.jl, read by sens_data.py)
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import sens_data as SD  # noqa: E402
from plotkit import colorbar, field_image, polyline  # noqa: E402


def _node_xy(img, nelx, nely, ix, iy):
    w, h = img.width, img.height
    c = img.get_center()
    return np.array([c[0] - w / 2 + ix / nelx * w, c[1] + h / 2 - iy / nely * h, 0.0])


def _load_arrow(p, color=ORANGE, length=0.55, up=False):
    s = p + (np.array([0, -length, 0]) if up else np.array([0, length, 0]))
    return Arrow(s, p, buff=0, color=color, stroke_width=5, tip_length=0.16, max_tip_length_to_length_ratio=0.4)


def _wall(img, height):
    c = img.get_center(); x = c[0] - img.width / 2
    g = VGroup(Line([x, c[1] - height / 2, 0], [x, c[1] + height / 2, 0], color=INK, stroke_width=3))
    for k in range(7):
        y = c[1] - height / 2 + (k + 0.5) * height / 7
        g.add(Line([x, y, 0], [x - 0.14, y - 0.12, 0], color=INK, stroke_width=1.6))
    return g


class AdjointMeaning(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = SD.adjoint_meaning()
        nelx, nely = d["nelx"], d["nely"]
        self.add(header("The adjoint is a displacement under a virtual load",
                        "solid cantilever; J = downward deflection at the top of mid-span (computed)"))
        w = 4.15
        xs = [-4.55, 0.0, 4.55]
        y0 = 0.55
        p1 = field_image(d["eu"], w, (xs[0], y0), log=True, vmin=np.log10(d["eu"].max()) - 3, vmax=np.log10(d["eu"].max()))
        p2 = field_image(d["el"], w, (xs[1], y0), log=True, vmin=np.log10(d["el"].max()) - 3, vmax=np.log10(d["el"].max()))
        sv = d["sens"]
        sl = np.sign(sv) * np.log10(1 + np.abs(sv) / np.abs(sv).max() * 1e3) / 3
        p3 = field_image(sl, w, (xs[2], y0), cmap="div", vmax=1)
        self.add(p1, p2, p3)
        for p in (p1, p2, p3):
            self.add(_wall(p[0], p[0].height + 0.2))
        a1 = _load_arrow(_node_xy(p1[0], nelx, nely, nelx, nely // 2) + np.array([0.12, 0, 0]), ORANGE)
        a2 = _load_arrow(_node_xy(p2[0], nelx, nely, nelx // 2, 0), PURPLE)
        self.add(a1, a2)
        self.add(M("real load f", 16, ORANGE).next_to(p1[0], UP, buff=0.1).align_to(a1, RIGHT).shift(LEFT * 0.18))
        self.add(M("unit virtual load", 16, PURPLE).next_to(a2, RIGHT, buff=0.08))
        titles = ["forward:  K u = f", "adjoint:  K λ = ∂J/∂u", "overlap:  dJ/dρ<sub>e</sub> = −g′ λ<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub>"]
        subs = ["energy u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub> (log, 3 decades)", "energy λ<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>λ<sub>e</sub> (log, 3 decades)", "blue: material reduces J   orange: increases J"]
        for x, t, s in zip(xs, titles, subs):
            self.add(M(t, 19, INK).move_to([x, y0 + 1.75, 0]))
            self.add(M(s, 15, MUTED).move_to([x, y0 - 1.0, 0]))
        self.add(colorbar((xs[0], y0 - 1.5), 2.2, "low", "high"))
        self.add(colorbar((xs[1], y0 - 1.5), 2.2, "low", "high"))
        self.add(colorbar((xs[2], y0 - 1.5), 2.2, "−", "+", cmap="div", title="signed log scale"))
        # the element used for the finite-difference check (column nelx/4, row nely/2 - 1 from the bottom)
        im3 = p3[0]
        cw, ch = im3.width / nelx, im3.height / nely
        ec = im3.get_corner(DL) + np.array([(nelx // 4 + 0.5) * cw, (nely - 1 - nely // 2 + 0.5) * ch, 0])
        self.add(Square(side_length=max(cw, ch) * 1.6, color=INK, stroke_width=2.2).move_to(ec))
        self.add(M("checked element", 13, INK).next_to(ec, RIGHT, buff=0.14))
        self.add(M("g′ = dg/dρ: slope of the stiffness interpolation", 13, MUTED).move_to([xs[2], y0 + 1.38, 0]))
        rows = VGroup(
            M("λ is the deflected shape under a unit force at the point where J is measured (Maxwell–Betti).", 17, INK),
            M("An element matters for J where the real load strains it <i>and</i> the virtual load strains it.", 17, INK),
            M(f"Check on the boxed element: adjoint dJ/dρ<sub>e</sub> = {d['adj']:.5f}, finite difference = {d['fd']:.5f}.", 17, MUTED),
        ).arrange(DOWN, buff=0.14).move_to([0, -2.45, 0])
        self.add(rows)


class ComplianceEnergy(Scene):
    def construct(self):
        self.camera.background_color = BG
        hist, info = SD.energy_history()
        self.add(header("Where the compliance gradient is large",
                        "|∂c/∂ρ<sub>e</sub>| = g′(ρ<sub>e</sub>) u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub> (top, log scale) and density (bottom), SIMP on a 60 × 30 cantilever (computed)"))
        n = len(hist)
        w = 2.9
        xs = np.linspace(-5.0, 5.05, n)
        emax = max(h[2].max() for h in hist)
        for x, (it, xg, en, c) in zip(xs, hist):
            lab = "final" if it == hist[-1][0] else ("start, ρ = 0.5" if it == 0 else f"iteration {it}")
            self.add(M(f"{lab}   c = {c:.1f}", 17, INK).move_to([x, 2.25, 0]))
            pe = field_image(en, w, (x, 1.1), log=True, vmin=np.log10(emax) - 4, vmax=np.log10(emax))
            pd = field_image(xg, w, (x, -0.65), cmap="density", vmin=0, vmax=1)
            self.add(pe, pd, _wall(pe[0], pe[0].height + 0.12), _wall(pd[0], pd[0].height + 0.12))
            if it == 0:
                ny, nx = en.shape
                a = _load_arrow(_node_xy(pe[0], nx, ny, nx, ny // 2) + np.array([0.1, 0, 0]), ORANGE, length=0.5)
                self.add(a, M("load", 14, ORANGE).next_to(a, LEFT, buff=0.06))
                self.add(M("clamped", 14, INK).rotate(PI / 2).next_to(pe[0], LEFT, buff=0.2))
        self.add(colorbar((-2.6, -1.85), 2.4, "10<sup>−4</sup> max", "max", title="|∂c/∂ρ<sub>e</sub>|"))
        self.add(colorbar((2.6, -1.85), 2.4, "ρ = 0", "1", cmap="density", title="density"))
        rows = VGroup(
            M("At the uniform start the gradient is the beam's energy field: peaks at the clamped corners, a valley along the neutral axis.", 16, INK),
            M("∂c/∂ρ<sub>e</sub> ≤ 0 everywhere: more material never hurts compliance. Later, the gradient is uniform along the bars.", 16, INK),
            M("Material leaves low-energy elements only because the volume constraint charges a price λ per unit volume.", 16, INK),
        ).arrange(DOWN, buff=0.12).move_to([0, -2.95, 0])
        self.add(rows)


class SelfWeightSplit(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = SD.selfweight_split()
        self.add(header("Self-weight: material adds stiffness and load",
                        "solid cantilever under its own weight only, penalized body load f<sub>e</sub> = g(ρ<sub>e</sub>) f<sub>e</sub><sup>0</sup> (computed)"))
        w = 4.15
        xs = [-4.55, 0.0, 4.55]
        y0 = 0.7
        net = d["net"]
        p1 = field_image(d["stiff"], w, (xs[0], y0), log=True, vmin=np.log10(d["stiff"].max()) - 3, vmax=np.log10(d["stiff"].max()))
        p2 = field_image(d["load"], w, (xs[1], y0), log=True, vmin=np.log10(d["load"].max()) - 3, vmax=np.log10(d["load"].max()))
        sgn = np.sign(net) * np.log10(1 + np.abs(net) / np.abs(net).max() * 1e3) / 3
        p3 = field_image(sgn, w, (xs[2], y0), cmap="div", vmax=1)
        self.add(p1, p2, p3)
        for p in (p1, p2, p3):
            self.add(_wall(p[0], p[0].height + 0.2))
        titles = ["stiffness term  u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub>", "load term  2 f<sub>e</sub><sup>0T</sup>u<sub>e</sub>", "net  ∂c/∂ρ<sub>e</sub> = g′(2f<sub>e</sub><sup>0T</sup>u<sub>e</sub> − u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub>)"]
        subs = ["adding material stiffens (lowers c)", "adding material adds weight (raises c)", "blue: helps   orange: hurts"]
        for x, t, s in zip(xs, titles, subs):
            self.add(M(t, 17, INK).move_to([x, y0 + 1.35, 0]))
            self.add(M(s, 15, MUTED).move_to([x, y0 - 1.0, 0]))
        self.add(colorbar((xs[0], y0 - 1.62), 2.2, "low", "high", title="log scale, 3 decades"))
        self.add(colorbar((xs[1], y0 - 1.62), 2.2, "low", "high", title="log scale, 3 decades"))
        self.add(colorbar((xs[2], y0 - 1.62), 2.2, "−", "+", cmap="div", title="signed log scale"))
        # gravity: the only load
        for p in (p1, p2, p3):
            im = p[0]
            for k in range(2 if p is p1 else 0, 5):
                x = im.get_left()[0] + (k + 0.5) * im.width / 5
                top = im.get_top()[1]
                self.add(Arrow([x, top + 0.42, 0], [x, top + 0.06, 0], buff=0, color=MUTED, stroke_width=3,
                               tip_length=0.11, max_tip_length_to_length_ratio=0.4))
        self.add(M("own weight", 14, MUTED).next_to(p1[0], UP, buff=0.14).align_to(p1[0], LEFT).shift(RIGHT * 0.05))
        # the element used for the finite-difference check (column nelx-3, row nely/2 - 1 from the bottom)
        ny, nx = net.shape
        im3 = p3[0]
        cw, ch = im3.width / nx, im3.height / ny
        ec = im3.get_corner(DL) + np.array([(nx - 3 + 0.5) * cw, (ny - 1 - ny // 2 + 0.5) * ch, 0])
        self.add(Square(side_length=max(cw, ch) * 1.6, color=INK, stroke_width=2.2).move_to(ec))
        self.add(M("checked element", 13, INK).next_to(ec, LEFT, buff=0.16))
        rows = VGroup(
            M(f"Under self-weight alone, {100 * d['frac_pos']:.0f}% of the elements have ∂c/∂ρ<sub>e</sub> &gt; 0: away from the root,", 16, INK),
            M("extra material adds more weight than stiffness, so removing it <i>lowers</i> c even with no volume limit.", 16, INK),
            M("With a fixed load, ∂c/∂ρ<sub>e</sub> ≤ 0 everywhere and this never happens.", 16, INK),
            M(f"Check on the boxed element: formula {d['adj']:,.0f}, finite difference {d['fd']:,.0f}.", 16, MUTED),
        ).arrange(DOWN, buff=0.13).move_to([0, -2.75, 0])
        self.add(rows)


class AdjointGraph(Scene):
    """Forward values and backward cotangents of the two-spring example."""

    def construct(self):
        self.camera.background_color = BG
        rho = np.array([0.5, 0.8]); k = rho ** 3
        K = np.array([[k[0] + k[1], -k[1]], [-k[1], k[1]]]); F = np.array([0.0, 1.0])
        u = np.linalg.solve(K, F); c = F @ u
        lam = np.linalg.solve(K.T, F)
        du = np.array([u[0], u[1] - u[0]]); dl = np.array([lam[0], lam[1] - lam[0]])
        kbar = -du * dl
        rbar = kbar * 3 * rho ** 2
        self.add(header("Reverse mode through a linear solve is the adjoint method",
                        "two springs in series, k<sub>e</sub> = ρ<sub>e</sub><sup>3</sup>, unit load at the free end: forward values (blue), cotangents (orange)"))
        xs = [-5.3, -2.0, 1.5, 5.0]
        names = ["ρ", "k = g(ρ)", "u = K(k)⁻¹F", "c = Fᵀu"]
        fwd = [f"({rho[0]:.1f}, {rho[1]:.1f})", f"({k[0]:.3f}, {k[1]:.3f})", f"({u[0]:.3f}, {u[1]:.3f})", f"{c:.3f}"]
        bwd = [f"ρ̄ = ({rbar[0]:.2f}, {rbar[1]:.3f})", f"k̄ = ({kbar[0]:.2f}, {kbar[1]:.3f})", f"ū = ∂c/∂u = (0, 1)", "c̄ = 1  (seed)"]
        rules = ["ρ̄ₑ = g′(ρₑ) k̄ₑ", "k̄ₑ = −λₑᵀ(∂Kₑ/∂kₑ)uₑ", "solve Kᵀλ = ū\nλ = (%.3f, %.3f)" % (lam[0], lam[1]), "ū = c̄ F"]
        for x, nm, fv, bv in zip(xs, names, fwd, bwd):
            self.add(RoundedRectangle(width=2.75, height=1.05, corner_radius=0.14, fill_color="#EFF6FF", fill_opacity=1, stroke_color=BLUE).move_to([x, 1.1, 0]))
            self.add(T(nm, 19, INK, BOLD).move_to([x, 1.3, 0]), T(fv, 17, BLUE).move_to([x, 0.88, 0]))
            self.add(RoundedRectangle(width=2.75, height=0.8, corner_radius=0.14, fill_color=AMBER_BG, fill_opacity=1, stroke_color=ORANGE).move_to([x, -1.05, 0]))
            self.add(T(bv, 16, ORANGE).move_to([x, -1.05, 0]))
        for a, b in zip(xs[:-1], xs[1:]):
            self.add(arrow([a + 1.4, 1.1, 0], [b - 1.4, 1.1, 0], BLUE, 4))
            self.add(arrow([b - 1.4, -1.05, 0], [a + 1.4, -1.05, 0], ORANGE, 4))
        labs = [["ρ̄ₑ = g′(ρₑ) k̄ₑ"], ["solve Kᵀλ = ū:  λ = (%.3f, %.3f)" % (lam[0], lam[1]), "k̄ₑ = −λₑᵀ(∂Kₑ/∂kₑ)uₑ"], ["ū = c̄ F"]]
        for (a, b), r in zip(zip(xs[:-1], xs[1:]), labs):
            self.add(VGroup(*[T(line, 16, ORANGE) for line in r]).arrange(DOWN, buff=0.12).move_to([(a + b) / 2, -0.03, 0]))
        exact = -3 * rho ** -4
        rows = VGroup(
            M("Read the orange row right to left: each node maps the incoming cotangent through the transpose of its local derivative.", 17, INK),
            M("The node <b>u = K⁻¹F</b> is where the adjoint equation appears: its pullback is one solve with Kᵀ.", 17, INK),
            M("Here λ = u because c = F<sup>T</sup>u makes the adjoint load ū equal to F: compliance is self-adjoint.", 16, INK),
            M(f"Result ρ̄ = ({rbar[0]:.3f}, {rbar[1]:.4f}) equals the exact gradient −3ρ<sub>e</sub><sup>−4</sup> = ({exact[0]:.3f}, {exact[1]:.4f}).", 17, MUTED),
        ).arrange(DOWN, buff=0.14).move_to([0, -2.95, 0])
        self.add(rows)
        self.add(T("forward pass", 16, BLUE, BOLD).move_to([-5.3, 2.05, 0]), T("reverse pass", 16, ORANGE, BOLD).move_to([-5.3, -1.75, 0]))
        # schematic of the two springs: wall, spring 1, node 1, spring 2, node 2, load
        def _spring(x0, x1, y, n=6, amp=0.09):
            xs_ = np.linspace(x0, x1, 2 * n + 3)
            pts = [[xs_[0], y, 0]] + [[xx, y + (amp if k % 2 else -amp), 0] for k, xx in enumerate(xs_[1:-1])] + [[xs_[-1], y, 0]]
            return VMobject(stroke_color=INK, stroke_width=2).set_points_as_corners(pts)
        ys, x0 = 2.05, 0.2
        sch = VGroup(Line([x0, ys - 0.22, 0], [x0, ys + 0.22, 0], color=INK, stroke_width=5),
                     _spring(x0, x0 + 1.3, ys), Dot([x0 + 1.3, ys, 0], radius=0.06, color=INK),
                     _spring(x0 + 1.3, x0 + 2.6, ys), Dot([x0 + 2.6, ys, 0], radius=0.06, color=INK),
                     arrow([x0 + 2.65, ys, 0], [x0 + 3.3, ys, 0], color=ORANGE, stroke_width=3, tip_length=0.12))
        sch.add(M("k<sub>1</sub>", 14, INK).move_to([x0 + 0.65, ys + 0.3, 0]), M("k<sub>2</sub>", 14, INK).move_to([x0 + 1.95, ys + 0.3, 0]),
                M("u<sub>1</sub>", 14, INK).move_to([x0 + 1.3, ys - 0.3, 0]), M("u<sub>2</sub>", 14, INK).move_to([x0 + 2.6, ys - 0.3, 0]),
                M("F = 1", 14, ORANGE).move_to([x0 + 3.65, ys, 0]))
        self.add(sch)


class ImplicitFunction(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The implicit-function theorem",
                        "one spring, k(ρ) = ρ<sup>3</sup>, unit load: the equilibrium set R(ρ, u) = ρ<sup>3</sup>u − 1 = 0 (computed)"))
        c2p, ax = make_plot_axes((-5.6, -2.2), 6.0, 4.4, (0.4, 1.05), (0, 12), [0.4, 0.6, 0.8, 1.0], [0, 4, 8, 12],
                                 x_label="design ρ", y_label="displacement u")
        self.add(ax)
        rr = np.linspace(0.45, 1.05, 200)
        self.add(polyline(c2p, rr, 1 / rr ** 3, BLUE, 4))
        r0 = 0.6; u0 = 1 / r0 ** 3; s = -3 * u0 / r0
        t = np.linspace(r0 - 0.12, r0 + 0.13, 2)
        self.add(polyline(c2p, t, u0 + s * (t - r0), ORANGE, 3.2, dashed=True))
        self.add(Dot(c2p(r0, u0), radius=0.08, color=INK))
        plab = M(f"ρ = {r0:g}, u = 1/ρ³ = {u0:.2f}", 15, INK).move_to(c2p(0.8, 5.6))
        self.add(plab, arrow(plab.get_left() + LEFT * 0.05, c2p(r0, u0) + np.array([0.12, 0.06, 0]), color=INK, stroke_width=2, tip_length=0.1))
        self.add(M("R(ρ, u) = 0", 18, BLUE).move_to(c2p(0.93, 2.4)))
        self.add(VGroup(M("dashed: tangent, slope", 16, ORANGE), M("du/dρ = −(∂R/∂u)⁻¹ ∂R/∂ρ", 16, ORANGE),
                        M(f"∂R/∂u = ρ³ = {r0**3:.3f},  ∂R/∂ρ = 3ρ²u = {3*r0**2*u0:.2f}", 15, ORANGE),
                        M(f"so du/dρ = −{3*r0**2*u0:.2f}/{r0**3:.3f} = −3u/ρ = {s:.2f}", 16, ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c2p(0.82, 9.6)))
        txt = VGroup(
            M("<b>No algorithm in the derivative.</b>", 19, INK),
            M("Along the curve R(ρ, u(ρ)) = 0, so", 17, INK),
            M("∂R/∂u · du/dρ + ∂R/∂ρ = 0.", 17, INK),
            M("The slope needs only the equation,", 17, INK),
            M("not how u was computed (LU, CG, …).", 17, INK),
            M("For K(ρ)u = f this is", 17, INK),
            M("K du/dρ = −(∂K/∂ρ)u: the direct method.", 17, INK),
            M("Its transpose is the adjoint solve.", 17, INK),
            M("Differentiating the CG iterations instead", 17, MUTED),
            M("would store every iterate and inherit", 17, MUTED),
            M("the stopping error of the solver.", 17, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([3.6, -0.15, 0])
        self.add(rounded_panel([3.6, -0.15, 0], 5.6, 5.0), txt)


class GradientCost(Scene):
    def construct(self):
        import json
        self.camera.background_color = BG
        rows = json.load(open(Path(__file__).resolve().parent / "gradcost.json"))
        n = np.array([r[0] for r in rows], float)
        fwd, adj, dr, fd = (np.array([r[k] for r in rows]) for k in (1, 2, 3, 4))
        self.add(header("Measured cost of one compliance gradient",
                        "TopOpt.jl (Cholesky, Zygote) on cantilever meshes from 50 to 51 200 elements; one CPU core (computed)"))
        lx = np.log10(n); xl = (1.5, 5.0)
        ys = [fwd, fwd + adj, fwd + dr, fwd + fd]
        ylo = np.floor(np.log10(min(y.min() for y in ys))); yhi = np.ceil(np.log10(max(y.max() for y in ys)))
        c2p, ax = make_plot_axes((-5.3, -2.3), 7.4, 4.6, xl, (ylo, yhi), [2, 3, 4, 5], list(range(int(ylo), int(yhi) + 1)),
                                 xtick_labels=["10²", "10³", "10⁴", "10⁵"],
                                 ytick_labels=["10" + str(k).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")) for k in range(int(ylo), int(yhi) + 1)],
                                 x_label="number of design variables n", y_label="seconds per gradient")
        self.add(ax)
        specs = [(fwd + fd, ORANGE, "finite differences (n refactorizations)"),
                 (fwd + dr, PURPLE, "direct method (n solves, one factorization)"),
                 (fwd + adj, BLUE, "adjoint (one solve)"),
                 (fwd, MUTED, "forward solve alone (under the adjoint line)")]
        for y, col, lab in specs[::-1]:  # forward solve first, so the adjoint is drawn over it
            self.add(polyline(c2p, lx, np.log10(y), col, 3.6, dashed=(col == MUTED)))
            # filled: every one of the n solves timed; hollow: extrapolated from a timed subset
            m_timed = {ORANGE: 60, PURPLE: 400}.get(col, np.inf)
            for nn, a, b in zip(n, lx, np.log10(y)):
                d_ = Dot(c2p(a, b), radius=0.065, color=col)
                if nn > m_timed:
                    d_.set_fill(BG, 1).set_stroke(col, 2.5)
                self.add(d_)
        leg = legend_block([legend_row(l, c, dashed=(c == MUTED)) for _, c, l in specs], (4.3, 1.3))
        self.add(leg)
        ratio = (fwd[-1] + fd[-1]) / (fwd[-1] + adj[-1])
        txt = VGroup(
            M(f"At n = {int(n[-1]):,}: adjoint {fwd[-1] + adj[-1]:.2f} s,", 17, INK),
            M(f"direct {fwd[-1] + dr[-1]:.0f} s, FD {fwd[-1] + fd[-1]:.0f} s", 17, INK),
            M(f"(FD is {ratio:,.0f}× the adjoint).", 17, INK),
            M("Filled dots: all n solves timed. Hollow dots:", 15, MUTED),
            M("extrapolated from timing 400 (direct)", 15, MUTED),
            M("or 60 (finite-difference) of the n solves.", 15, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.3, -1.3, 0])
        self.add(txt)


class LowRankLoads(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = SD.lowrank_loads()
        self.add(header("Three load cases, rank two",
                        "f₃ = 2 f₁, so F = [f₁ f₂ f₃] has two nonzero singular values (computed, 40 × 20 solid cantilever)"))
        c2p, ax = make_plot_axes((-5.6, -1.4), 4.2, 3.6, (0.4, 3.6), (0, 2.5), [1, 2, 3], [0, 1, 2],
                                 x_label="index i", y_label="singular value sᵢ")
        self.add(ax)
        for i, s in enumerate(d["S"]):
            self.add(Rectangle(width=0.6, height=max(c2p(0, s)[1] - c2p(0, 0)[1], 0.02), fill_color=BLUE if s > 1e-9 else GRID,
                               fill_opacity=1, stroke_width=0).move_to(c2p(i + 1, s / 2)))
            self.add(T(f"{s:.3f}", 15, INK).next_to(c2p(i + 1, s), UP, buff=0.08))
        tbl = VGroup()
        hdr = VGroup(*[M(h, 17, INK, BOLD) for h in ("load", "c from 3 solves", "c from r = 2 solves")]).arrange(RIGHT, buff=0.5)
        tbl.add(hdr)
        for i in range(3):
            row = VGroup(M(f"f<sub>{i + 1}</sub>", 17), M(f"{d['c_exact'][i]:.4f}", 17), M(f"{d['c_svd'][i]:.4f}", 17))
            for m, ref in zip(row, hdr):
                m.move_to([ref.get_center()[0], 0, 0])
            tbl.add(row)
        tbl.arrange(DOWN, buff=0.25)
        for r in tbl[1:]:
            for m, ref in zip(r, hdr):
                m.set_x(ref.get_center()[0])
        tbl.move_to([2.7, 0.8, 0])
        self.add(rounded_panel([2.7, 0.8, 0], 6.6, 2.6), tbl)
        # the three load cases on the clamped beam
        sw, sh = 1.45, 0.75
        for k, (x, lab) in enumerate(zip([1.0, 3.0, 5.0], ["f₁: tip", "f₂: top of mid-span", "f₃ = 2 f₁"])):
            r = Rectangle(width=sw, height=sh, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE, stroke_width=1.5).move_to([x, -1.5, 0])
            self.add(r, _wall(r, sh + 0.12))
            if k == 1:
                tip = r.get_top()
                a = _load_arrow(tip, ORANGE, length=0.45)
            else:
                tip = r.get_right()
                a = _load_arrow(tip + np.array([0.07, 0, 0]), ORANGE, length=0.45 if k == 0 else 0.9)
            self.add(a, M(lab, 15, INK).next_to(r, DOWN, buff=0.1))
        rows = VGroup(
            M("Solve K Q = U S for the r = 2 retained modes and form M = QᵀKQ (2 × 2);", 16, INK),
            M("then cᵢ = vᵢᵀ M vᵢ, with vᵢ the first r entries of row i of V.  c₃ = 4 c₁, as it must be, at no extra solve.", 16, INK),
            M(f"TopOpt.jl's MeanComplianceFun(method = :exact_svd) gives {d['mean']:.3f}, the mean of the three.", 16, MUTED),
        ).arrange(DOWN, buff=0.12).move_to([0, -3.25, 0])
        self.add(rows)


class HutchinsonProbes(Scene):
    """Running Hutchinson estimate of sum_i c_i and the probe sensitivity map."""

    def construct(self):
        self.camera.background_color = BG
        d = SD.hutchinson()
        tr = d["trace"]
        run_r = d["est"]["rademacher"]["running"]; run_g = d["est"]["gaussian"]["running"]
        N = len(run_r)
        self.add(header("Trace estimation with random probes",
                        f"24 load cases on a 40 × 20 solid cantilever: Σ c<sub>i</sub> = tr(FᵀK⁻¹F) = {tr:.0f}; each probe costs one solve (computed)"))
        c2p, ax = make_plot_axes((-5.8, -2.3), 5.9, 4.4, (0, np.log10(N)), (0, 2 * tr), [0, 1, 2], [0, tr, 2 * tr],
                                 xtick_labels=["1", "10", "100"], ytick_labels=["0", f"{tr:.0f}", f"{2 * tr:.0f}"],
                                 x_label="number of probes n<sub>v</sub> (log)", y_label="estimate of Σ cᵢ")
        self.add(ax)
        sr = d["sigma"]["rademacher"]
        kk = np.arange(1, N + 1)
        band_up = [c2p(np.log10(k), min(tr + sr / np.sqrt(k), 2 * tr)) for k in kk]
        band_lo = [c2p(np.log10(k), max(tr - sr / np.sqrt(k), 0)) for k in kk[::-1]]
        self.add(Polygon(*band_up, *band_lo, fill_color=BLUE, fill_opacity=0.12, stroke_width=0))
        self.add(DashedLine(c2p(0, tr), c2p(np.log10(N), tr), color=INK, stroke_width=2))
        self.add(M("exact", 15, INK).next_to(c2p(0.02, tr), UR, buff=0.05))
        self.add(legend_block([legend_row("Rademacher (±1) probes", BLUE), legend_row("Gaussian probes", ORANGE),
                               legend_row("±σ/√n<sub>v</sub> band (Rademacher)", "#93C5FD")], (3.9, -2.6)))
        k_t = ValueTracker(1)

        def curve(run, col):
            def f():
                k = int(k_t.get_value())
                ks = np.arange(1, k + 1)
                if k < 2:
                    return VGroup(Dot(c2p(0, min(run[0], 2 * tr)), radius=0.05, color=col))
                return polyline(c2p, np.log10(ks), np.clip(run[:k], 0, 2 * tr), col, 3)
            return always_redraw(f)

        self.add(curve(run_g, ORANGE), curve(run_r, BLUE))
        maps = d["maps"]; ex = d["exact_map"]
        vmax = np.abs(ex).max()
        w = 2.9  # images 1.45 tall, so the labels above them stay clear
        self.add(M("exact sensitivity Σᵢ ∂cᵢ/∂ρₑ (24 solves)", 16, INK).move_to([3.9, 2.42, 0]))
        self.add(field_image(-ex, w, (3.9, 1.48), log=True, vmin=np.log10(vmax) - 3, vmax=np.log10(vmax)))
        lab = M("probe estimate, n<sub>v</sub> = 1", 16, INK).move_to([3.9, 0.52, 0])
        self.add(lab)
        img = field_image(-maps[1], w, (3.9, -0.48), log=True, vmin=np.log10(vmax) - 3, vmax=np.log10(vmax))
        self.add(img)
        cnt = always_redraw(lambda: M(f"n<sub>v</sub> = {int(k_t.get_value())}", 20, BLUE, BOLD).move_to([-1.2, -1.6, 0]))
        self.add(cnt)
        note = M("each probe: one solve K z = F v, estimate zᵀK z", 15, MUTED).move_to([3.9, -1.52, 0])
        self.add(note)
        self.add(M("both maps: same log colour scale, 3 decades; dark = large", 15, MUTED).move_to([3.9, -1.85, 0]))
        self.wait(3.0)  # read the three panel labels before the sweep starts
        for target, nv in ((10, 10), (100, 100), (N, None)):
            self.play(k_t.animate.set_value(target), run_time=3.5 if target < N else 3.0, rate_func=linear)
            if nv is not None:
                newimg = field_image(-maps[nv], w, (3.9, -0.48), log=True, vmin=np.log10(vmax) - 3, vmax=np.log10(vmax))
                newlab = M(f"probe estimate, n<sub>v</sub> = {nv}", 16, INK).move_to(lab)
                # cross-fade: the panel is never empty
                cnt.suspend_updating()  # the counter is static while the right panel changes
                self.play(FadeOut(img), FadeOut(lab), FadeIn(newimg), FadeIn(newlab), run_time=0.8)
                cnt.resume_updating()
                img, lab = newimg, newlab
            self.wait(1.5)
        fin = M(f"after {N} probes: Rademacher {run_r[-1]:.0f}, Gaussian {run_g[-1]:.0f}; exact {tr:.0f}", 16, INK).move_to([-2.9, -3.55, 0])
        self.play(FadeIn(fin), run_time=0.6)
        self.wait(5.0)


class GradientCheck(Scene):
    """Directional finite-difference check of a TopOpt.jl gradient (gradcheck.csv from runs1.jl)."""

    def construct(self):
        self.camera.background_color = BG
        a = np.loadtxt(Path(__file__).resolve().parent / "gradcheck.csv", delimiter=",", skiprows=1)
        h, ec, ef = a[:, 0], a[:, 4], a[:, 5]
        self.add(header("Checking a TopOpt.jl gradient with finite differences",
                        "comp(filter(ρ)) on a 40 × 20 cantilever, random ρ and unit direction d; Zygote: ∇cᵀd = −1.24608 (computed)"))
        c2p, ax = make_plot_axes((-5.8, -2.45), 7.4, 4.8, (-11, -1), (-9, 1), list(range(-11, 0, 2)), [-8, -6, -4, -2, 0],
                                 xtick_labels=[f"10{s}" for s in ("⁻¹¹", "⁻⁹", "⁻⁷", "⁻⁵", "⁻³", "⁻¹")],
                                 ytick_labels=["10⁻⁸", "10⁻⁶", "10⁻⁴", "10⁻²", "1"],
                                 x_label="step h", y_label="relative error vs Zygote")
        self.add(ax)
        lh = np.log10(h)
        self.add(polyline(c2p, lh, np.log10(np.clip(ec, 1e-9, 10)), BLUE, 3.2), polyline(c2p, lh, np.log10(np.clip(ef, 1e-9, 10)), ORANGE, 3.2))
        for x, y, col in zip(lh, np.log10(ec), [BLUE] * len(lh)):
            self.add(Dot(c2p(x, y), radius=0.04, color=col))
        for x, y in zip(lh, np.log10(ef)):
            self.add(Dot(c2p(x, min(y, 1)), radius=0.04, color=ORANGE))
        ic = int(np.argmin(ec)); i_f = int(np.argmin(ef))
        for k, e, col in ((ic, ec, BLUE), (i_f, ef, ORANGE)):
            self.add(Circle(radius=0.13, color=col, stroke_width=2.5).move_to(c2p(lh[k], np.log10(e[k]))))
        # reference slopes next to the truncation branches
        ie = int(np.argmax(lh))
        xe = lh[ie]
        yc, yf = np.log10(ec[ie]), np.log10(ef[ie])
        self.add(DashedLine(c2p(xe - 1.25, yc - 0.7 - 2.5), c2p(xe, yc - 0.7), color=INK, stroke_width=2, dash_length=0.08))
        self.add(M("slope 2", 15, INK).next_to(c2p(xe - 1.0, yc - 0.7 - 2.3), RIGHT, buff=0.12))
        self.add(DashedLine(c2p(xe - 2.0, yf + 0.6 - 2.0), c2p(xe, yf + 0.6), color=INK, stroke_width=2, dash_length=0.08))
        self.add(M("slope 1", 15, INK).next_to(c2p(xe - 1.4, yf + 0.6 - 1.4), UL, buff=0.06))
        self.add(legend_block([legend_row("central difference", BLUE), legend_row("forward difference", ORANGE)], (4.3, 1.7)))
        lines = [M(f"circled: best central {ec[ic]:.1e} at h = {h[ic]:.1e},", 16, INK),
                 M(f"best forward {ef[i_f]:.1e} at h = {h[i_f]:.1e}", 16, INK),
                 M("Right of the minimum: truncation error,", 15, MUTED),
                 M("slope 2 (central) and 1 (forward), dashed.", 15, MUTED),
                 M("Left of it: round-off and solver noise", 15, MUTED),
                 M("in c (c ≈ 311) divided by h.", 15, MUTED)]
        self.add(VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([4.4, -0.6, 0]))
        self.add(VGroup(M("A correct gradient gives a V-shaped curve with a deep minimum (central: 10⁻⁷ to 10⁻⁸ at h ≈ 10⁻³ here);", 16, INK),
                        M("an error near 10⁻² at every h means a bug.", 16, INK)).arrange(DOWN, buff=0.08).move_to([0, -3.6, 0]))


# ---------------------------------------------------------------------------
# 2. Finite differences versus the adjoint method
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# One adjoint solve, three sensitivity routes (computed)
# ---------------------------------------------------------------------------


class SensitivityRoutesComputed(Scene):
    """Element, boundary and nodal compliance sensitivities from one FE solve on a SIMP design."""

    def construct(self):
        import topopt_simp  # noqa: E402
        from plotkit import field_rgb

        self.camera.background_color = BG
        nelx, nely, p, emin = 60, 30, 3.0, 1e-9
        _, _, info = topopt_simp.simp(nelx, nely, volfrac=0.5, maxit=120, return_info=True)
        xP = info["xPhys"]
        # u_e^T K_e^0 u_e from a TopOpt.jl solve (for compliance the adjoint is lambda = u)
        C, CE = topopt_simp.compliance([xP], nelx, nely, [topopt_simp.penalty_spec("power", p)], emin=emin)
        ce = CE[0][0]
        g_rho = p * xP ** (p - 1) * ce                                # -dc/drho_e
        G = lambda v: v.reshape(nelx, nely).T                         # (nely, nelx), row 0 = top
        rho = G(xP)
        # nodal level set phi = (nodal average of rho) - 0.5
        pad = np.pad(rho, 1, mode="edge")
        rn = 0.25 * (pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:])   # (nely+1, nelx+1)
        phi = rn - 0.5
        b = 0.1
        gq = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
        ga = -G(ce)                                                   # dc/dalpha_e for linear ersatz material
        dn = np.zeros_like(phi)
        for qy in gq:
            for qx in gq:
                N = {(0, 0): (1 - qx) * (1 - qy), (0, 1): qx * (1 - qy), (1, 0): (1 - qx) * qy, (1, 1): qx * qy}
                ph = sum(w * phi[dy:dy + nely, dx:dx + nelx] for (dy, dx), w in N.items())
                hp = 0.25 * (1 - np.tanh(ph / b) ** 2) / (2 * b)      # w_q * H_b'(phi_h)
                for (dy, dx), w in N.items():
                    dn[dy:dy + nely, dx:dx + nelx] += ga * hp * w
        self.add(header("One FE solve, three sensitivity routes",
                        "compliance of a 60×30 SIMP cantilever (TopOpt.jl); for compliance the adjoint is λ = u, so no extra solve (computed)"))
        W = 4.1
        YP = 0.55
        xs = (-4.5, 0.0, 4.5)
        # (1) element route
        lg = np.log10(np.maximum(g_rho, 1e-6))
        lo, hi = np.percentile(lg, 5), lg.max()
        self.add(field_image(G(lg), W, (xs[0], YP), cmap="seq", vmin=lo, vmax=hi, scale=8))
        # (2) boundary route: rho=0.5 contour coloured by the strain-energy density of the cell it crosses
        img = ImageMobject(np.kron(np.where(rho[..., None] > 0.5, np.array([226, 232, 240]), np.array([255, 255, 255])), np.ones((8, 8, 1))).astype(np.uint8))
        img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"]); img.set_width(W).move_to([xs[1], YP, 0])
        self.add(img, Rectangle(width=W, height=img.height, color=AXIS, stroke_width=1.4).move_to([xs[1], YP, 0]))
        h = W / nelx
        x0, y0 = xs[1] - W / 2, YP + img.height / 2
        P = lambda ix, iy: np.array([x0 + ix * h, y0 - iy * h, 0])
        lce = np.log10(np.maximum(G(ce), 1e-6))
        band = (np.abs(phi[:-1, :-1]) < 0.3)
        clo, chi = np.percentile(lce[band], 5), np.percentile(lce[band], 99)
        segs = VGroup()
        for iy in range(nely):
            for ix in range(nelx):
                c = [phi[iy, ix], phi[iy, ix + 1], phi[iy + 1, ix + 1], phi[iy + 1, ix]]
                corners = [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)]
                pts = []
                for k in range(4):
                    a, bb = c[k], c[(k + 1) % 4]
                    if (a > 0) != (bb > 0):
                        t = a / (a - bb)
                        (ax_, ay_), (bx_, by_) = corners[k], corners[(k + 1) % 4]
                        pts.append(P(ax_ + t * (bx_ - ax_), ay_ + t * (by_ - ay_)))
                if len(pts) >= 2:
                    rgb = field_rgb(np.array([lce[iy, ix]]), "seq", clo, chi)[0]
                    col = rgb_to_color(np.clip(rgb, 0, 255) / 255)
                    for k in range(0, len(pts) - 1, 2):
                        segs.add(Line(pts[k], pts[k + 1], color=col, stroke_width=6))
        self.add(segs)
        # (3) nodal route
        m = np.abs(dn).max()
        self.add(field_image(dn[::1], W * (nelx + 1) / nelx, (xs[2], YP), cmap="div", vmax=m, scale=8))
        titles = ["element route (density)", "boundary route (sharp Γ)", "nodal level-set route"]
        forms = [[r"$-\partial c/\partial\rho_e = p\,\rho_e^{p-1}\,u_e^{\mathsf T}K_e^0u_e$", "log scale"],
                 [r"$\rho=0.5$ contour coloured by", r"$u_e^{\mathsf T}K_e^0u_e = -g_\Gamma$ (log scale)"],
                 [r"$dc/d\varphi_a=\sum_e(\partial c/\partial\alpha_e)(\partial\alpha_e/\partial\varphi_a)$", r"$b=0.1$"]]
        notes = [[r"every element has a value", r"(tiny in void, via $\rho_e^{p-1}$)"],
                 [r"a value only on the boundary;", r"gray fill: $\rho>0.5$"],
                 [r"all values $\le 0$: adding material", r"lowers $c$; only a band near $\Gamma$"]]
        for t1, fm, nt, x in zip(titles, forms, notes, xs):
            self.add(M(t1, 17, INK, BOLD).move_to([x, 2.0, 0]))
            self.add(VGroup(*[TL(l, 15, MUTED) for l in fm]).arrange(DOWN, buff=0.05).move_to([x, -1.42, 0]))
            self.add(VGroup(*[TL(l, 15, INK) for l in nt]).arrange(DOWN, buff=0.05).move_to([x, -2.12, 0]))
        self.add(colorbar((xs[0], -0.78), 2.0, "small", "large", size=14))
        self.add(colorbar((xs[1], -0.78), 2.0, "small", "large", size=14))
        self.add(colorbar((xs[2], -0.78), 2.0, "−max", "+max", cmap="div", size=14))
        self.add(M(f"φ = (nodal average of ρ) − 0.5, 2×2 Gauss points, H_b′ = (1 − tanh²(φ/b))/(2b);  c = {float(C[0][0]):.1f}", 16, MUTED).move_to([0, -2.78, 0]))
        self.add(M("Same strain-energy information, three different supports: all elements, the boundary curve, the nodes in a band around it.", 16, INK).move_to([0, -3.28, 0]))


class PseudodensitiesPipeline(Scene):
    """How the PseudoDensities{I,P,F} flags change along the usual pipeline."""

    def construct(self):
        self.camera.background_color = BG
        head = header("PseudoDensities{I,P,F}: flags along the pipeline",
                      "I = interpolated (no TopOpt.jl function sets it), P = penalized, F = filtered;  labels, not checks")
        W, H = 3.35, 1.4
        xs = [-5.0, 0.0, 5.0]
        y1, y2, y3 = 1.45, -0.75, -2.65

        def flags(i, p, f, changed=None):
            parts = []
            for name, v in (("I", i), ("P", p), ("F", f)):
                txt = f"{name} = {'true' if v else 'false'}"
                parts.append(f'<span foreground="{ORANGE}"><b>{txt}</b></span>' if name == changed else txt)
            return ",  ".join(parts)

        spec = [
            (("x::Vector", "raw design variables"), (xs[0], y1), BLUE),
            (("PseudoDensities(x)", flags(0, 0, 0)), (xs[1], y1), BLUE),
            (("filtered", flags(0, 0, 1, "F")), (xs[2], y1), BLUE),
            (("projected", flags(0, 0, 1) + "\nflags unchanged"), (xs[2], y2), BLUE),
            (("penalized", flags(0, 1, 1, "P")), (xs[1], y2), BLUE),
            (("comp(·), vol(·), stress(·)", "take F = true densities and\napply the solver's penalty"), (xs[2], y3), GREEN),
        ]
        boxes, pos = [], []
        for (t, b), (x, y), c in spec:
            p = np.array([x, y, 0])
            boxes.append(step_box(t, b, color=c, width=W, height=H, title_size=21, body_size=17).move_to(p))
            pos.append(p)
        hw, hh = W / 2, H / 2
        arrows = VGroup(
            flow_arrow(pos[0] + [hw, 0, 0], pos[1] - [hw, 0, 0], label="wrap"),
            flow_arrow(pos[1] + [hw, 0, 0], pos[2] - [hw, 0, 0], label="filter"),
            flow_arrow(pos[2] - [0, hh, 0], pos[3] + [0, hh, 0], label="projection", label_side=RIGHT),
            flow_arrow(pos[3] - [hw, 0, 0], pos[4] + [hw, 0, 0], label="penalty(x)"),
            flow_arrow(pos[3] - [0, hh, 0], pos[5] + [0, hh, 0], color=GREEN, label="pass these", label_side=RIGHT),
        )
        ex = VGroup(
            M("filter: DensityFilter, ProjectedDensityFilter", 17, MUTED),
            M("projection: HeavisideProjection, …", 17, MUTED),
            M("penalty: PowerPenalty, RAMP, …", 17, MUTED),
            M(f'<span foreground="{ORANGE}"><b>orange</b></span>: the flag this step sets', 17, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.6, y3 - 0.45, 0])
        warn = VGroup(
            M("for plots and checks only: comp ignores the flags", 15, RED),
            M("and would apply the penalty a second time", 15, RED),
        ).arrange(DOWN, buff=0.06).next_to(boxes[4], DOWN, buff=0.14)
        self.add(head, *boxes, arrows, ex, warn)
