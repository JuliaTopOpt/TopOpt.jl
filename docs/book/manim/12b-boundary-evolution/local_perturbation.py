"""The ParaLeSTO local perturbation as a forward difference (review item 324).

LocalPerturbation: an 8x8 patch cut by a circular hole (phi = signed distance,
positive in material), one boundary point on a vertical grid line, the hat
perturbation phi - delta * max(0, 1.5 - r), the resulting q_ej on the cut
cells (marching-squares area fractions, as in OpenLSTO), and the error of the
forward difference against delta. Computed with NumPy. Render with manim
from this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
from book_style import *  # noqa: E402,F403
from plotkit import polyline  # noqa: E402

NX, NY = 8, 8
CX, CY, R = 3.3, 3.6, 2.6
DELTA, SUPPORT = 0.15, 1.5
XS, YS = np.meshgrid(np.arange(NX + 1.0), np.arange(NY + 1.0))
PHI0 = np.hypot(XS - CX, YS - CY) - R
CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def _cell_polygon(c):
    pts = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        pa, pb = np.array(CORNERS[k], float), np.array(CORNERS[(k + 1) % 4], float)
        if a >= 0:
            pts.append(pa)
        if (a >= 0) != (b >= 0):
            pts.append(pa + a / (a - b) * (pb - pa))
    return pts


def _corners(phi, j, i):
    return [phi[j, i], phi[j, i + 1], phi[j + 1, i + 1], phi[j + 1, i]]


def alphas(phi):
    A = np.zeros((NY, NX))
    for j in range(NY):
        for i in range(NX):
            p = _cell_polygon(_corners(phi, j, i))
            if len(p) >= 3:
                p = np.array(p)
                A[j, i] = 0.5 * abs(p[:, 0] @ np.roll(p[:, 1], -1) - p[:, 1] @ np.roll(p[:, 0], -1))
    return A


def boundary_segments(phi):
    segs = []
    for j in range(NY):
        for i in range(NX):
            c = _corners(phi, j, i)
            cut = []
            for k in range(4):
                a, b = c[k], c[(k + 1) % 4]
                if (a >= 0) != (b >= 0):
                    pa, pb = np.array(CORNERS[k], float), np.array(CORNERS[(k + 1) % 4], float)
                    cut.append(pa + a / (a - b) * (pb - pa) + [i, j])
            for m in range(0, len(cut) - 1, 2):
                segs.append((cut[m], cut[m + 1]))
    return segs


def data():
    col = PHI0[:, 5]
    iy = next(k for k in range(4, NY) if (col[k] < 0) != (col[k + 1] < 0))
    bp = (5.0, iy + col[iy] / (col[iy] - col[iy + 1]))
    hat = np.maximum(0, SUPPORT - np.hypot(XS - bp[0], YS - bp[1]))
    a0 = alphas(PHI0)

    def q(d):
        return (alphas(PHI0 - d * hat) - a0) / d

    h = 1e-5
    qref = (alphas(PHI0 - h * hat) - alphas(PHI0 + h * hat)) / (2 * h)
    deltas = 10.0 ** np.linspace(-14, 0, 57)
    err = np.array([np.abs(q(d) - qref).max() for d in deltas])
    return bp, hat, q(DELTA), qref, deltas, err


class LocalPerturbation(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The local perturbation is a forward difference",
                        "hat φ − δ·max(0, 1.5 − r) around one boundary point; q<sub>ej</sub> = (α<sub>e</sub><sup>pert</sup> − α<sub>e</sub>)/δ; computed"))
        bp, hat, Q, qref, deltas, err = data()
        s = 0.5

        def grid_panel(ox, oy):
            def c2p(x, y):
                return np.array([ox + x * s, oy + y * s, 0])
            g = VGroup()
            for i in range(NX + 1):
                g.add(Line(c2p(i, 0), c2p(i, NY), color=GRID, stroke_width=1))
            for j in range(NY + 1):
                g.add(Line(c2p(0, j), c2p(NX, j), color=GRID, stroke_width=1))
            return c2p, g

        # panel 1: hat values on the nodes, boundary before and after (delta = 0.15, true scale)
        c2p, g = grid_panel(-6.9, -2.9)
        self.add(g)
        for j in range(NY + 1):
            for i in range(NX + 1):
                if hat[j, i] > 0:
                    self.add(Dot(c2p(i, j), radius=0.05 + 0.07 * hat[j, i] / SUPPORT,
                                 color=interpolate_color(ManimColor("#FED7AA"), ManimColor(ORANGE), hat[j, i] / SUPPORT)))
        for a, b in boundary_segments(PHI0):
            self.add(Line(c2p(*a), c2p(*b), color=INK, stroke_width=3))
        for a, b in boundary_segments(PHI0 - DELTA * hat):
            self.add(DashedLine(c2p(*a), c2p(*b), color=ROSE, stroke_width=3, dash_length=0.06))
        self.add(Dot(c2p(*bp), radius=0.07, color=BLUE))
        self.add(Circle(radius=SUPPORT * s, color=ORANGE, stroke_width=1.4).move_to(c2p(*bp)))
        self.add(T("hole", 16, MUTED).move_to(c2p(CX, CY)))
        self.add(T("1  nodal hat and moved boundary", 18, INK, BOLD).next_to(c2p(NX / 2, NY), UP, buff=0.32))
        key = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=INK, stroke_width=3), T("boundary", 14, INK)).arrange(RIGHT, buff=0.1),
            VGroup(DashedLine(ORIGIN, RIGHT * 0.4, color=ROSE, stroke_width=3, dash_length=0.06),
                   T("after the hat, δ = 0.15", 14, ROSE)).arrange(RIGHT, buff=0.1),
            VGroup(Dot(radius=0.07, color=BLUE), T("boundary point j", 14, BLUE)).arrange(RIGHT, buff=0.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(c2p(0, 0), DOWN, buff=0.12, aligned_edge=UL)
        self.add(key)
        self.add(VGroup(T("dot size: hat value", 16, ORANGE), T("circle: r = 1.5", 16, ORANGE))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.05).next_to(c2p(0, NY), DR, buff=0.08))

        # panel 2: q_ej on the cells (boundary drawn first, numbers on top)
        c2p, g = grid_panel(-2.35, -2.9)
        qmax = np.abs(Q).max()
        labels = []
        for j in range(NY):
            for i in range(NX):
                if abs(Q[j, i]) > 1e-3 * DELTA:
                    t = abs(Q[j, i]) / qmax
                    fill = interpolate_color(ManimColor("#EFF6FF"), ManimColor(BLUE), t)
                    sq = Square(side_length=s, stroke_width=0, fill_opacity=1, fill_color=fill)
                    self.add(sq.move_to(c2p(i + 0.5, j + 0.5)))
                    lab = T(f"{abs(Q[j, i]):.2f}".replace("0.", "."), 14, BG if t > 0.55 else INK)
                    lab.move_to(c2p(i + 0.5, j + 0.5))
                    bg = Rectangle(width=lab.width + 0.06, height=lab.height + 0.06, stroke_width=0,
                                   fill_color=fill, fill_opacity=1).move_to(lab)
                    labels += [bg, lab]
        self.add(g)
        for a, b in boundary_segments(PHI0):
            self.add(Line(c2p(*a), c2p(*b), color=INK, stroke_width=2.4))
        self.add(*labels)
        self.add(M("<b>2  q<sub>ej</sub>: cell area change per unit δ</b>", 18, INK).next_to(c2p(NX / 2, NY), UP, buff=0.32))
        self.add(VGroup(M(f"Σ<sub>e</sub> q<sub>ej</sub> = {Q.sum():.2f}".replace("-", "−") + "  (all q<sub>ej</sub> &lt; 0; cells show |q<sub>ej</sub>|)", 16, INK),
                        M("the volume sensitivity s<sub>V,j</sub> clamps it to [−1.5, −0.5]", 16, MUTED)).arrange(DOWN, buff=0.08)
                 .next_to(c2p(NX / 2, 0), DOWN, buff=0.18))

        # panel 3: error against delta
        lx, ly = np.log10(deltas), np.log10(err)
        c2q, ax = make_plot_axes((3.2, -2.9), 3.5, 4.0, (-14, 0), (-10, 0),
                                 [-14, -10, -6, -2, 0], [-10, -6, -2, 0],
                                 xtick_labels=["10⁻¹⁴", "10⁻¹⁰", "10⁻⁶", "10⁻²", "1"],
                                 ytick_labels=["10⁻¹⁰", "10⁻⁶", "10⁻²", "1"],
                                 x_label="step δ", y_label="max error of q", y_label_buff=0.95)
        self.add(ax)
        keep = ly >= -10
        self.add(polyline(c2q, lx[keep], ly[keep], PURPLE, 3.2))
        self.add(Dot(c2q(np.log10(DELTA), np.interp(np.log10(DELTA), lx, ly)), radius=0.07, color=ROSE))
        self.add(M("δ = 0.15 (default)", 14, ROSE).next_to(c2q(np.log10(DELTA), np.interp(np.log10(DELTA), lx, ly)), LEFT, buff=0.12))
        self.add(M("truncation ∝ δ", 14, MUTED).move_to(c2q(-3.4, -8.7)))
        self.add(M("round-off ∝ 1/δ", 14, MUTED).move_to(c2q(-9.0, -2.6)))
        self.add(T("3  forward-difference error", 18, INK, BOLD).next_to([3.2 + 1.75, 1.1, 0], UP, buff=0.32))
