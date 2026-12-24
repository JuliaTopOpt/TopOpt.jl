"""Static Manim figure for the "Feature Mapping" chapter.

The element densities are computed by `capsule_map.jl` with TopOpt.jl's
`PillFeatureMapping` and stored in `julia_out/`; the profile curves are the
formulas of the chapter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"
P, Q, R, W = np.array([3.0, 2.0]), np.array([13.0, 6.0]), 1.5, 1.0
NX, NY = 16, 8


def quintic(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t**2)


def capsule_points(radius, to_scene, n=40):
    d = (Q - P) / np.linalg.norm(Q - P)
    nrm = np.array([-d[1], d[0]])
    ang0 = np.arctan2(nrm[1], nrm[0])
    pts = []
    for th in np.linspace(ang0, ang0 + np.pi, n):  # around P (left cap)
        pts.append(P + radius * np.array([np.cos(th), np.sin(th)]))
    for th in np.linspace(ang0 + np.pi, ang0 + 2 * np.pi, n):  # around Q (right cap)
        pts.append(Q + radius * np.array([np.cos(th), np.sin(th)]))
    return [to_scene(p) for p in pts]


class CapsuleMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("From a capsule to element densities",
                        "PillFeatureMapping on a 16 × 8 mesh: P = (3, 2), Q = (13, 6), r = 1.5, w = 1, quintic profile (computed)"))
        rho = np.loadtxt(DATA / "coarse_quintic.txt")
        cs, ox, oy = 0.42, -6.51, -2.25  # cell size and lower-left corner of the mesh

        def to_scene(p):
            return np.array([ox + cs * p[0], oy + cs * p[1], 0])

        panel_l = rounded_panel([-3.15, -0.75], 7.5, 5.2)
        cells = VGroup()
        for j in range(NY):
            for i in range(NX):
                v = rho[i + j * NX]
                sq = Square(side_length=cs, fill_color=density_color(v), fill_opacity=1, stroke_color=GRID, stroke_width=0.8)
                sq.move_to(to_scene([i + 0.5, j + 0.5]))
                cells.add(sq)
        inner = DashedVMobject(Polygon(*capsule_points(R - W, to_scene), stroke_color=ORANGE, stroke_width=2.4), num_dashes=40)
        outer = DashedVMobject(Polygon(*capsule_points(R + W, to_scene), stroke_color=ORANGE, stroke_width=2.4), num_dashes=60)
        bound = Polygon(*capsule_points(R, to_scene), stroke_color=ORANGE, stroke_width=4.0)
        seg = Line(to_scene(P), to_scene(Q), color=BLUE, stroke_width=3)
        dP = Dot(to_scene(P), radius=0.07, color=BLUE)
        dQ = Dot(to_scene(Q), radius=0.07, color=BLUE)
        lP = M("P", 22, BLUE, BOLD).next_to(dP, DOWN + LEFT, buff=0.08)
        lQ = M("Q", 22, BLUE, BOLD).next_to(dQ, UP + RIGHT, buff=0.08)
        xc = np.array([8.5, 5.5])
        hi = Square(side_length=cs, stroke_color=ROSE, stroke_width=4, fill_opacity=0).move_to(to_scene(xc))
        lab = M("ρ = 0.759", 20, ROSE, BOLD).move_to(to_scene([8.5, 8.75]))
        lab_line = Line(lab.get_bottom(), hi.get_top(), color=ROSE, stroke_width=2)
        leg = VGroup(
            legend_row(M("capsule boundary  s = 0", 16, INK), ORANGE),
            legend_row(M("band edges  s = ±w", 16, INK), ORANGE, dashed=True),
        ).arrange(RIGHT, buff=0.5).move_to([-3.15, -2.95, 0])
        self.add(panel_l, cells, outer, inner, bound, seg, dP, dQ, lP, lQ, hi, lab_line, lab, leg)

        # right: the two boundary profiles against the signed distance
        panel_r = rounded_panel([3.85, -0.75], 5.9, 5.2)
        c2p, axg = make_plot_axes((1.75, -2.2), 4.3, 2.9, (-2, 2), (0, 1), [-2, -1, 0, 1, 2], [0, 0.5, 1],
                                  x_label="signed distance s", y_label="density ψ", tick_font=16, label_font=19,
                                  y_label_buff=0.7)
        band = Polygon(c2p(-W, 0), c2p(W, 0), c2p(W, 1), c2p(-W, 1), fill_color=AMBER_BG, fill_opacity=1, stroke_width=0)
        lin = plot_curve(c2p, lambda z: np.clip((z + W) / (2 * W), 0, 1), (-2, 2), MUTED, stroke_width=3,
                         dashed=True, num_dashes=40)
        qui = plot_curve(c2p, lambda z: quintic((z + W) / (2 * W)), (-2, 2), BLUE, stroke_width=4)
        s0 = R - 1.2070
        pt = Dot(c2p(s0, quintic((s0 + W) / (2 * W))), radius=0.07, color=ROSE)
        bl = M("band  −w ≤ s ≤ w", 17, AMBER).move_to(c2p(0, 1.14))
        leg2 = VGroup(
            legend_row(M("quintic", 16, INK), BLUE),
            legend_row(M("linear", 16, INK), MUTED, dashed=True),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(c2p(1.45, 0.32))
        outside = T("outside", 15, MUTED).move_to(c2p(-1.5, 0.12))
        inside = T("inside", 15, MUTED).move_to(c2p(1.5, 0.9))
        self.add(panel_r, band, axg, lin, qui, pt, bl, leg2, outside, inside)
