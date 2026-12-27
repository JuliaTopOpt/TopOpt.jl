"""Buckling-constrained truss designs and one SDP barrier run (review items 424, 280).

BucklingSDPRun reads julia_out/buckling_sdp.json, written by
buckling_sdp_run.jl (TopOpt.jl, SDPBarrierAlg with Ipopt, the truss of
docs/tutorials/buckling.qmd). Left: the compliance-only design and the
SDP-constrained designs for c = 1 and c = 5, member width proportional to the
design variable, with the critical buckling mode overlaid and lambda_cr
annotated. Right: compliance, lambda_cr and lambda_min(S) at the end of every
barrier stage. Render with manim from this folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
from book_style import *  # noqa: E402,F403
from plotkit import polyline  # noqa: E402

DATA = json.loads((Path(__file__).resolve().parent / "julia_out" / "buckling_sdp.json").read_text())


def truss(design, center, scale, title, note, amp=0.38):
    nodes = np.array(DATA["nodes"])
    cells = np.array(DATA["cells"]) - 1
    x = np.array(design["x"])
    mode = np.array(design["mode"])
    org = np.array(center) - scale * np.array([4.25, 0.5])

    def p(xy):
        return np.array([org[0] + scale * xy[0], org[1] + scale * xy[1], 0])

    g = VGroup()
    for (a, b), xe in zip(cells, x):
        if xe < 0.005:
            g.add(DashedLine(p(nodes[a]), p(nodes[b]), color=GRID, stroke_width=1.2, dash_length=0.05))
        else:
            g.add(Line(p(nodes[a]), p(nodes[b]), color=INK, stroke_width=0.8 + 7 * xe))
    moved = nodes + amp * mode
    moving = np.abs(mode).max(axis=1) > 0.05
    for (a, b), xe in zip(cells, x):
        # draw the mode only where it moves, so the design stays readable
        if xe >= 0.005 and (moving[a] or moving[b]):
            g.add(Line(p(moved[a]), p(moved[b]), color=ROSE, stroke_width=2.2))
    for k in (0, 1):   # pinned left end
        g.add(Triangle(color=MUTED, fill_opacity=1).scale(0.07).rotate(-PI / 2).next_to(p(nodes[k]), LEFT, buff=0.0))
    tip = p(nodes[-1])
    g.add(Arrow(tip + RIGHT * 0.55, tip + RIGHT * 0.02, buff=0, color=ORANGE, stroke_width=4,
                max_tip_length_to_length_ratio=0.3))
    g.add(T(title, 17, INK, BOLD).move_to(p((4.25, 1.0)) + UP * 0.3))
    g.add(M(note, 15, MUTED).move_to(p((4.25, 0.0)) + DOWN * 0.32))
    return g


class BucklingSDPRun(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Buckling-constrained truss and one SDP barrier run",
                        "TopOpt.jl truss of the buckling tutorial, V = 0.5; c = required load factor; SDPBarrierAlg + Ipopt (computed)"))
        r1, r5 = DATA["runs"]["1.0"], DATA["runs"]["5.0"]
        co = r1["compliance_only"]
        designs = [
            (co, "compliance only (MMA)", f"compliance {co['compliance']:.6f},  λ<sub>cr</sub> = {co['lambda_cr']:.4f}"),
            (r1["sdp"], "SDP constraint, c = 1", f"compliance {r1['sdp']['compliance']:.6f},  λ<sub>cr</sub> = {r1['sdp']['lambda_cr']:.3f}"),
            (r5["sdp"], "SDP constraint, c = 5", f"compliance {r5['sdp']['compliance']:.6f},  λ<sub>cr</sub> = {r5['sdp']['lambda_cr']:.3f}"),
        ]
        for k, (dsg, title, note) in enumerate(designs):
            self.add(truss(dsg, (-3.55, 1.55 - 2.05 * k), 0.68, title, note))
        self.add(VGroup(M("black: bars, width ∝ area; dashed: x &lt; 0.005", 16, MUTED),
                        M("<span foreground='#E11D48'>red</span>: buckling mode; <span foreground='#EA580C'>orange</span>: load; ▶ supports", 16, MUTED)
                        ).arrange(DOWN, buff=0.04).move_to([-3.55, -3.62, 0]))

        # right: barrier stages
        st1, st5 = r1["stages"], r5["stages"]
        k1 = np.array([s["stage"] for s in st1])
        x0, w, h = 1.6, 4.9, 1.25
        f1 = np.array([s["compliance"] for s in st1]) * 1e3
        f5 = np.array([s["compliance"] for s in st5]) * 1e3
        c2a, axa = make_plot_axes((x0, 1.25), w, h, (1, 20), (5.9, 8.1), [1, 5, 10, 15, 20], [6, 7, 8],
                                  x_label=None, ytick_labels=["0.006", "0.007", "0.008"], y_label="compliance", y_label_buff=0.95, tick_font=13, label_font=15)
        self.add(axa, polyline(c2a, k1, f1, BLUE, 2.6), polyline(c2a, k1, f5, PURPLE, 2.6))
        l1 = np.array([s["lambda_cr"] for s in st1])
        l5 = np.array([s["lambda_cr"] for s in st5])
        c2b, axb = make_plot_axes((x0, -0.85), w, h, (1, 20), (0, 13), [1, 5, 10, 15, 20], [0, 5, 10],
                                  x_label=None, y_label="λ<sub>cr</sub>", y_label_buff=0.7, tick_font=13, label_font=15)
        self.add(axb, DashedLine(c2b(1, 1), c2b(20, 1), color=BLUE, stroke_width=1.4, dash_length=0.06),
                 DashedLine(c2b(1, 5), c2b(20, 5), color=PURPLE, stroke_width=1.4, dash_length=0.06),
                 polyline(c2b, k1, l1, BLUE, 2.6), polyline(c2b, k1, l5, PURPLE, 2.6))
        m1 = np.array([s["lambda_min_S"] for s in st1])
        m5 = np.array([s["lambda_min_S"] for s in st5])
        c2c, axc = make_plot_axes((x0, -2.95), w, h, (1, 20), (-11, 0), [1, 5, 10, 15, 20], [-10, -5, 0],
                                  ytick_labels=["10⁻¹⁰", "10⁻⁵", "1"],
                                  x_label="barrier stage (coefficient 10<sup>1−k</sup>)", y_label="λ<sub>min</sub>(S)",
                                  y_label_buff=1.05, tick_font=13, label_font=15)
        self.add(axc)
        for m, col in ((m1, BLUE), (m5, PURPLE)):
            lg = np.log10(np.clip(np.abs(m), 1e-11, None))
            pos = m > 0
            self.add(polyline(c2c, k1[pos], lg[pos], col, 2.6))
            for k, v in zip(k1[~pos], lg[~pos]):
                self.add(Cross(scale_factor=0.07, stroke_color=ROSE, stroke_width=3).move_to(c2c(k, v)))
        self.add(M("× c = 5 run: λ<sub>min</sub>(S) &lt; 0 (infeasible)", 16, ROSE).move_to(c2c(14.2, 1.7)))
        key = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=BLUE, stroke_width=3), T("c = 1 run", 16, INK)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=PURPLE, stroke_width=3), T("c = 5 run", 16, INK)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.4).move_to(c2a(14, 7.6))
        self.add(key)
        for st, col in ((r1["sdp_optimal_stage"], BLUE), (r5["sdp_optimal_stage"], PURPLE)):
            self.add(Dot(c2b(st, l1[st - 1] if col == BLUE else l5[st - 1]), radius=0.06, color=col))
        self.add(M("dashed: target c; dot: returned", 16, MUTED).move_to(c2b(15.0, 11.8)))
