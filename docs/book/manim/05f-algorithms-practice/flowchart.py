"""Decision chart for choosing an optimizer (05f, "Choosing an optimizer").

Hand-placed as a ladder: the questions run down the left, "yes" leads right to
an answer, "no" leads down to the next question. This keeps the text large at
the width the chapter shows the figure.
"""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

config.frame_width = 17.0
config.frame_height = 9.0

H = 0.72
FS = 19


def node(label, x, y, kind, width=None):
    fill, stroke = {"q": (AMBER_BG, AMBER), "a": (GREEN_BG, GREEN), "s": ("#EFF6FF", BLUE)}[kind]
    text = M(label, FS, INK, BOLD if kind == "a" else NORMAL)
    w = width or text.width + 0.6
    rect = RoundedRectangle(width=w, height=H, corner_radius=0.14, fill_color=fill, fill_opacity=1,
                            stroke_color=stroke, stroke_width=2.6).move_to([x, y, 0])
    text.move_to(rect.get_center())
    g = VGroup(rect, text)
    g.box = rect
    return g


def link(a, b, label, side):
    """Arrow from box a to box b; side 'r' (a's right edge) or 'd' (a's bottom edge)."""
    if side == "r":
        start = a.box.get_right()
        end = b.box.get_left()
        if abs(start[1] - end[1]) > 1e-6:  # elbow: go right, then up or down
            mid = np.array([start[0] + 0.35, start[1], 0])
            corner = np.array([mid[0], end[1], 0])
            path = VGroup(Line(start, mid, color=MUTED, stroke_width=3),
                          Line(mid, corner, color=MUTED, stroke_width=3),
                          Arrow(corner, end, buff=0, color=MUTED, stroke_width=3,
                                max_tip_length_to_length_ratio=0.5, tip_length=0.18))
            lab_pos = (corner + end) / 2 + 0.26 * (UP if end[1] > start[1] else DOWN)
        else:
            path = Arrow(start, end, buff=0.05, color=MUTED, stroke_width=3, tip_length=0.18)
            lab_pos = (start + end) / 2 + np.array([0, 0.26, 0])
    else:
        start = a.box.get_bottom()
        end = b.box.get_top()
        path = Arrow(start, end, buff=0.05, color=MUTED, stroke_width=3, tip_length=0.18)
        lab_pos = (start + end) / 2 + np.array([0.32, 0, 0])
    col = GREEN if label == "yes" else ROSE
    return VGroup(path, T(label, 20, col, BOLD).move_to(lab_pos))


class OptimizerFlowchart(Scene):
    def construct(self):
        self.camera.background_color = BG
        qw, sw = 5.7, 4.6
        qx = -8.3 + qw / 2
        sx = qx + qw / 2 + 0.95 + sw / 2
        ax = sx + sw / 2 + 1.05
        ys = [3.45, 2.05, 0.65, -0.75, -2.15]
        q1 = node("Must the design be exactly binary?", qx, ys[0], "q", qw)
        q2 = node("SAND (displacements are variables)?", qx, ys[1], "q", qw)
        q3 = node("A few equality constraints?", qx, ys[2], "q", qw)
        q4 = node("Matrix S(x) must stay positive semidefinite?", qx, ys[3], "q", qw)
        q5 = node("Many local constraints (one per element)?", qx, ys[4], "q", qw)
        a_mma = node("MMA87  (MMA02 if it oscillates)", qx, -3.65, "a", qw)

        sub = node("Only compliance + volume?", sx, ys[0], "q", sw)
        aw = 8.3 - ax
        a_beso = node("BESO, GESO or TOBS", ax + aw / 2, ys[0] + 0.5, "a", aw)
        a_tobs = node("TOBS; Juniper for small trusses", ax + aw / 2, ys[0] - 0.5, "a", aw)
        a2 = node("AugLagAlg", sx, ys[1], "a", sw)
        a3 = node("IpoptAlg, IPMAlg, AugLagAlg", sx, ys[2], "a", sw)
        a4 = node("SDPBarrierAlg with IpoptAlg", sx, ys[3], "a", sw)
        a5 = node("AugLagAlg, IPMAlg (unslacked)", sx, ys[4], "a", sw)
        notes = VGroup(
            VGroup(M("one equality per degree of freedom:", 16, MUTED),
                   M("too many Jacobian rows for Ipopt", 16, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
            VGroup(M("all inequalities in one barrier:", 16, MUTED),
                   M("no per-constraint Jacobian", 16, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08),
        )
        notes[0].next_to(a2.box, RIGHT, buff=0.3)
        notes[1].next_to(a5.box, RIGHT, buff=0.3)

        links = VGroup(
            link(q1, sub, "yes", "r"),
            link(sub, a_beso, "yes", "r"),
            link(sub, a_tobs, "no", "r"),
            link(q1, q2, "no", "d"),
            link(q2, a2, "yes", "r"),
            link(q2, q3, "no", "d"),
            link(q3, a3, "yes", "r"),
            link(q3, q4, "no", "d"),
            link(q4, a4, "yes", "r"),
            link(q4, q5, "no", "d"),
            link(q5, a5, "yes", "r"),
            link(q5, a_mma, "no", "d"),
        )
        legend = VGroup(
            node("question", 0, 0, "q"), node("first choice", 0, 0, "a"),
        ).arrange(RIGHT, buff=0.3).scale(0.85).move_to([5.6, -3.65, 0])
        self.add(links, q1, q2, q3, q4, q5, a_mma, sub, a_beso, a_tobs, a2, a3, a4, a5, notes, legend)
