"""The 88-line MATLAB code as a block map to TopOpt.jl (review item 918).

Top88Map: each block of top88.m (density-filter
variant) next to the TopOpt.jl call that replaces it, following
docs/tutorials/simp.qmd. Static. Render with manim from this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

MONO = "Noto Sans Mono"

ROWS = [
    ("problem", BLUE,
     ["nelx = 60; nely = 20; volfrac = 0.5;",
      "F = sparse(2, 1, -1, ...); fixeddofs = ..."],
     ["problem = HalfMBB((60, 20), (1.0, 1.0),",
      "                  1.0, 0.3, 1.0)"]),
    ("element", TEAL,
     ["KE = 1/(1-nu^2)/24*([A11 A12; ...]);",
      "edofMat = ...; iK = ...; jK = ...;"],
     ["solver = FEASolver(DirectSolver, problem;",
      "    xmin=1e-9, penalty=PowerPenaltyFun(3.0))"]),
    ("filter", PURPLE,
     ["H = sparse(iH, jH, sH);",
      "Hs = sum(H, 2);"],
     ["filter = DensityFilterFun(solver; rmin=1.5)"]),
    ("solve", INK,
     ["sK = KE(:)*(Emin+xPhys(:)'.^penal*...);",
      "U(free) = K(free,free)\\F(free);",
      "c = sum(sum((Emin+...).*ce));"],
     ["comp = ComplianceFun(solver)",
      "obj = x -> comp(filter(PseudoDensities(x)))"]),
    ("gradient", ORANGE,
     ["dc = -penal*(E0-Emin)*xPhys.^(penal-1).*ce;",
      "dc(:) = H*(dc(:)./Hs);"],
     ["Zygote.gradient(obj, x)   # automatic:",
      "# rrules of ComplianceFun, DensityFilterFun"]),
    ("volume", GREEN,
     ["dv = ones(nely, nelx);",
      "dv(:) = H*(dv(:)./Hs);"],
     ["volfrac = VolumeFun(solver)",
      "constr = x -> volfrac(filter(",
      "             PseudoDensities(x))) - 0.5"]),
    ("update", ROSE,
     ["while (l2-l1)/(l1+l2) > 1e-3",
      "  lmid = 0.5*(l2+l1);",
      "  xnew = max(0, max(x-move, min(1, ...)));"],
     ["model = Model(obj); addvar!(model, ...)",
      "add_ineq_constraint!(model, constr)",
      "optimize(model, MMA87(), x0; options)"]),
]


def code_block(lines, size):
    # Text drops leading blanks, so indent by shifting with the glyph width
    cw = Text("MMMMMMMMMM", font=MONO, font_size=size).width / 10
    g = VGroup(*[Text(s.lstrip(" "), font=MONO, font_size=size, color=INK) for s in lines])
    g.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    for s, t in zip(lines, g):
        t.shift(RIGHT * cw * (len(s) - len(s.lstrip(" "))))
    return g


class Top88Map(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("The 88-line code, block by block, in TopOpt.jl",
                        "top88.m (density filter, OC update) on the left; the call that replaces each block on the right"))
        xl, xr, w = -3.6, 3.6, 6.1
        self.add(T("top88.m (MATLAB)", 20, MUTED, BOLD).move_to([xl, 2.45, 0]))
        self.add(T("TopOpt.jl", 20, MUTED, BOLD).move_to([xr, 2.45, 0]))
        size = 13
        blocks = [(code_block(a, size), code_block(b, size)) for _, _, a, b in ROWS]
        widest = max(max(l.width, r.width) for l, r in blocks)
        scale = min(1.0, (w - 0.4) / widest)
        y = 2.12
        for (role, col, _, _), (left, right) in zip(ROWS, blocks):
            left.scale(scale)
            right.scale(scale)
            h = max(left.height, right.height) + 0.24
            yc = y - h / 2
            for x, code in ((xl, left), (xr, right)):
                panel = rounded_panel((x, yc), w, h, radius=0.1)
                panel.set_stroke(col, width=1.6)
                bar = Rectangle(width=0.08, height=h - 0.12, fill_color=col, fill_opacity=1,
                                stroke_width=0).move_to([x - w / 2 + 0.1, yc, 0])
                code.move_to([x, yc, 0]).align_to(panel, LEFT).shift(RIGHT * 0.25)
                self.add(panel, bar, code)
            self.add(Arrow([xl + w / 2 + 0.02, yc - 0.1, 0], [xr - w / 2 - 0.02, yc - 0.1, 0],
                           buff=0, color=col, stroke_width=3, max_tip_length_to_length_ratio=0.3))
            self.add(T(role, 13, col, BOLD).move_to([0, yc + 0.14, 0]))
            y -= h + 0.08
