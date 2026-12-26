"""Figures for the history chapter (history.qmd).

The timeline lists dates of works cited in the chapter. The gallery results
are computed with TopOpt.jl by gallery.jl (data in julia_out/).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"

FAMILY = {
    "truss": (TEAL, "truss layout"),
    "density": (BLUE, "density methods"),
    "boundary": (ORANGE, "level sets"),
    "explicit": (ROSE, "explicit geometry"),
    "discrete": (AMBER, "heuristic / discrete"),
    "algorithm": (PURPLE, "optimizers"),
}

EVENTS = [
    ("1904", "Michell:\noptimal\nframes", "truss"),
    ("1964", "Dorn, Gomory,\nGreenberg:\nground structure", "truss"),
    ("1987", "Svanberg:\nMMA", "algorithm"),
    ("1988", "Bendsøe,\nKikuchi:\nhomogenization", "density"),
    ("1989", "Bendsøe:\nSIMP", "density"),
    ("1997", "Xie, Steven:\nESO", "discrete"),
    ("1998", "Sigmund,\nPetersson:\ncheckerboards", "density"),
    ("2001", "99-line code;\nRAMP", "density"),
    ("2003–04", "Wang, Wang, Guo;\nAllaire et al.:\nlevel sets", "boundary"),
    ("2004", "Guest et al.:\nprojection", "density"),
    ("2011", "88-line code;\nHelmholtz filter", "density"),
    ("2014", "Guo et al.:\nMMC", "explicit"),
    ("2015", "Norato et al.:\ngeometry\nprojection", "explicit"),
    ("2018", "Sivapuram,\nPicelli:\nTOBS", "discrete"),
]


class HistoryTimeline(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("A timeline of topology optimization",
                        "milestones discussed in this chapter, coloured by family (not to scale)"))
        n = len(EVENTS)
        x0, x1, y = -6.1, 6.1, -0.1
        xs = np.linspace(x0, x1, n)
        # the axis, with a break between 1964 and 1987
        gap = (xs[1] + xs[2]) / 2
        self.add(Line([x0 - 0.3, y, 0], [gap - 0.12, y, 0], color=AXIS, stroke_width=4))
        self.add(Line([gap + 0.12, y, 0], [x1 + 0.3, y, 0], color=AXIS, stroke_width=4))
        for dx in (-0.12, 0.12):
            self.add(Line([gap + dx - 0.07, y - 0.15, 0], [gap + dx + 0.07, y + 0.15, 0], color=AXIS, stroke_width=3))
        for k, ((year, label, fam), x) in enumerate(zip(EVENTS, xs)):
            col = FAMILY[fam][0]
            up = k % 2 == 0
            stem_end = y + (1.05 if up else -1.05)
            self.add(Line([x, y, 0], [x, stem_end, 0], color=col, stroke_width=2.5))
            self.add(Dot([x, y, 0], radius=0.09, color=col))
            yr = T(year, 19, col, BOLD)
            lines = VGroup(*[T(s, 16, INK) for s in label.split("\n")]).arrange(DOWN, buff=0.05)
            block = VGroup(yr, lines).arrange(DOWN, buff=0.08)
            if up:
                block.next_to([x, stem_end, 0], UP, buff=0.08)
            else:
                block.next_to([x, stem_end, 0], DOWN, buff=0.08)
            if block.width > 1.8:
                block.scale_to_fit_width(1.8)
            self.add(block)
        rows = [legend_row(name, col) for col, name in FAMILY.values()]
        leg = VGroup(VGroup(*rows[:3]).arrange(RIGHT, buff=0.5),
                     VGroup(*rows[3:]).arrange(RIGHT, buff=0.5)).arrange(DOWN, buff=0.12).move_to([0, -3.35, 0])
        self.add(leg)


class HistoryGallery(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Two classic results, recomputed with TopOpt.jl",
                        "a Michell-type truss from a ground structure, and the half-MBB beam of the 99- and 88-line codes"))
        # left: Michell truss
        d = json.loads((DATA / "michell.json").read_text())
        nodes = np.array(d["nodes"])
        x = np.array(d["x"])
        xmax = x.max()
        lc = (-3.55, -0.2)
        self.add(rounded_panel(lc, 6.6, 5.2))
        span = nodes[:, 0].max() - nodes[:, 0].min()
        sc = 5.4 / span
        cx = (nodes[:, 0].max() + nodes[:, 0].min()) / 2
        to = lambda p: np.array([lc[0] + (p[0] - cx) * sc, lc[1] + 0.1 + p[1] * sc, 0])
        order = np.argsort(x)
        for b in order:
            t = x[b] / xmax
            if t < 0.02:
                continue
            i, j = d["bars"][b]
            self.add(Line(to(nodes[i - 1]), to(nodes[j - 1]),
                          color=interpolate_color(ManimColor("#CBD5E1"), ManimColor(INK), t ** 0.6),
                          stroke_width=0.6 + 6.0 * t))
        for s in d["supports"]:
            p = to(nodes[s - 1])
            self.add(Triangle(color=BLUE, fill_color=BLUE, fill_opacity=1).scale(0.09).rotate(-PI / 2)
                     .move_to(p + np.array([-0.12, 0, 0])))
        pl = to(nodes[d["load_node"] - 1])
        self.add(Arrow(pl, pl + np.array([0, -0.75, 0]), buff=0, color=ROSE, stroke_width=5,
                       max_tip_length_to_length_ratio=0.3))
        self.add(T("Michell-type cantilever", 20, INK, BOLD).move_to([lc[0], 2.05, 0]))
        self.add(VGroup(M(f"{len(x)} candidate bars, p = 1, volume fraction {d['V']:g}", 15, MUTED),
                        M("line width ∝ bar area; bars below 2% of the largest hidden", 15, MUTED))
                 .arrange(DOWN, buff=0.08).move_to([lc[0], -2.3, 0]))
        # right: MBB
        m = json.loads((DATA / "mbb.json").read_text())
        nx, ny, rho = m["nx"], m["ny"], m["rho"]
        rc = (3.55, -0.2)
        self.add(rounded_panel(rc, 6.6, 5.2))
        cs = 6.2 / (2 * nx)
        ox, oy = rc[0] - nx * cs, rc[1] - 0.25  # mirror the half beam to show the full MBB
        cells = VGroup()
        for c, v in enumerate(rho):
            i, j = c % nx, c // nx
            for xx in (ox + (nx + i + 0.5) * cs, ox + (nx - i - 0.5) * cs):
                cells.add(Square(side_length=cs, fill_color=density_color(v), fill_opacity=1, stroke_width=0)
                          .move_to([xx, oy + (j + 0.5) * cs - ny * cs / 2, 0]))
        self.add(cells)
        self.add(DashedLine([rc[0], oy - ny * cs / 2 - 0.15, 0], [rc[0], oy + ny * cs / 2 + 0.15, 0],
                            color=ROSE, stroke_width=2, dash_length=0.08))
        self.add(T("MBB beam", 20, INK, BOLD).move_to([rc[0], 2.05, 0]))
        self.add(VGroup(M("half beam 60 × 20, mirrored at the dashed line", 15, MUTED),
                        M(f"V = 0.5, p = 3, r<sub>min</sub> = 1.5, MMA; c = {m['c']:.1f} (half beam)", 15, MUTED))
                 .arrange(DOWN, buff=0.08).move_to([rc[0], -2.3, 0]))
