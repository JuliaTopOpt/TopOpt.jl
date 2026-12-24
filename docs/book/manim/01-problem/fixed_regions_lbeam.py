"""Fixed regions and masks on the L-beam (review item 754).

FixedRegionsLBeam: a 20x20 rectangular grid in which the upper-right quarter is
masked out, as LBeam(...; mesh = :rectangle) does, with the clamp on the top
edge of the remaining arm, the load at the midpoint of the right edge of the
lower arm (the LBeam convention), a fixed-solid pad under the load and a
fixed-void keep-out hole. Schematic. Render with manim from this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

FREE_FILL, FREE_STROKE, MASK_FILL = "#EFF6FF", "#93C5FD", "#E2E8F0"


def cell(kind, x, y, s, label_size):
    if kind == "free":
        return Square(side_length=s, fill_color=FREE_FILL, fill_opacity=1, stroke_color=FREE_STROKE,
                      stroke_width=1.0).move_to([x, y, 0])
    if kind == "solid":
        return VGroup(Square(side_length=s, fill_color=INK, fill_opacity=1, stroke_color=INK, stroke_width=1.0),
                      T("1", label_size, BG, BOLD)).arrange(ORIGIN).move_to([x, y, 0])
    if kind == "void":
        return VGroup(Square(side_length=s, fill_color="#FFFFFF", fill_opacity=1, stroke_color=INK, stroke_width=1.2),
                      T("0", label_size, INK, BOLD)).arrange(ORIGIN).move_to([x, y, 0])
    h = s / 2 - 0.04
    return VGroup(Square(side_length=s, fill_color=MASK_FILL, fill_opacity=1, stroke_color=MUTED, stroke_width=1.0),
                  Line([-h, -h, 0], [h, h, 0], color=MUTED, stroke_width=1.0),
                  Line([-h, h, 0], [h, -h, 0], color=MUTED, stroke_width=1.0)).move_to([x, y, 0])


class FixedRegionsLBeam(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Fixed regions and masks on the L-beam",
                        "a 20×20 rectangular grid; LBeam(...; mesh = :rectangle) masks the upper-right quarter"))
        n, s, sp = 20, 0.215, 0.235
        gx, gy = -3.1, -0.55
        kinds = np.full((n, n), "free", dtype=object)
        kinds[:10, 10:] = "masked"
        kinds[13:17, 18:] = "solid"               # pad under the load
        rr, cc = np.mgrid[0:n, 0:n]
        kinds[(rr - 4.5) ** 2 + (cc - 4.5) ** 2 <= 2.6**2] = "void"   # keep-out hole

        def pos(r, c):
            return gx + (c - (n - 1) / 2) * sp, gy + ((n - 1) / 2 - r) * sp

        for r in range(n):
            for c in range(n):
                self.add(cell(kinds[r, c], *pos(r, c), s, 10))
        # clamp on the top edge of the left arm
        x0 = pos(0, 0)[0] - s / 2
        x1 = pos(0, 9)[0] + s / 2
        ytop = pos(0, 0)[1] + s / 2
        self.add(Line([x0, ytop + 0.02, 0], [x1, ytop + 0.02, 0], color=INK, stroke_width=3))
        for xh in np.linspace(x0 + 0.1, x1, 12):
            self.add(Line([xh, ytop + 0.04, 0], [xh - 0.14, ytop + 0.2, 0], color=INK, stroke_width=1.6))
        self.add(T("clamped", 16, MUTED).next_to([0.5 * (x0 + x1), ytop + 0.22, 0], UP, buff=0.06))
        # load: midpoint of the right edge of the lower arm, downward
        xr = pos(0, n - 1)[0] + s / 2
        yl = 0.5 * (pos(14, 0)[1] + pos(15, 0)[1])
        self.add(Arrow([xr + 0.22, yl + 0.85, 0], [xr + 0.22, yl + 0.02, 0], buff=0, color=ROSE,
                       stroke_width=5, max_tip_length_to_length_ratio=0.25))
        self.add(Line([xr, yl, 0], [xr + 0.3, yl, 0], color=ROSE, stroke_width=2))
        self.add(T("load", 16, ROSE).next_to([xr + 0.22, yl + 0.85, 0], UP, buff=0.06))

        panel = rounded_panel((3.75, -0.55), 5.6, 4.9)
        self.add(panel)
        rows = [
            ("free", "Free design cell", "a design variable"),
            ("solid", "Fixed solid (ρ = 1)", "pad under the load"),
            ("void", "Fixed void (ρ = 0)", "keep-out hole, still meshed"),
            ("masked", "Masked out", "not in the design domain or volume"),
        ]
        for y, (kind, title, note) in zip((1.05, 0.0, -1.05, -2.1), rows):
            self.add(cell(kind, 1.5, y, 0.42, 17))
            self.add(M(title, 20, INK, BOLD).move_to([1.95, y + 0.16, 0], aligned_edge=LEFT))
            self.add(M(note, 17, MUTED).move_to([1.95, y - 0.2, 0], aligned_edge=LEFT))
