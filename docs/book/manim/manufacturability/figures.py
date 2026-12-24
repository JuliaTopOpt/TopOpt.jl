"""Static Manim figure for the "Manufacturability" chapter.

The fields and the three measures are computed by `diagnostics.jl` with
TopOpt.jl's `PerimeterFun`, `grayness` and `checkerboard_measure` and stored
in `julia_out/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"
NX, NY = 24, 12
TITLES = {
    "binary": "binary bar with a hole",
    "blurred": "the same bar, density-filtered",
    "checker": "with a checkerboard patch",
    "strut": "with a one-element strut",
}


def _fields():
    out = []
    for line in (DATA / "fields.txt").read_text().splitlines():
        parts = line.split()
        name, per, gray, cb = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        x = np.array([float(v) for v in parts[4:]])
        out.append((name, per, gray, cb, x))
    return out


class ManufacturabilityDiagnostics(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("What the three measures see",
                        "perimeter (PerimeterFun, unnormalized), grayness and checkerboard_measure on four 24 × 12 fields (computed)"))
        fields = _fields()
        base = {f[0]: f for f in fields}["binary"]
        centers = [(-3.5, 1.05), (3.5, 1.05), (-3.5, -2.0), (3.5, -2.0)]
        cs = 0.17
        for (name, per, gray, cb, x), (cx, cy) in zip(fields, centers):
            panel = rounded_panel([cx, cy - 0.15], 6.85, 2.85)
            title = T(TITLES[name], 19, INK, BOLD).move_to([cx, cy + 0.95, 0])
            fx0 = cx - 3.2
            cells = VGroup()
            for j in range(NY):
                for i in range(NX):
                    v = x[i + j * NX]
                    sq = Square(side_length=cs, fill_color=density_color(v), fill_opacity=1, stroke_width=0)
                    sq.move_to([fx0 + (i + 0.5) * cs, cy - 1.3 + (j + 0.5) * cs, 0])
                    cells.add(sq)
            frame = Rectangle(width=NX * cs, height=NY * cs, stroke_color=GRID, stroke_width=1.2).move_to(
                [fx0 + NX * cs / 2, cy - 1.3 + NY * cs / 2, 0])

            def colored(val, ref, fmt):
                col = INK if abs(val - ref) < 1e-9 else ROSE
                return M(fmt.format(val), 19, col, BOLD)

            rows = VGroup(
                VGroup(T("perimeter", 17, MUTED), colored(per, base[1], "{:.2f}")).arrange(DOWN, buff=0.06),
                VGroup(T("grayness", 17, MUTED), colored(gray, base[2], "{:.3f}")).arrange(DOWN, buff=0.06),
                VGroup(T("checkerboard", 17, MUTED), colored(cb, base[3], "{:.3f}")).arrange(DOWN, buff=0.06),
            ).arrange(DOWN, buff=0.18).move_to([cx + 2.25, cy - 0.3, 0])
            self.add(panel, title, cells, frame, rows)
        self.add(T("red: the value differs from the binary bar's", 16, MUTED).move_to([0, -3.75, 0]))
