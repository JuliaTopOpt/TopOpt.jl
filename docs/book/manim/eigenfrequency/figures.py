"""Static Manim figures for the "Eigenfrequency Optimization" chapter.

The data are computed by `eigen_modes.jl` (run by `render.sh`) with
TopOpt.jl's `EigenfrequencyFun` and stored in `julia_out/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"


def _load(name):
    return np.loadtxt(DATA / name, ndmin=2)


def _summary():
    out = {}
    for line in (DATA / "summary.txt").read_text().splitlines():
        k, v = line.split()
        out[k] = float(v)
    return out


def deformed_mesh(nodes, cells, U, fill, center, width, amp, stroke=GRID):
    """Cells of a 2D quad mesh displaced by amp * U, scaled to `width`."""
    x0, y0 = nodes[:, 0].min(), nodes[:, 1].min()
    span_x = nodes[:, 0].max() - x0
    span_y = nodes[:, 1].max() - y0
    s = width / span_x
    umax = np.abs(U).max()
    P = nodes + amp * U / umax
    g = VGroup()
    for e, c in enumerate(cells.astype(int) - 1):
        pts = [
            [center[0] + s * (P[n, 0] - x0 - span_x / 2), center[1] + s * (P[n, 1] - y0 - span_y / 2), 0]
            for n in c
        ]
        g.add(Polygon(*pts, fill_color=fill[e], fill_opacity=1, stroke_color=stroke, stroke_width=0.6))
    outline = Rectangle(width=width, height=s * span_y, stroke_color=AXIS, stroke_width=1.6).move_to(
        [center[0], center[1], 0]
    )
    outline = DashedVMobject(outline, num_dashes=60, dashed_ratio=0.5)
    clamp = VGroup(
        Line([center[0] - width / 2, center[1] - s * span_y / 2 - 0.1, 0],
             [center[0] - width / 2, center[1] + s * span_y / 2 + 0.1, 0], color=INK, stroke_width=4)
    )
    for yy in np.linspace(-s * span_y / 2, s * span_y / 2, 5):
        clamp.add(Line([center[0] - width / 2, center[1] + yy, 0],
                       [center[0] - width / 2 - 0.14, center[1] + yy - 0.14, 0], color=INK, stroke_width=1.8))
    return VGroup(outline, g, clamp)


def _cell_magnitude(cells, U):
    m = np.linalg.norm(U, axis=1)
    return np.array([m[c.astype(int) - 1].mean() for c in cells])


class EigenModes(Scene):
    def construct(self):
        self.camera.background_color = BG
        nodes, cells, S = _load("nodes.txt"), _load("cells.txt"), _summary()
        self.add(header("The first three vibration modes of a cantilever",
                        "solid 24 × 8 plane-stress cantilever, clamped on the left (computed with EigenfrequencyFun)"))
        names = ["first bending", "second bending", "axial"]
        for k, cx in zip(range(1, 4), (-4.6, 0.0, 4.6)):
            U = _load(f"solid_mode{k}.txt")
            mag = _cell_magnitude(cells, U)
            fill = [soft_blue_color(0.15 + 0.85 * v / mag.max()) for v in mag]
            panel = rounded_panel([cx, -0.35], 4.35, 4.6)
            mesh = deformed_mesh(nodes, cells, U, fill, (cx - 0.05, -0.15), 3.5, (2.2, 2.2, 2.5)[k - 1])
            t1 = T(f"mode {k}", 24, INK, BOLD).move_to([cx, 1.55, 0])
            t2 = M(f"ω<sub>{k}</sub> = {S[f'solid_omega{k}']:.4f}", 22, BLUE).move_to([cx, -1.9, 0])
            t3 = T(names[k - 1], 19, MUTED).move_to([cx, -2.35, 0])
            self.add(panel, mesh, t1, t2, t3)
        self.add(T("dashed: undeformed mesh;  colour: displacement magnitude;  shapes scaled for visibility",
                   17, MUTED).move_to([0, -3.25, 0]))


class EigenMassLaw(Scene):
    def construct(self):
        self.camera.background_color = BG
        nodes, cells, S = _load("nodes.txt"), _load("cells.txt"), _summary()
        self.add(header("The mass law decides what the optimizer builds",
                        "maximize ω<sub>1</sub> at volume 0.5: 24 × 8 cantilever, SIMP exponent 3, x<sub>min</sub> = 0.01, 60 MMA iterations (computed)"))
        cases = [
            ("optimized with ρ<sub>M</sub> = ρ<sub>K</sub>  (power mass law)", "power", "linear",
             [f"reported ω<sub>1</sub> = {S['design_power_omega1']:.4f}",
              f"with the physical linear mass: ω<sub>1</sub> = {S['design_power_omega1_other_mass']:.4f}",
              f"gray elements (0.05 &lt; x &lt; 0.95): {100 * S['design_power_gray_fraction']:.0f}%"], ROSE),
            ("optimized with the linear mass law", "linear", "power",
             [f"ω<sub>1</sub> = {S['design_linear_omega1']:.4f}",
              f"with ρ<sub>M</sub> = ρ<sub>K</sub> instead: ω<sub>1</sub> = {S['design_linear_omega1_other_mass']:.4f}",
              f"gray elements (0.05 &lt; x &lt; 0.95): {100 * S['design_linear_gray_fraction']:.0f}%"], GREEN),
        ]
        for (title, tag, other, lines, col), cx in zip(cases, (-3.55, 3.55)):
            x = _load(f"design_{tag}.txt")[:, 0]
            U = _load(f"design_{tag}_mode1.txt")
            fill = [density_color(v) for v in x]
            panel = rounded_panel([cx, -0.45], 6.75, 5.3)
            mesh = deformed_mesh(nodes, cells, U, fill, (cx + 0.1, 0.05), 5.2, 1.2)
            t1 = M(title, 20, INK, BOLD).move_to([cx, 1.75, 0])
            if t1.width > 6.3:
                t1.scale_to_fit_width(6.3)
            txt = VGroup(M(lines[0], 21, col, BOLD), M(lines[1], 18, INK), M(lines[2], 18, MUTED)).arrange(DOWN, buff=0.12)
            txt.move_to([cx, -2.15, 0])
            self.add(panel, mesh, t1, txt)
        self.add(T("grey level: design density x (black = solid);  shapes: first mode, scaled;  dashed: undeformed mesh",
                   16, MUTED).move_to([0, -3.4, 0]))
