"""B-spline spaces as built-in filters (Chapter 7).

All data are computed by `bspline.jl` with TopOpt.jl and stored in
`julia_out/`; this file only draws them.

    BSplineBasis        the uniform B-spline basis of degree 0-3 (1600 × 900)
    BSplineKnotSpans    Qian's half-MBB beam in B-spline spaces of different
                        knot spans and degrees (1600 × 900)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"
COLORS = [BLUE, ORANGE, TEAL, PURPLE, ROSE, AMBER, GREEN]
LIGHT = np.array([0xF8, 0xFA, 0xFC], dtype=float)
DARK = np.array([0x1E, 0x29, 0x3B], dtype=float)


def _basis():
    x, rows = None, {}
    for line in open(DATA / "bspline_basis.txt"):
        key, *vals = line.split()
        v = np.array(list(map(float, vals)))
        if key == "x":
            x = v
        else:
            rows.setdefault(key, []).append(v)
    return x, rows


def _runs():
    out = {}
    for line in open(DATA / "bspline_runs.txt"):
        label, c, it, *vals = line.split()
        out[label] = (float(c), int(it), np.array(list(map(float, vals))).reshape(32, 96))
    return out


def density_image(rho, width, scale=4):
    rgb = LIGHT + np.clip(rho, 0, 1)[..., None] * (DARK - LIGHT)
    rgb = np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8)
    im = ImageMobject(rgb)
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.scale_to_fit_width(width)
    return im


class BSplineBasis(Scene):
    def construct(self):
        self.camera.background_color = BG
        x, rows = _basis()
        self.add(header(
            "Uniform B-spline basis functions",
            "four knot spans of width δ = 2 on [0, 8]; computed with BSplineDensityMap and bspline_field",
        ))
        W, H = 5.6, 1.7
        origins = [(-6.6, 0.55), (0.9, 0.55), (-6.6, -2.55), (0.9, -2.55)]
        for p, (ox, oy) in enumerate(origins):
            c2p, ax = make_plot_axes(
                (ox, oy), W, H, (0, 8), (0, 1.05), [0, 2, 4, 6, 8], [0, 0.5, 1],
                xtick_labels=["0", "δ", "2δ", "3δ", "4δ"], tick_font=14,
            )
            self.add(ax)
            funcs = rows[f"p{p}"]
            total = np.sum(funcs, axis=0)
            for j, f in enumerate(funcs):
                pts = [c2p(a, b) for a, b in zip(x, f)]
                if p == 0:  # piecewise constant: draw each step separately
                    on = f > 0.5
                    xs = x[on]
                    if len(xs):
                        self.add(Line(c2p(xs[0], 1), c2p(xs[-1], 1), color=COLORS[j % 7], stroke_width=4))
                    continue
                self.add(VMobject().set_points_as_corners(pts).set_stroke(COLORS[j % 7], 3.6))
            self.add(DashedVMobject(
                VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(x, total)]),
                num_dashes=40).set_stroke(INK, 2))
            n = len(funcs)
            self.add(T(f"degree p = {p}: {n} functions, each spans {p + 1} knot interval{'s' if p else ''}",
                       17, INK, BOLD).move_to([ox + W / 2, oy + H + 0.3, 0]))
        self.add(T("dashed: the sum of the basis functions, 1 everywhere in [0, 8]; "
                   "a density is a weighted average of the p + 1 coefficients above it",
                   16, MUTED).move_to([0, -3.65, 0]))


class BSplineKnotSpans(Scene):
    def construct(self):
        self.camera.background_color = BG
        runs = _runs()
        self.add(header(
            "Fewer knot spans or a higher degree: a coarser built-in filter",
            "half MBB beam of Qian (2013), 96 × 32 Q4 elements, volume 0.5, MMA; "
            "computed with BSplineDensityMap (Qian's compliance in brackets)",
        ))
        panels = [
            ("p2_D192x64", "p = 2, 192 × 64 knot spans", 184.86, "checkerboards: spans finer than elements"),
            ("p2_D123x41", "p = 2, 123 × 41 knot spans", 199.12, "the finest checkerboard-free space"),
            ("p2_D96x32", "p = 2, 96 × 32 knot spans", 204.18, "one span per element"),
            ("p2_D48x16", "p = 2, 48 × 16 knot spans", 223.27, "thick members, fewer holes"),
            ("p4_D192x64", "p = 4, 192 × 64 knot spans", 196.61, "higher degree: fewer checkerboard patches"),
            ("p6_D192x64", "p = 6, 192 × 64 knot spans", 200.85, "higher still: checkerboard-free"),
        ]
        W = 4.3
        pos = [(-4.6, 1.15), (0.0, 1.15), (4.6, 1.15), (-4.6, -1.95), (0.0, -1.95), (4.6, -1.95)]
        for (key, title, ref, note), (cx, cy) in zip(panels, pos):
            c, it, rho = runs[key]
            im = density_image(rho, W).move_to([cx, cy, 0])
            frame = Rectangle(width=im.width, height=im.height, stroke_color=GRID, stroke_width=1.2).move_to(im)
            self.add(im, frame,
                     T(title, 17, INK, BOLD).next_to(im, UP, buff=0.12),
                     T(f"c = {c:.2f}  ({ref:.2f}),  {it} iterations", 15, BLUE).next_to(im, DOWN, buff=0.1),
                     T(note, 14, MUTED).next_to(im, DOWN, buff=0.42))
