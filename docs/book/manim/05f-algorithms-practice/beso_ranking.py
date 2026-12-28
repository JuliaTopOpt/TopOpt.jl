"""BESO ranking on a real run (review item 825).

BESORanking: the computed BESO run of beso_data.py (80x40 cantilever,
er = 0.02, rmin = 3, p = 3, averaged sensitivities). Each frame shows the
design with the cells removed or added in that iteration, the averaged
sensitivities sorted in decreasing order with the bisection threshold and the
temporary volume target, and the compliance history. Render with manim from
this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from book_style import *  # noqa: E402,F403

SOLID = np.array([30, 41, 59])
VOID = np.array([248, 250, 252])
REMOVED = np.array([225, 29, 72])
ADDED = np.array([21, 128, 61])
FLOOR = 1e-4


def design_rgb(prev, cur):
    rgb = np.where(cur[..., None] > 0.5, SOLID, VOID)
    rgb = np.where(((prev > 0.5) & (cur < 0.5))[..., None], REMOVED, rgb)
    rgb = np.where(((prev < 0.5) & (cur > 0.5))[..., None], ADDED, rgb)
    return rgb.astype(np.uint8)


class BESORanking(Scene):
    def construct(self):
        from beso_data import cached

        self.camera.background_color = BG
        d = cached()
        frames, comps, avgs, ths = d["frames"], d["comps"], d["avgs"], d["ths"]
        n = len(frames)
        self.add(header("BESO on a real run: rank, threshold, update",
                        "80×40 cantilever, er = 0.02, r<sub>min</sub> = 3, p = 3, averaged sensitivities (computed)"))

        # left: design
        cx, cy, w = -3.55, 0.35, 6.2

        def design_img(i):
            prev = np.ones_like(frames[0]) if i == 0 else frames[i - 1]
            img = ImageMobject(np.kron(design_rgb(prev, frames[i]), np.ones((8, 8, 1), dtype=np.uint8)))
            img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            img.width = w
            return img.move_to([cx, cy, 0])

        self.add(Rectangle(width=w + 0.05, height=w / 2 + 0.05, stroke_color=PANEL_STROKE, stroke_width=1.5)
                 .move_to([cx, cy, 0]))
        key = VGroup(*[
            VGroup(Square(0.2, fill_color=rgb_to_color(c / 255), fill_opacity=1, stroke_width=0.8,
                          stroke_color=AXIS), T(lab, 15, INK)).arrange(RIGHT, buff=0.1)
            for c, lab in ((SOLID, "solid"), (REMOVED, "removed now"), (ADDED, "added now"))
        ]).arrange(RIGHT, buff=0.4).move_to([cx, cy - w / 4 - 0.35, 0])
        self.add(key)

        # right top: sorted sensitivities (log scale, normalized by the largest)
        c2s, ax_s = make_plot_axes((1.35, 0.15), 4.9, 2.2, (0, 1), (np.log10(FLOOR), 0),
                                   [0, 0.25, 0.5, 0.75, 1], [-4, -2, 0],
                                   ytick_labels=["10⁻⁴", "10⁻²", "1"],
                                   x_label=None, y_label="sensitivity / max", y_label_buff=0.8,
                                   tick_font=14, label_font=16)
        self.add(ax_s, M("cells ranked by sensitivity (fraction of all cells)", 15, MUTED)
                 .move_to(c2s(0.5, np.log10(FLOOR)) + DOWN * 0.48))
        for j, (col, lab) in enumerate([(BLUE, "kept solid"), (AXIS, "set void")]):
            y = -3.0 - 0.55 * j
            self.add(Line(c2s(0.04, y), c2s(0.12, y), color=col, stroke_width=3.2),
                     T(lab, 14, INK).next_to(c2s(0.13, y), RIGHT, buff=0.08))
        # right bottom: compliance
        cmax = float(np.max(comps)) * 1.1
        c2c, ax_c = make_plot_axes((1.35, -2.75), 4.9, 1.6, (0, 20 * int(np.ceil(n / 20))), (0, cmax),
                                   [0, 20, 40, 60], [0, round(cmax / 2), round(cmax)],
                                   x_label="iteration", y_label="compliance", y_label_buff=0.8,
                                   tick_font=14, label_font=16)
        self.add(ax_c)

        dyn = Group()
        self.add(dyn)
        N = frames[0].size
        r = (np.arange(N) + 0.5) / N
        for i in range(n):
            self.remove(dyn)
            dyn = Group()
            dyn.add(design_img(i))
            s = np.sort(avgs[i])[::-1]
            s = np.log10(np.maximum(s / s[0], FLOOR))
            th = np.log10(max(ths[i] / np.sort(avgs[i])[-1], FLOOR))
            vfrac = frames[i].mean()
            k = int(round(vfrac * N))
            pts = [c2s(x, y) for x, y in zip(r[::8], s[::8])]
            kept = VMobject(stroke_color=BLUE, stroke_width=3.2).set_points_as_corners(pts[: k // 8 + 1])
            gone = VMobject(stroke_color=AXIS, stroke_width=3.2).set_points_as_corners(pts[k // 8:])
            dyn.add(kept, gone)
            dyn.add(DashedLine(c2s(0, th), c2s(1, th), color=ROSE, stroke_width=2, dash_length=0.08))
            dyn.add(on_bg(M("threshold", 14, ROSE).next_to(c2s(0.02, th), DOWN, buff=0.05, aligned_edge=LEFT)))
            dyn.add(DashedLine(c2s(vfrac, np.log10(FLOOR)), c2s(vfrac, 0), color=TEAL, stroke_width=2,
                               dash_length=0.08))
            dyn.add(M(f"target V = {vfrac:.2f}", 14, TEAL).next_to(c2s(min(vfrac, 0.84), 0), UP, buff=0.05))
            cp = [c2c(j + 1, comps[j]) for j in range(i + 1)]
            if i:
                dyn.add(VMobject(stroke_color=BLUE, stroke_width=3).set_points_as_corners(cp))
            dyn.add(Dot(cp[-1], radius=0.05, color=BLUE))
            dyn.add(VGroup(M(f"iteration {i + 1}", 19, INK, BOLD), M(f"c = {comps[i]:.1f}", 17, MUTED))
                    .arrange(RIGHT, buff=0.4).move_to([cx, cy + w / 4 + 0.3, 0]))
            self.add(dyn)
            self.wait(0.14 if i < n - 1 else 2.5)
