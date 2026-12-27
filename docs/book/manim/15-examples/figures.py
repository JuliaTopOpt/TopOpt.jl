"""Computed Manim figures for "Examples in the Software".

The data are the outputs of the TopOpt.jl scripts in ``runs/`` next to this
file (``ladder.jl``, ``ladder2.jl``, ``extra.jl``): final physical densities
(``*_final.txt``, one row per element column x, one column per element row y,
Ferrite cell order), iteration snapshots, and per-evaluation histories
(``*_hist.txt``: evaluation, compliance, volume fraction, gray fraction).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

RUNS = Path(os.environ.get("TOPOPT_RUNS", Path(__file__).resolve().parent / "runs"))


def _arr(name):
    """Read a TopOpt.jl design file and return an image array (rows top to bottom)."""
    a = np.loadtxt(RUNS / name)  # shape (nelx, nely), y index from bottom
    return a.T[::-1, :]


def _img(x, width):
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    scale = max(1, int(round(480 / x.shape[1])))
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    im = ImageMobject(rgb.astype(np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.set_width(width)
    return im


def _framed(x, width, center):
    im = _img(x, width).move_to(center)
    fr = Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(center)
    return Group(im, fr)


def _gray(x):
    return float(((x > 0.1) & (x < 0.9)).mean())


def _log_axes(origin, width, height, n, lo, hi, ticks, xticks, label_font=14, x_label_buff=0.4, y_label=None, y_label_buff=0.6):
    return make_plot_axes(origin=origin, width=width, height=height, xlim=(0, n), ylim=(np.log10(lo), np.log10(hi)),
                          xticks=xticks, yticks=[np.log10(v) for v in ticks], ytick_labels=[f"{v:g}" for v in ticks],
                          x_label="iteration", y_label=y_label, label_font=label_font, tick_font=13, x_label_buff=x_label_buff,
                          y_label_buff=y_label_buff)


def _curve(c2p, ys, lo, hi, color):
    pts = [c2p(i + 1, np.log10(np.clip(v, lo, hi))) for i, v in enumerate(ys)]
    return VMobject(color=color, stroke_width=3).set_points_as_corners(pts)


class LadderResults(Scene):
    """Steps 4 and 5 of the ladder on the 60 x 20 cantilever."""

    def construct(self):
        self.camera.background_color = BG
        head = header("The ladder, executed: steps 4 and 5",
                      "TopOpt.jl 0.18.2, 60 × 20 cantilever, volume ≤ 0.5, density filter rmin = 2, MMA87")
        out = Group()
        out.add(rounded_panel([-3.55, 0.95, 0], 6.85, 3.2), rounded_panel([3.55, 0.95, 0], 6.85, 3.2), rounded_panel([0, -2.25, 0], 14.0, 2.85))
        h4 = np.loadtxt(RUNS / "step4_hist.txt")
        x4 = _arr("step4_final.txt")
        out.add(T("Step 4: p = 3 from a uniform start", 17, BLUE, BOLD).move_to([-3.55, 2.3, 0]))
        out.add(_framed(x4, 2.6, [-5.25, 0.85, 0]))
        out.add(T(f"c = {h4[-1, 1]:.1f}", 14, INK).move_to([-5.25, -0.1, 0]))
        out.add(T(f"gray {100 * _gray(x4):.0f}%", 14, INK).move_to([-5.25, -0.38, 0]))
        n4 = len(h4)
        # raised and narrowed: "iteration" sat on the panel border and the last tick label poked out of the panel
        c2p, ax = _log_axes((-2.95, 0.12), 2.6, 1.7, n4, 150, 1000, [200, 500, 1000], [0, 100, 200], x_label_buff=0.5)
        out.add(ax, _curve(c2p, h4[:, 1], 150, 1000, BLUE))
        out.add(T("compliance", 12, MUTED).move_to(c2p(n4 * 0.62, np.log10(800))))
        h5 = np.loadtxt(RUNS / "step5_hist.txt")
        marks = np.atleast_1d(np.loadtxt(RUNS / "step5_marks.txt")).astype(int)
        n5 = len(h5)
        out.add(T("Step 5: continuation p = 1, 1.5, 2, 2.5, 3", 17, PURPLE, BOLD).move_to([3.55, 2.3, 0]))
        xt = list(range(0, n5 + 1, 100 if n5 > 300 else 50))
        c2q, ax2 = _log_axes((0.75, 0.12), 5.4, 1.7, n5, 130, 230, [150, 200], xt, x_label_buff=0.5)
        out.add(ax2, _curve(c2q, h5[:, 0], 130, 230, PURPLE))
        for m in marks[:-1]:
            out.add(DashedLine(c2q(m + 0.5, np.log10(130)), c2q(m + 0.5, np.log10(230)), color=AXIS, stroke_width=1.3, dash_length=0.05))
        out.add(T("dashed: p raised", 12, MUTED).move_to([3.45, 1.98, 0]))  # above the plot: inside, the spike and a dashed line crossed it
        ps = [1.0, 1.5, 2.0, 2.5, 3.0]
        out.add(T("Designs at the end of each continuation stage (physical, filtered field)", 15, INK, BOLD).move_to([0, -0.98, 0]))
        start = 0
        for k, (p, m) in enumerate(zip(ps, marks)):
            x = _arr(f"step5_p{p}_final.txt")
            cx = -5.6 + 2.8 * k
            out.add(_framed(x, 2.55, [cx, -2.05, 0]))
            out.add(T(f"p = {p:g}: c = {h5[m - 1, 0]:.1f}", 13, INK).move_to([cx, -2.75, 0]))
            out.add(T(f"{m - start} evals, gray {100 * _gray(x):.0f}%", 12, MUTED).move_to([cx, -3.02, 0]))
            start = m
        self.add(head, out)


class CompleteLoop(Scene):
    """The 160 x 80 density-based complete loop as printed in the chapter."""

    def construct(self):
        self.camera.background_color = BG
        h = np.loadtxt(RUNS / "full_hist.txt")
        x = _arr("full_final.txt")
        n = len(h)
        head = header("Output of the density-based complete loop",
                      "TopOpt.jl 0.18.2, 160 × 80 cantilever, p = 3, rmin = 2, volume ≤ 0.5, MMA87, maxiter = 100")
        out = Group()
        out.add(rounded_panel([-3.3, 0.6, 0], 7.3, 4.2), rounded_panel([3.85, 0.6, 0], 6.2, 4.2))
        out.add(T("Final physical design (filtered densities)", 16, INK, BOLD).move_to([-3.3, 2.4, 0]))
        out.add(_framed(x, 6.6, [-3.3, 0.55, 0]))
        out.add(T(f"c = {h[-1, 1]:.2f}   volume {h[-1, 2]:.3f}   gray {100 * _gray(x):.0f}%", 14, INK).move_to([-3.3, -1.25, 0]))
        out.add(T("History", 16, INK, BOLD).move_to([3.85, 2.4, 0]))
        lo, hi = 50, 2000
        c2p, ax = _log_axes((1.85, -0.95), 3.95, 2.9, n, lo, hi, [100, 300, 1000], [0, 25, 50, 75, 100],
                            y_label="compliance", y_label_buff=0.75)
        out.add(ax, _curve(c2p, h[:, 1], lo, hi, BLUE))
        g2p = lambda i, g: c2p(i, np.log10(lo) + g * (np.log10(hi) - np.log10(lo)))
        out.add(Line(g2p(n, 0), g2p(n, 1), color=ORANGE, stroke_width=1.5))
        for g in (0, 0.5, 1):
            out.add(Line(g2p(n, g), g2p(n, g) + RIGHT * 0.08, color=ORANGE, stroke_width=1.5),
                    T(f"{int(100 * g)}%", 13, ORANGE).next_to(g2p(n, g), RIGHT, buff=0.12))
        out.add(T("gray", 14, ORANGE).rotate(PI / 2).next_to(g2p(n, 0.5), RIGHT, buff=0.62))
        out.add(VMobject(color=ORANGE, stroke_width=3).set_points_as_corners([g2p(i + 1, v) for i, v in enumerate(h[:, 3])]))
        out.add(VGroup(legend_row("compliance (left, log axis)", BLUE, font_size=16), legend_row("gray fraction (right axis)", ORANGE, font_size=16)).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([4.15, 0.85, 0]))
        snaps = [k for k in (1, 5, 10, 20, 40, 60) if (RUNS / f"full_snap{k}.txt").exists()]
        out.add(T("Physical design at selected iterations", 15, INK, BOLD).move_to([0, -1.9, 0]))
        items = [(k, _arr(f"full_snap{k}.txt")) for k in snaps] + [(n, x)]
        w = 13.4 / len(items)
        for j, (k, xx) in enumerate(items):
            cx = -6.7 + w * (j + 0.5)
            out.add(_framed(xx, w - 0.2, [cx, -2.75, 0]))
            out.add(T("final (100 iterations)" if j == len(items) - 1 else f"evaluation {k}", 12, MUTED).move_to([cx, -3.55, 0]))
        self.add(head, out)


class GradientSweep(Scene):
    """Finite-difference step sweep for the ladder's step 2/3 gradient checks."""

    def construct(self):
        self.camera.background_color = BG
        head = header("Step 2 and 3 gradient checks: the error depends on h",
                      "TopOpt.jl 0.18.2, 60 × 20 cantilever; Zygote gradient vs finite differences")
        out = Group()
        specs = [("fdsweep_p1.txt", "Step 2: p = 1, no filter, x = 0.5", -3.55), ("fdsweep_p3filt.txt", "Step 3: p = 3, filter rmin = 2, x = 0.5", 3.55)]
        for fname, title, cx in specs:
            M_ = np.loadtxt(RUNS / fname)
            out.add(rounded_panel([cx, -0.35, 0], 6.85, 5.6))
            out.add(T(title, 16, INK, BOLD).move_to([cx, 2.1, 0]))
            c2p, ax = make_plot_axes(origin=(cx - 2.2, -2.35), width=4.75, height=3.7, xlim=(-10, -1), ylim=(-12, 0),
                                     xticks=[-10, -8, -6, -4, -2], xtick_labels=["1e-10", "1e-8", "1e-6", "1e-4", "1e-2"],
                                     yticks=[-12, -9, -6, -3, 0], ytick_labels=["1e-12", "1e-9", "1e-6", "1e-3", "1"],
                                     x_label="step h", y_label="relative error", y_label_buff=0.85, label_font=14, tick_font=12, x_label_buff=0.42)
            out.add(ax)
            lh = np.log10(M_[:, 0])
            for col_i, color in [(1, TEAL), (2, BLUE), (3, ORANGE)]:
                v = np.log10(np.clip(M_[:, col_i], 1e-12, 1.0))
                out.add(VMobject(color=color, stroke_width=3).set_points_as_corners([c2p(a, b) for a, b in zip(lh, v)]))
            j = int(np.argmin(M_[:, 2]))
            out.add(Dot(c2p(lh[j], np.log10(M_[j, 2])), radius=0.06, color=BLUE))
            out.add(T(f"best {M_[j, 2]:.0e} at h = {M_[j, 0]:.0e}", 12, BLUE).next_to(c2p(lh[j], np.log10(M_[j, 2])), DOWN, buff=0.12))
            k6 = int(np.argmin(np.abs(lh + 6)))
            out.add(Dot(c2p(lh[k6], np.log10(M_[k6, 1])), radius=0.06, color=TEAL))
            k4 = int(np.argmin(np.abs(lh + 4)))
            out.add(Dot(c2p(lh[k4], np.log10(M_[k4, 1])), radius=0.06, color=TEAL))
            out.add(T("h = 1e-6", 11, TEAL).next_to(c2p(lh[k6], np.log10(M_[k6, 1])), DOWN + LEFT, buff=0.12).shift(LEFT * 0.3))  # clear of the descending curves
            out.add(T("h = 1e-4 (ladder)", 11, TEAL).next_to(c2p(lh[k4], np.log10(M_[k4, 1])), DOWN + LEFT, buff=0.05))
        leg = VGroup(legend_row("central, coordinate 37", TEAL, font_size=13), legend_row("central, random unit direction", BLUE, font_size=13),
                     legend_row("forward, random unit direction", ORANGE, font_size=13)).arrange(RIGHT, buff=0.5).move_to([0, -3.45, 0])
        out.add(leg)
        self.add(head, out)
