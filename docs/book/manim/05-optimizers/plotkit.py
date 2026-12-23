"""Small plotting helpers shared by the optimizer and sensitivity figures."""

from __future__ import annotations

import numpy as np
from manim import *

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

_WHITE = np.array([0xF8, 0xFA, 0xFC], float)
_INK = np.array([0x1E, 0x29, 0x3B], float)
_BLUE = np.array([0x25, 0x63, 0xEB], float)
_ORANGE = np.array([0xEA, 0x58, 0x0C], float)
_PALE = np.array([0xF1, 0xF5, 0xF9], float)
_SEQ = [np.array(c, float) for c in ([0xF8, 0xFA, 0xFC], [0xBF, 0xDB, 0xFE], [0x3B, 0x82, 0xF6], [0x1E, 0x3A, 0x8A], [0x0F, 0x17, 0x2A])]


def _seq(t):
    t = np.clip(t, 0, 1) * (len(_SEQ) - 1)
    i = np.minimum(t.astype(int), len(_SEQ) - 2)
    f = (t - i)[..., None]
    lo = np.stack([_SEQ[k] for k in range(len(_SEQ))])[i]
    hi = np.stack([_SEQ[k] for k in range(len(_SEQ))])[i + 1]
    return lo + f * (hi - lo)


def field_rgb(arr, cmap="seq", vmin=None, vmax=None, log=False):
    a = np.asarray(arr, float)
    if log:
        a = np.log10(np.maximum(np.abs(a), 1e-300))
    if cmap == "div":
        m = np.max(np.abs(a)) if vmax is None else vmax
        t = np.clip(a / m, -1, 1)[..., None]
        return np.where(t < 0, _PALE + (-t) * (_BLUE - _PALE), _PALE + t * (_ORANGE - _PALE))
    lo = np.min(a) if vmin is None else vmin
    hi = np.max(a) if vmax is None else vmax
    t = (a - lo) / max(hi - lo, 1e-300)
    if cmap == "density":
        t = np.clip(t, 0, 1)[..., None]
        return _WHITE + t * (_INK - _WHITE)
    return _seq(t)


def field_image(arr, width, center, cmap="seq", vmin=None, vmax=None, log=False, scale=10, frame=True):
    rgb = field_rgb(arr, cmap, vmin, vmax, log)
    img = ImageMobject(np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.set_width(width).move_to([center[0], center[1], 0])
    if not frame:
        return Group(img)
    fr = Rectangle(width=img.width, height=img.height, color=AXIS, stroke_width=1.4).move_to(img.get_center())
    return Group(img, fr)


def polyline(c2p, xs, ys, color, width=3.2, dashed=False):
    pts = [c2p(x, y) for x, y in zip(xs, ys)]
    m = VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(pts)
    if dashed:
        return DashedVMobject(m, num_dashes=max(8, len(pts) * 2), dashed_ratio=0.55)
    return m


def colorbar(center, width, label_lo, label_hi, cmap="seq", title=None, size=15):
    t = np.linspace(0, 1, 200)[None, :]
    if cmap == "div":
        rgb = field_rgb(2 * t - 1, "div", vmax=1)
    else:
        rgb = field_rgb(t, cmap, 0, 1)
    img = ImageMobject(np.kron(rgb, np.ones((8, 1, 1))).astype(np.uint8)).stretch_to_fit_width(width).stretch_to_fit_height(0.14)
    img.move_to([center[0], center[1], 0])
    g = Group(img, Rectangle(width=width, height=0.14, color=AXIS, stroke_width=1).move_to(img))
    g.add(M(label_lo, size, MUTED).next_to(img, LEFT, buff=0.12), M(label_hi, size, MUTED).next_to(img, RIGHT, buff=0.12))
    if title:
        g.add(M(title, size, INK).next_to(img, UP, buff=0.08))
    return g


def dot(p, color, r=0.07):
    return Dot([p[0], p[1], 0], radius=r, color=color)


def contour_lines(c2p, fn, xlim, ylim, levels, n=140, color="#CBD5E1", width=1.6, Z=None):
    """Marching-squares level curves of fn(X, Y) (vectorized) drawn as one VMobject per level."""
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    if Z is None:
        Z = fn(X, Y)
    out = VGroup()
    for lev in levels:
        vm = VMobject(stroke_color=color, stroke_width=width)
        S = Z - lev
        for j in range(n - 1):
            for i in range(n - 1):
                c = (S[j, i], S[j, i + 1], S[j + 1, i + 1], S[j + 1, i])
                if not np.all(np.isfinite(c)) or (min(c) > 0) or (max(c) < 0):
                    continue
                pts = []
                corners = ((xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1]))
                for k in range(4):
                    a, b = c[k], c[(k + 1) % 4]
                    if (a > 0) != (b > 0) and a != b:
                        t = a / (a - b)
                        p, q = corners[k], corners[(k + 1) % 4]
                        pts.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                for m in range(0, len(pts) - 1, 2):
                    vm.start_new_path(c2p(*pts[m]))
                    vm.add_line_to(c2p(*pts[m + 1]))
        if len(vm.points):
            out.add(vm)
    return out
