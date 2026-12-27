"""Manim figure for the Glossary: a visual index of seven key terms."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from manim import *
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

PW, PH = 3.35, 3.05  # panel width/height


def _img(rgb, width):
    im = ImageMobject(np.asarray(rgb, dtype=np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.set_width(width)
    return im


def _density_rgb(x, scale):
    lo = np.array([0xF8, 0xFA, 0xFC], float)
    hi = np.array([0x1E, 0x29, 0x3B], float)
    rgb = lo[None, None] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None]
    return np.kron(rgb, np.ones((scale, scale, 1)))


def _checkerboard_crop():
    """Real unfiltered SIMP design (p = 3, no filter) computed with TopOpt.jl (topopt_simp)."""
    cache = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-glossary-nofilt.npy"
    if cache.exists():
        return np.load(cache)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from topopt_simp import cantilever_bc
    from topopt_simp import simp

    s, _ = simp(60, 20, 0.5, 3.0, 1.0, bc=cantilever_bc, maxit=150, record_every=1000, filt="none", tol=0.005)
    x = s[-1][1]
    np.save(cache, x)
    return x


class GlossaryVisualIndex(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Glossary visual index", "Seven terms that are easier to see than to read")
        self.add(head)
        top = [-5.25, -1.75, 1.75, 5.25]
        bot = [-3.5, 0.0, 3.5]
        centers = [(x, 0.95) for x in top] + [(x, -2.3) for x in bot]
        titles = ["Checkerboard", "Hourglass mode", "Signed distance", "Marching squares", "KKT geometry", "PSD cone (slice)", "Most probable point"]
        builders = [self.checker, self.hourglass, self.signed, self.marching, self.kkt, self.psd, self.mpp]
        for (cx, cy), title, b in zip(centers, titles, builders):
            self.add(rounded_panel([cx, cy, 0], PW, PH))
            self.add(T(title, 17, INK, BOLD).move_to([cx, cy + PH / 2 - 0.22, 0]))
            b(np.array([cx, cy - 0.12, 0]))

    def cap(self, c, text):
        lines = text.split("\n")
        self.add(VGroup(*[T(ln, 12, MUTED) for ln in lines]).arrange(DOWN, buff=0.03)
                 .move_to(c + np.array([0, -PH / 2 + 0.3 + 0.17 * (len(lines) - 1), 0])))

    # (a) checkerboard: real unfiltered SIMP result, zoomed
    def checker(self, c):
        x = _checkerboard_crop()
        crop = x[5:15, 33:49]
        im = _img(_density_rgb(crop, 12), 2.9).move_to(c + np.array([0, 0.08, 0]))
        fr = Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(im)
        self.add(im, fr)
        self.cap(c, "unfiltered SIMP, 16 × 10 zoom")

    # (b) hourglass mode of a bilinear quad
    def hourglass(self, c):
        s = 0.85
        xi = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
        a = 0.35
        ux = a * xi[:, 0] * xi[:, 1]
        und = [c + s * np.array([p[0], p[1], 0]) for p in xi]
        dfm = [c + s * np.array([p[0] + u, p[1], 0]) for p, u in zip(xi, ux)]
        self.add(DashedVMobject(Polygon(*und, color=AXIS, stroke_width=2), num_dashes=28))
        self.add(Polygon(*dfm, color=ROSE, stroke_width=3.5, fill_color=ROSE, fill_opacity=0.12))
        for p in dfm:
            self.add(Dot(p, radius=0.05, color=ROSE))
        self.add(Dot(c, radius=0.07, color=BLUE))
        self.add(T("1 Gauss point:", 11, BLUE).move_to(c + np.array([0, -0.22, 0])))
        self.add(T("zero strain", 11, BLUE).move_to(c + np.array([0, -0.4, 0])))
        self.cap(c, "u_x = a ξη: zero-energy mode")

    # (c) signed distance to a circle, positive inside
    def signed(self, c):
        n = 120
        r0 = 0.8
        g = np.linspace(-1.4, 1.4, n)
        X, Y = np.meshgrid(g, -g)
        phi = r0 - np.hypot(X, Y)
        t = np.clip(phi / 1.0, -1, 1)
        pos = np.array([0x25, 0x63, 0xEB], float)
        neg = np.array([0xEA, 0x58, 0x0C], float)
        wh = np.array([255, 255, 255], float)
        rgb = np.where(t[..., None] > 0, wh + t[..., None] * (pos - wh) * 0.75, wh - t[..., None] * (neg - wh) * 0.75)
        w = 2.35
        im = _img(rgb, w).move_to(c + np.array([0, 0.08, 0]))
        self.add(im)
        cc = im.get_center()
        sc = w / 2.8
        for lev in [-0.4, 0.4]:
            r = r0 - lev
            self.add(DashedVMobject(Circle(radius=r * sc, color=MUTED, stroke_width=1.4).move_to(cc), num_dashes=30))
        self.add(Circle(radius=r0 * sc, color=INK, stroke_width=3).move_to(cc))
        self.add(on_bg(T("φ > 0", 14, BLUE, BOLD).move_to(cc)))
        self.add(on_bg(T("φ < 0", 14, ORANGE, BOLD).move_to(cc + np.array([0.85, -1.0, 0]))))
        self.cap(c, "φ = 0 on Γ, |∇φ| = 1")

    # (d) marching squares on nodal values
    def marching(self, c):
        n = 5
        h = 0.55
        o = c + np.array([-(n - 1) * h / 2, -(n - 1) * h / 2 + 0.1, 0])
        P = lambda i, j: o + np.array([i * h, j * h, 0])
        phi = np.array([[1.25 - np.hypot(i - 2.3, j - 1.8) for j in range(n)] for i in range(n)])
        for i in range(n):
            self.add(Line(P(i, 0), P(i, n - 1), color=GRID, stroke_width=1.2))
            self.add(Line(P(0, i), P(n - 1, i), color=GRID, stroke_width=1.2))
        for i in range(n - 1):
            for j in range(n - 1):
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                pts = []
                for k in range(4):
                    a, b = corners[k], corners[(k + 1) % 4]
                    fa, fb = phi[a], phi[b]
                    if (fa > 0) != (fb > 0):
                        t = fa / (fa - fb)
                        pts.append(P(*a) + t * (P(*b) - P(*a)))
                for k in range(0, len(pts) - 1, 2):
                    self.add(Line(pts[k], pts[k + 1], color=PURPLE, stroke_width=4))
        for i in range(n):
            for j in range(n):
                col = BLUE if phi[i, j] > 0 else ORANGE
                self.add(Dot(P(i, j), radius=0.06, color=col))
        self.cap(c, "blue φ > 0, orange φ < 0 → cut")

    # (e) KKT: -grad f = lambda grad g at the constrained optimum
    def kkt(self, c):
        s = 0.62
        tgt = np.array([2.0, 1.5])
        xs = np.array([1.25, 0.75])
        o = c + np.array([-1.15, -1.0, 0])
        Q = lambda p: o + s * np.array([p[0], p[1], 0])
        feas = Polygon(Q([0, 0]), Q([2, 0]), Q([0, 2]), stroke_width=0, fill_color=GREEN, fill_opacity=0.15)
        self.add(feas, Line(Q([2.0, 0]), Q([0, 2.0]), color=GREEN, stroke_width=2.5))
        for r in [0.45, 0.75, 1.35]:
            self.add(Circle(radius=r * s, color=GRID, stroke_width=1.6).move_to(Q(tgt)))
        self.add(Circle(radius=np.hypot(*(tgt - xs)) * s, color=AXIS, stroke_width=2).move_to(Q(tgt)))
        self.add(Dot(Q(tgt), radius=0.04, color=MUTED))
        self.add(Dot(Q(xs), radius=0.07, color=INK))
        self.add(Arrow(Q(xs), Q(xs + 0.6 * np.array([1, 1])), buff=0, color=ORANGE, stroke_width=4, max_tip_length_to_length_ratio=0.3))
        self.add(Arrow(Q(xs), Q(xs + 0.6 * np.array([-1, -1])), buff=0, color=BLUE, stroke_width=4, max_tip_length_to_length_ratio=0.3))
        self.add(T("λ∇g", 12, ORANGE, BOLD).move_to(Q(xs + np.array([0.95, 0.35]))))
        self.add(T("∇f", 12, BLUE, BOLD).move_to(Q(xs + np.array([-0.85, -0.45]))))
        self.add(T("g ≤ 0", 12, GREEN).move_to(Q([0.35, 1.0])))
        self.add(T("x*", 12, INK).move_to(Q(xs + np.array([0.12, -0.42]))))  # feasible side, off the constraint line
        self.cap(c, "∇f + λ∇g = 0, λ = 1.5 ≥ 0")

    # (f) PSD cone: trace-one slice of 2x2 symmetric matrices
    def psd(self, c):
        s = 1.42
        cc = c + np.array([0, 0.2, 0])
        self.add(Square(side_length=s * 1.2, color=GRID, stroke_width=1.2, fill_color=ROSE, fill_opacity=0.08).move_to(cc))
        self.add(Circle(radius=s * 0.5, color=BLUE, stroke_width=3, fill_color=BLUE, fill_opacity=0.18).move_to(cc))
        self.add(T("PD", 13, BLUE, BOLD).move_to(cc + np.array([-0.25, 0.22, 0])))
        self.add(T("indefinite", 11, ROSE).move_to(cc + np.array([s * 0.62 + 0.15, -s * 0.5, 0])))
        self.add(Line(cc + np.array([-s * 0.6, 0, 0]), cc + np.array([s * 0.6, 0, 0]), color=GRID, stroke_width=1))
        self.add(Line(cc + np.array([0, -s * 0.6, 0]), cc + np.array([0, s * 0.6, 0]), color=GRID, stroke_width=1))
        self.add(T("x", 11, MUTED).move_to(cc + np.array([s * 0.6 + 0.12, 0.0, 0])))
        self.add(T("y", 11, MUTED).move_to(cc + np.array([0.0, s * 0.6 + 0.14, 0])))  # above the box, not on the axis
        self.cap(c, "[[½+x, y], [y, ½−x]] ⪰ 0 iff\nx² + y² ≤ ¼; rim: singular")

    # (g) MPP in standard normal space
    def mpp(self, c):
        s = 0.3
        o = c + np.array([-0.55, -0.45, 0])
        Q = lambda p: o + s * np.array([p[0], p[1], 0])
        g = lambda u: 3.0 - 0.6 * u[0] - 0.8 * u[1] - 0.12 * (0.8 * u[0] - 0.6 * u[1]) ** 2
        res = minimize(lambda u: u @ u, np.array([1.0, 1.0]), constraints=[{"type": "eq", "fun": g}])
        us = res.x
        beta = np.linalg.norm(us)
        for r in [1, 2]:
            self.add(Circle(radius=r * s, color=GRID, stroke_width=1.5).move_to(Q([0, 0])))
        tt = np.linspace(-3.2, 3.2, 200)
        pts = []
        for t in tt:
            # parametrize along the tangent direction, solve g = 0 along the normal (0.6, 0.8)
            base = t * np.array([0.8, -0.6])
            lo, hi = -2.0, 8.0
            for _ in range(60):
                m = 0.5 * (lo + hi)
                if g(base + m * np.array([0.6, 0.8])) > 0:
                    lo = m
                else:
                    hi = m
            p = base + lo * np.array([0.6, 0.8])
            if -1.6 < p[0] < 5.2 and -1.4 < p[1] < 4.3:
                pts.append(Q(p))
        self.add(VMobject(color=ROSE, stroke_width=3).set_points_smoothly(pts))
        self.add(Line(Q([0, 0]), Q(us), color=INK, stroke_width=2.5))
        self.add(Dot(Q([0, 0]), radius=0.05, color=INK), Dot(Q(us), radius=0.07, color=ROSE))
        self.add(T(f"β = {beta:.2f}", 12, INK).move_to(Q(us * 0.5) + np.array([-0.38, 0.12, 0])))
        self.add(T("MPP", 12, ROSE, BOLD).move_to(Q(us) + np.array([0.33, 0.12, 0])))
        self.add(T("g(u) = 0", 11, ROSE).move_to(Q([5.0, 0.2])))
        self.cap(c, "failure point closest to 0")
