"""How each design representation of TopOpt.jl becomes element densities.

All fields and densities are computed by `pipeline.jl` with TopOpt.jl and
stored in `julia_out/`; this file only draws them.

    RepresentationPipeline  static figure, 4 rows × 3 columns (render 1600 × 1464)
    ComponentMotion         animation of four components and their densities
                            (render 1600 × 900)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from book_style import *  # noqa: E402,F403
from figures import component_outline, density_image, tdf_image  # noqa: E402

DATA = Path(__file__).resolve().parent / "julia_out"
NX, NY = 40, 20


def _pipeline():
    out = {}
    for line in open(DATA / "pipeline.txt"):
        key, *vals = line.split()
        out[key] = np.array(list(map(float, vals)))
    return out


def _frame(im):
    return Rectangle(width=im.width, height=im.height, stroke_color=GRID, stroke_width=1.2).move_to(im)


def _to_scene(im):
    """Map mesh coordinates (0..NX, 0..NY) to scene points inside image im."""
    x0, y0 = im.get_left()[0], im.get_bottom()[1]
    s = im.width / NX
    return lambda p: np.array([x0 + s * p[0], y0 + s * p[1], 0])


def _capsule_outline(p1, p2, r, n=40):
    d = (p2 - p1) / np.linalg.norm(p2 - p1)
    a0 = np.arctan2(d[0], -d[1])  # normal direction
    pts = [p1 + r * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(a0, a0 + np.pi, n)]
    pts += [p2 + r * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(a0 + np.pi, a0 + 2 * np.pi, n)]
    return pts


class RepresentationPipeline(Scene):
    def construct(self):
        config.frame_height = 13.0
        config.frame_width = 13.0 * 1600 / 1464
        self.camera.frame_height = config.frame_height
        self.camera.frame_width = config.frame_width
        self.camera.background_color = BG
        d = _pipeline()
        W = 3.8
        cols = [-4.5, 0.0, 4.5]
        title = T("From design variables to element densities", 34, INK, BOLD).move_to([0, 6.05, 0])
        sub = T("one 40 × 20 cantilever mesh, four TopOpt.jl design representations (all fields computed)", 19, MUTED
                ).move_to([0, 5.5, 0])
        self.add(title, sub)
        for x, h in zip(cols, ["design variables", "intermediate field", "element densities ρ"]):
            self.add(T(h, 21, INK, BOLD).move_to([x, 0, 0]).align_to(np.array([0, 5.1, 0]), UP))

        rows = [
            ("Density", "PseudoDensities, DensityFilterFun, SigmoidProjectionFun",
             ["800 element values x ∈ [0, 1]", "density filter, r_min = 2", "sigmoid projection, β = 12"]),
            ("Level set", "SignedDistanceDensityMap",
             ["861 nodal signed distances φ", "φ interpolated: inside blue, outside orange", "area fraction of each cell inside φ > 0"]),
            ("Feature mapping: capsules", "CapsuleDensityMap",
             ["3 capsules: 15 variables (P, Q, r)", "signed distance to the nearest capsule", "smooth profile of the distance"]),
            ("Feature mapping: moving morphable components", "MorphableComponentDensityMap",
             ["4 components: 24 variables (x₀, y₀, L, t₁, t₂, θ)", "K-S union of the components' TDFs", "smoothed Heaviside, averaged over nodes"]),
        ]
        for i, (name, api, caps) in enumerate(rows):
            ly = 4.3 - 2.75 * i
            iy = ly - 1.25
            lab = VGroup(T(name, 20, INK, BOLD), T(api, 16, BLUE)).arrange(RIGHT, buff=0.3)
            lab.move_to([0, ly, 0]).align_to(np.array([cols[0] - W / 2, 0, 0]), LEFT)
            self.add(lab)
            ims = []
            if i == 0:
                ims = [density_image(d["density_x"].reshape(NY, NX), W, 8),
                       density_image(d["density_filtered"].reshape(NY, NX), W, 8),
                       density_image(d["density_rho"].reshape(NY, NX), W, 8)]
            elif i == 1:
                phi = d["levelset_phi"].reshape(NY + 1, NX + 1)
                blank = density_image(np.zeros((NY, NX)), W, 8)
                ims = [blank, tdf_image(phi / 4, W, 8), density_image(d["levelset_rho"].reshape(NY, NX), W, 8)]
            elif i == 2:
                blank = density_image(np.zeros((NY, NX)), W, 8)
                ims = [blank, tdf_image(-d["capsule_dist"].reshape(NY, NX) / 4, W, 8),
                       density_image(d["capsule_rho"].reshape(NY, NX), W, 8)]
            else:
                blank = density_image(np.zeros((NY, NX)), W, 8)
                ims = [blank, tdf_image(d["mmc_tdf"].reshape(NY + 1, NX + 1) * 2, W, 8),
                       density_image(d["mmc_rho"].reshape(NY, NX), W, 8)]
            for x, im, cap in zip(cols, ims, caps):
                im.move_to([x, iy, 0])
                self.add(im, _frame(im), T(cap, 15, MUTED).next_to(im, DOWN, buff=0.08))
            for a, b in [(0, 1), (1, 2)]:
                self.add(Arrow([cols[a] + W / 2 + 0.05, iy, 0], [cols[b] - W / 2 - 0.05, iy, 0], buff=0,
                               color=MUTED, stroke_width=4, max_tip_length_to_length_ratio=0.45))
            f = _to_scene(ims[0])
            if i == 1:  # nodal values as coloured dots
                phi = d["levelset_phi"].reshape(NY + 1, NX + 1)
                dots = VGroup()
                for jj in range(NY + 1):
                    for ii in range(NX + 1):
                        v = phi[NY - jj, ii]
                        col = BLUE if v > 0 else ORANGE
                        dots.add(Dot(f([ii, jj]), radius=0.012 + 0.008 * min(abs(v), 4), color=col))
                self.add(dots)
            elif i == 2:
                xc = d["capsule_x"]
                for k in range(3):
                    p1, p2, r = xc[5 * k:5 * k + 2], xc[5 * k + 2:5 * k + 4], xc[5 * k + 4]
                    self.add(Polygon(*[f(p) for p in _capsule_outline(p1, p2, r)], stroke_color=ORANGE, stroke_width=2),
                             Line(f(p1), f(p2), color=BLUE, stroke_width=3),
                             Dot(f(p1), radius=0.05, color=BLUE), Dot(f(p2), radius=0.05, color=BLUE))
            elif i == 3:
                xm = d["mmc_x"]
                for k in range(4):
                    b = xm[6 * k:6 * k + 6]
                    self.add(Polygon(*[f(p) for p in component_outline(b)], stroke_color=ORANGE, stroke_width=2),
                             Dot(f(b[:2]), radius=0.05, color=BLUE))


class ComponentMotion(Scene):
    def construct(self):
        self.camera.background_color = BG
        frames = []
        for line in open(DATA / "pipeline_motion.txt"):
            xs, rho = line.split("|")
            frames.append((np.array(list(map(float, xs.split()))), np.array(list(map(float, rho.split())))))
        self.add(header("Moving morphable components: parameters in, densities out",
                        "four components on a 40 × 20 mesh; each frame is MorphableComponentDensityMap applied to the parameters (computed)"))
        W = 8.6
        center = np.array([-2.2, -0.65, 0])
        k = ValueTracker(0)

        def image():
            x, rho = frames[int(round(k.get_value()))]
            im = density_image(rho.reshape(NY, NX), W, 8).move_to(center)
            return im

        def outlines():
            x, _ = frames[int(round(k.get_value()))]
            f = _to_scene(Rectangle(width=W, height=W / 2).move_to(center))
            g = VGroup()
            for c in range(4):
                b = x[6 * c:6 * c + 6]
                g.add(Polygon(*[f(p) for p in component_outline(b)], stroke_color=ORANGE, stroke_width=3))
                g.add(Dot(f(b[:2]), radius=0.06, color=BLUE))
            return g

        def table():
            x, rho = frames[int(round(k.get_value()))]
            rows = [T("x₀     y₀      L     t₁    t₂      θ", 17, INK, BOLD)]
            for c in range(4):
                b = x[6 * c:6 * c + 6]
                rows.append(T("  ".join(f"{v:5.1f}" for v in b[:5]) + f"  {b[5]:5.2f}", 17, MUTED))
            rows.append(T(f"material fraction {rho.mean():.3f}", 17, BLUE))
            return VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([4.6, -0.65, 0])

        im = always_redraw(image)
        fr = Rectangle(width=W, height=W / 2, stroke_color=GRID, stroke_width=1.2).move_to(center)
        ol = always_redraw(outlines)
        tb = always_redraw(table)
        cap = T("gray scale: element densities ρ · orange: component outlines (φᵢ = 0) · blue: centres", 16, MUTED
                ).move_to([-2.2, -3.25, 0])
        self.add(im, fr, ol, tb, cap)
        self.wait(0.6)
        self.play(k.animate.set_value(len(frames) - 1), run_time=5, rate_func=linear)
        self.wait(0.8)
        self.play(k.animate.set_value(0), run_time=5, rate_func=linear)
        self.wait(0.4)
