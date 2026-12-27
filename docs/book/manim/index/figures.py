"""Static figures for the preface (index.qmd)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def _field_image(a, cmap, width):
    a = np.asarray(a, float)
    rgb = np.zeros(a.shape + (3,), dtype=np.uint8)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            rgb[i, j] = (np.array(ManimColor(cmap(a[i, j])).to_rgb()) * 255).astype(np.uint8)
    img = ImageMobject(np.kron(rgb, np.ones((6, 6, 1), dtype=np.uint8)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.width = width
    return img


class TwoParadigms(Scene):
    """The same computed cantilever as a density field and as a level-set function."""

    def construct(self):
        from scipy import ndimage
        from topopt_simp import simp

        self.camera.background_color = BG
        nelx, nely = 60, 30
        snaps, comps = simp(nelx, nely, 0.5, 3.0, 1.5, maxit=200)
        rho = snaps[-1][1]
        solid = rho > 0.5
        phi = ndimage.distance_transform_edt(solid) - ndimage.distance_transform_edt(~solid)
        self.add(header("Two ways to describe the same design",
                        "A computed 60×30 cantilever (SIMP, volume 0.5) and the level-set function of its thresholded shape"))
        w = 5.9
        left = _field_image(rho, density_color, w).move_to([-3.4, 0.55, 0])
        lim = np.abs(phi).max()

        def div(v):
            t = v / lim
            if t >= 0:
                return interpolate_color(ManimColor("#F8FAFC"), ManimColor(BLUE), min(1.0, 2.2 * t))
            return interpolate_color(ManimColor("#F8FAFC"), ManimColor(ORANGE), min(1.0, -2.2 * t))

        right = _field_image(phi, div, w).move_to([3.4, 0.55, 0])
        self.add(left, right)
        # zero contour of phi, traced on cell edges between solid and void
        h = w / nelx
        x0, y0 = 3.4 - w / 2, 0.55 + nely * h / 2
        segs = VGroup()
        for i in range(nely):
            for j in range(nelx):
                if j + 1 < nelx and solid[i, j] != solid[i, j + 1]:
                    xx = x0 + (j + 1) * h
                    segs.add(Line([xx, y0 - i * h, 0], [xx, y0 - (i + 1) * h, 0], color=INK, stroke_width=2.6))
                if i + 1 < nely and solid[i, j] != solid[i + 1, j]:
                    yy = y0 - (i + 1) * h
                    segs.add(Line([x0 + j * h, yy, 0], [x0 + (j + 1) * h, yy, 0], color=INK, stroke_width=2.6))
        self.add(segs)
        self.add(T("Density-based", 22, INK, BOLD).move_to([-3.4, 2.3, 0]),
                 T("Level set", 22, INK, BOLD).move_to([3.4, 2.3, 0]))
        self.add(M("one number ρ<sub>e</sub> in [0, 1] per element;\ngray cells are allowed but penalized", 17, MUTED)
                 .move_to([-3.4, -1.35, 0]))
        self.add(M("a function φ: <span foreground='#2563EB'>φ &gt; 0 solid</span>, "
                   "<span foreground='#EA580C'>φ &lt; 0 void</span>;\nthe boundary is the zero contour (black); darker = farther from it", 17, MUTED)
                 .move_to([3.4, -1.35, 0]))
        # a horizontal slice of phi through the middle row
        row = nely // 2
        c2p, ax = make_plot_axes((0.7, -3.55), 5.4, 1.2, (0, nelx), (-lim, lim), [0, 30, 60], [-round(lim), 0, round(lim)],
                                 x_label=None, y_label=None, tick_font=13)
        self.add(ax, dashed_segment(c2p, 0, 0, nelx, 0, MUTED))
        pts = [c2p(j + 0.5, phi[row, j]) for j in range(nelx)]
        self.add(VMobject(color=BLUE, stroke_width=3).set_points_as_corners(pts))
        self.add(M("φ along the middle row, elements 0 to 60:\nit changes sign at each boundary", 15, MUTED).move_to([3.4, -2.1, 0]))
        hist_note = M(f"compliance c = {comps[-1]:.1f} after {len(comps)} iterations", 15, MUTED).move_to([-3.4, -2.05, 0])
        self.add(hist_note)


class TwoLanguage(Scene):
    """The two-language problem versus one Julia function."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("The two-language problem",
                        "Where the element loop lives, and what you must touch to change it"))

        def box(c, w, h, title, lines, fill=PANEL, stroke=PANEL_STROKE):
            bg = rounded_panel(c, w, h, fill=fill, stroke=stroke)
            txt = VGroup(T(title, 19, INK, BOLD), *[M(l, 15, MUTED) for l in lines]).arrange(DOWN, buff=0.1)
            return VGroup(bg, txt.move_to([c[0], c[1], 0]))

        self.add(T("Two languages (e.g. Python + C)", 22, INK, BOLD).move_to([-3.6, 2.25, 0]))
        a = box((-3.6, 1.1), 5.6, 1.4, "Python script: readable", ["problem setup, optimizer loop,", "filters as array operations"])
        b = box((-3.6, -1.3), 5.6, 1.4, "C/C++ extension: fast", ["element loop, assembly, solver;", "compiled separately, own types"],
                fill=AMBER_BG, stroke=AMBER_STROKE)
        self.add(a, b, arrow([-3.6, 0.38, 0], [-3.6, -0.55, 0], MUTED, 4, 0.14),
                 M("binding layer: copy or wrap arrays,\nno dual numbers across the boundary", 14, ROSE).move_to([-1.3, -0.1, 0]))
        self.add(M("A new penalty or a derivative needs edits in <b>both</b> languages.", 16, INK).move_to([-3.6, -2.55, 0]))

        self.add(T("One language (Julia)", 22, INK, BOLD).move_to([3.6, 2.25, 0]))
        c = box((3.6, 1.1), 5.6, 1.4, "Generic Julia function", ["element loop written once,", "reads like the math"],
                fill=GREEN_BG, stroke=GREEN_STROKE)
        self.add(c)
        for k, (name, what, col) in enumerate([("Float64", "native code", BLUE), ("Dual", "value + derivative", ORANGE),
                                               ("Float32", "GPU arrays", TEAL)]):
            x = 3.6 + (k - 1) * 2.2
            self.add(arrow([3.6, 0.38, 0], [x, -0.62, 0], MUTED, 3, 0.12))
            self.add(rounded_panel((x, -1.2), 2.1, 1.0, fill=PANEL, stroke=col))
            self.add(VGroup(T(name, 17, col, BOLD), M(what, 15, col)).arrange(DOWN, buff=0.08).move_to([x, -1.2, 0]))
        self.add(M("The compiler specializes the same source for each number type.", 16, INK).move_to([3.6, -2.55, 0]))
        self.add(M("Trade-off: Julia pays a one-time compilation delay the first time each function runs.", 15, MUTED)
                 .move_to([0, -3.4, 0]))


class TopOptLoop(Scene):
    """The optimization loop the book explains, with the chapter that covers each step."""

    def construct(self):
        self.camera.background_color = BG
        head = header("The loop this book explains",
                      "solid arrows: the forward analysis and the design update;  dashed: derivatives")
        W, H = 3.2, 1.55
        steps = [
            ("design x", "the optimization\nvariables", "", BLUE),
            ("x → densities ρ", "filter, projection,\nor level-set map", "Filters; Level Set", BLUE),
            ("ρ → stiffness", "K(ρ) = Σ g(ρ<sub>e</sub>) K<sub>e</sub>", "From Density to Stiffness", BLUE),
            ("solve K(ρ) u = f", "finite-element\nanalysis", "Finite-Element Analysis", BLUE),
            ("responses", "objective, constraints:\ncompliance, stress, …", "Standard Problem; Extensions", BLUE),
            ("optimizer", "MMA, Ipopt, OC,\nTOBS, …", "Optimizers", ORANGE),
        ]
        pos = snake_positions(6, 3, x_span=10.4, y_top=1.3, row_gap=3.0)
        boxes = [step_box(t, b, tag=tag or None, color=c, width=W, height=H, title_size=24, body_size=19)
                 for (t, b, tag, c) in steps]
        for i, (b, p) in enumerate(zip(boxes, pos)):
            b.shift(p - b[0].get_center())  # the outline, not outline + tag, sits on the grid point
            if i < 3 and len(b) > 2:
                b[2].next_to(b[0], UP, buff=0.08)  # top row: chapter tag above, clear of the arrows
        hw, hh = W / 2, H / 2
        arrows = VGroup(
            flow_arrow(pos[0] + [hw, 0, 0], pos[1] - [hw, 0, 0]),
            flow_arrow(pos[1] + [hw, 0, 0], pos[2] - [hw, 0, 0]),
            flow_arrow(pos[2] - [0, hh, 0], pos[3] + [0, hh, 0]),
            flow_arrow(pos[3] - [hw, 0, 0], pos[4] + [hw, 0, 0]),
            flow_arrow(pos[4] - [hw, 0, 0], pos[5] + [hw, 0, 0], dashed=True, color=ORANGE,
                       label="gradient", label_side=UP, label_color=ORANGE),
            flow_arrow(pos[5] + [0, hh, 0], pos[0] - [0, hh, 0], label="new x", label_side=LEFT),
        )
        sens = VGroup(M("adjoint / reverse-mode AD", 17, ORANGE), M("Sensitivities; Automatic Differentiation", 16, AXIS)).arrange(DOWN, buff=0.08).move_to([arrows[4][0].get_center()[0], -3.3, 0])
        self.add(head, *boxes, arrows, sens)
