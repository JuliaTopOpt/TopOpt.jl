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


class EigenModesOscillating(Scene):
    """The three cantilever modes of EigenModes, each oscillating at its own frequency."""

    def construct(self):
        self.camera.background_color = BG
        nodes, cells, S = _load("nodes.txt"), _load("cells.txt"), _summary()
        w = np.array([S[f"solid_omega{k}"] for k in (1, 2, 3)])
        self.add(header("Each mode vibrates at its own frequency",
                        f"the modes of the 24 × 8 cantilever, time-scaled so that mode 1 completes 2¼ cycles; "
                        f"ω<sub>2</sub>/ω<sub>1</sub> = {w[1] / w[0]:.2f}, ω<sub>3</sub>/ω<sub>1</sub> = {w[2] / w[0]:.2f}"))
        names = ["first bending", "second bending", "axial"]
        t = ValueTracker(0.0)
        Us = [_load(f"solid_mode{k}.txt") for k in (1, 2, 3)]
        amps = (2.2, 2.2, 2.5)
        for k, cx in zip(range(3), (-4.6, 0.0, 4.6)):
            mag = _cell_magnitude(cells, Us[k])
            fill = [soft_blue_color(0.15 + 0.85 * v / mag.max()) for v in mag]
            panel = rounded_panel([cx, -0.35], 4.35, 4.6)
            self.add(panel, T(f"mode {k + 1}", 24, INK, BOLD).move_to([cx, 1.55, 0]),
                     M(f"ω<sub>{k + 1}</sub> = {w[k]:.4f}", 22, BLUE).move_to([cx, -1.9, 0]),
                     T(names[k], 19, MUTED).move_to([cx, -2.35, 0]))

            def make(k=k, cx=cx, fill=fill):
                s = np.sin(w[k] / w[0] * t.get_value())
                # keep the sign of U: amp may be negative; avoid a zero division in deformed_mesh
                return deformed_mesh(nodes, cells, Us[k] * s + 1e-12, fill, (cx - 0.05, -0.15), 3.5,
                                     amps[k] * max(abs(s), 1e-9) * (1 if s >= 0 else 1))

            self.add(always_redraw(make))
        self.add(T("time runs at the same rate in all three panels; shapes scaled for visibility", 17, MUTED)
                 .move_to([0, -3.25, 0]))
        self.play(t.animate.set_value(4.5 * PI), run_time=11.25, rate_func=linear)


def _spring(xa, xb, y, coils=6, amp=0.16):
    pts = [np.array([xa, y, 0])]
    lead = 0.15
    xs = np.linspace(xa + lead, xb - lead, 2 * coils + 1)
    pts.append(np.array([xa + lead, y, 0]))
    for i, x in enumerate(xs[1:-1]):
        pts.append(np.array([x, y + (amp if i % 2 == 0 else -amp), 0]))
    pts += [np.array([xb - lead, y, 0]), np.array([xb, y, 0])]
    return VMobject(color=INK, stroke_width=2.6).set_points_as_corners(pts)


class TwoMassModes(Scene):
    """The two-mass chain of the chapter: each mode, and a general motion as their sum."""

    def construct(self):
        self.camera.background_color = BG
        w1, w2 = (np.sqrt(5) - 1) / 2, (np.sqrt(5) + 1) / 2
        phi1, phi2 = np.array([1.0, w2]), np.array([1.0, -w1])
        self.add(header("Two masses, two modes",
                        "K φ = λ M φ with K = [2 −1; −1 1], M = I: a mode is a shape that moves in step at one frequency"))
        rows = [
            (1.35, "mode 1:  ω<sub>1</sub> = 0.618,  φ<sub>1</sub> ∝ (1, 1.618)", "both masses move together", BLUE),
            (-0.45, "mode 2:  ω<sub>2</sub> = 1.618,  φ<sub>2</sub> ∝ (1, −0.618)", "the masses move against each other", ORANGE),
            (-2.25, "release mass 2 alone:  u(0) = (0, 1)", "= 0.447 φ<sub>1</sub> cos ω<sub>1</sub>t − 0.447 φ<sub>2</sub> cos ω<sub>2</sub>t: not periodic in one shape", PURPLE),
        ]
        xw, x1, x2, s = -6.2, -3.6, -1.1, 0.55
        t = ValueTracker(0.0)

        def disp(k, tt):
            if k == 0:
                return 0.85 * phi1 / phi1.max() * np.cos(w1 * tt)
            if k == 1:
                return 0.85 * phi2 / np.abs(phi2).max() * np.cos(w2 * tt)
            return 0.447 * phi1 * np.cos(w1 * tt) - 0.447 * phi2 * np.cos(w2 * tt)

        for k, (y, l1, l2, col) in enumerate(rows):
            panel = rounded_panel([0, y], 13.6, 1.6)
            wall = VGroup(Line([xw, y - 0.45, 0], [xw, y + 0.45, 0], color=INK, stroke_width=4),
                          *[Line([xw, y + yy, 0], [xw - 0.15, y + yy - 0.15, 0], color=INK, stroke_width=1.8)
                            for yy in np.linspace(-0.4, 0.4, 5)])
            eq = VGroup(*[DashedLine([xx, y - 0.45, 0], [xx, y + 0.45, 0], color=GRID, stroke_width=1.5)
                          for xx in (x1, x2)])
            txt = VGroup(M(l1, 19, col, BOLD), M(l2, 16, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            if txt.width > 6.0:
                txt.scale_to_fit_width(6.0)
            txt.move_to([3.55, y, 0])
            self.add(panel, wall, eq, txt)

            def make(k=k, y=y, col=col):
                u = disp(k, t.get_value()) * s
                p1, p2 = x1 + u[0], x2 + u[1]
                m1 = Square(0.55, fill_color=col, fill_opacity=0.85, stroke_color=INK, stroke_width=2).move_to([p1, y, 0])
                m2 = Square(0.55, fill_color=col, fill_opacity=0.85, stroke_color=INK, stroke_width=2).move_to([p2, y, 0])
                return VGroup(_spring(xw, p1 - 0.275, y), _spring(p1 + 0.275, p2 - 0.275, y), m1, m2)

            self.add(always_redraw(make))
        self.play(t.animate.set_value(2 * 2 * PI / w1), run_time=12, rate_func=linear)


class EigenCrossing(Scene):
    """Maximizing ω1 drives it into ω2: history and final design of a clamped–clamped beam (TopOpt.jl)."""

    def construct(self):
        self.camera.background_color = BG
        h = _load("crossing_history.txt")
        x = _load("crossing_design.txt")[:, 0]
        nodes, cells = _load("crossing_nodes.txt"), _load("crossing_cells.txt")
        self.add(header("Maximizing the lowest frequency drives it into the next one",
                        "clamped–clamped 48 × 16 beam, volume 0.5, linear mass law, density filter r = 2, MMA (computed with TopOpt.jl)"))
        left = rounded_panel([-3.05, -0.55], 7.7, 5.75)
        it = np.arange(len(h))
        c2p, ax = make_plot_axes(
            (-5.85, -2.7), 6.0, 4.35, (0, len(h) - 1), (0.01, 0.036),
            [0, 20, 40, 60, 80, 100], [0.01, 0.015, 0.02, 0.025, 0.03, 0.035],
            ytick_labels=["0.010", "0.015", "0.020", "0.025", "0.030", "0.035"],
            x_label="MMA iteration", y_label="angular frequency ω", y_label_buff=0.95,
        )
        cols = (BLUE, ORANGE, AXIS)
        curves = VGroup(*[
            VMobject(color=c, stroke_width=3.6 if k < 2 else 2.6).set_points_as_corners(
                [c2p(i, w) for i, w in zip(it, h[:, k])])
            for k, c in enumerate(cols)
        ])
        leg = legend_block([legend_row("ω<sub>1</sub> (maximized)", BLUE), legend_row("ω<sub>2</sub>", ORANGE),
                            legend_row("ω<sub>3</sub>", AXIS)], (-1.15, -1.95))
        k18 = int(np.argmin(h[15:25, 0])) + 15
        dip = Dot(c2p(k18, h[k18, 0]), radius=0.07, color=ROSE)
        tdip = M(f"iteration {k18}: a step that raises ω<sub>2</sub>\nlowers ω<sub>1</sub> to {h[k18, 0]:.4f}", 15, ROSE)
        tdip.next_to(dip, DOWN, buff=0.15).shift(RIGHT * 1.5)
        gap = M(f"final: ω<sub>1</sub> = {h[-1, 0]:.4f}, ω<sub>2</sub> = {h[-1, 1]:.4f} (gap {100 * (h[-1, 1] / h[-1, 0] - 1):.1f}%)\n"
                f"start: ω<sub>1</sub> = {h[0, 0]:.4f}, ω<sub>2</sub> = {h[0, 1]:.4f} (gap {100 * (h[0, 1] / h[0, 0] - 1):.0f}%)", 15, INK)
        gap.move_to([-3.05, 1.95, 0])

        right = rounded_panel([3.85, -0.55], 6.1, 5.75)
        fill = [density_color(v) for v in x]
        g = VGroup()
        for k, (yc, title) in enumerate(((1.5, "final design"), (-0.15, "mode 1"), (-1.8, "mode 2"))):
            U = np.zeros_like(nodes) if k == 0 else _load(f"crossing_mode{k}.txt")
            wd = 3.5
            mesh = deformed_mesh(nodes, cells, U + (1e-12 if k == 0 else 0), fill, (4.35, yc - 0.15), wd,
                                 0.0 if k == 0 else 1.3)
            sc = wd / 48
            rclamp = Line([4.35 + wd / 2, yc - 0.15 - sc * 8 - 0.1, 0], [4.35 + wd / 2, yc - 0.15 + sc * 8 + 0.1, 0],
                          color=INK, stroke_width=4)
            g.add(mesh, rclamp, T(title, 17, MUTED).move_to([1.85, yc - 0.15, 0]))
        note = M("76% and 83% of the two modes' kinetic energy\nis in gray elements (x &lt; 0.5): check a 0/1 design", 15, MUTED).move_to([3.85, -3.12, 0])
        self.add(left, ax, curves, leg, dip, tdip, gap, right, g, note)
