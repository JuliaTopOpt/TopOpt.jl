"""Manim figures for Chapter 6, "From Density to Stiffness"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. The interpolation problem
# ---------------------------------------------------------------------------


class DensityToStiffness(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Density → stiffness → stiffness per unit volume",
                        "g(ρ) = ρ<sup>3</sup>: gray material costs volume but returns little stiffness"))
        densities = [1.0, 0.75, 0.5, 0.25, 0.0]
        cell, spacing, cx = 0.62, 0.95, 0.4
        rows = [
            (1.45, "density", "ρ ∈ [0, 1]", densities, lambda r: f"{r:.2f}", density_color),
            (-0.15, "stiffness", "g(ρ) = ρ<sup>3</sup>", [r ** 3 for r in densities],
             lambda v: f"{v:.3f}", density_color),
            (-1.85, "stiffness per volume", "g(ρ)/ρ = ρ<sup>2</sup>",
             [r ** 2 if r > 0 else None for r in densities],
             lambda v: "–" if v is None else f"{v:.2f}", soft_blue_color),
        ]
        for y, name, formula, vals, fmt, colf in rows:
            lab = VGroup(T(name, 23, INK, BOLD), M(formula, 20, MUTED)).arrange(DOWN, buff=0.1)
            lab.move_to([-4.3, y, 0])
            self.add(lab)
            for i, v in enumerate(vals):
                x = cx + (i - 2) * spacing
                sq = Square(side_length=cell, fill_color=colf(0 if v is None else v), fill_opacity=1,
                            stroke_color=GRID, stroke_width=1.6).move_to([x, y, 0])
                self.add(sq, T(fmt(v), 18, MUTED).move_to([x, y - cell / 2 - 0.25, 0]))
                if i == 2:
                    self.add(SurroundingRectangle(sq, buff=0.08, color=ORANGE, stroke_width=4,
                                                  corner_radius=0.06))
        note = M("at ρ = 0.5 you pay <b>half</b> the volume for <b>one eighth</b> of the stiffness:\n"
                 "a quarter of the stiffness per unit volume of solid material", 19, ORANGE)
        note.move_to([0.3, -3.35, 0])
        self.add(note)


# ---------------------------------------------------------------------------
# 2. Why the power law works
# ---------------------------------------------------------------------------


class PowerLaw(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Why the power law penalizes gray", "Stiffness factor g(ρ) = ρ<sup>p</sup>, no void floor")

        c2p, axes = make_plot_axes(
            origin=(-4.6, -2.7),
            width=8.3,
            height=4.55,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xtick_labels=["0", "0.25", "0.50", "0.75", "1"],
            ytick_labels=["0", "0.25", "0.50", "0.75", "1"],
            x_label="density ρ",
            y_label="stiffness g(ρ)",
            tick_font=17,
            label_font=22,
            y_label_buff=0.95,
        )

        curve1 = plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=3.0, dashed=True)
        curve2 = plot_curve(c2p, lambda x: x**2, (0, 1), BLUE, stroke_width=4.5)
        curve3 = plot_curve(c2p, lambda x: x**3, (0, 1), ORANGE, stroke_width=4.8)

        legend = legend_block(
            [
                legend_row(M("p = 1", 19, INK), MUTED, dashed=True),
                legend_row(M("p = 2", 19, INK), BLUE),
                legend_row(M("p = 3", 19, INK), ORANGE),
            ],
            center=c2p(0.14, 0.83),
            buff=0.12,
        )

        point = Dot(c2p(0.5, 0.125), color=ORANGE, radius=0.08)
        vline = dashed_segment(c2p, 0.5, 0, 0.5, 0.125)
        hline = dashed_segment(c2p, 0, 0.125, 0.5, 0.125)
        point_label = VGroup(
            M("ρ = 0.50", 20, INK),
            M("g = 0.125", 20, ORANGE, BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.04)
        point_label.move_to(c2p(0.73, 0.12))

        self.add(head, axes, curve1, curve2, curve3, legend, vline, hline, point, point_label)


# ---------------------------------------------------------------------------
# 3. Penalty families in TopOpt.jl
# ---------------------------------------------------------------------------


class PenaltyFamilies(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalty families in TopOpt.jl",
                        "Parameters matched so that every curve passes through P(0.5) = 0.125"))
        ps = 2 * np.arccosh(4.0)
        fams = [
            ("Power, p = 3", BLUE, lambda x: x ** 3, lambda x: 3 * x ** 2),
            ("RAMP, p = 6", ORANGE, lambda x: x / (1 + 6 * (1 - x)), lambda x: 7 / (1 + 6 * (1 - x)) ** 2),
            (f"Sinh, p = {ps:.2f}", PURPLE, lambda x: np.sinh(ps * x) / np.sinh(ps),
             lambda x: ps * np.cosh(ps * x) / np.sinh(ps)),
        ]
        self.add(T("value  P(ρ)", 23, INK, BOLD).move_to([-3.35, 2.25, 0]))
        c2p, ax = make_plot_axes(origin=(-5.8, -2.7), width=4.9, height=4.4, xlim=(0, 1), ylim=(0, 1),
                                 xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], x_label="density ρ",
                                 y_label="P(ρ)", tick_font=16, label_font=20)
        self.add(ax, plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=2.6, dashed=True))
        for _, col, f, _ in fams:
            self.add(plot_curve(c2p, f, (0, 1), col, stroke_width=4.2))
        self.add(Dot(c2p(0.5, 0.125), color=INK, radius=0.065))
        rows = [legend_row("linear", MUTED, dashed=True)] + [legend_row(n, c) for n, c, _, _ in fams]
        self.add(legend_block(rows, center=c2p(0.27, 0.78), buff=0.1))

        self.add(T("slope  P′(ρ)", 23, INK, BOLD).move_to([3.3, 2.25, 0]))
        c2q, ax2 = make_plot_axes(origin=(1.0, -2.7), width=4.9, height=4.4, xlim=(0, 1), ylim=(0, 7.5),
                                  xticks=[0, 0.5, 1], yticks=[0, 1, 3, 5, 7], x_label="density ρ",
                                  y_label="P′(ρ)", tick_font=16, label_font=20, y_label_buff=0.6)
        self.add(ax2, DashedLine(c2q(0, 1), c2q(1, 1), color=MUTED, stroke_width=2, dash_length=0.06))
        for name, col, _, df in fams:
            self.add(plot_curve(c2q, df, (0, 1), col, stroke_width=4.2))
        # slopes at rho = 0
        labs = [("P′(0) = 0", BLUE, 0.0), ("P′(0) = 0.14", ORANGE, 7 / 49), (f"P′(0) = {ps / np.sinh(ps):.2f}", PURPLE, ps / np.sinh(ps))]
        for k, (txt, col, v) in enumerate(labs):
            self.add(Dot(c2q(0, v), color=col, radius=0.07))
            self.add(T(txt, 17, col, BOLD).move_to(c2q(0.08, 2.9 + 0.62 * (2 - k)), aligned_edge=LEFT))
        self.add(M("power law: void elements get <b>zero</b> stiffness gradient", 18, INK).move_to([0, -3.55, 0]))


# ---------------------------------------------------------------------------
# 4. Penalty versus projection
# ---------------------------------------------------------------------------


class PenaltyVsProjection(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Penalty and projection do different jobs",
                        "A penalty maps density to stiffness; a projection maps a filtered density to a new density"))
        panels = [
            (-4.75, "Penalty  ρ<sup>3</sup>", "density ρ",
             [(lambda x: x ** 3, BLUE, "p = 3")]),
            (0.0, "Exponential Heaviside", "filtered density x",
             [(lambda x, b=b: 1 - np.exp(-b * x) + x * np.exp(-b), c, f"β = {b}")
              for b, c in [(2, TEAL), (5, PURPLE), (10, ROSE)]]),
            (4.75, "tanh threshold, η = 0.5", "filtered density x",
             [(lambda x, b=b: (np.tanh(b / 2) + np.tanh(b * (x - 0.5))) / (2 * np.tanh(b / 2)), c, f"β = {b}")
              for b, c in [(2, TEAL), (8, PURPLE), (32, ROSE)]]),
        ]
        for cx, title, xl, curves in panels:
            self.add(M(title, 22, INK, BOLD).move_to([cx, 2.2, 0]))
            c2p, ax = make_plot_axes(origin=(cx - 1.75, -2.2), width=3.5, height=3.6, xlim=(0, 1), ylim=(0, 1),
                                     xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], x_label=xl, y_label=None,
                                     tick_font=15, label_font=18)
            self.add(ax, plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=2.4, dashed=True))
            rows = []
            for f, col, lab in curves:
                self.add(plot_curve(c2p, f, (0, 1), col, stroke_width=4.0))
                rows.append(legend_row(lab, col, font_size=16, sample_width=0.34))
            self.add(legend_block(rows, center=c2p(0.78, 0.2), buff=0.07))
        self.add(M("one-sided: pushes almost\neverything <b>up</b>", 17, MUTED).move_to([0, -3.4, 0]))
        self.add(M("symmetric: below η goes down,\nabove η goes up", 17, MUTED).move_to([4.75, -3.4, 0]))
        self.add(M("bends gray stiffness <b>down</b>", 17, MUTED).move_to([-4.75, -3.25, 0]))


# ---------------------------------------------------------------------------
# 5. The minimum density and the stiffness floor
# ---------------------------------------------------------------------------


class StiffnessFloor(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("The void floor keeps void stiffness nonzero")

        left_title = T("Void stiffness near ρ = 0", 23, INK, BOLD).move_to([-3.15, 2.05, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.55, -2.55),
            width=4.8,
            height=3.9,
            xlim=(0, 0.2),
            ylim=(0, 0.02),
            xticks=[0, 0.05, 0.1, 0.15, 0.2],
            yticks=[0, 0.005, 0.01, 0.015, 0.02],
            xtick_labels=["0", "0.05", "0.10", "0.15", "0.20"],
            ytick_labels=["0", "0.005", "0.010", "0.015", "0.020"],
            x_label="density ρ",
            y_label="stiffness g(ρ)",
            tick_font=15,
            label_font=19,
            y_label_buff=0.92,
        )

        def interp(x, xmin):
            return xmin + (1 - xmin) * x**3

        curve_zero = plot_curve(c2p_l, lambda x: interp(x, 0.0), (0, 0.2), MUTED, stroke_width=2.8, dashed=True)
        curve_1e3 = plot_curve(c2p_l, lambda x: interp(x, 1e-3), (0, 0.2), BLUE, stroke_width=4.2)
        curve_1e2 = plot_curve(c2p_l, lambda x: interp(x, 1e-2), (0, 0.2), ORANGE, stroke_width=4.5)

        origin_dots = VGroup(
            Dot(c2p_l(0, 0.0), color=MUTED, radius=0.065),
            Dot(c2p_l(0, 0.001), color=BLUE, radius=0.07),
            Dot(c2p_l(0, 0.01), color=ORANGE, radius=0.075),
        )

        legend_l = legend_block(
            [
                legend_row(M("x<sub>min</sub> = 10<sup>−2</sup>", 18, INK), ORANGE),
                legend_row(M("x<sub>min</sub> = 10<sup>−3</sup>", 18, INK), BLUE),
                legend_row(M("x<sub>min</sub> = 0", 18, INK), MUTED, dashed=True),
            ],
            center=[-4.0, 0.72, 0],
            buff=0.11,
        )

        right_title = T("Compliance penalty of a weak mode", 23, INK, BOLD).move_to([3.15, 2.05, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.0, -2.55),
            width=4.8,
            height=3.8,
            xlim=(-4, -2),
            ylim=(2, 4),
            xticks=[-4, -3, -2],
            yticks=[2, 3, 4],
            xtick_labels=["10⁻⁴", "10⁻³", "10⁻²"],
            ytick_labels=["10²", "10³", "10⁴"],
            x_label="void floor x<sub>min</sub>",
            y_label="relative compliance penalty",
            tick_font=16,
            label_font=19,
            y_label_buff=0.95,
        )
        scaling_line = Line(c2p_r(-4, 4), c2p_r(-2, 2), color=ORANGE, stroke_width=4.5)
        scaling_dots = VGroup(
            Dot(c2p_r(-4, 4), color=INK, radius=0.085),
            Dot(c2p_r(-3, 3), color=BLUE, radius=0.095),
            Dot(c2p_r(-2, 2), color=ORANGE, radius=0.085),
        )
        scaling_label = M("C ∝ 1 / x<sub>min</sub>", 25, ORANGE, BOLD).move_to(c2p_r(-2.55, 3.50))
        dot_note = T("orange, blue: the two floors\nplotted on the left", 15, MUTED).move_to(c2p_r(-3.3, 2.45))

        self.add(
            head,
            left_title,
            axes_l,
            curve_zero,
            curve_1e3,
            curve_1e2,
            origin_dots,
            legend_l,
            right_title,
            axes_r,
            scaling_line,
            scaling_dots,
            scaling_label,
            dot_note,
        )


# ---------------------------------------------------------------------------
# 6. Continuation SIMP (animation)
# ---------------------------------------------------------------------------


def density_image(x, scale=8):
    """RGB image of a density array (row 0 = top), light = void, dark = solid."""
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


def continuation_run():
    import topopt_simp  # noqa: E402

    stages = [1.0, 1.5, 2.0, 2.5, 3.0]
    x = None
    frames = []  # (p, global iteration, xPhys, compliance)
    it0 = 0
    for p in stages:
        snaps, comps, x = topopt_simp.simp(90, 30, volfrac=0.5, penal=p, rmin=1.5,
                                      maxit=40, x0=x, return_x=True)
        for it, xp in snaps:
            frames.append((p, it0 + it, xp, comps[it - 1]))
        it0 += len(comps)
    return frames


class ContinuationSIMP(Scene):
    def construct(self):
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        frames = continuation_run()
        snaps3, comps3 = topopt_simp.simp(90, 30, volfrac=0.5, penal=3.0, rmin=1.5, maxit=200)
        c_direct = comps3[-1]
        self.add(header("Continuation SIMP on a cantilever (computed)",
                        "p = 1 → 1.5 → 2 → 2.5 → 3, each stage warm-started from the previous design"))
        width = 6.6
        center = np.array([-2.6, 1.15, 0])
        frame_box = Rectangle(width=width, height=width / 3, color=AXIS, stroke_width=2).move_to(center)
        n_it = frames[-1][1]
        cmax = max(f[3] for f in frames)
        c2p, ax = make_plot_axes(origin=(-5.6, -3.3), width=11.0, height=2.3, xlim=(0, n_it),
                                 ylim=(100, 50 * np.ceil(cmax / 50)), xticks=list(range(0, n_it + 1, 40)),
                                 yticks=[100, 150, 200, 250, 300][: int((50 * np.ceil(cmax / 50) - 100) // 50) + 1],
                                 x_label="iteration (all stages)", y_label="compliance", tick_font=14,
                                 label_font=17, y_label_buff=0.75)
        self.add(ax)

        def img(k):
            return density_image(frames[k][2]).set_width(width).move_to(center)

        def label(k):
            p, it, xp, c = frames[k]
            return VGroup(
                M(f"p = {p:g}", 32, ROSE, weight=BOLD),
                T(f"iteration {it}", 21, MUTED),
                T(f"compliance {c:.1f}", 21, MUTED),
                T(f"grayness {100 * topopt_simp.grayness(xp):.0f}%", 21, MUTED),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.9, 1.15, 0])

        im, lab = img(0), label(0)
        trace = VGroup()
        self.add(im, frame_box, lab, trace)
        self.wait(1.0)
        last_p = frames[0][0]
        for k in range(1, len(frames)):
            new_im, new_lab = img(k), label(k)
            self.remove(im, lab)
            im, lab = new_im, new_lab
            seg = Line(c2p(frames[k - 1][1], frames[k - 1][3]), c2p(frames[k][1], frames[k][3]),
                       color=BLUE, stroke_width=3.5)
            trace.add(seg)
            self.add(im, lab)
            self.bring_to_front(frame_box)
            if frames[k][0] != last_p:
                last_p = frames[k][0]
                self.add(DashedLine(c2p(frames[k][1], 100), c2p(frames[k][1], 50 * np.ceil(cmax / 50)),
                                    color=GRID, stroke_width=1.5, dash_length=0.05))
                self.add(T(f"p = {last_p:g}", 14, ROSE).next_to(c2p(frames[k][1], 50 * np.ceil(cmax / 50)), DOWN + RIGHT, buff=0.05))
                self.wait(0.6)
            else:
                self.wait(1 / 15)
        self.add(DashedLine(c2p(0, c_direct), c2p(n_it, c_direct), color=ORANGE, stroke_width=2.5,
                            dash_length=0.08))
        self.add(T(f"p = 3 from a uniform start: {c_direct:.1f}", 16, ORANGE).next_to(c2p(n_it * 0.03, c_direct), UP + RIGHT, buff=0.05))
        note = T(f"continuation ends at {frames[-1][3]:.1f}: the compliance jumps when p rises, then recovers",
                 19, INK).move_to([0, -0.45, 0])
        self.add(note)
        self.wait(7.5)  # two annotations (about 23 words) before the loop restarts


class PenaltyComparison(Scene):
    def construct(self):
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        self.add(header("The same problem at four penalty exponents (computed)",
                        "Cantilever 90×30, 50% material, density filter r<sub>min</sub> = 1.5, no continuation"))
        w = 5.6
        pos = [(-3.2, 1.05), (3.2, 1.05), (-3.2, -1.95), (3.2, -1.95)]
        for (cx, cy), p in zip(pos, [1, 2, 3, 5]):
            snaps, comps = topopt_simp.simp(90, 30, penal=p, maxit=200)
            xp = snaps[-1][1]
            im = density_image(xp).set_width(w).move_to([cx, cy, 0])
            box = Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.6).move_to([cx, cy, 0])
            cap = M(f"<b>p = {p}</b>    grayness {100 * topopt_simp.grayness(xp):.0f}%", 20, INK)
            cap.next_to(box, DOWN, buff=0.14)
            self.add(im, box, cap)


class StiffnessPerVolume(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Why the power law penalizes gray",
                        "Stiffness g(ρ) = ρ<sup>p</sup> (left) and stiffness bought per unit of material, g(ρ)/ρ = ρ<sup>p−1</sup> (right)"))
        cols = [(1, TEAL), (2, BLUE), (3, ROSE)]
        c2p, ax = make_plot_axes(origin=(-5.9, -2.6), width=4.9, height=4.4, xlim=(0, 1), ylim=(0, 1.05),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1],
                                 x_label="density ρ", y_label="stiffness  g(ρ)", tick_font=15, label_font=20)
        c2q, ax2 = make_plot_axes(origin=(1.2, -2.6), width=4.9, height=4.4, xlim=(0, 1), ylim=(0, 1.05),
                                  xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1],
                                  x_label="density ρ", y_label="stiffness per volume  g(ρ)/ρ",
                                  tick_font=15, label_font=20)
        self.add(ax, ax2)
        # shade the "bad deal" region for p = 3 on the right
        pts = [c2q(r, r ** 2) for r in np.linspace(0, 1, 60)] + [c2q(1, 1), c2q(0, 1)]
        self.add(Polygon(*pts, fill_color=ROSE, fill_opacity=0.08, stroke_width=0))
        rows = []
        for p, col in cols:
            self.add(plot_curve(c2p, lambda r, p=p: r ** p, (0, 1), col, dashed=(p == 1)))
            self.add(plot_curve(c2q, lambda r, p=p: r ** (p - 1), (0, 1), col))
            rows.append(legend_row(f"p = {p}", col, dashed=(p == 1)))
        self.add(legend_block(rows, center=c2p(0.18, 0.82)))
        self.add(Dot(c2p(0.5, 0.125), color=ROSE, radius=0.075), dashed_segment(c2p, 0.5, 0, 0.5, 0.125),
                 dashed_segment(c2p, 0, 0.125, 0.5, 0.125))
        self.add(M("ρ = 0.5:  g = 0.125", 18, ROSE, BOLD).move_to(c2p(0.56, 0.06), aligned_edge=LEFT))
        self.add(Dot(c2q(0.5, 0.25), color=ROSE, radius=0.075))
        self.add(M("ρ = 0.5, p = 3:\na quarter of the stiffness\nper volume of solid", 17, ROSE).move_to(
            c2q(0.53, 0.13), aligned_edge=LEFT))
        self.add(M("shaded: stiffness lost by\nbuying gray instead of solid", 16, MUTED).move_to(c2q(0.05, 0.86),
                                                                                             aligned_edge=LEFT))


# ---------------------------------------------------------------------------
# 7. Grayness (static)
# ---------------------------------------------------------------------------


class Grayness(Scene):
    def construct(self):
        import material_data as md
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        g = md.gray_runs()
        xp = g["final"]
        ny, nx = xp.shape
        gval = topopt_simp.grayness(xp)
        self.add(header("Grayness of a computed design",
                        "Cantilever 90×30, p = 3, density filter r<sub>min</sub> = 1.5: cells with 0.1 &lt; ρ̃ &lt; 0.9 tinted orange"))
        lo = np.array([0xF8, 0xFA, 0xFC], float)
        hi = np.array([0x1E, 0x29, 0x3B], float)
        rgb = lo + np.clip(xp, 0, 1)[:, :, None] * (hi - lo)
        band = (xp > 0.1) & (xp < 0.9)
        amber = np.array([0xF9, 0x73, 0x16], float)
        rgb[band] = 0.45 * rgb[band] + 0.55 * amber
        w = 7.2
        im = ImageMobject(np.kron(rgb, np.ones((8, 8, 1))).astype(np.uint8)).set_width(w).move_to([-2.4, 1.15, 0])
        self.add(im, Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.5).move_to([-2.4, 1.15, 0]))
        self.add(VGroup(T("grayness", 22, MUTED), T(f"{100 * gval:.0f}%", 64, AMBER, BOLD),
                        T(f"{int(band.sum())} of {band.size} cells", 18, MUTED)).arrange(DOWN, buff=0.1)
                 .move_to([4.6, 1.15, 0]))
        self.add(T("mostly the filter's boundary band around every member", 17, MUTED).move_to([-2.4, -0.25, 0]))
        itf = [a for a, _ in g["g_fixed"]]
        gf = [b for _, b in g["g_fixed"]]
        itc = [a for a, _ in g["g_cont"]]
        gc = [b for _, b in g["g_cont"]]
        xmax = max(itf[-1], itc[-1])
        c2p, ax = make_plot_axes(origin=(-5.2, -3.3), width=9.0, height=2.4, xlim=(0, xmax), ylim=(0, 1),
                                 xticks=[0, 50, 100, 150, 200][: 1 + int(xmax // 50)], yticks=[0, 0.5, 1],
                                 ytick_labels=["0", "50%", "100%"], x_label="iteration", y_label="grayness",
                                 tick_font=14, label_font=17, y_label_buff=0.75)
        self.add(ax)
        self.add(VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(itf, gf)]).set_stroke(ROSE, 3.5))
        self.add(VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(itc, gc)]).set_stroke(TEAL, 3.5))
        self.add(legend_block([legend_row("p = 3 from the start", ROSE, font_size=16),
                               legend_row("continuation p = 1 → 3", TEAL, font_size=16)], center=[5.4, -2.2, 0]))


class HashinShtrikman(Scene):
    def construct(self):
        import material_data as md

        self.camera.background_color = BG
        nu = 1 / 3
        self.add(header("Is ρᵖ a real material? The Hashin–Shtrikman test",
                        "2D solid–void composite, ν = 1/3: ρ<sup>p</sup> is realizable only if it stays below both upper bounds"))
        r = np.linspace(1e-3, 1, 400)
        kap, mu = md.hs_bounds(r, nu)
        # left: moduli
        self.add(T("moduli / solid (HS bulk = shear for ν = 1/3)", 20, INK, BOLD).move_to([-3.4, 2.25, 0]))
        c2p, ax = make_plot_axes(origin=(-5.9, -2.6), width=5.0, height=4.4, xlim=(0, 1), ylim=(0, 1.02),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1], x_label="volume fraction ρ",
                                 y_label="modulus / solid", tick_font=15, label_font=19)
        self.add(ax)
        kfun = lambda t: float(md.hs_bounds(t, nu)[0])
        mfun = lambda t: float(md.hs_bounds(t, nu)[1])
        self.add(plot_curve(c2p, kfun, (1e-3, 1), INK, stroke_width=5))
        cols = [(1, TEAL), (2, BLUE), (3, ROSE), (4, PURPLE)]
        rows = [legend_row("HS upper bound", INK)]
        for p, col in cols:
            self.add(plot_curve(c2p, lambda t, p=p: t ** p, (0, 1), col, stroke_width=3.4))
            rows.append(legend_row(f"ρ<sup>{p}</sup>", col))
        self.add(legend_block(rows, center=c2p(0.3, 0.8), buff=0.08).move_to(c2p(0.03, 0.8), aligned_edge=LEFT))
        # right: ratio
        self.add(M("realizability ratio  max(ρ<sup>p</sup>/κ<sub>HS</sub>, ρ<sup>p</sup>/μ<sub>HS</sub>)", 20, INK,
                   BOLD).move_to([3.55, 2.25, 0]))
        c2q, ax2 = make_plot_axes(origin=(1.3, -2.6), width=5.0, height=4.4, xlim=(0, 1), ylim=(0, 1.4),
                                  xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1], x_label="volume fraction ρ",
                                  y_label="ratio", tick_font=15, label_font=19, y_label_buff=0.6)
        self.add(Polygon(c2q(0, 1), c2q(1, 1), c2q(1, 1.4), c2q(0, 1.4), fill_color=ROSE, fill_opacity=0.07,
                         stroke_width=0))
        self.add(ax2, DashedLine(c2q(0, 1), c2q(1, 1), color=MUTED, stroke_width=2, dash_length=0.06))
        self.add(T("not realizable", 17, ROSE).move_to(c2q(0.2, 1.3)))
        for p, col in [(2, BLUE), (2.5, ORANGE), (3, ROSE), (4, PURPLE)]:
            ratio = lambda t, p=p: min(1.4, max(t ** p / kfun(t), t ** p / mfun(t)))
            self.add(plot_curve(c2q, ratio, (0.02, 1), col, stroke_width=3.6))
            xl = {2: 0.72, 2.5: 0.93, 3: 0.5, 4: 0.6}[p]
            lab = T(f"p = {p:g}", 16, col, BOLD)
            if p == 2:
                lab.next_to(c2q(xl, ratio(xl)), UP, buff=0.1)
            elif p == 2.5:
                lab.move_to(c2q(0.9, 1.24))  # in the shaded band, clear of the blue and orange curves
            else:
                lab.next_to(c2q(xl, ratio(xl)), RIGHT, buff=0.28)
            self.add(lab)
        self.add(M("p* = max{2/(1−ν), 4/(1+ν)} = 3 for ν = 1/3", 19, INK).move_to([3.8, -3.55, 0]))
        self.add(M("p = 1, 2 lie <b>above</b> the bound near ρ = 1", 19, INK).move_to([-3.4, -3.55, 0]))


class FloorOrderings(Scene):
    def construct(self):
        self.camera.background_color = BG
        xm = 1e-3
        self.add(header("Two floor orderings give very different void stiffness",
                        "x<sub>min</sub> = 10<sup>−3</sup>: penalty first (solid) versus floor first (dashed), log scale"))
        c2p, ax = make_plot_axes(origin=(-4.2, -2.8), width=7.6, height=5.0, xlim=(0, 1), ylim=(-16, 0.3),
                                 xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[-15, -12, -9, -6, -3, 0],
                                 ytick_labels=[None] * 6, x_label="density ρ", y_label="stiffness factor g(ρ)",
                                 tick_font=16, label_font=20, y_label_buff=1.05)
        self.add(ax)
        for e in (-15, -12, -9, -6, -3, 0):
            self.add(M(f"10<sup>{e}</sup>" if e else "1", 16, MUTED).next_to(c2p(0, e), LEFT, buff=0.12))
        rows = []
        for p, col in [(1, TEAL), (3, BLUE), (5, ROSE)]:
            self.add(plot_curve(c2p, lambda r, p=p: np.log10(xm + (1 - xm) * r ** p), (0, 1), col))
            self.add(plot_curve(c2p, lambda r, p=p: np.log10((xm + (1 - xm) * r) ** p), (0, 1), col,
                                dashed=True, num_dashes=40))
            rows.append(legend_row(f"p = {p}", col))
        rows += [legend_row("x<sub>min</sub> + (1−x<sub>min</sub>)ρ<sup>p</sup>  (default)", INK),
                 legend_row("(x<sub>min</sub> + (1−x<sub>min</sub>)ρ)<sup>p</sup>", INK, dashed=True)]
        self.add(legend_block(rows, center=[5.0, 0.4, 0], buff=0.1))
        self.add(T("solid curves: g(0) = 10⁻³ for every p", 18, INK).move_to(c2p(0.3, -5.0), aligned_edge=LEFT))
        self.add(T("dashed: g(0) = 10⁻⁹ (p = 3)", 18, BLUE).move_to(c2p(0.05, -8.4), aligned_edge=LEFT))
        self.add(T("dashed: g(0) = 10⁻¹⁵ (p = 5)", 18, ROSE).move_to(c2p(0.05, -14.4), aligned_edge=LEFT))


class SensitivityFactor(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Large p silences low-density elements",
                        "Stiffness slope g′(ρ) = pρ<sup>p−1</sup>, the factor in ∂c/∂ρ<sub>e</sub> = −pρ<sup>p−1</sup> u<sub>e</sub><sup>T</sup>K<sub>e</sub><sup>0</sup>u<sub>e</sub> (log scale)"))
        c2p, ax = make_plot_axes(origin=(-4.6, -2.8), width=7.8, height=5.0, xlim=(0, 1), ylim=(-10, 1.2),
                                 xticks=[0, 0.1, 0.25, 0.5, 0.75, 1], yticks=[-10, -8, -6, -4, -2, 0, 1],
                                 ytick_labels=[None] * 7, x_label="density ρ", y_label="g′(ρ)",
                                 tick_font=15, label_font=20, y_label_buff=0.95)
        self.add(ax)
        for e in (-10, -8, -6, -4, -2, 0, 1):
            self.add(M(f"10<sup>{e}</sup>" if e not in (0, 1) else ("1" if e == 0 else "10"), 15, MUTED)
                     .next_to(c2p(0, e), LEFT, buff=0.12))
        self.add(DashedLine(c2p(0.1, -10), c2p(0.1, 1.2), color=GRID, stroke_width=2, dash_length=0.06))
        rows = []
        for p, col in [(1, TEAL), (3, BLUE), (6, ORANGE), (10, ROSE)]:
            f = lambda r, p=p: np.log10(p * r ** (p - 1))
            r0 = 0.0 if p == 1 else (1e-10 / p) ** (1 / (p - 1))
            # geometric sampling: the curves are steep near ρ = 0
            rs = np.geomspace(max(r0, 1e-4), 1, 400)
            self.add(VMobject(color=col, stroke_width=4.2).set_points_smoothly([c2p(r, f(r)) for r in rs]))
            v = p * 0.1 ** (p - 1)
            self.add(Dot(c2p(0.1, np.log10(v)), color=col, radius=0.07))
            self.add(M(f"{v:.0e}".replace("e-0", "e-").replace("1e+00", "1") if p > 1 else "1", 15, col)
                     .next_to(c2p(0.1, np.log10(v)), UR if p == 1 else RIGHT, buff=0.1))
            rows.append(legend_row(f"p = {p}", col))
        self.add(legend_block(rows, center=[5.0, 0.2, 0]))
        self.add(M("an element that drifts to ρ = 0.1 under p = 10\nreceives a signal 10<sup>−8</sup> times weaker than at p = 1",
                   17, ROSE).move_to(c2p(0.62, -7.4)))


def _mesh_polys(x, u, nelx, nely, cell, origin, scale):
    """Deformed Q4 mesh as filled polygons; origin = top-left corner in scene units."""
    ox, oy = origin
    g = VGroup()
    for ix in range(nelx):
        for iy in range(nely):
            corners = []
            for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
                n = (nely + 1) * (ix + dx) + (iy + dy)
                px = ox + (ix + dx + scale * u[2 * n]) * cell
                py = oy - (iy + dy - scale * u[2 * n + 1]) * cell
                corners.append([px, py, 0])
            solid = x[iy, ix] > 0.5
            g.add(Polygon(*corners, fill_color=density_color(0.9 if solid else 0.04), fill_opacity=1,
                          stroke_color=GRID if not solid else "#334155", stroke_width=0.5))
    return g


class WeakModes(Scene):
    def construct(self):
        import material_data as md

        self.camera.background_color = BG
        nelx, nely = md.WEAK_NELX, md.WEAK_NELY
        xms, res = md.weak_sweep()
        lx = np.log10(xms)
        self.add(header("What the void floor punishes (computed)",
                        "Plate clamped on the left, unit load (orange). Shapes are normalized; compliance is not."))
        names = [("shadow", "loaded node inside a void hole"),
                 ("island", "island in a void moat"),
                 ("hinge", "island on a one-node hinge")]
        cols = {"shadow": BLUE, "island": ORANGE, "hinge": PURPLE}
        cell = 0.135
        tops = [2.32, 0.27, -1.78]
        ox = -6.4
        tr = ValueTracker(lx[0])   # drives the deformed meshes (left)
        tr2 = ValueTracker(lx[0])  # drives the compliance curves and their readout (right)

        def u_at(name):
            t = tr.get_value()
            us = res[name]["u"]
            i = int(np.clip(np.searchsorted(-lx, -t) - 1, 0, len(lx) - 2))
            w = (t - lx[i]) / (lx[i + 1] - lx[i])
            u = (1 - w) * us[i] + w * us[i + 1]
            return u / np.abs(u).max()

        for (name, desc), top in zip(names, tops):
            x = res[name]["x"]
            node = res[name]["node"]
            nx_, ny_ = node // (nely + 1), node % (nely + 1)
            mesh = always_redraw(lambda name=name, x=x, top=top: _mesh_polys(x, u_at(name), nelx, nely, cell,
                                                                            (ox, top), 1.2))
            self.add(mesh)

            def load_arrow(name=name, top=top, nx_=nx_, ny_=ny_):
                u = u_at(name)
                n = (nely + 1) * nx_ + ny_
                p = np.array([ox + (nx_ + 1.2 * u[2 * n]) * cell, top - (ny_ - 1.2 * u[2 * n + 1]) * cell, 0])
                return Arrow(p + UP * 0.55, p, buff=0, color=ORANGE, stroke_width=5, tip_length=0.14)

            self.add(always_redraw(load_arrow))
            wall = Line([ox, top, 0], [ox, top - nely * cell, 0], color=INK, stroke_width=3)
            hatch = VGroup(*[Line([ox, top - k * cell * 2, 0], [ox - 0.15, top - k * cell * 2 - 0.15, 0],
                                  color=INK, stroke_width=1.5) for k in range(7)])
            self.add(wall, hatch)
            self.add(on_bg(T(desc, 17, cols[name], BOLD).move_to([ox + nelx * cell / 2, top + 0.22, 0])).set_z_index(5))

        # right: compliance versus 1/xmin
        c2p, ax = make_plot_axes(origin=(0.6, -2.55), width=5.6, height=4.6, xlim=(1, 5), ylim=(1, 5),
                                 xticks=[1, 2, 3, 4, 5], yticks=[1, 2, 3, 4, 5],
                                 xtick_labels=["10", "10²", "10³", "10⁴", "10⁵"],
                                 ytick_labels=["10", "10²", "10³", "10⁴", "10⁵"],
                                 x_label="1 / x<sub>min</sub>", y_label="compliance c", tick_font=15,
                                 label_font=19, y_label_buff=0.75)
        self.add(ax)
        self.add(DashedLine(c2p(2, 1.5), c2p(5, 4.5), color=MUTED, stroke_width=2, dash_length=0.07))
        self.add(M("dashed: slope 1, c ∝ 1/x<sub>min</sub>", 16, MUTED).move_to(c2p(4.1, 1.55)))
        for name, _ in names:
            lc = np.log10(res[name]["c"])
            pts = [c2p(-a, b) for a, b in zip(lx, lc)]
            self.add(VMobject().set_points_smoothly(pts).set_stroke(cols[name], 2, opacity=0.25))

            def live(name=name, lc=lc):
                t = tr2.get_value()
                k = max(2, int(np.searchsorted(-lx, -t)) + 1)
                k = min(k, len(lx))
                xs = list(-lx[:k])
                ys = list(lc[:k])
                if xs[-1] > -t:
                    xs[-1] = -t
                    ys[-1] = np.interp(-t, -lx, lc)
                line = VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(xs, ys)])
                line.set_stroke(cols[name], 4.5)
                return VGroup(line, Dot(c2p(xs[-1], ys[-1]), color=cols[name], radius=0.08))

            self.add(always_redraw(live))
        readout = always_redraw(lambda: M(f"x<sub>min</sub> = 10<sup>{tr2.get_value():.1f}</sup>", 24, INK,
                                          BOLD).move_to(c2p(2.0, 4.7)))
        self.add(readout)
        self.wait(1.5)
        # one region at a time: first the compliance curves (right), then the shapes (left)
        self.play(tr2.animate.set_value(lx[-1]), run_time=6, rate_func=linear)
        self.wait(1.0)
        snote = M(f"shapes as x<sub>min</sub> goes from 10<sup>{lx[0]:.0f}</sup> to 10<sup>{lx[-1]:.0f}</sup>", 17, MUTED).move_to([-4.3, -3.65, 0])
        self.play(FadeIn(snote), run_time=0.5)
        self.play(tr.animate.set_value(lx[-1]), run_time=5, rate_func=linear)
        self.add(M("each case: c grows like 1/x<sub>min</sub>; the deformation\nconcentrates in the part held only by void",
                   17, INK).move_to([3.4, -3.65, 0]))
        self.wait(6.5)


class PenaltyEnvelope(Scene):
    def construct(self):
        import material_data as md

        self.camera.background_color = BG
        pg, cur = md.env_curves()
        C = np.array([c["c"] for c in cur])
        self.add(header("C*(p) is the lower envelope of fixed-design curves",
                        "Computed: cantilever 90×30, continuation designs; each curve is one fixed design evaluated at every p"))
        ymin, ymax = 145, 240
        c2p, ax = make_plot_axes(origin=(-5.6, -2.9), width=8.4, height=5.1, xlim=(1, 4), ylim=(ymin, ymax),
                                 xticks=[1, 1.5, 2, 2.5, 3, 3.5, 4], yticks=[150, 175, 200, 225],
                                 x_label="penalty exponent p", y_label="compliance C(ρ, p)", tick_font=15,
                                 label_font=20, y_label_buff=0.85)
        self.add(ax)
        palette = [TEAL, BLUE, PURPLE, ORANGE, ROSE]
        rows = []
        for d, col in zip(cur, palette):
            pts = [c2p(p, c) for p, c in zip(pg, d["c"]) if c <= ymax]
            self.add(VMobject().set_points_smoothly(pts).set_stroke(col, 3.2))
            i = int(np.argmin(np.abs(pg - d["p"])))
            c0, s = d["c"][i], d["dcdp"][i]
            dp = min(0.45, (c0 - ymin) / s, (ymax - c0) / s)
            self.add(Line(c2p(max(1, d["p"] - dp), c0 - s * (d["p"] - max(1, d["p"] - dp))), c2p(d["p"] + dp, c0 + s * dp), color=col,
                          stroke_width=2).set_opacity(0.7))
            self.add(Dot(c2p(d["p"], c0), color=col, radius=0.085))
            rows.append(legend_row(f"design optimized at p = {d['p']:g}", col, font_size=16))
        env = C.min(axis=0)
        self.add(DashedVMobject(VMobject().set_points_as_corners([c2p(p, c) for p, c in zip(pg, env)]),
                                num_dashes=60).set_stroke(INK, 3.5))
        rows.append(legend_row("lower envelope", INK, dashed=True, font_size=16))
        leg = legend_block(rows, center=[4.75, 0.5, 0], buff=0.1)
        self.add(leg, M("dot: the design's own p;\nthin straight line: its tangent ∂C/∂p", 15, MUTED)
                 .next_to(leg, DOWN, buff=0.2))


class PenaltySweep(Scene):
    def construct(self):
        import material_data as md

        self.camera.background_color = BG
        designs = md.env_designs()
        pg, cur = md.env_curves()
        d1, d3 = designs[0], designs[-1]
        c1, c3 = cur[0]["c"], cur[-1]["c"]
        nelx, nely = md.ENV_NELX, md.ENV_NELY
        self.add(header("Raising p on a fixed design (computed, no re-optimization)",
                        "Images show the stiffness field ρ<sup>p</sup>: the gray design loses stiffness, the crisp one barely changes"))
        tr = ValueTracker(1.0)
        w = 5.4

        def stiff_img(xphys, cx):
            p = tr.get_value()
            im = xphys.reshape(nelx, nely).T ** p
            lo = np.array([0xF8, 0xFA, 0xFC], float)
            hi = np.array([0x1E, 0x29, 0x3B], float)
            rgb = lo + np.clip(im, 0, 1)[:, :, None] * (hi - lo)
            rgb = np.kron(rgb, np.ones((6, 6, 1))).astype(np.uint8)
            return ImageMobject(rgb).set_width(w).move_to([cx, 1.35, 0])

        for d, cx, col, lab in [(d1, -3.3, TEAL, "optimum for p = 1 (gray)"), (d3, 3.3, ROSE, "optimum for p = 3 (crisp)")]:
            self.add(always_redraw(lambda d=d, cx=cx: stiff_img(d["xphys"], cx)))
            self.add(Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.5).move_to([cx, 1.35, 0]))
            self.add(T(lab, 18, col, BOLD).move_to([cx, 2.45, 0]))
        c2p, ax = make_plot_axes(origin=(-4.4, -3.3), width=8.0, height=3.2, xlim=(1, 4), ylim=(100, 750),
                                 xticks=[1, 2, 3, 4], yticks=[100, 300, 500, 700], x_label="penalty exponent p",
                                 y_label="compliance", tick_font=14, label_font=18, y_label_buff=0.8)
        self.add(ax)

        def trace(cs, col):
            p = tr.get_value()
            m = pg <= p + 1e-9
            xs, ys = list(pg[m]), list(np.minimum(cs[m], 750))
            if len(xs) < 2:
                xs, ys = [1, 1.0001], [cs[0], cs[0]]
            line = VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(xs, ys)]).set_stroke(col, 4)
            return VGroup(line, Dot(c2p(xs[-1], ys[-1]), color=col, radius=0.07))

        self.add(always_redraw(lambda: trace(c1, TEAL)), always_redraw(lambda: trace(c3, ROSE)))
        self.add(always_redraw(lambda: M(f"p = {tr.get_value():.2f}", 26, INK, BOLD).move_to([5.3, -1.0, 0])))

        def readout():
            p = tr.get_value()
            a, b = np.interp(p, pg, c1), np.interp(p, pg, c3)
            return VGroup(T(f"{a:.0f}", 20, TEAL, BOLD), T(f"{b:.0f}", 20, ROSE, BOLD)).arrange(DOWN, buff=0.15)\
                .move_to([5.3, -2.0, 0])

        self.add(always_redraw(readout))
        self.wait(0.8)
        self.play(tr.animate.set_value(4.0), run_time=9, rate_func=linear)
        self.wait(4)


class ProjectedPenaltyTrap(Scene):
    def construct(self):
        import material_data as md
        import topopt_simp  # noqa: E402

        self.camera.background_color = BG
        tr = md.projected_penalty_trap()
        t = tr["trap"]
        self.add(header("A projection inside the penalty makes gray cheap",
                        "Computed, cantilever 90×30: the stiffness reads Π<sub>10</sub>(ρ̃)<sup>3</sup> but the volume constraint reads ρ̃"))
        c2p, ax = make_plot_axes(origin=(-6.3, -2.4), width=3.6, height=3.8, xlim=(0, 1), ylim=(0, 4),
                                 xticks=[0, 0.5, 1], yticks=[0, 1, 2, 3, 4], x_label="density ρ̃",
                                 y_label="stiffness per volume", tick_font=14, label_font=17, y_label_buff=0.6)
        self.add(T("efficiency g(ρ̃)/ρ̃", 19, INK, BOLD).move_to([-4.5, 2.1, 0]), ax)
        self.add(plot_curve(c2p, lambda r: r ** 2, (0, 1), BLUE))
        self.add(plot_curve(c2p, lambda r: min(4, md.heaviside(r, 10) ** 3 / max(r, 1e-6)), (0.06, 1), ROSE))
        self.add(legend_block([legend_row("ρ̃<sup>3</sup>", BLUE, font_size=16),
                               legend_row("Π<sub>10</sub>(ρ̃)<sup>3</sup>", ROSE, font_size=16)],
                              center=c2p(0.62, 3.3)))
        w = 4.3
        for cx, field, title, sub in [
            (-0.1, t["xt"], "what the volume counts: ρ̃",
             f"mean {t['xt'].mean():.2f}, grayness {100 * topopt_simp.grayness(t['xt']):.0f}%"),
            (4.65, t["stiff"], "what the stiffness sees: Π(ρ̃)<sup>3</sup>",
             f"grayness {100 * topopt_simp.grayness(t['stiff']):.0f}%"),
        ]:
            lo = np.array([0xF8, 0xFA, 0xFC], float)
            hi = np.array([0x1E, 0x29, 0x3B], float)
            rgb = lo + np.clip(field, 0, 1)[:, :, None] * (hi - lo)
            im = ImageMobject(np.kron(rgb, np.ones((6, 6, 1))).astype(np.uint8)).set_width(w).move_to([cx, 0.2, 0])
            self.add(im, Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.5).move_to([cx, 0.2, 0]))
            self.add(M(title, 18, INK, BOLD).move_to([cx, 1.25, 0]), T(sub, 16, MUTED).move_to([cx, -0.85, 0]))
        self.add(M(f"compliance {t['c']:.1f} (plain ρ̃<sup>3</sup> with the same filter and volume: {tr['plain']['c']:.1f})",
                   18, INK).move_to([2.3, -1.7, 0]))
        self.add(TL(r"$\Pi_{\beta}(\tilde\rho)=1-e^{-\beta\tilde\rho}+\tilde\rho\,e^{-\beta}$ (Heaviside projection), here $\beta=10$", 17, MUTED).move_to([2.3, -2.25, 0]))
        self.add(M("gray at ρ̃ = 0.25 costs 0.25 of volume but delivers Π<sub>10</sub>(0.25)<sup>3</sup> = 0.77 of the stiffness",
                   17, ROSE).move_to([0.3, -3.2, 0]))
