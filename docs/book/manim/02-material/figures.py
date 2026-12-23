"""Manim figures for Chapter 6, "From Density to Stiffness"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. The interpolation problem
# ---------------------------------------------------------------------------


class DensityToStiffness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Density → stiffness")

        densities = [1.0, 0.75, 0.5, 0.25, 0.0]
        cell_size = 0.66
        spacing = 0.80
        center_x = -0.9
        top_y = 1.25
        bottom_y = -1.25

        def positions(i, y):
            return [center_x + (i - 2) * spacing, y, 0]

        top_cells = VGroup(
            *[
                Square(
                    side_length=cell_size,
                    fill_color=density_color(r),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.6,
                ).move_to(positions(i, top_y))
                for i, r in enumerate(densities)
            ]
        )
        bottom_cells = VGroup(
            *[
                Square(
                    side_length=cell_size,
                    fill_color=density_color(r**3),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.6,
                ).move_to(positions(i, bottom_y))
                for i, r in enumerate(densities)
            ]
        )

        top_vals = VGroup(
            *[
                T(f"{r:.2f}", 18, MUTED).move_to([positions(i, top_y)[0], top_y + cell_size / 2 + 0.27, 0])
                for i, r in enumerate(densities)
            ]
        )
        bottom_vals = VGroup(
            *[
                T(f"{r**3:.3f}", 18, MUTED).move_to(
                    [positions(i, bottom_y)[0], bottom_y - cell_size / 2 - 0.27, 0]
                )
                for i, r in enumerate(densities)
            ]
        )

        top_label = VGroup(
            T("density", 24, INK, BOLD),
            M("ρ ∈ [0, 1]", 21, MUTED),
        ).arrange(DOWN, buff=0.12)
        top_label.move_to([-4.45, top_y, 0])

        bottom_label = VGroup(
            T("stiffness", 24, INK, BOLD),
            M("g(ρ) = ρ<sup>3</sup>", 21, MUTED),
        ).arrange(DOWN, buff=0.12)
        bottom_label.move_to([-4.45, bottom_y, 0])

        down_arrow = Arrow(
            [1.55, 0.48, 0],
            [1.55, -0.48, 0],
            buff=0,
            color=MUTED,
            stroke_width=6,
            tip_length=0.22,
            max_tip_length_to_length_ratio=0.35,
        )
        formula = M("g(ρ) = ρ<sup>3</sup>", 30, BLUE, BOLD).move_to([3.15, 0.0, 0])

        highlights = VGroup(
            SurroundingRectangle(top_cells[2], buff=0.09, color=ORANGE, stroke_width=4, corner_radius=0.06),
            SurroundingRectangle(bottom_cells[2], buff=0.09, color=ORANGE, stroke_width=4, corner_radius=0.06),
        )

        self.add(
            head,
            top_cells,
            bottom_cells,
            top_vals,
            bottom_vals,
            top_label,
            bottom_label,
            down_arrow,
            formula,
            highlights,
        )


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
        head = header("Penalty families in TopOpt.jl", "Parameters matched so that every curve passes through P(0.5) = 0.125")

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
            y_label="penalty P(ρ)",
            tick_font=17,
            label_font=22,
            y_label_buff=0.95,
        )

        linear = plot_curve(c2p, lambda x: x, (0, 1), MUTED, stroke_width=3.0, dashed=True)
        power = plot_curve(c2p, lambda x: x**3, (0, 1), BLUE, stroke_width=4.5)
        ramp = plot_curve(c2p, lambda x: x / (1 + 6 * (1 - x)), (0, 1), ORANGE, stroke_width=4.5)
        ps = 2 * np.arccosh(4.0)
        sinh_curve = plot_curve(c2p, lambda x: np.sinh(ps * x) / np.sinh(ps), (0, 1), PURPLE, stroke_width=4.5)
        match = Dot(c2p(0.5, 0.125), color=INK, radius=0.07)

        legend = legend_block(
            [
                legend_row(M("Linear", 19, INK), MUTED, dashed=True),
                legend_row(M("Power, p = 3", 19, INK), BLUE),
                legend_row(M("RAMP, p = 6", 19, INK), ORANGE),
                legend_row(M("Sinh, p = 4.13", 19, INK), PURPLE),
            ],
            center=c2p(0.15, 0.77),
            buff=0.11,
        )

        self.add(head, axes, linear, power, ramp, sinh_curve, legend, match)


# ---------------------------------------------------------------------------
# 4. Penalty versus projection
# ---------------------------------------------------------------------------


class PenaltyVsProjection(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Penalty and projection do different jobs")

        # Left: penalty
        left_title = M("Penalty  P(ρ) = ρ<sup>3</sup>", 25, INK, BOLD).move_to([-3.30, 2.50, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.45, -2.45),
            width=4.4,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="density ρ",
            y_label="penalty P(ρ)",
            tick_font=17,
            label_font=20,
            y_label_buff=0.90,
        )
        linear_l = plot_curve(c2p_l, lambda x: x, (0, 1), MUTED, stroke_width=2.8, dashed=True)
        power_l = plot_curve(c2p_l, lambda x: x**3, (0, 1), BLUE, stroke_width=4.5)
        diag_label = M("P = ρ", 17, MUTED).next_to(c2p_l(0.82, 0.82), UL, buff=0.05)

        pt = Dot(c2p_l(0.5, 0.125), color=BLUE, radius=0.075)
        vline = dashed_segment(c2p_l, 0.5, 0, 0.5, 0.125)
        hline = dashed_segment(c2p_l, 0, 0.125, 0.5, 0.125)
        pt_label = M("P(0.5) = 0.125", 19, BLUE, BOLD).move_to(c2p_l(0.64, 0.06), aligned_edge=LEFT)

        # Right: projection
        right_title = M("Projection  Π<sub>β</sub>(x)", 25, INK, BOLD).move_to([3.10, 2.50, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(0.95, -2.45),
            width=4.4,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="filtered density x",
            y_label="projected density",
            tick_font=17,
            label_font=20,
            y_label_buff=0.90,
        )
        identity_r = plot_curve(c2p_r, lambda x: x, (0, 1), MUTED, stroke_width=2.8, dashed=True)

        def heaviside(x, beta):
            return 1 - np.exp(-beta * x) + x * np.exp(-beta)

        beta2 = plot_curve(c2p_r, lambda x: heaviside(x, 2), (0, 1), TEAL, stroke_width=4.2)
        beta5 = plot_curve(c2p_r, lambda x: heaviside(x, 5), (0, 1), PURPLE, stroke_width=4.2)
        beta10 = plot_curve(c2p_r, lambda x: heaviside(x, 10), (0, 1), ROSE, stroke_width=4.5)

        legend_r = legend_block(
            [
                legend_row(M("identity", 17, INK), MUTED, dashed=True, sample_width=0.36),
                legend_row(M("β = 2", 17, INK), TEAL, sample_width=0.36),
                legend_row(M("β = 5", 17, INK), PURPLE, sample_width=0.36),
                legend_row(M("β = 10", 17, INK), ROSE, sample_width=0.36),
            ],
            center=c2p_r(0.77, 0.23),
            buff=0.08,
        )

        self.add(
            head,
            left_title,
            right_title,
            axes_l,
            axes_r,
            linear_l,
            power_l,
            diag_label,
            vline,
            hline,
            pt,
            pt_label,
            identity_r,
            beta2,
            beta5,
            beta10,
            legend_r,
        )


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
            Dot(c2p_r(-4, 4), color=ROSE, radius=0.085),
            Dot(c2p_r(-3, 3), color=ORANGE, radius=0.095),
            Dot(c2p_r(-2, 2), color=BLUE, radius=0.085),
        )
        scaling_label = M("C ∝ 1 / x<sub>min</sub>", 25, ORANGE, BOLD).move_to(c2p_r(-2.55, 3.50))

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
    import simp88

    stages = [1.0, 1.5, 2.0, 2.5, 3.0]
    x = None
    frames = []  # (p, global iteration, xPhys, compliance)
    it0 = 0
    for p in stages:
        snaps, comps, x = simp88.simp(90, 30, volfrac=0.5, penal=p, rmin=1.5,
                                      maxit=40, x0=x, return_x=True)
        for it, xp in snaps:
            frames.append((p, it0 + it, xp, comps[it - 1]))
        it0 += len(comps)
    return frames


class ContinuationSIMP(Scene):
    def construct(self):
        import simp88

        self.camera.background_color = BG
        frames = continuation_run()
        self.add(header("Continuation SIMP on a cantilever (computed)",
                        "p = 1 → 1.5 → 2 → 2.5 → 3, each stage warm-started from the previous design"))
        width = 8.4
        center = np.array([0, 0.75, 0])
        frame_box = Rectangle(width=width, height=width / 3, color=AXIS, stroke_width=2).move_to(center)

        def img(k):
            return density_image(frames[k][2]).set_width(width).move_to(center)

        def label(k):
            p, it, xp, c = frames[k]
            return VGroup(
                M(f"p = {p:g}", 30, ROSE, weight=BOLD),
                T(f"iteration {it}", 22, MUTED),
                T(f"grayness {100 * simp88.grayness(xp):.0f}%", 22, MUTED),
            ).arrange(RIGHT, buff=0.7).move_to([0, -1.9, 0])

        im, lab = img(0), label(0)
        self.add(im, frame_box, lab)
        self.wait(1.0)
        last_p = frames[0][0]
        for k in range(1, len(frames)):
            new_im, new_lab = img(k), label(k)
            self.remove(im, lab)
            im, lab = new_im, new_lab
            self.add(im, lab)
            self.bring_to_front(frame_box)
            if frames[k][0] != last_p:
                last_p = frames[k][0]
                self.wait(0.6)
            else:
                self.wait(1 / 15)
        note = T("Low p finds the layout; higher p removes the gray", 22, INK).move_to([0, -2.8, 0])
        self.add(note)
        self.wait(4.0)


class PenaltyComparison(Scene):
    def construct(self):
        import simp88

        self.camera.background_color = BG
        self.add(header("The same problem at four penalty exponents (computed)",
                        "Cantilever 90×30, 50% material, density filter r<sub>min</sub> = 1.5, no continuation"))
        w = 5.6
        pos = [(-3.2, 1.05), (3.2, 1.05), (-3.2, -1.95), (3.2, -1.95)]
        for (cx, cy), p in zip(pos, [1, 2, 3, 5]):
            snaps, comps = simp88.simp(90, 30, penal=p, maxit=200)
            xp = snaps[-1][1]
            im = density_image(xp).set_width(w).move_to([cx, cy, 0])
            box = Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.6).move_to([cx, cy, 0])
            cap = M(f"<b>p = {p}</b>    grayness {100 * simp88.grayness(xp):.0f}%", 20, INK)
            cap.next_to(box, DOWN, buff=0.14)
            self.add(im, box, cap)


class StiffnessPerVolume(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("Stiffness bought per unit of material",
                        "Efficiency g(ρ)/ρ = ρ<sup>p−1</sup>: for every p &gt; 1 solid material is the best buy"))
        c2p, axes = make_plot_axes(origin=(-4.6, -2.8), width=7.8, height=4.6,
                                   xlim=(0, 1), ylim=(0, 1.1),
                                   xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1],
                                   x_label="density ρ", y_label="stiffness per volume  g(ρ)/ρ")
        self.add(axes)
        rows = []
        for p, col in [(1, TEAL), (2, BLUE), (3, ROSE)]:
            self.add(plot_curve(c2p, lambda r, p=p: r ** (p - 1), (0.0, 1.0), col))
            rows.append(legend_row(f"p = {p}", col))
        self.add(legend_block(rows, center=[4.4, 1.3, 0]))
        d = Dot(c2p(0.5, 0.25), color=ROSE, radius=0.08)
        t = M("ρ = 0.5, p = 3: a quarter of the\nstiffness per volume of solid", 18, ROSE)
        t.next_to(d, DOWN + RIGHT, buff=0.15)
        self.add(d, t)


# ---------------------------------------------------------------------------
# 7. Grayness (static)
# ---------------------------------------------------------------------------


class Grayness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Grayness counts elements in the gray band",
            "fraction of elements with 0.1 &lt; ρ̂ &lt; 0.9",
        )

        mixed = np.array(
            [
                [1.00, 0.85, 0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85],
                [0.85, 0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00],
                [0.55, 0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00, 0.85],
                [0.20, 0.05, 0.00, 0.05, 0.20, 0.55, 0.85, 1.00, 0.85, 0.55],
            ]
        )
        n_cells = mixed.size
        count = int(np.sum((mixed > 0.1) & (mixed < 0.9)))

        # Shared color legend and gray-band marker.
        bar_w = 4.2
        bar_h = 0.26
        bar_x0 = -2.1
        bar_y = 2.05
        legend = VGroup()
        n_seg = 60
        for i in range(n_seg):
            t = (i + 0.5) / n_seg
            seg = Rectangle(
                width=bar_w / n_seg + 0.002,
                height=bar_h,
                fill_color=density_color(t),
                fill_opacity=1,
                stroke_width=0,
            ).move_to([bar_x0 + (i + 0.5) * bar_w / n_seg, bar_y, 0])
            legend.add(seg)
        legend.add(
            Rectangle(
                width=bar_w,
                height=bar_h,
                fill_opacity=0,
                stroke_color=GRID,
                stroke_width=1.2,
            ).move_to([bar_x0 + bar_w / 2, bar_y, 0])
        )
        band_x0 = bar_x0 + 0.1 * bar_w
        band_x1 = bar_x0 + 0.9 * bar_w
        legend.add(
            Rectangle(
                width=band_x1 - band_x0,
                height=bar_h + 0.12,
                fill_opacity=0,
                stroke_color=AMBER_HL,
                stroke_width=2.4,
            ).move_to([(band_x0 + band_x1) / 2, bar_y, 0])
        )
        for t, lab in [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]:
            x = bar_x0 + t * bar_w
            legend.add(
                Line(
                    [x, bar_y - bar_h / 2 - 0.03, 0],
                    [x, bar_y - bar_h / 2 - 0.11, 0],
                    color=AXIS,
                    stroke_width=1.5,
                )
            )
            legend.add(T(lab, 16, MUTED).move_to([x, bar_y - bar_h / 2 - 0.28, 0]))
        legend.add(
            M("gray band  0.1 &lt; ρ̂ &lt; 0.9", 20, AMBER, BOLD).move_to(
                [bar_x0 + bar_w + 0.28, bar_y, 0], aligned_edge=LEFT
            )
        )

        cell_size = 0.45
        spacing = 0.52
        grid_cx = -1.65
        grid_cy = -0.85
        cells = VGroup()
        outlines = VGroup()
        for r in range(4):
            for c in range(10):
                cell = Square(
                    side_length=cell_size,
                    fill_color=density_color(mixed[r, c]),
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.0,
                )
                cell.move_to([grid_cx + (c - 4.5) * spacing, grid_cy + (1.5 - r) * spacing, 0])
                cells.add(cell)
                if 0.1 < mixed[r, c] < 0.9:
                    outlines.add(
                        SurroundingRectangle(
                            cell,
                            buff=0.012,
                            corner_radius=0.03,
                            color=AMBER_HL,
                            stroke_width=2.2,
                        )
                    )

        readout = VGroup(
            T("grayness", 24, MUTED),
            T(f"{count / n_cells:.0%}", 76, AMBER, BOLD),
            T(f"{count} of {n_cells} cells in band", 21, MUTED),
        ).arrange(DOWN, buff=0.14)
        readout.move_to([3.85, -0.80, 0])

        self.add(head, legend, cells, outlines, readout)
