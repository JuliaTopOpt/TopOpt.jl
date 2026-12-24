"""Manim figures for the nonlinear mechanics chapter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


class ComplianceVsCompliantMechanism(Scene):
    """Contrast stiffness-driven compliance with output-displacement maximization."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Classical compliance versus a compliant mechanism",
            "Same equilibrium solver; the objective asks for different structural behavior",
        )

        # Panels.
        left_c = np.array([-3.55, -0.35, 0.0])
        right_c = np.array([3.55, -0.35, 0.0])
        panels = VGroup(
            rounded_panel([left_c[0], left_c[1], 0], 6.30, 4.85),
            rounded_panel([right_c[0], right_c[1], 0], 6.30, 4.85),
        )
        lt = T("Classical compliance", 24, BLUE, BOLD).move_to([left_c[0], 1.62, 0])
        ls = M("minimize the total work  f<sup>T</sup>u", 18, MUTED).move_to(
            [left_c[0], 1.15, 0]
        )
        rt = T("Compliant mechanism", 24, ORANGE, BOLD).move_to([right_c[0], 1.62, 0])
        rs = M("maximize selected output displacement  u<sub>out</sub>", 18, MUTED)
        if rs.width > 5.75:
            rs.scale_to_fit_width(5.75)
        rs.move_to([right_c[0], 1.15, 0])

        # ------------------------------------------------------------------
        # Left panel: stiff cantilever subject to tip load.
        # ------------------------------------------------------------------
        wall_x = -6.05
        beam_y0 = -0.82
        beam_x0, beam_x1 = wall_x, -2.10
        beam_len = beam_x1 - beam_x0
        wall = Line(
            [wall_x, beam_y0 - 0.72, 0],
            [wall_x, beam_y0 + 0.72, 0],
            color=INK,
            stroke_width=5,
        )
        hatches = VGroup()
        for yy in np.linspace(beam_y0 - 0.60, beam_y0 + 0.60, 6):
            hatches.add(
                Line(
                    [wall_x, yy, 0],
                    [wall_x - 0.20, yy - 0.14, 0],
                    color=MUTED,
                    stroke_width=2.0,
                )
            )

        def cantilever_polygon(tip_drop):
            def profile(s):
                v = -tip_drop * 0.5 * (3 * s**2 - s**3)
                height = 0.56 - 0.20 * s
                x = beam_x0 + beam_len * s
                return x, beam_y0 + v, height

            ss = np.linspace(0, 1, 80)
            top = []
            bot = []
            for s in ss:
                x, yc, h = profile(s)
                top.append([x, yc + h / 2, 0])
                bot.append([x, yc - h / 2, 0])
            pts = top + bot[::-1]
            return Polygon(
                *pts,
                fill_color="#DBEAFE",
                fill_opacity=1,
                stroke_color=BLUE,
                stroke_width=2.4,
            )

        beam_undeformed = cantilever_polygon(0.0)
        beam_deformed = cantilever_polygon(0.16)
        tip_drop = 0.16
        ghost = DashedVMobject(
            beam_undeformed.copy().set_fill(opacity=0).set_stroke(AXIS, 1.6),
            num_dashes=45,
            dashed_ratio=0.55,
        )
        load_arrow_l = arrow(
            [beam_x1 - 0.05, beam_y0 + 1.02, 0],
            [beam_x1 - 0.05, beam_y0 + 0.36, 0],
            color=ORANGE,
            stroke_width=5.0,
            tip_length=0.17,
        )
        load_lab_l = M("f", 19, ORANGE, BOLD).next_to(load_arrow_l, LEFT, buff=0.12)
        tip_arrow_l = arrow(
            [beam_x1 + 0.32, beam_y0, 0],
            [beam_x1 + 0.32, beam_y0 - tip_drop, 0],
            color=BLUE,
            stroke_width=3.8,
            tip_length=0.13,
        )
        tip_lab_l = M("small u<sub>tip</sub>", 15, BLUE, BOLD).next_to(
            tip_arrow_l, RIGHT, buff=0.14
        )
        eq_l = M("c = f<sup>T</sup>u = u<sup>T</sup>K u", 25, INK, BOLD).move_to(
            [left_c[0], -1.85, 0]
        )
        desc_l = T("minimize c  →  maximize stiffness", 18, BLUE, BOLD).move_to(
            [left_c[0], -2.32, 0]
        )

        # ------------------------------------------------------------------
        # Right panel: compliant flexure lever / displacement inverter.
        # Input load at the left end is downward; the output tip moves up.
        # ------------------------------------------------------------------
        px, py = 3.45, -0.55
        pivot = np.array([px, py, 0.0])
        half_len = 1.72
        lever_h = 0.30
        angle = 0.18

        def lever_group(theta):
            bar = RoundedRectangle(
                width=2 * half_len,
                height=lever_h,
                corner_radius=0.12,
                fill_color="#FFEDD5",
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px, py, 0])
            pad_l = Circle(
                radius=0.12,
                fill_color=BG,
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px - half_len, py, 0])
            pad_r = Circle(
                radius=0.12,
                fill_color=BG,
                fill_opacity=1,
                stroke_color=ORANGE,
                stroke_width=2.4,
            ).move_to([px + half_len, py, 0])
            g = VGroup(bar, pad_l, pad_r)
            if theta != 0:
                g.rotate(theta, about_point=pivot)
            return g

        lever0 = lever_group(0.0)
        lever1 = lever_group(angle)
        reference = DashedLine(
            [px - half_len, py, 0],
            [px + half_len, py, 0],
            color=AXIS,
            stroke_width=1.8,
            dash_length=0.09,
            dashed_ratio=0.55,
        )
        support_top_y = -1.30
        ground = Rectangle(
            width=1.10,
            height=0.24,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=INK,
            stroke_width=2.0,
        ).move_to([px, support_top_y - 0.12, 0])
        ground_hatches = VGroup()
        for xx in np.linspace(px - 0.45, px + 0.45, 5):
            ground_hatches.add(
                Line(
                    [xx, support_top_y - 0.24, 0],
                    [xx - 0.14, support_top_y - 0.40, 0],
                    color=MUTED,
                    stroke_width=1.8,
                )
            )

        theta_tracker = ValueTracker(0.0)

        def flexure_neck():
            theta = theta_tracker.get_value()
            offset = np.array([0.0, -lever_h / 2 + 0.03, 0.0])
            rotated = np.array(
                [
                    offset[0] * np.cos(theta) - offset[1] * np.sin(theta),
                    offset[0] * np.sin(theta) + offset[1] * np.cos(theta),
                    0.0,
                ]
            )
            top = pivot + rotated
            bottom = np.array([px, support_top_y + 0.02, 0.0])
            bend = theta / angle
            return CubicBezier(
                bottom,
                bottom + np.array([0.16 * bend, 0.32, 0.0]),
                top + np.array([-0.10 * bend, -0.30, 0.0]),
                top,
                color=ORANGE,
                stroke_width=13,
            )

        neck = always_redraw(flexure_neck)
        flexure_lab = T("elastic flexure", 13, MUTED).move_to([px + 0.88, -1.02, 0])

        load_arrow_r = arrow(
            [px - half_len, py + 0.86, 0],
            [px - half_len, py + 0.24, 0],
            color=ORANGE,
            stroke_width=5.0,
            tip_length=0.17,
        )
        load_lab_r = M("input f", 16, ORANGE, BOLD).next_to(load_arrow_r, LEFT, buff=0.12)
        output_arrow_r = arrow(
            [px + half_len + 0.28, py, 0],
            [px + half_len + 0.28, py + half_len * np.sin(angle), 0],
            color=GREEN,
            stroke_width=4.0,
            tip_length=0.14,
        )
        output_lab_r = M("output u<sub>out</sub>", 15, GREEN, BOLD).next_to(
            output_arrow_r, UP, buff=0.12
        )
        input_motion_arrow = arrow(
            [px - half_len - 0.28, py, 0],
            [px - half_len - 0.28, py - half_len * np.sin(angle), 0],
            color=ORANGE,
            stroke_width=3.2,
            tip_length=0.11,
        )
        eq_r = M("J = −u<sub>out</sub>", 27, INK, BOLD).move_to([right_c[0], -1.86, 0])
        desc_r = T("minimize J  ⇔  maximize output motion", 18, ORANGE, BOLD).move_to(
            [right_c[0], -2.32, 0]
        )

        # Footer.
        footer = M(
            "ComplianceFun: total work f<sup>T</sup>u     OutputDisplacementFun: selected displacement u<sub>out</sub>",
            16,
            MUTED,
        )
        if footer.width > 12.6:
            footer.scale_to_fit_width(12.6)
        footer.move_to([0, -3.34, 0])

        # ------------------------------------------------------------------
        # Sequence.
        # ------------------------------------------------------------------
        self.play(FadeIn(head), FadeIn(panels), FadeIn(lt), FadeIn(ls), run_time=0.7)
        self.play(
            Create(wall),
            FadeIn(hatches),
            Create(beam_undeformed),
            GrowArrow(load_arrow_l),
            FadeIn(load_lab_l),
            run_time=0.8,
        )
        self.play(
            Transform(beam_undeformed, beam_deformed),
            FadeIn(ghost),
            load_arrow_l.animate.shift(DOWN * 0.11),
            load_lab_l.animate.shift(DOWN * 0.11),
            run_time=1.2,
        )
        self.play(GrowArrow(tip_arrow_l), FadeIn(tip_lab_l), FadeIn(eq_l), FadeIn(desc_l), run_time=0.6)
        self.wait(0.5)

        self.play(FadeIn(rt), FadeIn(rs), run_time=0.5)
        self.play(
            FadeIn(ground),
            FadeIn(ground_hatches),
            FadeIn(neck),
            FadeIn(flexure_lab),
            Create(reference),
            Create(lever0),
            GrowArrow(load_arrow_r),
            FadeIn(load_lab_r),
            run_time=0.8,
        )
        self.play(
            Transform(lever0, lever1),
            theta_tracker.animate.set_value(angle),
            load_arrow_r.animate.shift(DOWN * half_len * np.sin(angle)),
            load_lab_r.animate.shift(DOWN * half_len * np.sin(angle)),
            run_time=1.4,
        )
        self.play(
            GrowArrow(output_arrow_r),
            GrowArrow(input_motion_arrow),
            FadeIn(output_lab_r),
            FadeIn(eq_r),
            FadeIn(desc_r),
            run_time=0.7,
        )
        self.play(FadeIn(footer), run_time=0.4)
        self.wait(4.0)
