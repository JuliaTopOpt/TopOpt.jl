"""Animated Manim figure for Chapter 28, "Examples in the Software"."""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


class WorkflowMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three executable optimization loops",
            "Same FEA and responses; different design representation",
        )
        self.play(FadeIn(head), run_time=0.6)

        centers = [-4.70, -1.57, 1.57, 4.70]

        def pipeline_act(act_title, boxes, bottom_text, accent, fill, stroke):
            act = VGroup()
            act.add(T(act_title, 30, BLUE, BOLD).move_to([0, 2.15, 0]))
            box_groups = []
            for xc, (title, detail) in zip(centers, boxes):
                bg = rounded_panel([xc, 0.0, 0], 2.75, 1.60, fill=fill, stroke=stroke, radius=0.16)
                txt = VGroup(
                    M(title, 22, INK, BOLD),
                    M(detail, 16, MUTED),
                ).arrange(DOWN, buff=0.10).move_to([xc, 0.0, 0])
                box_groups.append(VGroup(bg, txt))
            act.add(*box_groups)
            for i in range(3):
                act.add(
                    arrow(
                        [centers[i] + 1.42, 0.0, 0],
                        [centers[i + 1] - 1.42, 0.0, 0],
                        color=accent,
                        stroke_width=3.6,
                        tip_length=0.13,
                    )
                )
            act.add(M(bottom_text, 21, INK).move_to([0, -1.45, 0]))
            return act

        # Act 1: density loop.
        act1 = pipeline_act(
            "1 · Density loop",
            [
                ("Problem", "mesh, loads, supports"),
                ("FEASolver", "SIMP stiffness"),
                ("Density filter", "raw ρ → filtered ρ̃"),
                ("MMA model", "optimize ρ and volume"),
            ],
            "raw density ρ → filtered field → objective and volume",
            BLUE,
            "#EFF6FF",
            "#BFDBFE",
        )
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.9)
        self.wait(2.2)

        # Act 2: sharp boundary evolution.
        act2 = pipeline_act(
            "2 · Sharp boundary evolution",
            [
                ("Problem", "mesh, loads, holes"),
                ("Shape derivative", "boundary sensitivity"),
                ("Velocity solve", "normal speed V<sub>n</sub>"),
                ("HJ transport", "WENO5 update + reinit"),
            ],
            "boundary Γ = {φ = 0}; optional hole nucleation",
            TEAL,
            "#F0FDFA",
            "#99F6E4",
        )
        self.play(FadeOut(act1), FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(2.2)

        # Act 3: nodal level-set map.
        act3 = pipeline_act(
            "3 · Nodal level-set map",
            [
                ("Problem", "mesh, loads, supports"),
                ("Nodal map", "nodal φ, bandwidth b"),
                ("Heaviside H<sub>b</sub>", "φ → area fractions α<sub>e</sub>"),
                ("MMA model", "optimize nodal φ"),
            ],
            "same ComplianceFun and VolumeFun responses",
            AMBER_HL,
            "#FFF7ED",
            "#FDBA74",
        )
        self.play(FadeOut(act2), FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(2.2)

        # Final summary frame.
        final = VGroup()
        final.add(T("Shared core", 30, BLUE, BOLD).move_to([0, 1.85, 0]))
        final.add(M("Same problem, FEA, and responses", 32, INK, BOLD).move_to([0, 0.75, 0]))
        final.add(T("Different design representation and update step", 24, MUTED).move_to([0, -0.10, 0]))
        pill_labels = [
            ("Density", BLUE, "#EFF6FF", "#BFDBFE"),
            ("Boundary evolution", TEAL, "#F0FDFA", "#99F6E4"),
            ("Nodal map", AMBER_HL, "#FFF7ED", "#FDBA74"),
        ]
        pills = VGroup()
        for xc, (label, accent, fill, stroke) in zip([-4.4, 0.0, 4.4], pill_labels):
            bg = rounded_panel([xc, -1.35, 0], 3.45, 0.78, fill=fill, stroke=stroke, radius=0.18)
            txt = T(label, 22, accent, BOLD).move_to([xc, -1.35, 0])
            pills.add(VGroup(bg, txt))
        final.add(pills)
        self.play(FadeOut(act3), FadeIn(final, shift=UP * 0.05), run_time=0.8)
        self.wait(4.0)
