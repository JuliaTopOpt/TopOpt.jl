"""Animation for Chapter 12e, "Level-Set Method: Implementation and Scope"."""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


class ImplementationMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Level-set implementations and result types",
            "Three implementations share concepts but package different solvers and outputs",
        )
        self.play(FadeIn(head), run_time=0.6)

        box_xs = [-4.15, 0.0, 4.15]
        box_w, box_h = 3.50, 1.65
        box_y = 0.02

        def build_flow(title, subtitle, color, fill, stroke, lines, highlight=2):
            group = VGroup()
            group.add(M(title, 28, color, BOLD).move_to([0, 2.00, 0]))
            for idx, (xc, line_group) in enumerate(zip(box_xs, lines)):
                is_hi = idx == highlight
                group.add(
                    rounded_panel(
                        [xc, box_y, 0],
                        box_w,
                        box_h,
                        fill=fill if is_hi else BG,
                        stroke=stroke if is_hi else PANEL_STROKE,
                        radius=0.16,
                    )
                )
                txt = VGroup(*[M(line, 22, INK, BOLD if is_hi else NORMAL) for line in line_group]).arrange(
                    DOWN, buff=0.09
                )
                txt.move_to([xc, box_y, 0])
                group.add(txt)
                if idx < 2:
                    group.add(
                        arrow(
                            [xc + box_w / 2 + 0.10, box_y, 0],
                            [box_xs[idx + 1] - box_w / 2 - 0.10, box_y, 0],
                            color=color,
                            stroke_width=3.4,
                            tip_length=0.14,
                        )
                    )
            group.add(T(subtitle, 21, MUTED).move_to([0, -1.72, 0]))
            return group

        # Act 1: faithful OpenLSTO port.
        act1 = build_flow(
            "1 · OpenLSTO faithful port",
            "Self-contained Julia translation of the OpenLSTO code",
            BLUE,
            "#EFF6FF",
            "#BFDBFE",
            [
                ["Own FEA +", "sensitivities"],
                ["WENO · fast marching", "hole nucleation"],
                ["OpenLSTO", "LevelSetResult"],
            ],
        )
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.4)

        # Act 2: shared-FEA boundary drivers.
        act2 = build_flow(
            "2 · Shared-FEA boundary drivers",
            "Same boundary algorithm on TopOpt's shared solver",
            AMBER,
            AMBER_BG,
            AMBER_STROKE,
            [
                ["OpenLSTO geometry", "+ fast marching"],
                ["TopOpt FEASolver", "+ shared sensitivities"],
                ["LevelSetResult", "with histories"],
            ],
        )
        self.play(FadeOut(act1), run_time=0.4)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.6)
        self.wait(2.4)

        # Act 3: nodal design representation.
        act3 = build_flow(
            "3 · SignedDistanceDensityMap",
            "Density functions reuse the same objective and adjoint code",
            TEAL,
            "#F0FDFA",
            "#99F6E4",
            [
                ["Nodal values φ<sub>a</sub>", "on the grid"],
                ["Smooth Heaviside", "quadrature → α<sub>e</sub>"],
                ["PseudoDensities", "+ reverse-mode rrule"],
            ],
        )
        self.play(FadeOut(act2), run_time=0.4)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.6)
        self.wait(2.4)

        # Act 4: summary of outputs.
        act4 = VGroup()
        act4.add(M("Shared concepts, different outputs", 28, BLUE, BOLD).move_to([0, 2.00, 0]))
        rows = [
            (BLUE, "OpenLSTO", "OpenLSTO.LevelSetResult"),
            (AMBER, "Shared-FEA", "LevelSetResult + area_fractions(result)"),
            (TEAL, "Nodal map", "PseudoDensities + rrule"),
        ]
        for k, (color, impl, result) in enumerate(rows):
            y = 1.05 - k * 1.10
            act4.add(rounded_panel([0, y, 0], 11.0, 0.82, fill=BG, stroke=PANEL_STROKE, radius=0.14))
            act4.add(M(impl, 24, color, BOLD).move_to([-3.50, y, 0]))
            arrow_m = T("→", 26, MUTED, BOLD).move_to([-1.95, y, 0])
            act4.add(arrow_m)
            act4.add(M(result, 22, INK, BOLD).next_to(arrow_m, RIGHT, buff=0.50))
        act4.add(T("2D and 3D boundary drivers share the OpenLSTO level-set core", 21, MUTED).move_to([0, -2.05, 0]))
        self.play(FadeOut(act3), run_time=0.4)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.6)
        # Hold the final frame before the looping animation restarts.
        self.wait(4.0)
