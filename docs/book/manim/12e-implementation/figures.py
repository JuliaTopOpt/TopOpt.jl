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
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.5)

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
        self.wait(5.5)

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
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(5.5)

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
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(5.5)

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
        self.play(FadeOut(act3), run_time=0.5)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.8)
        # Hold the final frame before the looping animation restarts.
        self.wait(8.5)


class PinSupportOptions(Scene):
    """Side view (x-z plane) of the 3D cantilever: what each pin_support option protects."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "pin_support in compliance_minimization_3d",
            "Side view (x right, z up): clamped face at x = 0, load at the bottom of the far end",
        )
        specs = [
            (-4.75, ":none", "only the FEA supports;", "the boundary may retreat from the clamped face", None),
            (0.0, ":soft", "boundary points with x ≤ 2 get a large", "positive sensitivity (10⁵), so they move outward", "soft"),
            (4.75, ":hard", "level-set nodes on x = 0 and x = 1 are", "fixed solid and never updated", "hard"),
        ]
        out = VGroup()
        W, H = 3.6, 1.8
        for cx, name, l1, l2, kind in specs:
            out.add(rounded_panel([cx, -0.45, 0], 4.55, 4.9))
            out.add(T(name, 20, PURPLE, BOLD).move_to([cx, 1.65, 0]))
            x0, y0 = cx - W / 2, -0.85
            body = Rectangle(width=W, height=H, stroke_color=INK, stroke_width=2, fill_color="#CBD5E1", fill_opacity=1)
            body.move_to([cx, y0 + H / 2, 0])
            out.add(body)
            # a hole to suggest an evolving design
            out.add(Ellipse(width=1.1, height=0.7, stroke_color=INK, stroke_width=1.5, fill_color=PANEL, fill_opacity=1).move_to([cx + 0.2, y0 + H / 2, 0]))
            # clamp hatch
            wall = VGroup(Line([x0, y0 - 0.1, 0], [x0, y0 + H + 0.1, 0], color=INK, stroke_width=4))
            for k in range(7):
                yy = y0 - 0.05 + k * (H + 0.1) / 6
                wall.add(Line([x0, yy, 0], [x0 - 0.18, yy - 0.18, 0], color=INK, stroke_width=1.6))
            out.add(wall)
            # load region (always protected)
            cell = W / 20
            out.add(Rectangle(width=2 * cell, height=2 * cell, stroke_width=0, fill_color=ORANGE, fill_opacity=0.55).move_to([x0 + W - cell, y0 + cell, 0]))
            out.add(Arrow([x0 + W - cell, y0 - 0.05, 0], [x0 + W - cell, y0 - 0.65, 0], buff=0, color=ORANGE, stroke_width=4, max_tip_length_to_length_ratio=0.3))
            if kind == "soft":
                out.add(Rectangle(width=2 * cell, height=H, stroke_width=0, fill_color=TEAL, fill_opacity=0.5).move_to([x0 + cell, y0 + H / 2, 0]))
            if kind == "hard":
                out.add(Rectangle(width=cell, height=H, stroke_width=0, fill_color=BLUE, fill_opacity=0.75).move_to([x0 + cell / 2, y0 + H / 2, 0]))
            out.add(VGroup(T(l1, 13.5, INK), T(l2, 13.5, INK)).arrange(DOWN, buff=0.06).move_to([cx, -2.25, 0]))
        leg = VGroup(
            VGroup(Square(0.22, stroke_width=0, fill_color=ORANGE, fill_opacity=0.55), T("load region, always biased to stay solid", 14)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.22, stroke_width=0, fill_color=TEAL, fill_opacity=0.5), T("soft: strongly biased outward", 14)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.22, stroke_width=0, fill_color=BLUE, fill_opacity=0.75), T("hard: fixed solid nodes", 14)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.5).move_to([0, -3.2, 0])
        self.add(head, out, leg)
