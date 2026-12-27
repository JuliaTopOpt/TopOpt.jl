"""Animation for Chapter 21, "Level-Set Method: Implementation and Scope"."""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


class PinSupportOptions(Scene):
    """Side view (x-z plane) of the 3D cantilever: what each pin_support option protects."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "pin_support in compliance_minimization_3d",
            "Side view (x right, z up): clamped face at x = 0, load at the bottom of the far end",
        )
        specs = [
            (-4.65, ":none", "only the FEA supports;\nthe boundary may retreat\nfrom the clamped face", None),
            (0.0, ":soft", "boundary points with x ≤ 2 get\na large positive sensitivity (10⁵),\nso they move outward", "soft"),
            (4.65, ":hard", "level-set nodes on x = 0 and\nx = 1 are fixed solid and\nnever updated", "hard"),
        ]
        out = VGroup()
        W, H = 3.6, 1.8
        for cx, name, txt, kind in specs:
            out.add(rounded_panel([cx, -0.45, 0], 4.5, 4.9))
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
            out.add(VGroup(*[T(ln, 13.5, INK) for ln in txt.split("\n")]).arrange(DOWN, buff=0.06).move_to([cx, -2.3, 0]))
        leg = VGroup(
            VGroup(Square(0.22, stroke_width=0, fill_color=ORANGE, fill_opacity=0.55), T("load region, always biased to stay solid", 14)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.22, stroke_width=0, fill_color=TEAL, fill_opacity=0.5), T("soft: strongly biased outward", 14)).arrange(RIGHT, buff=0.1),
            VGroup(Square(0.22, stroke_width=0, fill_color=BLUE, fill_opacity=0.75), T("hard: fixed solid nodes", 14)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.5).move_to([0, -3.2, 0])
        self.add(head, out, leg)
