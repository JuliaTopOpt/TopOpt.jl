"""Static Manim figures for Chapter 12d, "Level-Set Method: Connections, Limits, Special Cases"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Three parameterizations feed one reduced model
# ---------------------------------------------------------------------------


class RepresentationHierarchy(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three parameterizations, one reduced model",
            "Different design variables map to the same element area fractions",
        )

        xl = -4.35
        box_w, box_h = 4.9, 1.05
        boxes_spec = [
            (
                1.42,
                BLUE,
                "#EFF6FF",
                "#BFDBFE",
                "Sharp boundary",
                "level set φ → geometric cut-cell α<sub>e</sub>",
                "Π<sub>0</sub>",
            ),
            (
                0.0,
                AMBER,
                AMBER_BG,
                AMBER_STROKE,
                "Diffuse nodal map",
                "nodal φ<sub>a</sub> → quadrature H<sub>b</sub> → α<sub>e</sub>",
                "Π<sub>b</sub>",
            ),
            (
                -1.42,
                TEAL,
                "#F0FDFA",
                "#99F6E4",
                "Element density",
                "independent α<sub>e</sub> ∈ [0,1]",
                "Π<sub>density</sub>",
            ),
        ]
        boxes = VGroup()
        map_arrows = VGroup()
        map_labels = VGroup()
        for y, color, fill, stroke, title, line, map_lab in boxes_spec:
            box = rounded_panel([xl, y, 0], box_w, box_h, fill=fill, stroke=stroke, radius=0.16)
            box_title = T(title, 20, color, BOLD).move_to([xl, y + 0.21, 0])
            box_line = M(line, 16.5, INK).move_to([xl, y - 0.20, 0])
            boxes.add(VGroup(box, box_title, box_line))
            arr = arrow([-1.78, y, 0], [0.68, y, 0], color=color, stroke_width=3.4, tip_length=0.14)
            map_arrows.add(arr)
            map_labels.add(M(map_lab, 17, color, BOLD).move_to([-0.55, y + 0.26, 0]))

        # Right panel: common area-fraction space and reduced model.
        rpanel = rounded_panel([3.55, 0.0, 0], 5.55, 4.20)
        rtitle = T("Shared reduced model", 22, INK, BOLD).move_to([3.55, 1.72, 0])

        alpha_grid = np.array(
            [
                [0.0, 0.15, 0.75, 1.0],
                [0.05, 0.90, 1.0, 0.65],
                [0.20, 0.85, 0.45, 0.10],
                [0.0, 0.05, 0.0, 0.0],
            ]
        )
        cs = 0.30
        cgx, cgy = 3.55, 0.72
        grid = VGroup()
        for iy in range(4):
            for ix in range(4):
                a = alpha_grid[3 - iy, ix]
                fill = interpolate_color(ManimColor("#FFFFFF"), ManimColor("#93C5FD"), float(a))
                grid.add(
                    Rectangle(
                        width=cs,
                        height=cs,
                        fill_color=fill,
                        fill_opacity=1,
                        stroke_color=GRID,
                        stroke_width=1.2,
                    ).move_to([cgx + (ix - 1.5) * cs, cgy + (iy - 1.5) * cs, 0])
                )

        d_label = M("α ∈ [0,1]<sup>E</sup>", 20, INK, BOLD).move_to([3.55, -0.12, 0])
        model_line = M("same K(α), J(α), V(α)", 20, INK, BOLD).move_to([3.55, -0.72, 0])

        self.add(head, boxes, map_arrows, map_labels, rpanel, rtitle, grid, d_label, model_line)


# ---------------------------------------------------------------------------
# 2. Area-fraction convergence as b -> 0
# ---------------------------------------------------------------------------


class DiffuseSharpLimit(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Diffuse area fractions converge as b → 0",
            "Oblique interface in one cell; the error scales as O(b²) once the band is resolved",
        )

        panel = rounded_panel([0, -0.30, 0], 10.4, 5.0)

        # Exact log-log data for a square cell with an oblique shifted interface.
        theta = np.pi / 4.0
        ca, sa = np.cos(theta), np.sin(theta)
        d_int = 0.5 * ca + 0.35 * sa
        xf = np.linspace(0.0, 1.0, 30001)
        t0 = ca * xf - d_int
        t1 = t0 + sa

        def logcosh(z):
            z = np.abs(z)
            return z + np.log1p(np.exp(-2.0 * z)) - np.log(2.0)

        def area_b(b):
            F1 = t1 / 2.0 + (b / 2.0) * logcosh(t1 / b)
            F0 = t0 / 2.0 + (b / 2.0) * logcosh(t0 / b)
            return float(np.trapezoid((F1 - F0) / sa, xf))

        y0 = 0.35 - (xf - 0.5) * ca / sa
        a0 = float(np.trapezoid(np.clip(1.0 - y0, 0.0, 1.0), xf))
        b_vals = np.array([0.15, 0.10, 0.07, 0.05, 0.03, 0.02])
        errs = np.array([abs(area_b(b) - a0) for b in b_vals])
        x_log = np.log10(b_vals)
        y_log = np.log10(errs)

        c2p, axes = make_plot_axes(
            origin=(-3.10, -1.80),
            width=7.50,
            height=3.30,
            xlim=(-1.85, -0.78),
            ylim=(-3.75, -1.65),
            xticks=[np.log10(0.15), np.log10(0.07), np.log10(0.03)],
            yticks=[-3.5, -3.0, -2.5, -2.0],
            xtick_labels=["0.15", "0.07", "0.03"],
            ytick_labels=["3×10⁻⁴", "10⁻³", "3×10⁻³", "10⁻²"],
            x_label="bandwidth b / h",
            y_label="|α<sub>e</sub><sup>(b)</sup> − α<sub>e</sub><sup>(0)</sup>|",
            label_font=20,
            tick_font=16,
            x_label_buff=0.58,
            y_label_buff=1.15,
        )
        data_curve = VGroup(
            *[
                Line(c2p(x_log[k], y_log[k]), c2p(x_log[k + 1], y_log[k + 1]), color=TEAL, stroke_width=4.6)
                for k in range(len(b_vals) - 1)
            ],
            *[Dot(c2p(x_log[k], y_log[k]), radius=0.07, color=TEAL) for k in range(len(b_vals))],
        )
        x_ref = np.array([-1.70, -0.80])
        y_ref = y_log[-1] + 2.0 * (x_ref - x_log[-1]) - 0.18
        ref_line = DashedLine(
            c2p(x_ref[0], y_ref[0]), c2p(x_ref[1], y_ref[1]), color=ORANGE, stroke_width=3.0, dash_length=0.085
        )
        ref_lab = M("O(b²)", 19, ORANGE, BOLD).move_to(c2p(-1.38, -3.32))

        self.add(head, panel, axes, data_curve, ref_line, ref_lab)


# ---------------------------------------------------------------------------
# 3. Shape-space step versus nodal-map step
# ---------------------------------------------------------------------------


class ShapeVsNodalStep(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Shape-space gradient flow versus nodal-map step",
            "Same reduced gradient; different step variables and geometry representations",
        )

        panels = VGroup(
            rounded_panel([-3.45, -0.35, 0], 6.2, 4.7),
            rounded_panel([3.45, -0.35, 0], 6.2, 4.7),
        )

        # Left: boundary evolution by normal velocity.
        ltitle = T("Shape-space gradient flow", 22, INK, BOLD).move_to([-3.45, 1.55, 0])
        lsub = T("normal velocity moves Γ with move limits", 15.5, MUTED).move_to([-3.45, 1.16, 0])

        cx, cy, a, b = -3.45, -0.42, 1.55, 0.86
        thetas = np.linspace(0, 2 * np.pi, 140, endpoint=False)
        shape_pts = [np.array([cx + a * np.cos(t), cy + b * np.sin(t), 0]) for t in thetas]
        shape = Polygon(*shape_pts, fill_color="#DBEAFE", fill_opacity=1, stroke_color=INK, stroke_width=3.2)
        outer_pts = [np.array([cx + (a + 0.22) * np.cos(t), cy + (b + 0.22) * np.sin(t), 0]) for t in thetas]
        outer = DashedVMobject(
            Polygon(*outer_pts, fill_opacity=0, stroke_color=MUTED, stroke_width=2.2),
            num_dashes=64,
            dashed_ratio=0.55,
            color=MUTED,
        )
        vel_arrows = VGroup()
        for t in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            p = np.array([cx + a * np.cos(t), cy + b * np.sin(t), 0])
            normal = np.array([np.cos(t) / a, np.sin(t) / b, 0])
            normal = normal / np.linalg.norm(normal)
            length = 0.05 + 0.09 * (0.5 + 0.5 * np.cos(3.0 * t))
            vel_arrows.add(
                arrow(p + normal * 0.04, p + normal * (0.04 + length), color=ORANGE, stroke_width=2.8, tip_length=0.10)
            )
        omega_lab = M("Ω", 26, BLUE, BOLD).move_to([cx, cy, 0])
        gamma_lab = M("Γ", 20, INK, BOLD).move_to([cx, cy + b - 0.22, 0])
        vn_lab = M("V<sub>n</sub>", 19, ORANGE, BOLD).move_to([cx + a + 0.55, cy, 0])
        limit_lab = T("move limit", 16, MUTED).move_to([cx, cy - b - 0.46, 0])

        # Right: nodal finite-dimensional step with diffuse band.
        rtitle = T("Nodal-map step", 22, INK, BOLD).move_to([3.45, 1.55, 0])
        rsub = M("nodal update under box bounds, bandwidth b", 15.0, MUTED).move_to([3.45, 1.16, 0])

        rcx, rcy = 3.45, -0.42
        ra, rb = 1.34, 0.74
        band_pts = [np.array([rcx + ra * np.cos(t), rcy + rb * np.sin(t), 0]) for t in thetas]
        band = VMobject().set_points_smoothly(band_pts + [band_pts[0]])
        band.set_stroke(color="#FDBA74", width=24.0, opacity=0.60)
        rshape = Polygon(*band_pts, fill_color="#DBEAFE", fill_opacity=1, stroke_color=INK, stroke_width=3.0)

        gh = 0.52
        gxs = [rcx + (i - 2) * gh for i in range(5)]
        gys = [rcy + (j - 2) * gh for j in range(5)]
        grid_lines = VGroup(
            *[Line([gxs[0], y, 0], [gxs[-1], y, 0], color=GRID, stroke_width=1.1) for y in gys],
            *[Line([x, gys[0], 0], [x, gys[-1], 0], color=GRID, stroke_width=1.1) for x in gxs],
        )
        node_dots = VGroup()
        for x in gxs:
            for y in gys:
                inside = ((x - rcx) / ra) ** 2 + ((y - rcy) / rb) ** 2 <= 1.0
                node_dots.add(Dot([x, y, 0], radius=0.052, color=BLUE if inside else AMBER))
        rnote = M("nodal grid φ<sub>a</sub> · diffuse band O(b)", 16.5, MUTED).move_to([3.45, -1.85, 0])

        self.add(
            head,
            panels,
            ltitle,
            lsub,
            outer,
            shape,
            vel_arrows,
            omega_lab,
            gamma_lab,
            vn_lab,
            limit_lab,
            rtitle,
            rsub,
            grid_lines,
            band,
            rshape,
            node_dots,
            rnote,
        )
