"""Static Manim figures for Chapter 20, "Level-Set Method: Connections, Limits, Special Cases"."""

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
            "Straight 45° interface in one cell, exact integrals: slope 2 only once b is small compared with the cell",
        )

        panel = rounded_panel([0, -0.30, 0], 10.4, 5.0)

        # Exact log-log data for a square cell with an oblique shifted interface.
        theta = np.pi / 4.0
        ca, sa = np.cos(theta), np.sin(theta)
        d_int = 0.5 * ca + 0.35 * sa
        xf = np.linspace(0.0, 1.0, 200001)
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
        b_vals = np.array([0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
        errs = np.array([abs(area_b(b) - a0) for b in b_vals])
        x_log = np.log10(b_vals)
        y_log = np.log10(errs)

        c2p, axes = make_plot_axes(
            origin=(-3.10, -1.80),
            width=7.50,
            height=3.30,
            xlim=(-2.4, -0.45),
            ylim=(-4.9, -1.3),
            xticks=[np.log10(v) for v in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]],
            yticks=[-4, -3, -2],
            xtick_labels=["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"],
            ytick_labels=["10⁻⁴", "10⁻³", "10⁻²"],
            x_label="interface width b / h",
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
        x_ref = np.array([-2.2, -1.0])  # starts above the x axis (was drawn below it, into the tick labels)
        y_ref = y_log[-1] + 2.0 * (x_ref - x_log[-1]) - 0.25
        ref_line = DashedLine(
            c2p(x_ref[0], y_ref[0]), c2p(x_ref[1], y_ref[1]), color=ORANGE, stroke_width=3.0, dash_length=0.085
        )
        ref_lab = M("slope 2", 19, ORANGE, BOLD).move_to(c2p(-1.55, -3.85))
        slopes = np.diff(y_log) / np.diff(x_log)
        notes = VGroup()
        for k in [0, 1, 2, 5]:
            xm, ym = 0.5 * (x_log[k] + x_log[k + 1]), 0.5 * (y_log[k] + y_log[k + 1])
            notes.add(T(f"{slopes[k]:.1f}", 15, TEAL, BOLD).move_to(c2p(xm, ym) + np.array([-0.2, 0.3, 0])))
        note = VGroup(T("local slopes in teal", 14, TEAL), T("the straight part of the band cancels exactly;", 14, MUTED),
                      T("the error comes from where the band meets", 14, MUTED), TL(r"the cell edges (area $\sim b^2$)", 14, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to(c2p(-2.0, -1.75) + np.array([0.9, 0, 0]))

        self.add(head, panel, axes, data_curve, ref_line, ref_lab, notes, note)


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
        rsub = M("nodal update under box bounds, interface width b", 15.0, MUTED).move_to([3.45, 1.16, 0])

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


# ---------------------------------------------------------------------------
# 4. Image of the diffuse nodal map for two elements sharing a node
# ---------------------------------------------------------------------------


def _nodal_image_two_elements(G=50, n=81):
    """Occupancy grid of (alpha_1, alpha_2) reachable by the 1D two-element
    diffuse nodal map with two-point Gauss quadrature and bounds |phi| <= 4b."""
    b = 1.0
    hb = lambda t: 0.5 * (1 + np.tanh(t / b))
    g = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
    p = np.linspace(-4 * b, 4 * b, n)
    p0, p1, p2 = np.meshgrid(p, p, p, indexing="ij")
    a1 = sum(0.5 * hb((1 - s) * p0 + s * p1) for s in g)
    a2 = sum(0.5 * hb((1 - s) * p1 + s * p2) for s in g)
    occ = np.zeros((G, G), bool)
    occ[np.minimum((a1 * G).astype(int), G - 1), np.minimum((a2 * G).astype(int), G - 1)] = True
    return occ


class NodalImageSet(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Which density fields can each map produce?",
            "Two 1D elements share the middle node: (α<sub>1</sub>, α<sub>2</sub>) reachable with φ<sub>0</sub>, φ<sub>1</sub>, φ<sub>2</sub> in [−4b, 4b]",
        )
        # left: setup sketch
        lp = rounded_panel([-3.9, -0.45, 0], 5.6, 4.9)
        lt = T("Setup", 19, INK, BOLD).move_to([-3.9, 1.7, 0])
        xs = [-5.9, -3.9, -1.9]
        bar = VGroup(
            Rectangle(width=2.0, height=0.5, fill_color="#DBEAFE", fill_opacity=1, stroke_color=BLUE).move_to([-4.9, 0.6, 0]),
            Rectangle(width=2.0, height=0.5, fill_color="#FFEDD5", fill_opacity=1, stroke_color=ORANGE).move_to([-2.9, 0.6, 0]),
        )
        nodes = VGroup(*[Dot([x, 0.6, 0], color=INK, radius=0.08) for x in xs])
        nlab = VGroup(*[M(f"φ<sub>{i}</sub>", 18).next_to(nodes[i], UP, buff=0.32) for i in range(3)])
        elab = VGroup(M("α<sub>1</sub>", 18, BLUE, BOLD).move_to([-4.9, 0.6, 0]), M("α<sub>2</sub>", 18, ORANGE, BOLD).move_to([-2.9, 0.6, 0]))
        txt = VGroup(
            T("α_e = mean of H_b(φ) at two Gauss points", 15, INK),
            T("interface width b = h, bounds |φ| ≤ 4b", 15, INK),
            T("φ₁ is shared: it controls both elements", 15, PURPLE, BOLD),
            T("Solid next to void, (1, 0), needs φ₁ ≫ b", 15, MUTED),
            T("for element 1 and φ₁ ≪ −b for element 2:", 15, MUTED),
            T("impossible with a diffuse interface.", 15, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.9, -1.15, 0])
        # right: image plot
        rp = rounded_panel([3.0, -0.45, 0], 7.4, 4.9)
        c2p, axes = make_plot_axes(
            origin=(0.2, -2.2), width=3.05, height=3.05, xlim=(0, 1), ylim=(0, 1),
            xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], x_label="α<sub>1</sub>", y_label="α<sub>2</sub>",
            label_font=17, tick_font=13, x_label_buff=0.45, y_label_buff=0.6,
        )
        occ = _nodal_image_two_elements()
        G = occ.shape[0]
        cells = VGroup()
        for i in range(G):
            for j in range(G):
                col = "#93C5FD" if occ[i, j] else "#FDA4AF"
                r = Square(side_length=3.05 / G, stroke_width=0, fill_color=col, fill_opacity=1)
                r.move_to(c2p((i + 0.5) / G, (j + 0.5) / G))
                cells.add(r)
        frame = Square(side_length=3.05, stroke_color=INK, stroke_width=2, fill_opacity=0).move_to(c2p(0.5, 0.5))
        c10 = Circle(radius=0.26, color=ROSE, stroke_width=3).move_to(c2p(0.94, 0.06))  # clear of the tick labels
        c01 = Circle(radius=0.26, color=ROSE, stroke_width=3).move_to(c2p(0.06, 0.94))
        leg = VGroup(
            VGroup(Square(0.22, stroke_width=1, stroke_color=INK, fill_color="#93C5FD", fill_opacity=1), T("reached by the nodal map Π_b", 14)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.22, stroke_width=1, stroke_color=INK, fill_color="#FDA4AF", fill_opacity=1), T("not reachable", 14)).arrange(RIGHT, buff=0.12),
            T("Element density: whole square", 14, INK, BOLD),
            T("Sharp map Π₀: whole square too", 14, INK, BOLD),
            T("(interface exactly at node 1 gives (1, 0))", 13, MUTED),
            T("Π_b never reaches exactly 0 or 1", 13, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        if leg.width > 3.15:   # keep the legend inside the card
            leg.scale_to_fit_width(3.15)
        leg.move_to([3.45 + leg.width / 2, -0.4, 0])
        self.add(head, lp, lt, bar, nodes, nlab, elab, txt, rp, cells, frame, axes, c10, c01, leg)


# ---------------------------------------------------------------------------
# 5. The trust-region velocity law, point by point
# ---------------------------------------------------------------------------


class TrustRegionVelocity(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Where Vₙ = −τ(G + λ) comes from",
            "Each boundary point minimizes its own parabola; one scalar λ is tuned until the area change is right",
        )
        tau, vmax = 1.0, 1.0
        Gs = [(-1.6, BLUE, "G = −1.6"), (-0.6, TEAL, "G = −0.6"), (0.9, ORANGE, "G = 0.9")]
        lam = 0.2
        lp = rounded_panel([-3.55, -0.6, 0], 6.75, 5.2)
        lt = M("Per-point model  (G + λ) V + V²/(2τ),  λ = 0.2", 17, INK, BOLD).move_to([-3.55, 1.7, 0])
        c2p, axes = make_plot_axes(
            origin=(-6.2, -1.35), width=5.45, height=2.75, xlim=(-2.2, 2.2), ylim=(-1.6, 1.6),
            xticks=[-2, -1, 0, 1, 2], yticks=[-1, 0, 1], x_label="normal velocity V", y_label="model value",
            label_font=16, tick_font=13, x_label_buff=0.42, y_label_buff=0.45,
        )
        box = Rectangle(width=c2p(vmax, 0)[0] - c2p(-vmax, 0)[0], height=2.75, stroke_width=0,
                        fill_color=GREEN_BG, fill_opacity=1).move_to([c2p(0, 0)[0], -1.35 + 1.375, 0])
        boxlab = TL(r"\textbf{allowed} $|V|\le v_{\max}$", 13, GREEN).move_to(c2p(0.1, 1.38))
        curves = VGroup()
        labs = VGroup()
        for G, col, lab in Gs:
            f = lambda v, G=G: (G + lam) * v + v * v / (2 * tau)
            vv = np.linspace(-2.2, 2.2, 441)
            ok = vv[np.abs(f(vv)) <= 1.6]
            curves.add(plot_curve(c2p, f, (ok.min(), ok.max()), col, stroke_width=3.4))
            vstar = -tau * (G + lam)
            vclip = max(-vmax, min(vmax, vstar))
            if abs(vstar) <= 2.2:
                curves.add(Dot(c2p(vstar, max(-1.6, f(vstar))), color=col, radius=0.05, fill_opacity=0.35))
            curves.add(Dot(c2p(vclip, f(vclip)), color=col, radius=0.08))
            labs.add(M(f"{lab}: V* = {vstar:+.1f} → {vclip:+.1f}", 13, col, BOLD))
        labs.arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to([-4.6, -2.68, 0])
        curves.add(labs)
        note_l = VGroup(T("faint dot: unconstrained", 12.5, MUTED), T("minimizer −τ(G + λ)", 12.5, MUTED), T("solid dot: after the clip", 12.5, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([-1.55, -2.68, 0])

        rp = rounded_panel([3.55, -0.6, 0], 6.75, 5.2)
        rt = M("Total area change ∫V<sub>n</sub> ds as λ varies", 17, INK, BOLD).move_to([3.55, 1.7, 0])
        rng = np.random.default_rng(3)
        Gfield = np.sort(rng.normal(-0.4, 0.8, 400))
        ds = 4.0 / Gfield.size
        def area(lmb):
            return float(np.sum(np.clip(-tau * (Gfield + lmb), -vmax, vmax)) * ds)
        c2q, axes2 = make_plot_axes(
            origin=(0.85, -2.3), width=5.6, height=3.4, xlim=(-2.5, 3.0), ylim=(-4.2, 4.2),
            xticks=[-2, -1, 0, 1, 2, 3], yticks=[-4, -2, 0, 2, 4], x_label="volume multiplier λ", y_label="∫ V<sub>n</sub> ds",
            label_font=16, tick_font=13, x_label_buff=0.42, y_label_buff=0.45,
        )
        acurve = plot_curve(c2q, area, (-2.5, 3.0), PURPLE, stroke_width=3.6)
        target = -0.8
        tline = DashedLine(c2q(-2.5, target), c2q(3.0, target), color=ROSE, stroke_width=2.2, dash_length=0.08)
        lo, hi = -2.5, 3.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if area(mid) > target:
                lo = mid
            else:
                hi = mid
        lstar = 0.5 * (lo + hi)
        sol = Dot(c2q(lstar, target), color=ROSE, radius=0.08)
        sl = M(f"λ* = {lstar:.2f}\ngives ΔA = {target}", 14, ROSE, BOLD).next_to(c2q(lstar, target), UR, buff=0.15)  # above the dashed line, right of the curve
        flat = TL(r"flat ends: every point clipped at $\pm v_{\max}$", 13, MUTED).move_to(c2q(1.25, 3.1))
        ttl = T("target ΔA", 16, ROSE).next_to(c2q(3.0, target), DOWN, buff=0.08, aligned_edge=RIGHT)
        self.add(head, lp, lt, box, axes, boxlab, curves, note_l, rp, rt, axes2, acurve, tline, ttl, sol, sl, flat)


# ---------------------------------------------------------------------------
# 6. Tangential motion does not change the shape
# ---------------------------------------------------------------------------


class TangentialVsNormal(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Only the normal velocity changes the shape",
            "Hadamard structure theorem: the shape derivative is an integral of G V<sub>n</sub> over Γ",
        )
        out = VGroup()
        for cx, kind in [(-3.5, "t"), (3.5, "n")]:
            out.add(rounded_panel([cx, -0.45, 0], 6.4, 4.9))
            c = Circle(radius=1.25, color=INK, stroke_width=3, fill_color="#1E293B", fill_opacity=0.85).move_to([cx, -0.45, 0])
            out.add(c)
            for t in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                p = np.array([cx + 1.25 * np.cos(t), -0.45 + 1.25 * np.sin(t), 0])
                if kind == "t":
                    d = np.array([-np.sin(t), np.cos(t), 0])
                    col = BLUE
                else:
                    d = np.array([np.cos(t), np.sin(t), 0])
                    col = GREEN
                out.add(Arrow(p, p + 0.5 * d, buff=0, color=col, stroke_width=3.5, max_tip_length_to_length_ratio=0.3))
            if kind == "n":
                out.add(DashedVMobject(Circle(radius=1.6, color=GREEN, stroke_width=2.5).move_to([cx, -0.45, 0]), num_dashes=40))
        out.add(T("Tangential velocity: points slide along Γ", 17, BLUE, BOLD).move_to([-3.5, 1.65, 0]))
        out.add(T("the set Ω is unchanged:  DJ[V] = 0", 15, MUTED).move_to([-3.5, -2.6, 0]))
        out.add(T("Normal velocity: Γ moves outward", 17, GREEN, BOLD).move_to([3.5, 1.65, 0]))
        out.add(M("area grows by Δt ∫<sub>Γ</sub> V<sub>n</sub> ds", 15, MUTED).move_to([3.5, -2.6, 0]))
        self.add(head, out)


# ---------------------------------------------------------------------------
# 7. One derivative, three steepest-descent directions
# ---------------------------------------------------------------------------


class MetricDirections(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Steepest descent depends on how step size is measured",
            "Same derivative of compliance, interface at x = 10.3h: the descent direction under three inner products",
        )
        x0 = 10.3
        xs = np.arange(0, 21)
        def nodal(b):
            g = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
            out = np.zeros(xs.size)
            for e in range(20):
                for s in g:
                    xq = e + s
                    w = 0.5 / (2 * b) / np.cosh((x0 - xq) / b) ** 2
                    out[e] += w * (1 - s)
                    out[e + 1] += w * s
            return out
        panels = VGroup()
        specs = [
            (-4.75, "L²(Γ): boundary velocity", BLUE),
            (0.0, "Euclidean on nodal values", ORANGE),
            (4.75, "H¹ (Sobolev) smoothing", PURPLE),
        ]
        for cx, title, col in specs:
            panels.add(rounded_panel([cx, -0.45, 0], 4.55, 4.9))
            panels.add(T(title, 17, col, BOLD).move_to([cx, 1.65, 0]))
        # panel 1: a spike at the interface (one number per boundary point)
        c1, a1 = make_plot_axes(origin=(-6.75, -2.1), width=4.0, height=2.7, xlim=(0, 20), ylim=(0, 1.1),
                                xticks=[0, 10, 20], yticks=[0, 1], ytick_labels=["0", ""], x_label="x / h",
                                label_font=15, tick_font=12, x_label_buff=0.4)
        spike = Arrow(c1(x0, 0), c1(x0, 1.0), buff=0, color=BLUE, stroke_width=5, max_tip_length_to_length_ratio=0.12)
        sl = T("Vₙ = −τG, lives on Γ only", 13, BLUE).move_to([-4.75, 1.25, 0])
        # panel 2: nodal gradient bars for two interface widths
        c2, a2 = make_plot_axes(origin=(-2.0, -2.1), width=4.0, height=2.7, xlim=(0, 20), ylim=(0, 1.1),
                                xticks=[0, 10, 20], yticks=[0, 1], ytick_labels=["0", ""], x_label="node a",
                                label_font=15, tick_font=12, x_label_buff=0.4)
        bars = VGroup()
        for b, colr, off in [(0.5, ORANGE, -0.18), (2.0, TEAL, 0.18)]:
            v = nodal(b)
            v = v / v.max()
            for a in xs:
                if v[a] > 0.01:
                    p0 = c2(a + off, 0)
                    p1 = c2(a + off, v[a])
                    bars.add(Line(p0, p1, color=colr, stroke_width=5))
        bl = VGroup(legend_row("b = h/2", ORANGE, font_size=13), legend_row("b = 2h", TEAL, font_size=13)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c2(4.0, 0.85))
        sl2 = M("chain rule to the nodes: g<sub>φ</sub> = Aᵀ g<sub>α</sub>", 13, ORANGE).move_to([0, 1.25, 0])
        # panel 3: H1 smoothing: solve (1 - l^2 d^2/dx^2) v = delta
        c3, a3 = make_plot_axes(origin=(2.75, -2.1), width=4.0, height=2.7, xlim=(0, 20), ylim=(0, 1.1),
                                xticks=[0, 10, 20], yticks=[0, 1], ytick_labels=["0", ""], x_label="x / h",
                                label_font=15, tick_font=12, x_label_buff=0.4)
        hcurves = VGroup()
        for ell, ccol in [(1.5, PURPLE), (4.0, "#A78BFA")]:
            hcurves.add(plot_curve(c3, lambda x, ell=ell: np.exp(-abs(x - x0) / ell), (0, 20), ccol, stroke_width=3.4))
        hl = VGroup(legend_row("ℓ = 1.5h", PURPLE, font_size=13), legend_row("ℓ = 4h", "#A78BFA", font_size=13)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c3(3.5, 0.85))
        sl3 = T("(1 − ℓ²∂²) V = −G δ_Γ:  e^(−|x − x₀|/ℓ)", 13, PURPLE).move_to([4.75, 1.25, 0])
        foot = T("Each direction is normalized to peak 1.", 14, MUTED).move_to([0, -3.2, 0])
        self.add(head, panels, a1, spike, sl, a2, bars, bl, sl2, a3, hcurves, hl, sl3, foot)


# ---------------------------------------------------------------------------
# 8. Same-problem experiment (computed with parity_data/parity.jl, parity2.jl)
# ---------------------------------------------------------------------------

PD = Path(__file__).resolve().parent / "parity_data"
NELX, NELY = 40, 20


def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[k:k + 2], 16) for k in (0, 2, 4)], float)


def _cmap_image(field, lo, hi, colors, scale=8):
    """Nearest-neighbour RGB image of a 2-D field (row 0 = bottom)."""
    f = np.clip((np.asarray(field, float) - lo) / (hi - lo), 0, 1)[::-1]
    cs = np.array([_hex_rgb(c) for c in colors])
    t = f * (len(cs) - 1)
    k = np.minimum(t.astype(int), len(cs) - 2)
    w = (t - k)[..., None]
    rgb = cs[k] * (1 - w) + cs[k + 1] * w
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


DENS = ["#F8FAFC", "#1E293B"]
DIVG = ["#B91C1C", "#FCA5A5", "#F8FAFC", "#93C5FD", "#1D4ED8"]


def _alpha(name):
    """Element fractions stored in level-set (x-fastest) order -> (NELY, NELX)."""
    return np.loadtxt(PD / f"{name}.csv", delimiter=",").reshape(NELY, NELX)


def _design(field, center, width, colors=DENS, lo=0.0, hi=1.0):
    im = _cmap_image(field, lo, hi, colors)
    im.stretch_to_fit_width(width).stretch_to_fit_height(width * field.shape[0] / field.shape[1])
    im.move_to([center[0], center[1], 0])
    frame = Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(im)
    return Group(im, frame)


def _summary_rows():
    rows = {}
    for fn in ("summary.txt", "summary2.txt"):
        p = PD / fn
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            tok = line.split()
            if not tok or "C_lin=" not in line or "iterate" in line:
                continue
            import re
            vals = {k: v for k, v in re.findall(r"([A-Za-z_]+)=\s*([-+0-9.eE]+)", line)}
            rows[tok[0]] = vals
    return rows


class SameProblemDesigns(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "One cantilever, six optimizer runs: final designs",
            "40 × 20 cantilever, volume ≤ 0.5, nine initial holes; all scored by one linear-stiffness FE model",
        )
        rows = _summary_rows()
        spec = [
            ("boundary_gauss", "shared_gauss_alpha", "Boundary evolution (Gauss LS)", BLUE),
            ("boundary_lp", "shared_lp_alpha", "Boundary evolution (local perturbation)", BLUE),
            ("simp_p3", "simp_alpha", "SIMP p = 3, filter r = 2", TEAL),
            ("nodal_b05", "nodal_b05_alpha", "Nodal map, b = h/2, linear stiffness", ORANGE),
            ("nodal_b2", "nodal_b2_alpha", "Nodal map, b = 2h, linear stiffness", ORANGE),
            ("nodal_b05_p3", "nodal_b05_p3_alpha", "Nodal map, b = h/2, stiffness α³", PURPLE),
        ]
        xs = [-4.55, 0.0, 4.55]
        ys = [1.05, -1.95]
        W = 4.0
        mobs = Group()
        for i, (key, fn, title, col) in enumerate(spec):
            cx, cy = xs[i % 3], ys[i // 3]
            mobs.add(rounded_panel([cx, cy - 0.05, 0], 4.42, 2.85))
            mobs.add(T(title, 15, col, BOLD).move_to([cx, cy + 1.12, 0]))
            mobs.add(_design(_alpha(fn), [cx, cy + 0.0, 0], W))
            r = rows[key]
            mobs.add(M(
                f"C<sub>lin</sub> = {float(r['C_lin']):.2f}   C<sub>thr</sub> = {float(r['C_thr']):.2f}   gray = {float(r['gray']):.2f}",
                14, INK).move_to([cx, cy - 1.2, 0]))
        foot = M(
            "C<sub>lin</sub>: compliance with E<sub>e</sub> = α<sub>e</sub>E (x<sub>min</sub> = 10<sup>−3</sup>);  "
            "C<sub>thr</sub>: compliance after rounding α<sub>e</sub> &gt; 0.5 to solid;  "
            "gray = mean 4α(1 − α)",
            14, MUTED).move_to([0, -3.62, 0])
        self.add(head, mobs, foot)


class SameProblemHistories(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "How the runs get there",
            "Iteration 0 is the common nine-hole start; boundary runs: 60 steps; MMA runs: until converged",
        )
        H = {k: np.loadtxt(PD / f"{k}_hist.csv", delimiter=",") for k in
             ("shared_gauss", "shared_lp", "nodal_b05", "nodal_b2", "simp")}
        series = [
            ("shared_gauss", "boundary, Gauss LS", BLUE, False),
            ("shared_lp", "boundary, local perturbation", "#60A5FA", True),
            ("nodal_b05", "nodal, b = h/2", ORANGE, False),
            ("nodal_b2", "nodal, b = 2h", AMBER, True),
            ("simp", "SIMP p = 3", TEAL, False),
        ]
        panels = VGroup(rounded_panel([-3.5, -0.45, 0], 6.6, 5.0), rounded_panel([3.5, -0.45, 0], 6.6, 5.0))
        t1 = M("objective (own model): compliance", 18, INK, BOLD).move_to([-3.5, 1.75, 0])
        t2 = T("material volume fraction", 18, INK, BOLD).move_to([3.5, 1.75, 0])
        c1, a1 = make_plot_axes(origin=(-6.0, -2.3), width=5.4, height=3.6, xlim=(0, 70), ylim=(10, 30),
                                xticks=[0, 20, 40, 60], yticks=[10, 15, 20, 25, 30], x_label="iteration",
                                label_font=16, tick_font=13, x_label_buff=0.45)
        c2, a2 = make_plot_axes(origin=(1.0, -2.3), width=5.4, height=3.6, xlim=(0, 70), ylim=(0.2, 0.9),
                                xticks=[0, 20, 40, 60], yticks=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                                x_label="iteration", label_font=16, tick_font=13, x_label_buff=0.45)
        curves = VGroup()

        def poly(c2p, x, y, lo, hi, col, dashed):
            pts = [c2p(xi, min(max(yi, lo), hi)) for xi, yi in zip(x, y)]
            m = VMobject(stroke_color=col, stroke_width=3.0).set_points_as_corners(pts)
            return DashedVMobject(m, num_dashes=max(20, 3 * len(pts)), dashed_ratio=0.6) if dashed else m

        for key, lab, col, dsh in series:
            h = H[key]
            it = np.arange(len(h))
            if key != "simp":  # SIMP's own objective is the penalized compliance; not comparable
                curves.add(poly(c1, it, h[:, 0], 10, 30, col, dsh))
            curves.add(poly(c2, it, h[:, 1], 0.2, 0.9, col, dsh))
        tgt = DashedLine(c2(0, 0.5), c2(70, 0.5), color=MUTED, stroke_width=1.6, dash_length=0.08)
        tgl = T("target 0.5", 13, MUTED).next_to(c2(70, 0.5), UP, buff=0.06).shift(LEFT * 0.4)
        ov = H["nodal_b05"][1, 0]
        ovl = M(f"MMA iterate 1: C = {ov:.0f} (off scale), volume {H['nodal_b05'][1, 1]:.2f}", 13, ORANGE)
        ovl.move_to(c1(36, 28.6))
        ova = Arrow(ovl.get_left() + LEFT * 0.05, c1(1, 29.9), buff=0.05, color=ORANGE, stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.15)
        note = M("SIMP omitted: its objective uses α³", 13, TEAL).move_to(c1(50, 11.2))
        leg = legend_block([legend_row(lab, col, dsh, font_size=13) for _, lab, col, dsh in series], (4.85, 0.75), buff=0.06)
        self.add(head, panels, t1, t2, a1, a2, curves, tgt, tgl, ovl, ova, note, leg)


class OneActualStep(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "One actual step of each method, from the same start",
            "Computed on the 40 × 20 cantilever: element fractions before and after the first update, and their change",
        )
        b0, b1 = _alpha("boundary_alpha_it0"), _alpha("boundary_alpha_it1")
        n0, n1 = _alpha("nodal_b05_iterate0_alpha"), _alpha("nodal_b05_iterate1_alpha")
        W = 3.6
        xs = [-4.4, -0.3, 4.1]
        mobs = Group()
        for row, (y, a0, a1, name, col) in enumerate([
            (1.0, b0, b1, "Boundary evolution: move-limited normal velocity, then reinitialize", BLUE),
            (-1.95, n0, n1, "Nodal map b = h/2 with MMA: all 861 nodal values move at once", ORANGE),
        ]):
            mobs.add(rounded_panel([0, y - 0.05, 0], 13.4, 2.75))
            mobs.add(T(name, 16, col, BOLD).move_to([0, y + 1.05, 0]))
            d = a1 - a0
            mx = np.abs(d).max()
            mobs.add(_design(a0, [xs[0], y - 0.1, 0], W))
            mobs.add(_design(a1, [xs[1], y - 0.1, 0], W))
            mobs.add(_design(d, [xs[2], y - 0.1, 0], W, DIVG, -1.0, 1.0))
            mobs.add(M(f"start: volume {a0.mean():.3f}", 13, MUTED).next_to(mobs[-3], DOWN, buff=0.08))
            mobs.add(M(f"after one step: volume {a1.mean():.3f}", 13, MUTED).next_to(mobs[-3], DOWN, buff=0.08))
            mobs.add(M(f"Δα: {np.count_nonzero(np.abs(d) > 1e-3)} of 800 cells change, max |Δα| = {mx:.2f}", 13, MUTED)
                     .next_to(mobs[-3], DOWN, buff=0.08))
            mobs.add(TX(r"\to", 26, MUTED).move_to([(xs[0] + xs[1]) / 2, y - 0.1, 0]))
        cb = Group()
        for k, (lab, c) in enumerate([("Δα = −1", DIVG[0]), ("0", DIVG[2]), ("+1", DIVG[4])]):
            sq = Square(0.16, fill_color=c, fill_opacity=1, stroke_color=AXIS, stroke_width=0.8)
            cb.add(VGroup(sq, T(lab, 12, MUTED).next_to(sq, RIGHT, buff=0.06)))
        cb.arrange(RIGHT, buff=0.3).move_to([4.1, -3.6, 0])
        self.add(head, mobs, cb)


class NodalDeadZone(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Where the nodal gradient vanishes",
            "Nodal map b = h/2 on the cantilever: nodal values φ<sub>a</sub> (left) and log<sub>10</sub>|∂C/∂φ<sub>a</sub>| (right)",
        )
        nx1, ny1 = NELX + 1, NELY + 1
        phi = np.loadtxt(PD / "nodal_b05_phi.csv").reshape(ny1, nx1)
        g0 = np.abs(np.loadtxt(PD / "nodal_b05_grad_it0.csv")).reshape(ny1, nx1)
        g1 = np.abs(np.loadtxt(PD / "nodal_b05_grad_final.csv")).reshape(ny1, nx1)
        phi0 = np.clip(np.loadtxt(PD / "sd0.csv"), -2, 2).reshape(ny1, nx1)
        pb = 2.0
        W = 3.6
        xs = [-3.7, 3.7]
        mobs = Group()
        for row, (y, ph, g, lab) in enumerate([(1.0, phi0, g0, "start (clipped signed distance)"),
                                               (-1.95, phi, g1, "final MMA iterate")]):
            mobs.add(rounded_panel([0, y - 0.05, 0], 13.4, 2.75))
            mobs.add(T(lab, 16, INK, BOLD).move_to([0, y + 0.2, 0]))
            mobs.add(_design(ph, [xs[0], y + 0.05, 0], W, ["#B45309", "#FDE68A", "#F8FAFC", "#BFDBFE", "#1D4ED8"], -pb, pb))
            lg = np.log10(np.maximum(g, 1e-12) / g.max())
            mobs.add(_design(lg, [xs[1], y + 0.05, 0], W, ["#0F172A", "#475569", "#CBD5E1", "#FDE68A", "#E11D48"], -6, 0))
            nb = int(np.count_nonzero(np.abs(ph) >= pb * (1 - 1e-6)))
            nd = int(np.count_nonzero(g < 1e-3 * g.max()))
            mobs.add(M(f"{nb} of 861 nodes at the bound |φ<sub>a</sub>| = 4b = 2", 13, MUTED)
                     .move_to([xs[0], y - 1.08, 0]))
            mobs.add(M(f"{nd} of 861 nodes with |g<sub>a</sub>| &lt; 10<sup>−3</sup> max|g|", 13, MUTED)
                     .move_to([xs[1], y - 1.08, 0]))
        k1 = Group(*[VGroup(Square(0.16, fill_color=c, fill_opacity=1, stroke_color=AXIS, stroke_width=0.8),
                            M(l, 12, MUTED)).arrange(RIGHT, buff=0.06)
                     for l, c in [("φ = −2 (void)", "#B45309"), ("0", "#F8FAFC"), ("+2 (solid)", "#1D4ED8")]]
                   ).arrange(RIGHT, buff=0.25).move_to([xs[0], -3.62, 0])
        k2 = Group(*[VGroup(Square(0.16, fill_color=c, fill_opacity=1, stroke_color=AXIS, stroke_width=0.8),
                            M(l, 12, MUTED)).arrange(RIGHT, buff=0.06)
                     for l, c in [("≤ 10<sup>−6</sup> max", "#0F172A"), ("10<sup>−3</sup>", "#CBD5E1"),
                                  ("max |g|", "#E11D48")]]).arrange(RIGHT, buff=0.25).move_to([xs[1], -3.62, 0])
        self.add(head, mobs, k1, k2)


class RepresentationHierarchy1D(Scene):
    """Same 1-D boundary, three parameterizations, one alpha vector each (computed)."""

    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three parameterizations, one reduced model",
            "A bar of 10 cells whose material ends at x₀ = 4.3h: each representation produces element fractions α<sub>e</sub>",
        )
        E, x0, b = 10, 4.3, 0.5
        gp = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])
        Hb = lambda t: 0.5 * (1 + np.tanh(t / b))
        sharp = np.clip(x0 - np.arange(E), 0, 1)
        nodes = np.arange(E + 1, dtype=float)
        phin = x0 - nodes
        diffuse = np.array([np.mean(Hb(phin[e] + (phin[e + 1] - phin[e]) * gp)) for e in range(E)])
        dens = np.array([1.0, 0.95, 1.0, 0.6, 0.3, 0.25, 0.0, 0.2, 0.0, 0.0])
        rows = [
            ("Sharp level set  Π<sub>0</sub>", BLUE, "φ = x₀ − x;\nα<sub>e</sub> = length of {φ &gt; 0} in the cell", sharp, "step"),
            ("Diffuse nodal map  Π<sub>b</sub> (b = h/2)", AMBER, "nodal φ<sub>a</sub>; α<sub>e</sub> = mean of\nH<sub>b</sub>(φ<sub>h</sub>) at 2 Gauss points", diffuse, "ramp"),
            ("Element density  Π<sub>density</sub>", TEAL, "one free α<sub>e</sub> ∈ [0, 1] per cell\n(an arbitrary example)", dens, "free"),
        ]
        mobs = VGroup()
        ys = [1.55, -0.25, -2.05]
        for (ttl, col, sub, a, kind), y in zip(rows, ys):
            mobs.add(rounded_panel([-0.9, y - 0.05, 0], 11.6, 1.65))
            mobs.add(M(ttl, 17, col, BOLD).next_to([-6.5, y + 0.45, 0], RIGHT, buff=0))
            mobs.add(VGroup(*[M(ln, 13, MUTED) for ln in sub.split("\n")]).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
                     .next_to([-6.5, y - 0.2, 0], RIGHT, buff=0))
            c2p, ax = make_plot_axes(origin=(-1.0, y - 0.45), width=5.3, height=0.95, xlim=(0, 10), ylim=(0, 1),
                                     xticks=[0, 5, 10], yticks=[0, 1], tick_font=11, label_font=12)
            mobs.add(ax)
            if kind == "step":
                mobs.add(VMobject(stroke_color=col, stroke_width=3).set_points_as_corners(
                    [c2p(0, 1), c2p(x0, 1), c2p(x0, 0), c2p(10, 0)]))
                mobs.add(T("indicator of {φ > 0}", 11, col).move_to(c2p(7.3, 0.75)))
            elif kind == "ramp":
                mobs.add(plot_curve(c2p, lambda x: Hb(x0 - x), (0, 10), col, stroke_width=3))
                mobs.add(M("H<sub>b</sub>(φ<sub>h</sub>(x))", 11, col).move_to(c2p(7.3, 0.75)))
            for e in range(E):
                h = a[e]
                if h > 1e-3:
                    mobs.add(Rectangle(width=0.3, height=max(h, 1e-3) * 1.0, fill_color=col, fill_opacity=0.35,
                                       stroke_width=0).move_to(c2p(e + 0.5, h / 2)))
            for e in range(E):
                mobs.add(T("0" if a[e] < 5e-3 else ("1" if a[e] > 0.995 else f"{a[e]:.2f}"), 10, INK).move_to(c2p(e + 0.5, 1.0) + np.array([0, 0.12, 0])))
        model = rounded_panel([6.0, -0.3, 0], 1.6, 4.8, fill=GREEN_BG, stroke=GREEN_STROKE)
        mt = VGroup(T("same", 15, GREEN, BOLD), T("FE model", 15, GREEN, BOLD), T("K(α)u = f", 14, INK),
                    T("objective", 13, MUTED), T("volume", 13, MUTED), T("adjoint", 13, MUTED)).arrange(DOWN, buff=0.12).move_to(model)
        arrows = VGroup(*[Arrow([4.75, y - 0.05, 0], [5.15, -0.3 + (y + 0.3) * 0.6, 0], buff=0, color=MUTED, stroke_width=2.5,
                                tip_length=0.14, max_tip_length_to_length_ratio=0.5) for y in ys])
        alab = M("α ∈ [0,1]<sup>10</sup>", 13, MUTED).move_to([6.0, 2.35, 0])
        foot = M(f"Volume Σα<sub>e</sub>h: sharp {sharp.sum():.2f}, diffuse {diffuse.sum():.2f}, density {dens.sum():.2f}. "
                 "Only the density row can take values that no interface would produce.", 14, MUTED).move_to([0, -3.35, 0])
        self.add(head, mobs, model, mt, arrows, alab, foot)
