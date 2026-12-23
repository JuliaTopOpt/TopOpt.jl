"""Static figures and animation for Chapter 12b, "Level-Set Method: Boundary Evolution"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def crossing(a, va, b, vb):
    s = va / (va - vb)
    return a + s * (b - a)


def marching_squares(xs, ys, phi):
    """Return (segments, alpha) for a nodal field on a rectilinear grid."""
    nx = len(xs) - 1
    ny = len(ys) - 1
    segments = []
    alpha = np.zeros((ny, nx))
    for iy in range(ny):
        for ix in range(nx):
            corners = [
                np.array([xs[ix], ys[iy], 0.0]),
                np.array([xs[ix + 1], ys[iy], 0.0]),
                np.array([xs[ix + 1], ys[iy + 1], 0.0]),
                np.array([xs[ix], ys[iy + 1], 0.0]),
            ]
            vals = [phi[ix, iy], phi[ix + 1, iy], phi[ix + 1, iy + 1], phi[ix, iy + 1]]
            pts = []
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
                va, vb = vals[a], vals[b]
                if va * vb < 0:
                    pts.append(crossing(corners[a], va, corners[b], vb))
            if len(pts) == 2:
                segments.append((pts[0], pts[1]))
            elif len(pts) == 4:
                total = sum(vals)
                first_inside = vals[0] > 0
                if (first_inside and total > 0) or ((not first_inside) and total < 0):
                    segments.append((pts[0], pts[1]))
                    segments.append((pts[2], pts[3]))
                else:
                    segments.append((pts[0], pts[3]))
                    segments.append((pts[1], pts[2]))
            if all(v > 0 for v in vals):
                alpha[iy, ix] = 1.0
            elif all(v < 0 for v in vals):
                alpha[iy, ix] = 0.0
            else:
                center = sum(corners) / 4.0
                poly = [c for c, v in zip(corners, vals) if v > 0] + pts
                if len(poly) >= 3:
                    poly.sort(key=lambda p: np.arctan2(p[1] - center[1], p[0] - center[0]))
                    area = 0.5 * abs(
                        sum(
                            poly[k][0] * poly[(k + 1) % len(poly)][1]
                            - poly[(k + 1) % len(poly)][0] * poly[k][1]
                            for k in range(len(poly))
                        )
                    )
                    alpha[iy, ix] = area / (abs(xs[1] - xs[0]) * abs(ys[1] - ys[0]))
    return segments, alpha


def draw_grid_panel(xc, yc, h=0.46, mode="gauss", support_radius=None):
    """Draw a small 4x4-cell grid with a curved contour and support disk."""
    xs = [xc + (i - 2) * h for i in range(5)]
    ys = [yc + (j - 2) * h for j in range(5)]

    def contour_y(x):
        return yc + 0.12 * np.sin(2.2 * (x - xc) / h)

    cells = VGroup()
    for iy in range(4):
        for ix in range(4):
            cx_cell = xs[ix] + h / 2
            cy_cell = ys[iy] + h / 2
            ph = cy_cell - contour_y(cx_cell)
            fill = ManimColor("#EFF6FF") if ph > 0 else ManimColor("#FFF7ED")
            cells.add(
                Rectangle(
                    width=h,
                    height=h,
                    fill_color=fill,
                    fill_opacity=1,
                    stroke_color=GRID,
                    stroke_width=1.1,
                ).move_to([cx_cell, cy_cell, 0])
            )

    xs_plot = np.linspace(xs[0], xs[-1], 80)
    ys_plot = contour_y(xs_plot)
    contour = VMobject().set_points_smoothly([np.array([x, y, 0]) for x, y in zip(xs_plot, ys_plot)])
    contour.set_stroke(ROSE, width=3.6)

    g = VGroup(cells, contour)

    if mode == "gauss":
        offsets = [-h / (2 * np.sqrt(3)), h / (2 * np.sqrt(3))]
        for ix in range(4):
            for iy in range(4):
                cx_cell = xs[ix] + h / 2
                cy_cell = ys[iy] + h / 2
                for dx in offsets:
                    for dy in offsets:
                        pt = np.array([cx_cell + dx, cy_cell + dy, 0])
                        inside = np.linalg.norm(pt[:2] - np.array([xc, yc])) < support_radius
                        g.add(Dot(pt, radius=0.042 if inside else 0.030, color=BLUE if inside else GRID))
    else:
        for ix in range(5):
            for iy in range(5):
                pt = np.array([xs[ix], ys[iy], 0])
                inside = np.linalg.norm(pt[:2] - np.array([xc, yc])) < support_radius
                if inside:
                    g.add(Dot(pt, radius=0.075, color=ORANGE))
                else:
                    g.add(Dot(pt, radius=0.040, color=MUTED))

    if support_radius is not None:
        circ = DashedVMobject(
            Circle(radius=support_radius, color=BLUE if mode == "gauss" else AMBER, stroke_width=2.8),
            num_dashes=30,
            dashed_ratio=0.55,
        ).move_to([xc, yc, 0])
        g.add(circ)

    p_dot = Dot([xc, yc, 0], radius=0.085, color=ROSE)
    p_dot.set_stroke(color=BG, width=2.0)
    p_lab = M("x<sub>Γ</sub>", 18, ROSE, BOLD).next_to(p_dot, UP + RIGHT, buff=0.08)
    g.add(p_dot, p_lab)
    return g


# ---------------------------------------------------------------------------
# 1. Marching squares: boundary points and tributary lengths
# ---------------------------------------------------------------------------


class MarchingSquaresBoundary(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Marching squares builds the boundary and its weights",
            "Edge crossings connect into segments; each boundary point gets half of each incident length",
        )

        panel = rounded_panel([0, -0.35, 0], 10.8, 4.7)

        h = 1.0
        cx, cy = -2.15, -0.35
        xs = [cx + (i - 1.5) * h for i in range(4)]
        ys = [cy + (j - 1.5) * h for j in range(4)]

        def phi_func(x, y):
            return y + 0.45 - 0.10 * (x - cx) ** 2

        phi = np.array([[phi_func(x, y) for y in ys] for x in xs])
        segments, alpha = marching_squares(xs, ys, phi)

        cells = VGroup()
        for iy in range(3):
            for ix in range(3):
                a = float(np.clip(alpha[iy, ix], 0.0, 1.0))
                color = interpolate_color(ManimColor("#FFFFFF"), ManimColor("#BFDBFE"), a)
                cells.add(
                    Rectangle(
                        width=h,
                        height=h,
                        fill_color=color,
                        fill_opacity=1,
                        stroke_color=GRID,
                        stroke_width=1.4,
                    ).move_to([xs[ix] + h / 2, ys[iy] + h / 2, 0])
                )

        node_dots = VGroup()
        for ix in range(4):
            for iy in range(4):
                node_dots.add(
                    Dot([xs[ix], ys[iy], 0], radius=0.040, color=BLUE if phi[ix, iy] > 0 else AMBER)
                )

        points = []
        seg_ids = []
        tol = 1e-3
        for p, q in segments:
            ids = []
            for pt in (p, q):
                found = None
                for k, old in enumerate(points):
                    if np.linalg.norm(pt - old) < tol:
                        found = k
                        break
                if found is None:
                    points.append(pt)
                    ids.append(len(points) - 1)
                else:
                    ids.append(found)
            seg_ids.append((ids[0], ids[1]))
        incident = [[] for _ in points]
        for s_idx, (a, b) in enumerate(seg_ids):
            incident[a].append(s_idx)
            incident[b].append(s_idx)
        candidates = [k for k, inc in enumerate(incident) if len(inc) == 2]
        j = min(candidates, key=lambda k: np.linalg.norm(points[k][:2] - np.array([cx, cy])))

        seg_group = VGroup()
        for s_idx, (a, b) in enumerate(seg_ids):
            if s_idx in incident[j]:
                seg = Line(points[a], points[b], color=ORANGE, stroke_width=5.6)
            else:
                seg = Line(points[a], points[b], color=ROSE, stroke_width=4.0)
            seg_group.add(seg)

        bdots = VGroup(
            *[
                Dot(points[k], radius=0.05 if k != j else 0.09, color=INK if k != j else ORANGE)
                for k in range(len(points))
            ]
        )
        bdots[j].set_stroke(color=BG, width=2.0)
        j_lab = T("j", 20, ORANGE, BOLD).next_to(points[j], DOWN + LEFT, buff=0.12)

        # Label the two incident lengths, offset perpendicular to each segment.
        mid_labels = VGroup()
        for idx, s_idx in enumerate(incident[j]):
            a, b = seg_ids[s_idx]
            mid = (points[a] + points[b]) / 2
            vec = points[b] - points[a]
            vec = vec / np.linalg.norm(vec)
            perp = np.array([-vec[1], vec[0], 0.0])
            if idx == 0 and perp[1] < 0:
                perp = -perp
            if idx == 1 and perp[1] > 0:
                perp = -perp
            lab = M(f"ℓ<sub>{idx + 1}</sub>", 20, ORANGE, BOLD)
            lab.move_to(mid + perp * 0.26)
            mid_labels.add(lab)

        # Place the curve label beside its right endpoint.
        zero_y = -0.45 + 0.10 * (xs[-1] - cx) ** 2
        gamma_lab = M("Γ", 22, ROSE, BOLD).move_to([xs[-1] + 0.28, zero_y, 0])

        notes = VGroup(
            M("cell shade = solid fraction α<sub>e</sub>", 18.5, INK, BOLD),
            M("L<sub>j</sub> = ½ (ℓ<sub>1</sub> + ℓ<sub>2</sub>)", 28, INK, BOLD),
            T("tributary length of boundary point j", 17, MUTED),
        ).arrange(DOWN, buff=0.18)
        notes.move_to([2.35, -0.15, 0])

        self.add(
            head,
            panel,
            cells,
            node_dots,
            seg_group,
            bdots,
            j_lab,
            mid_labels,
            gamma_lab,
            notes,
        )


# ---------------------------------------------------------------------------
# 2. Two boundary-sensitivity mappings
# ---------------------------------------------------------------------------


class SensitivityMappingVariants(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Two boundary-sensitivity mappings",
            "Fit nearby Gauss-point fields or perturb nodal φ locally",
        )

        panels = VGroup(
            rounded_panel([-3.45, -0.35, 0], 6.2, 4.7),
            rounded_panel([3.45, -0.35, 0], 6.2, 4.7),
        )

        # Left: weighted least-squares fit of Gauss-point fields.
        ltitle = T("Gauss least squares", 24, INK, BOLD).move_to([-3.45, 1.48, 0])
        xc_l, yc = -3.45, -0.18
        r_ls = 2.0 * 0.46
        lgrid = draw_grid_panel(xc_l, yc, h=0.46, mode="gauss", support_radius=r_ls)
        lnote = M("Gauss points · fit radius r = 2 cells", 18, MUTED).move_to([-3.45, -1.72, 0])

        # Right: local perturbation of nodal values.
        rtitle = T("Local perturbation", 24, INK, BOLD).move_to([3.45, 1.48, 0])
        xc_r = 3.45
        support = 1.5 * 0.46
        rgrid = draw_grid_panel(xc_r, yc, h=0.46, mode="nodes", support_radius=support)
        rnote = M("1.5-cell support · δ = 0.15", 18, MUTED).move_to([3.45, -1.72, 0])

        self.add(
            head,
            panels,
            ltitle,
            lgrid,
            lnote,
            rtitle,
            rgrid,
            rnote,
        )


# ---------------------------------------------------------------------------
# 3. Scalar Newton area solve and pointwise velocity clamp
# ---------------------------------------------------------------------------


class VelocityNewtonClamp(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Scalar Newton solve and velocity clamps",
            "A single multiplier meets the area target; pointwise bounds clip the velocity update",
        )

        panels = VGroup(
            rounded_panel([-3.45, -0.35, 0], 6.2, 4.7),
            rounded_panel([3.45, -0.35, 0], 6.2, 4.7),
        )

        # Synthetic boundary data for A(lambda).
        L = np.array([1.0, 1.2, 0.9, 1.0])
        s1 = np.array([1.0, 0.7, 0.4, 0.2])
        s2 = -1.0
        lambda_g, d_dom, A_gamma = 0.4, 0.8, 4.0
        A_target = 5.0

        def A_of(lam):
            c = np.minimum(d_dom, lambda_g * s2 + lam * s1)
            return A_gamma + float(np.sum(L * c))

        lam_root = (A_target - A_of(0.0)) / float(np.sum(L * s1))

        ltitle = T("Area-target solve", 24, INK, BOLD).move_to([-3.45, 1.35, 0])

        c2p, axes_l = make_plot_axes(
            origin=(-5.35, -1.70),
            width=4.45,
            height=2.55,
            xlim=(-0.35, 2.15),
            ylim=(1.4, 6.4),
            xticks=[0.0, 0.5, 1.0, 1.5, 2.0],
            yticks=[2.0, 3.0, 4.0, 5.0, 6.0],
            xtick_labels=["0", "0.5", "1.0", "1.5", "2.0"],
            ytick_labels=["2", "3", "4", "5", "6"],
            x_label="trial multiplier λ",
            y_label="predicted area A(λ)",
            label_font=19,
            tick_font=15.5,
            x_label_buff=0.52,
            y_label_buff=0.86,
        )
        curve = ParametricFunction(
            lambda lam_: c2p(lam_, A_of(lam_)),
            t_range=[-0.35, 2.15],
            color=BLUE,
            stroke_width=4.2,
        )
        target_line = DashedLine(
            c2p(-0.35, A_target), c2p(2.15, A_target), color=ROSE, stroke_width=2.6, dash_length=0.075
        )
        target_lab = M("A<sub>target</sub>", 18.5, ROSE, BOLD).next_to(c2p(1.84, A_target), UP, buff=0.08)
        p0 = c2p(0.0, A_of(0.0))
        p_root = c2p(lam_root, A_target)
        tangent = DashedLine(p0, p_root, color=ORANGE, stroke_width=2.8, dash_length=0.08)
        tangent_lab = T("Newton step", 17.5, ORANGE, BOLD).move_to(c2p(0.28, 4.35))
        p0_dot = Dot(p0, radius=0.065, color=INK)
        root_guide = DashedLine(c2p(lam_root, 1.4), p_root, color=TEAL, stroke_width=2.0, dash_length=0.065)
        root_dot = Dot(p_root, radius=0.085, color=TEAL)
        root_lab = M("λ<sub>f</sub>", 19.5, TEAL, BOLD).next_to(c2p(lam_root, 2.65), RIGHT, buff=0.10)

        # Right panel: pointwise clipped velocity law.
        rtitle = T("Pointwise velocity clamp", 24, INK, BOLD).move_to([3.45, 1.35, 0])

        c2q, axes_r = make_plot_axes(
            origin=(1.95, -1.62),
            width=3.40,
            height=2.40,
            xlim=(-1.5, 1.5),
            ylim=(-1.15, 1.15),
            xticks=[-1.0, 0.0, 1.0],
            yticks=[-1.0, 0.0, 1.0],
            xtick_labels=["−1", "0", "1"],
            ytick_labels=["−1", "0", "1"],
            x_label="combined sensitivity z<sub>i</sub>",
            y_label="velocity v<sub>i</sub>",
            label_font=19,
            tick_font=15.5,
            x_label_buff=0.50,
            y_label_buff=0.82,
        )
        vmax = 0.62
        clip_left = Line(c2q(-1.5, vmax), c2q(-vmax, vmax), color=BLUE, stroke_width=4.0)
        clip_mid = Line(c2q(-vmax, vmax), c2q(vmax, -vmax), color=BLUE, stroke_width=4.0)
        clip_right = Line(c2q(vmax, -vmax), c2q(1.5, -vmax), color=BLUE, stroke_width=4.0)
        ref_line = DashedLine(c2q(-1.1, 1.1), c2q(1.1, -1.1), color=MUTED, stroke_width=2.0, dash_length=0.065)
        up_lim = DashedLine(c2q(-1.5, vmax), c2q(1.5, vmax), color=GRID, stroke_width=1.6)
        lo_lim = DashedLine(c2q(-1.5, -vmax), c2q(1.5, -vmax), color=GRID, stroke_width=1.6)
        clip_lab = T("clipped", 17.5, BLUE, BOLD).next_to(c2q(1.08, -vmax), UP, buff=0.08)
        vmax_lab = M("+v<sub>max</sub>", 16.5, MUTED).next_to(c2q(1.5, vmax), RIGHT, buff=0.08)
        vmin_lab = M("−v<sub>max</sub>", 16.5, MUTED).next_to(c2q(1.5, -vmax), RIGHT, buff=0.08)

        self.add(
            head,
            panels,
            ltitle,
            axes_l,
            curve,
            target_line,
            target_lab,
            tangent,
            tangent_lab,
            p0_dot,
            root_guide,
            root_dot,
            root_lab,
            rtitle,
            axes_r,
            ref_line,
            up_lim,
            lo_lim,
            clip_left,
            clip_mid,
            clip_right,
            clip_lab,
            vmax_lab,
            vmin_lab,
        )


# ---------------------------------------------------------------------------
# 4. Hamilton-Jacobi WENO reconstruction and upwind selection (animation)
# ---------------------------------------------------------------------------


class WenoUpwindStencil(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Hamilton–Jacobi WENO reconstruction",
            "Three one-sided stencils, smoothness weights, and upwind selection",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: five differences on the six-node stencil.
        act1 = VGroup()
        act1.add(T("1 · Five differences", 28, BLUE, BOLD).move_to([0, 2.05, 0]))
        xs = [-2.5 + k * 1.0 for k in range(6)]
        yn = 0.70
        act1.add(Line([xs[0] - 0.30, yn, 0], [xs[-1] + 0.30, yn, 0], color=AXIS, stroke_width=2.6))
        for x in xs:
            act1.add(Dot([x, yn, 0], radius=0.10, color=INK))
        node_lbls = [
            "φ<sub>i−2</sub>",
            "φ<sub>i−1</sub>",
            "φ<sub>i</sub>",
            "φ<sub>i+1</sub>",
            "φ<sub>i+2</sub>",
            "φ<sub>i+3</sub>",
        ]
        for x, lbl in zip(xs, node_lbls):
            act1.add(M(lbl, 25, INK, BOLD).move_to([x, yn + 0.52, 0]))
        v_lbls = ["v5", "v4", "v3", "v2", "v1"]
        for k in range(5):
            xm = (xs[k] + xs[k + 1]) / 2
            act1.add(M(v_lbls[k], 25, MUTED, BOLD).move_to([xm, yn - 0.50, 0]))
        act1.add(M("v<sub>k</sub> = difference across one grid interval", 21, INK).move_to([0, -1.35, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.2)

        # Act 2: three candidate third-order stencils.
        act2 = VGroup()
        act2.add(T("2 · Three candidate stencils", 28, BLUE, BOLD).move_to([0, 2.05, 0]))
        rows = [
            ("stencil 1", "(2v<sub>1</sub> − 7v<sub>2</sub> + 11v<sub>3</sub>) / 6", TEAL),
            ("stencil 2", "(5v<sub>3</sub> − v<sub>2</sub> + 2v<sub>4</sub>) / 6", BLUE),
            ("stencil 3", "(2v<sub>3</sub> + 5v<sub>4</sub> − v<sub>5</sub>) / 6", PURPLE),
        ]
        for k, (label, formula, color) in enumerate(rows):
            y = 1.05 - k * 1.15
            act2.add(rounded_panel([0, y, 0], 10.0, 0.82, fill=BG, stroke=PANEL_STROKE, radius=0.14))
            act2.add(M(label, 22, color, BOLD).move_to([-3.55, y, 0]))
            act2.add(M(formula, 27, INK, BOLD).move_to([0.55, y, 0]))
        act2.add(M("Three third-order reconstructions of the same one-sided derivative", 20, MUTED).move_to([0, -2.35, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.4)

        # Act 3: adaptive weights for smooth versus kinked data.
        def weno_weights(phi):
            v1 = phi[5] - phi[4]
            v2 = phi[4] - phi[3]
            v3 = phi[3] - phi[2]
            v4 = phi[2] - phi[1]
            v5 = phi[1] - phi[0]
            S1 = 13 / 12 * (v1 - 2 * v2 + v3) ** 2 + 1 / 4 * (v1 - 4 * v2 + 3 * v3) ** 2
            S2 = 13 / 12 * (v2 - 2 * v3 + v4) ** 2 + 1 / 4 * (v2 - v4) ** 2
            S3 = 13 / 12 * (v3 - 2 * v4 + v5) ** 2 + 1 / 4 * (3 * v3 - 4 * v4 + v5) ** 2
            eps = 1e-6
            alpha = np.array([0.1 / (S1 + eps) ** 2, 0.6 / (S2 + eps) ** 2, 0.3 / (S3 + eps) ** 2])
            return alpha / alpha.sum()

        w_smooth = weno_weights(np.array([0.80, 0.62, 0.42, 0.22, 0.04, -0.10]))
        w_kink = weno_weights(np.array([0.80, 0.62, 0.42, 0.20, -0.05, -0.30]))

        act3 = VGroup()
        act3.add(T("3 · Smoothness weights adapt", 28, BLUE, BOLD).move_to([0, 2.05, 0]))
        base_y = -1.35
        bar_h = 3.0
        colors = [TEAL, BLUE, PURPLE]
        group_centers = [-2.8, 2.9]
        bar_w, bar_gap = 0.58, 0.24
        act3.add(Line([-5.4, base_y, 0], [5.4, base_y, 0], color=AXIS, stroke_width=2.4))
        for gi, (weights, glabel) in enumerate([(w_smooth, "smooth data"), (w_kink, "curvature change")]):
            x0 = group_centers[gi] - (3 * bar_w + 2 * bar_gap) / 2
            for k, w in enumerate(weights):
                bx = x0 + k * (bar_w + bar_gap)
                height = max(0.04, float(w) * bar_h)
                act3.add(
                    Rectangle(
                        width=bar_w,
                        height=height,
                        fill_color=colors[k],
                        fill_opacity=0.95,
                        stroke_width=0,
                    ).move_to([bx + bar_w / 2, base_y + height / 2, 0])
                )
                act3.add(
                    M(f"{w:.2f}", 19, INK, BOLD).move_to([bx + bar_w / 2, base_y + height + 0.20, 0])
                )
            act3.add(T(glabel, 22, MUTED, BOLD).move_to([group_centers[gi], base_y - 0.35, 0]))
        legend = VGroup(
            VGroup(Square(side_length=0.20, fill_color=TEAL, fill_opacity=1, stroke_width=0), M("w<sub>1</sub>", 21, INK)).arrange(RIGHT, buff=0.10),
            VGroup(Square(side_length=0.20, fill_color=BLUE, fill_opacity=1, stroke_width=0), M("w<sub>2</sub>", 21, INK)).arrange(RIGHT, buff=0.10),
            VGroup(Square(side_length=0.20, fill_color=PURPLE, fill_opacity=1, stroke_width=0), M("w<sub>3</sub>", 21, INK)).arrange(RIGHT, buff=0.10),
        ).arrange(RIGHT, buff=0.35)
        legend.move_to([0, 1.35, 0])
        act3.add(legend)
        act3.add(M("α<sub>j</sub> = C<sub>j</sub> / (S<sub>j</sub> + ε)²,   w<sub>j</sub> = α<sub>j</sub> / Σ α<sub>k</sub>", 22, INK).move_to([0, -2.35, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.45)
        self.wait(2.4)

        # Act 4: Godunov upwind selection.
        act4 = VGroup()
        act4.add(T("4 · Upwind selects the derivative sign", 28, BLUE, BOLD).move_to([0, 2.05, 0]))
        strip_y = 1.00
        void = Rectangle(width=2.7, height=0.72, fill_color="#FEF3C7", fill_opacity=1, stroke_width=0).move_to([-1.35, strip_y, 0])
        solid = Rectangle(width=2.7, height=0.72, fill_color="#DBEAFE", fill_opacity=1, stroke_width=0).move_to([1.35, strip_y, 0])
        iface = Line([0, strip_y - 0.36, 0], [0, strip_y + 0.36, 0], color=ROSE, stroke_width=4.2)
        act4.add(void, solid, iface)
        act4.add(T("void", 22, AMBER, BOLD).move_to([-1.35, strip_y, 0]))
        act4.add(T("solid", 22, BLUE, BOLD).move_to([1.35, strip_y, 0]))
        act4.add(arrow([-1.35, strip_y + 0.55, 0], [0.55, strip_y + 0.55, 0], color=ORANGE, stroke_width=3.4, tip_length=0.14))
        act4.add(M("v &gt; 0", 21, ORANGE, BOLD).next_to([0.55, strip_y + 0.55, 0], RIGHT, buff=0.12))
        act4.add(M("upwind", 19, MUTED, BOLD).move_to([-2.35, strip_y - 0.58, 0]))
        act4.add(M("downwind", 19, MUTED, BOLD).move_to([2.35, strip_y - 0.58, 0]))
        act4.add(
            M("|∇φ| ≈ √[ max(D<sub>x</sub><sup>−</sup>φ, 0)² + min(D<sub>x</sub><sup>+</sup>φ, 0)²", 24, INK, BOLD).move_to([0, -0.35, 0])
        )
        act4.add(
            M("+ max(D<sub>y</sub><sup>−</sup>φ, 0)² + min(D<sub>y</sub><sup>+</sup>φ, 0)² ]", 24, INK, BOLD).move_to([0, -0.92, 0])
        )
        act4.add(M("v &lt; 0 reverses the signs;   φ<sub>i</sub> ← φ<sub>i</sub> − Δt |∇φ|<sub>i</sub> v<sub>i</sub>", 22, MUTED).move_to([0, -1.78, 0]))
        self.play(FadeOut(act3), run_time=0.35)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.45)
        # Hold the final frame before the looping animation restarts.
        self.wait(4.0)


# ---------------------------------------------------------------------------
# Upwind differencing and the CFL limit in 1D (computed)
# ---------------------------------------------------------------------------


def _tri(x):
    return 4.0 * (0.25 - np.abs((x % 1.0) - 0.5))


def advect_1d(scheme, cfl, T=0.3, N=100, stop_at=None):
    """Return (x, u, steps, stopped_early)."""
    x = np.linspace(0, 1, N, endpoint=False)
    h = 1.0 / N
    u = _tri(x)
    dt = cfl * h
    n = int(round(T / dt))
    for k in range(n):
        if scheme == "upwind":
            u = u - cfl * (u - np.roll(u, 1))
        else:
            u = u - 0.5 * cfl * (np.roll(u, -1) - np.roll(u, 1))
        if stop_at is not None and np.abs(u).max() > stop_at:
            return x, u, k + 1, True
    return x, u, n, False


class UpwindCFL(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Upwind differences and the CFL limit",
            "1D transport φ_t + φ_x = 0 of a signed-distance-like zigzag on 100 cells, moved 0.3 to the right",
        )
        x0 = np.linspace(0, 1, 100, endpoint=False)
        exact = _tri(x0 - 0.3)
        panels = [
            (-3.52, "Central vs upwind (CFL 0.5)", [("central", 0.5, ROSE), ("upwind", 0.5, BLUE)]),
            (3.52, "Upwind at three CFL numbers", [("upwind", 0.5, BLUE), ("upwind", 1.0, GREEN), ("upwind", 1.5, ROSE)]),
        ]
        g = Group()
        for cx, title, runs in panels:
            g.add(rounded_panel([cx, -0.35, 0], 6.65, 4.55))
            g.add(T(title, 19, INK, BOLD).move_to([cx, 1.55, 0]))
            c2p, axes = make_plot_axes(
                origin=(cx - 2.4, -1.95), width=4.6, height=2.55,
                xlim=(0, 1), ylim=(-1.5, 1.5), xticks=[0, 0.5, 1], yticks=[-1, 0, 1],
                x_label="x", y_label="φ", label_font=16, tick_font=13, x_label_buff=0.45, y_label_buff=0.45,
            )
            g.add(axes)
            g.add(DashedVMobject(VMobject(color=INK, stroke_width=2.4).set_points_as_corners([c2p(a, b) for a, b in zip(x0, exact)]), num_dashes=60))
            rows = [legend_row(M("exact", 13, INK), INK, dashed=True, sample_width=0.3)]
            for scheme, cfl, col in runs:
                x, u, k, early = advect_1d(scheme, cfl, stop_at=1.45)
                g.add(VMobject(color=col, stroke_width=3.0).set_points_as_corners([c2p(a, b) for a, b in zip(x, np.clip(u, -1.5, 1.5))]))
                tag = f"{scheme}, CFL {cfl:g}" + (f": unstable, shown after {k} steps" if early else "")
                rows.append(legend_row(M(tag, 13, INK), col, sample_width=0.3))
            leg = legend_block(rows, center=[cx, 0, 0], buff=0.05)
            leg.next_to([cx, 1.32, 0], DOWN, buff=0.0)
            g.add(leg)
        note = T("CFL = v Δt / h.  Upwind is stable for CFL ≤ 1 (exact at CFL = 1 in 1D); central differencing with forward Euler is unstable at any CFL", 13, MUTED).move_to([0, -2.95, 0])
        self.add(head, g, note)
