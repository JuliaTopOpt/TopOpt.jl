"""Static figures and animation for Chapter 18, "Level-Set Method: Boundary Evolution"."""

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
            M("<span foreground='#2563EB'>●</span> node φ > 0   <span foreground='#B45309'>●</span> node φ < 0   <span foreground='#0F172A'>●</span> boundary point", 15, MUTED),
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
        lnote = VGroup(TL(r"blue: Gauss points within $r=2$ cells (dashed)", 16, MUTED),
                       TL(r"their fit is evaluated at the boundary point $x_\Gamma$", 16, MUTED)).arrange(DOWN, buff=0.08).move_to([-3.45, -1.85, 0])

        # Right: local perturbation of nodal values.
        rtitle = T("Local perturbation", 24, INK, BOLD).move_to([3.45, 1.48, 0])
        xc_r = 3.45
        support = 1.5 * 0.46
        rgrid = draw_grid_panel(xc_r, yc, h=0.46, mode="nodes", support_radius=support)
        rnote = VGroup(TL(r"orange: nodes within 1.5 cells of $x_\Gamma$ (dashed)", 16, MUTED),
                       TL(r"their $\varphi$ is lowered by up to $1.5\,\delta$, $\delta=0.15$", 16, MUTED)).arrange(DOWN, buff=0.08).move_to([3.45, -1.85, 0])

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
        ref_lab = M("dashed: unclipped v = −z", 14, MUTED).next_to(c2q(-0.95, 0.95), RIGHT, buff=0.12)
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
            ref_lab,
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
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.0)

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
        self.wait(3.5)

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
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(6.0)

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
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(6.0)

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
            TX(r"|\nabla\varphi|\approx\Big[\max(D_x^-\varphi,0)^2+\min(D_x^+\varphi,0)^2", 24, INK).move_to([0, -0.35, 0])
        )
        act4.add(
            TX(r"+\max(D_y^-\varphi,0)^2+\min(D_y^+\varphi,0)^2\Big]^{1/2}", 24, INK).move_to([0, -0.92, 0])
        )
        act4.add(M("v &lt; 0 reverses the signs;   φ<sub>i</sub> ← φ<sub>i</sub> − Δt |∇φ|<sub>i</sub> v<sub>i</sub>", 22, MUTED).move_to([0, -1.78, 0]))
        self.play(FadeOut(act3), run_time=0.5)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.8)
        # Hold the final frame before the looping animation restarts.
        self.wait(8.0)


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
                # plot top kept below the legend so clipped spikes (drawn up to 1.5) do not cross it
                origin=(cx - 2.3, -2.0), width=4.5, height=2.2,
                xlim=(0, 1), ylim=(-1.5, 1.5), xticks=[0, 0.5, 1], yticks=[-1, 0, 1],
                x_label="x", y_label="φ", label_font=16, tick_font=13, x_label_buff=0.42, y_label_buff=0.6,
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


# ---------------------------------------------------------------------------
# Computed figures added for the learner review
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "12-levelset"))
import lsgeom as LG  # noqa: E402

SOLID_FILL = "#BFDBFE"
VOID_FILL = "#FEF3C7"


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[k:k + 2], 16) for k in (0, 2, 4)], float)


def cmap_image(field, lo, hi, colors, nearest=False):
    f = np.clip((np.asarray(field, float) - lo) / (hi - lo), 0, 1)[::-1]
    cs = np.array([_hex(c) for c in colors])
    t = f * (len(cs) - 1)
    k = np.minimum(t.astype(int), len(cs) - 2)
    w = (t - k)[..., None]
    im = ImageMobject((cs[k] * (1 - w) + cs[k + 1] * w).astype(np.uint8))
    if nearest:
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return im


def ms_cell(f, center, size, show_vals=False, val_size=13, hyperbola=False, mode="ms"):
    """Draw one unit cell with corner values f (ccw from bottom-left): the solid
    polygon by marching squares (mode="ms") or by four-triangle clipping
    (mode="tri"), corner dots and the zero-contour chords."""
    cx, cy = center
    P = lambda p: np.array([cx + (p[0] - 0.5) * size, cy + (p[1] - 0.5) * size, 0])
    g = VGroup()
    g.add(Square(side_length=size, fill_color=VOID_FILL, fill_opacity=1, stroke_width=0).move_to([cx, cy, 0]))
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    # rasterize the polygonal solid region exactly via the chosen rule
    if mode == "ms":
        segs = LG.cell_segments(f)
        if min(f) > 0:
            polys = [corners]
        elif max(f) <= 0:
            polys = []
        else:
            cuts = {}
            for k in range(4):
                a, b = k, (k + 1) % 4
                if (f[a] > 0) != (f[b] > 0):
                    cuts[k] = LG._cut(corners[a], corners[b], f[a], f[b])
            if len(cuts) == 4:
                centre_solid = sum(f) > 0
                if centre_solid:
                    poly = []
                    for k in range(4):
                        if f[k] > 0:
                            poly.append(corners[k])
                        poly.append(cuts[k])
                    polys = [poly]
                else:
                    polys = [[corners[k], cuts[k], cuts[(k - 1) % 4]] for k in range(4) if f[k] > 0]
            else:
                poly = []
                for k in range(4):
                    if f[k] > 0:
                        poly.append(corners[k])
                    if k in cuts:
                        poly.append(cuts[k])
                polys = [poly]
    else:
        segs = []
        c = (0.5, 0.5)
        fc = sum(f) / 4
        polys = []
        for k in range(4):
            tri = [(corners[k], f[k]), (corners[(k + 1) % 4], f[(k + 1) % 4]), (c, fc)]
            poly = []
            for m in range(3):
                (p, fp), (q, fq) = tri[m], tri[(m + 1) % 3]
                if fp > 0:
                    poly.append(p)
                if (fp > 0) != (fq > 0):
                    poly.append(LG._cut(p, q, fp, fq))
            if len(poly) >= 3:
                polys.append(poly)
            # chord inside the triangle
            cps = []
            for m in range(3):
                (p, fp), (q, fq) = tri[m], tri[(m + 1) % 3]
                if (fp > 0) != (fq > 0):
                    cps.append(LG._cut(p, q, fp, fq))
            if len(cps) == 2:
                segs.append((cps[0], cps[1]))
        for k in range(4):
            g.add(DashedLine(P(corners[k]), P(c), color=AXIS, stroke_width=1.2, dash_length=0.05))
    for poly in polys:
        g.add(Polygon(*[P(p) for p in poly], fill_color=SOLID_FILL, fill_opacity=1, stroke_width=0))
    g.add(Square(side_length=size, stroke_color=INK, stroke_width=1.6, fill_opacity=0).move_to([cx, cy, 0]))
    if hyperbola:
        n = 161
        s = np.linspace(0, 1, n)
        X, Y = np.meshgrid(s, s)
        V = f[0] * (1 - X) * (1 - Y) + f[1] * X * (1 - Y) + f[2] * X * Y + f[3] * (1 - X) * Y
        hs = LG.contour_segments(V, s, s)
        g.add(VGroup(*[Line(P(a), P(b), color=PURPLE, stroke_width=2.6) for a, b in hs]))
    for a, b in segs:
        g.add(Line(P(a), P(b), color=ROSE, stroke_width=3.2))
    for k, p in enumerate(corners):
        inside = f[k] > 0
        g.add(Dot(P(p), radius=0.055 * size / 0.6 if size < 1 else 0.07,
                  color=BLUE if inside else AMBER, fill_opacity=1 if inside else 1))
        if show_vals:
            off = np.array([(-0.32 if p[0] == 0 else 0.32), (-0.2 if p[1] == 0 else 0.2), 0])
            g.add(T(f"{f[k]:+g}", val_size, BLUE if inside else AMBER, BOLD).move_to(P(p) + off))
    return g


class MarchingSquaresCases(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Marching squares: the 16 sign cases and the saddle",
            "Blue corners φ &gt; 0 (solid), amber corners φ &lt; 0; red chords join the edge crossings",
        )
        g = VGroup()
        size = 0.6
        for idx in range(16):
            bits = [(idx >> k) & 1 for k in range(4)]  # corner k inside?
            f = [1.0 if b else -1.0 for b in bits]
            saddle = idx in (5, 10)
            if saddle:
                f[1 if idx == 5 else 0] *= 1.4  # make the centre sum negative -> centre void
            row, col = divmod(idx, 8)
            cx, cy = -5.25 + col * 1.5, 2.12 - row * 1.0
            g.add(ms_cell(f, (cx, cy), size))
            g.add(T(str(idx), 13, ROSE if saddle else MUTED, BOLD if saddle else NORMAL).move_to([cx, cy - 0.43, 0]))
        top_note = M("case = Σ<sub>k</sub> 2<sup>k</sup> [φ<sub>k</sub> &gt; 0], corners k = 0…3 counter-clockwise from bottom-left; 5 and 10 are saddles",
                     12, MUTED).move_to([0, 0.36, 0])

        # bottom: one saddle cell, three ways
        sv = (1.0, -1.0, 1.0, -1.5)
        sv2 = (1.5, -1.0, 1.0, -1.0)
        bottom = VGroup()
        specs = [
            (sv, "ms", f"centre sum {sum(sv):+g} &lt; 0: centre void", f"marching squares α = {LG.cell_area_ms(sv):.3f}"),
            (sv2, "ms", f"centre sum {sum(sv2):+g} &gt; 0: centre solid", f"marching squares α = {LG.cell_area_ms(sv2):.3f}"),
            (sv, "tri", "four triangles (hole nucleation)", f"triangle rule α = {LG.cell_area_triangles(sv):.3f}"),
        ]
        for k, (f, mode, t1, t2) in enumerate(specs):
            cx = -4.3 + k * 4.3
            bottom.add(rounded_panel([cx, -1.68, 0], 3.9, 3.38))
            bottom.add(ms_cell(f, (cx, -1.48), 1.25, show_vals=True, hyperbola=True, mode=mode))
            bottom.add(M(t1, 13.5, INK, BOLD).move_to([cx, -0.2, 0]))
            bottom.add(M(t2, 14, ROSE if mode == "ms" else TEAL, BOLD).move_to([cx, -2.75, 0]))
            bottom.add(M(f"exact bilinear α = {LG.bilinear_area(np.array(f)):.3f}", 13.5, PURPLE).move_to([cx, -3.08, 0]))
        leg = VGroup(legend_row("marching-squares chords", ROSE), legend_row("true bilinear zero set (hyperbola)", PURPLE)
                     ).arrange(RIGHT, buff=0.5).scale(0.85).move_to([0, -3.7, 0])  # was below the frame
        self.add(head, g, top_note, bottom, leg)


class InitialSignedDistance(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The initial field φ₀ = min(d_D, d_j) is positive in material",
            "Exact signed distance except inside overlapping holes; elsewhere only its gradient kinks along medial lines",
        )
        nx, ny = 40, 20
        n = 4  # samples per cell
        xs = np.linspace(0, nx, nx * n + 1)
        ys = np.linspace(0, ny, ny * n + 1)
        X, Y = np.meshgrid(xs, ys)
        holes = [(13.0, 10.0, 4.0), (19.0, 10.0, 4.0), (33.0, 4.0, 3.0)]
        dD = np.minimum.reduce([X, nx - X, Y, ny - Y])
        dj = [np.hypot(X - cx, Y - cy) - r for cx, cy, r in holes]
        phi0 = np.minimum(dD, np.min(dj, axis=0))
        # exact signed distance to the material boundary (hole boundaries and the outer edge)
        segs = LG.contour_segments(np.min(dj, axis=0), xs, ys)
        segs += [((0, 0), (nx, 0)), ((nx, 0), (nx, ny)), ((nx, ny), (0, ny)), ((0, ny), (0, 0))]
        dex = np.sign(phi0) * LG.dist_to_segments(X, Y, segs)
        err = np.abs(phi0 - dex)

        # left: field and contours
        W = 5.6
        Hh = W / 2
        lc = np.array([-3.45, 0.85, 0.0])
        im = cmap_image(phi0, -4, 8, ["#B45309", "#FDE68A", "#F8FAFC", "#93C5FD", "#1D4ED8"])
        im.stretch_to_fit_width(W).stretch_to_fit_height(Hh).move_to(lc)
        to_s = lambda p: lc + np.array([(p[0] / nx - 0.5) * W, (p[1] / ny - 0.5) * Hh, 0])
        lines = VGroup()
        for c in range(-3, 9):
            ss = LG.contour_segments(phi0 - c, xs, ys)
            lines.add(VGroup(*[Line(to_s(a), to_s(b), color=ROSE if c == 0 else INK, stroke_width=3 if c == 0 else 0.8)
                               for a, b in ss]))
        cut = DashedLine(to_s((0, 10)), to_s((40, 10)), color=TEAL, stroke_width=2.5, dash_length=0.08)
        fr = Rectangle(width=W, height=Hh, stroke_color=AXIS, stroke_width=1.2).move_to(lc)
        lt = M("φ₀ and its level sets (spacing 1); Γ in red", 16, INK, BOLD).move_to(lc + np.array([0, Hh / 2 + 0.25, 0]))

        # right: error against the exact signed distance
        rc = np.array([3.45, 0.85, 0.0])
        im2 = cmap_image(err, 0, 2.5, ["#F8FAFC", "#C4B5FD", "#6D28D9"])
        im2.stretch_to_fit_width(W).stretch_to_fit_height(Hh).move_to(rc)
        to_r = lambda p: rc + np.array([(p[0] / nx - 0.5) * W, (p[1] / ny - 0.5) * Hh, 0])
        bnd = VGroup(*[Line(to_r(a), to_r(b), color=ROSE, stroke_width=2) for a, b in LG.contour_segments(phi0, xs, ys)])
        fr2 = Rectangle(width=W, height=Hh, stroke_color=AXIS, stroke_width=1.2).move_to(rc)
        rt = M(f"|φ₀ − exact signed distance|, max {err.max():.2f} cells", 16, INK, BOLD).move_to(rc + np.array([0, Hh / 2 + 0.25, 0]))
        rmax = VGroup(M("white: φ₀ is the exact signed distance", 16, MUTED),
                      M(f"purple: error up to {err.max():.2f} cells, where the two left holes overlap", 16, PURPLE)).arrange(DOWN, buff=0.04).move_to(rc + np.array([0, -Hh / 2 - 0.4, 0]))
        cb = cmap_image(np.linspace(-4, 8, 120)[None, :].repeat(3, 0), -4, 8, ["#B45309", "#FDE68A", "#F8FAFC", "#93C5FD", "#1D4ED8"])
        cb.stretch_to_fit_width(3.0).stretch_to_fit_height(0.16).move_to(lc + np.array([0.15, -Hh / 2 - 0.3, 0]))
        ckey = Group(cb, M("φ₀:  −4", 16, MUTED).next_to(cb, LEFT, buff=0.1), M("+8", 16, MUTED).next_to(cb, RIGHT, buff=0.1),
                      M("hole (φ₀ &lt; 0)", 16, AMBER).next_to(cb, DOWN, buff=0.06).align_to(cb, LEFT).shift(LEFT * 0.4),
                      M("material (φ₀ &gt; 0)", 16, BLUE).next_to(cb, DOWN, buff=0.06).align_to(cb, RIGHT).shift(RIGHT * 0.4))

        # bottom: 1D slice along y = 10
        PW = 8.4
        c2p, axes = make_plot_axes(origin=(-6.3, -3.6), width=PW, height=1.55, xlim=(0, 40), ylim=(-4.5, 10.5),
                                   xticks=[0, 10, 20, 30, 40], yticks=[-4, 0, 4, 8], x_label=None, tick_font=14)
        jrow = ny * n // 2
        xr = xs
        dD_r, dA, dB, ph = dD[jrow], dj[0][jrow], dj[1][jrow], phi0[jrow]
        # shade material along the slice
        mat = VGroup()
        inside = ph > 0
        k = 0
        while k < len(xr):
            if inside[k]:
                k0 = k
                while k < len(xr) and inside[k]:
                    k += 1
                mat.add(Rectangle(width=(xr[k - 1] - xr[k0]) / 40 * PW, height=1.55, fill_color=SOLID_FILL,
                                  fill_opacity=0.6, stroke_width=0).move_to(c2p((xr[k0] + xr[k - 1]) / 2, 3)))
            k += 1
        line = lambda yv, col, w=3, dash=False: (DashedVMobject if dash else (lambda m, **kw: m))(
            VMobject().set_points_as_corners([c2p(x, max(-4.5, min(10.5, v))) for x, v in zip(xr, yv)]).set_stroke(col, w),
            **({"num_dashes": 60} if dash else {}))
        curves = VGroup(line(dD_r, BLUE, 2.5, True), line(dA, AMBER, 2.5, True), line(dB, PURPLE, 2.5, True), line(ph, ROSE, 4))
        zero = Line(c2p(0, 0), c2p(40, 0), color=AXIS, stroke_width=1.2)
        leg = VGroup(legend_row("d<sub>D</sub> (outer edge, + inside)", BLUE, True), legend_row("d<sub>1</sub> (left hole)", AMBER, True),
                     legend_row("d<sub>2</sub> (middle hole)", PURPLE, True),
                     legend_row("φ₀ = min(…)", ROSE)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([4.75, -2.85, 0])
        st = M("values along the teal dashed line (y = 10) against x; shaded: material", 16, INK).move_to([-2.1, -1.78, 0])
        self.add(head, im, lines, cut, fr, lt, ckey, im2, bnd, fr2, rt, rmax, mat, axes, zero, curves, leg, st)


class NewtonIterates(Scene):
    """Newton iterates of the driver's scalar solve on a piecewise-linear A(lambda)
    (synthetic boundary data, actual update rule: central-difference slope with
    delta = 0.1, lambda0 = 0, stop when |A - A_target| < 1e-3)."""

    def construct(self):
        self.camera.background_color = BG
        rng = np.random.default_rng(3)
        N = 30
        L = rng.uniform(0.6, 1.2, N)
        s1 = np.sort(rng.uniform(0.1, 1.0, N))
        lg, lo, up, AG = 0.4, -0.5, 0.5, 20.0
        A = lambda lam: AG + np.sum(L * np.clip(-lg + lam * s1, lo, up))

        def newton(target, lam=0.0, d=0.1, it=20):
            pts = [lam]
            for _ in range(it):
                r = A(lam) - target
                if abs(r) < 1e-3:
                    return pts, "converged"
                sl = (A(lam + d) - A(lam - d)) / (2 * d)
                if sl == 0:
                    return pts, "zero slope"
                lam = lam - r / sl
                pts.append(lam)
            return pts, "max iterations"

        head = header(
            "Newton iterates on the predicted area A(λ)",
            "30 boundary points, synthetic data; the driver's rule: central-difference slope, δ<sub>λ</sub> = 0.1, λ<sub>0</sub> = 0",
        )
        out = VGroup()
        for k, (target, ttl) in enumerate([(30.0, "reachable target"), (34.0, "target above the saturated area")]):
            cx = -3.5 + 7.0 * k
            out.add(rounded_panel([cx, -0.45, 0], 6.6, 5.4))
            out.add(T(ttl, 19, INK, BOLD).move_to([cx, 1.95, 0]))
            c2p, axes = make_plot_axes(origin=(cx - 2.58, -2.02), width=5.38, height=3.32, xlim=(-0.5, 8), ylim=(5, 36),
                                       xticks=[0, 2, 4, 6, 8], yticks=[10, 20, 30], x_label="λ = λ<sub>f</sub>, weight on the objective sensitivity",
                                       y_label="A(λ)", tick_font=13, label_font=15, x_label_buff=0.42, y_label_buff=0.55)
            out.add(axes)
            lam = np.linspace(-0.5, 8, 800)
            out.add(VMobject().set_points_as_corners([c2p(x, A(x)) for x in lam]).set_stroke(INK, 3))
            out.add(DashedLine(c2p(-0.5, target), c2p(8, target), color=TEAL, stroke_width=2.2, dash_length=0.07))
            out.add(M(f"A<sub>target</sub> = {target:g}", 14, TEAL).move_to(c2p(1.2, target + 1.6)))
            pts, status = newton(target)
            clusters = []
            for j, lj in enumerate(pts):
                pj = c2p(lj, A(lj))
                if clusters and np.linalg.norm(pj - clusters[-1][1]) < 0.35:
                    clusters[-1][2] = j
                else:
                    clusters.append([j, pj, j])
            for j0, p0, j1 in clusters:
                lab = str(j0) if j0 == j1 else f"{j0}–{j1}"
                out.add(T(lab, 12, ROSE, BOLD).move_to(p0 + np.array([0.12 + 0.1 * (j0 != j1), -0.2, 0])))
            for j, lj in enumerate(pts):
                yj = A(lj)
                out.add(Dot(c2p(lj, yj), radius=0.06, color=ROSE))
                if j + 1 < len(pts):
                    out.add(Line(c2p(lj, yj), c2p(pts[j + 1], target), color=ROSE, stroke_width=1.6))
                    out.add(DashedLine(c2p(pts[j + 1], target), c2p(pts[j + 1], A(pts[j + 1])), color=ROSE,
                                       stroke_width=1.2, dash_length=0.05))
            msg = (f"{status} after {len(pts) - 1} steps, λ = {pts[-1]:.3f}" if status == "converged"
                   else f"iterate {len(pts) - 1}: λ = {pts[-1]:.2f} on the flat piece, slope 0")
            out.add(M(msg, 14, ROSE, BOLD).move_to([cx, -3.0, 0]))
        notes = VGroup(
            M(f"Box clamps as in the stress driver: A(λ) is monotone and piecewise linear, flat above λ ≈ {0.9 / s1.min():.2f}.", 14, MUTED),
            M("The stress driver accepts this saturated state once all points are clamped; the compliance driver throws on a zero slope.", 14, MUTED),
        ).arrange(DOWN, buff=0.08).move_to([0, -3.6, 0])
        self.add(head, out, notes)


class FastMarchingSets(Scene):
    """First-order fast marching from a circular interface on a 17 x 12 node grid:
    accepted (frozen), trial (heap) and far nodes; then the narrow band and mines."""

    def construct(self):
        self.camera.background_color = BG
        nx, ny = 17, 12
        xs, ys = np.arange(nx, dtype=float), np.arange(ny, dtype=float)
        X, Y = np.meshgrid(xs, ys)
        phi = np.hypot(X - 7.4, Y - 5.6) - 3.1
        d, snaps = LG.fast_marching(phi, record=True)
        head = header(
            "Fast marching: freeze the smallest trial distance, repeat",
            "Frozen (dark) · trial in the heap (orange) · far (grey); distances grow outward from Γ in order",
        )
        sp = 0.46
        org = np.array([-6.3, -2.85, 0])
        to_s = lambda x, y: org + np.array([x * sp, y * sp, 0])
        grid = VGroup()
        for i in range(nx):
            grid.add(Line(to_s(i, 0), to_s(i, ny - 1), color=GRID, stroke_width=0.8))
        for j in range(ny):
            grid.add(Line(to_s(0, j), to_s(nx - 1, j), color=GRID, stroke_width=0.8))
        fs = np.linspace(0, 2 * np.pi, 200)
        circ = VMobject().set_points_as_corners([to_s(7.4 + 3.1 * np.cos(t), 5.6 + 3.1 * np.sin(t)) for t in fs]).set_stroke(ROSE, 3.5)
        k_tr = ValueTracker(0)
        panel = rounded_panel([4.45, -0.4, 0], 4.6, 5.4)

        def state():
            k = int(round(k_tr.get_value()))
            acc, tri, dd = snaps[min(k, len(snaps) - 1)]
            g = VGroup()
            for j in range(ny):
                for i in range(nx):
                    if acc[j, i]:
                        g.add(Dot(to_s(i, j), radius=0.085, color=INK))
                    elif tri[j, i]:
                        g.add(Dot(to_s(i, j), radius=0.095, color=ORANGE))
                    else:
                        g.add(Dot(to_s(i, j), radius=0.06, color="#CBD5E1"))
            # heap readout
            trial = sorted([(dd[j, i], i, j) for j in range(ny) for i in range(nx) if tri[j, i]])[:6]
            rows = VGroup(T("heap (smallest first)", 16, INK, BOLD))
            for v, i, j in trial:
                rows.add(T(f"node ({i:2d},{j:2d})   d = {v:.2f}", 14, ORANGE))
            if not trial:
                rows.add(T("empty: every node is frozen", 14, MUTED))
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to([4.45, 0.55, 0])
            nacc = int(acc.sum())
            g.add(rows)
            g.add(T(f"frozen: {nacc}   trial: {int(tri.sum())}   far: {nx * ny - nacc - int(tri.sum())}", 15, INK).move_to([4.45, -1.6, 0]))
            return g

        st = always_redraw(state)
        why = VGroup(
            T("Why the order is safe:", 15, INK, BOLD),
            T("a node's distance depends only on", 14, MUTED),
            T("smaller distances (upwind), so the", 14, MUTED),
            T("smallest trial value can never change.", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([4.45, -2.55, 0])
        self.add(head, panel, grid, circ, st, why)
        self.wait(4.5)
        self.play(k_tr.animate.set_value(len(snaps) - 1), run_time=10, rate_func=linear)
        self.wait(1.5)
        # narrow band and mines (narrow band of 4 cells here; the drivers default to 6)
        bw = 4
        band = VGroup()
        for j in range(ny):
            for i in range(nx):
                a = abs(d[j, i])
                if a < bw:
                    col = PURPLE if a > bw - 1 else BLUE
                    band.add(Square(side_length=sp * 0.9, fill_color=col, fill_opacity=0.22 if a <= bw - 1 else 0.45,
                                    stroke_width=0).move_to(to_s(i, j)))
        mines_lab = VGroup(
            T("Narrow band |φ| < 4 (blue)", 15, BLUE, BOLD),
            T("Mines: n − 1 < |φ| < n  (n = narrow_band_cells)", 14, PURPLE, BOLD),
            T("(purple). If transport brings |φ| < 1", 14, MUTED),
            T("at a mine, the field is reinitialized.", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        if mines_lab.width > 4.2:  # keep the block inside the 4.6-wide panel
            mines_lab.scale_to_fit_width(4.2)
        mines_lab.move_to([4.45, -2.4, 0])
        self.play(FadeOut(why), run_time=0.5)
        self.play(FadeIn(band), FadeIn(mines_lab), run_time=1.0)
        self.wait(10.0)


class VelocityExtension(Scene):
    def construct(self):
        self.camera.background_color = BG
        n = 161
        xs = np.linspace(-10, 10, n)
        X, Y = np.meshgrid(xs, xs)
        R0 = 5.0
        r = np.hypot(X, Y)
        th = np.arctan2(Y, X)
        phi = R0 - r
        Vb = lambda t: np.cos(3 * t) + 0.4 * np.sin(t)
        ext = Vb(th)
        # inverse-squared-distance smoothing of 120 boundary samples within radius 3
        tb = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        bx, by, bv = R0 * np.cos(tb), R0 * np.sin(tb), Vb(tb)
        num = np.zeros_like(X)
        den = np.zeros_like(X)
        for x0, y0, v0 in zip(bx, by, bv):
            d2 = (X - x0) ** 2 + (Y - y0) ** 2
            w = np.where(d2 < 9.0, 1.0 / np.maximum(d2, 1e-6), 0.0)
            num += w * v0
            den += w
        idw = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        band = (np.abs(phi) < 2.5) & (den > 0)
        h = xs[1] - xs[0]
        dev = []
        for V in (ext, np.nan_to_num(idw)):
            row = []
            for dt in (0.1, 0.05):
                phi1 = phi + dt * V * LG.central_grad_norm(phi, h)
                G = LG.central_grad_norm(phi1, h)
                row.append(np.abs(G - 1)[band & (r > 3.0) & (r < 7.0)].max())
            dev.append(row)
        self.dev = dev
        head = header(
            "Velocity extension: keep V constant along the normals",
            "Boundary speed V(θ) = cos 3θ + 0.4 sin θ on a circle of radius 5, extended into a band of half-width 2.5",
        )
        cols = ["#B91C1C", "#FCA5A5", "#F8FAFC", "#93C5FD", "#1D4ED8"]
        S = 3.5
        out = Group()
        for k, (V, ttl, sub) in enumerate([(ext, "extension along normals", "∇V · ∇φ = 0"),
                                           (idw, "inverse-distance smoothing", "weights 1/r², radius 3")]):
            cx = -4.6 + 4.6 * k
            Vm = np.where(band, V, np.nan)
            f = np.nan_to_num(Vm, nan=0.0)
            im = cmap_image(f, -1.4, 1.4, cols)
            mask = np.where(band, 1.0, 0.0)
            # white outside the band
            rgb = np.array(im.pixel_array, dtype=float)
            rgb[..., :3] = rgb[..., :3] * mask[::-1, :, None] + 255 * (1 - mask[::-1, :, None])
            im = ImageMobject(rgb.astype(np.uint8)).stretch_to_fit_width(S).stretch_to_fit_height(S).move_to([cx, 0.05, 0])
            to_s = lambda p, cx=cx: np.array([cx + p[0] / 20 * S, 0.05 + p[1] / 20 * S, 0])
            out.add(im, Rectangle(width=S, height=S, stroke_color=AXIS, stroke_width=1.0).move_to(im))
            out.add(VMobject().set_points_as_corners([to_s((R0 * np.cos(t), R0 * np.sin(t))) for t in np.linspace(0, 2 * np.pi, 200)]).set_stroke(INK, 2.5))
            for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                out.add(DashedLine(to_s((2.5 * np.cos(t), 2.5 * np.sin(t))), to_s((7.5 * np.cos(t), 7.5 * np.sin(t))),
                                   color=MUTED, stroke_width=1.0, dash_length=0.05))
            out.add(T(ttl, 17, INK, BOLD).move_to([cx, 2.2, 0]))
            out.add(M(sub, 14, MUTED).move_to([cx, 1.92, 0]))
            out.add(M(f"max ||∇φ| − 1| after one step:", 14, ROSE if k else TEAL, BOLD).move_to([cx, -1.9, 0]))
            out.add(M(f"Δt = 0.1: {dev[k][0]:.4f}    Δt = 0.05: {dev[k][1]:.4f}", 14, ROSE if k else TEAL, BOLD).move_to([cx, -2.2, 0]))
        # right: V along one normal line
        t0 = 0.35
        c2p, axes = make_plot_axes(origin=(2.75, -1.55), width=3.6, height=3.0, xlim=(2.5, 7.5), ylim=(-0.2, 1.5),
                                   xticks=[2.5, 5, 7.5], yticks=[0, 0.5, 1.0, 1.5], x_label="distance from centre",
                                   y_label="V along θ = 0.35", tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.55)
        rr = np.linspace(2.5, 7.5, 200)
        Vext = np.full_like(rr, Vb(t0))
        Vidw = []
        for rv in rr:
            x0, y0 = rv * np.cos(t0), rv * np.sin(t0)
            d2 = (bx - x0) ** 2 + (by - y0) ** 2
            w = np.where(d2 < 9.0, 1 / np.maximum(d2, 1e-6), 0)
            Vidw.append((w * bv).sum() / w.sum() if w.sum() > 0 else np.nan)
        Vidw = np.array(Vidw)
        ok = ~np.isnan(Vidw)
        out.add(axes)
        out.add(VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(rr, Vext)]).set_stroke(TEAL, 3.5))
        out.add(VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(rr[ok], Vidw[ok])]).set_stroke(ROSE, 3.5))
        out.add(DashedLine(c2p(5, -0.2), c2p(5, 1.5), color=INK, stroke_width=1.5, dash_length=0.06))
        out.add(T("Γ", 14, INK).move_to(c2p(5.2, 1.4)))
        out.add(VGroup(legend_row("along normals", TEAL), legend_row("inverse distance", ROSE)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([4.6, 2.0, 0]))
        cb_im = cmap_image(np.linspace(-1.4, 1.4, 64)[None, :].repeat(3, 0), -1.4, 1.4, cols).stretch_to_fit_width(3.0).stretch_to_fit_height(0.16).move_to([-2.3, -2.75, 0])
        out.add(cb_im, T("−1.4", 12, MUTED).next_to(cb_im, LEFT, buff=0.08), T("1.4", 12, MUTED).next_to(cb_im, RIGHT, buff=0.08),
                M("V", 13, INK).next_to(cb_im, UP, buff=0.04))
        notes = VGroup(
            M("If V is constant along each normal, ∇V ⟂ ∇φ, and φ + Δt V|∇φ| keeps |∇φ| = 1 up to O(Δt²) (only a tangential term remains).", 14, MUTED),
            M("Smoothing by distance also varies V along the normal, so ∂V/∂n ≠ 0 changes |∇φ| at first order and bends the level sets.", 14, MUTED),
        ).arrange(DOWN, buff=0.08).move_to([0, -3.3, 0])
        self.add(head, out, notes)


# ---------------------------------------------------------------------------
# Topological derivative versus strain energy density on a solid cantilever
# ---------------------------------------------------------------------------


class TopologicalIndicator(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Where a new hole costs least",
            "Fully solid 40 × 20 cantilever (left edge clamped, load at mid right edge), plane stress, ν = 0.3, E = 1",
        )
        nx, ny, nu = 40, 20, 0.3
        from topopt_simp import stresses  # TopOpt.jl PointLoadCantilever (E = 1, ν = 0.3, unit load)

        sig, comp = stresses(np.ones((ny, nx)), nx, ny, emin=1e-3, penal=3.0)
        sig = sig[::-1]  # row 0 = bottom, as in the rest of this scene
        sxx, syy, sxy = sig[..., 0], sig[..., 1], sig[..., 2]
        ss = sxx ** 2 + syy ** 2 + 2 * sxy ** 2
        tr = sxx + syy
        DT = np.pi * (4 * ss - tr ** 2)  # E = 1
        w = 0.5 * ((1 + nu) * ss - nu * tr ** 2)  # strain energy density, E = 1
        cols = ["#F8FAFC", "#FDE68A", "#F97316", "#7F1D1D"]
        W = 5.6
        mobs = Group()
        for cx, fld, ttl, sub in [
            (-3.45, DT, "Topological derivative D<sub>T</sub> = π(4σ:σ − (tr σ)²)/E",
             "compliance increase per unit r² (small traction-free hole)"),
            (3.45, w, "Strain energy density w = ((1+ν)σ:σ − ν(tr σ)²)/(2E)",
             "the pointwise compliance shape sensitivity used by OpenLSTO"),
        ]:
            mobs.add(rounded_panel([cx, -0.12, 0], 6.6, 4.2))
            mobs.add(M(ttl, 15, INK, BOLD).move_to([cx, 1.7, 0]))
            mobs.add(T(sub, 13, MUTED).move_to([cx, 1.32, 0]))
            lv = np.log10(np.maximum(fld, 1e-12) / fld.max())
            im = cmap_image(lv, -3, 0, cols, nearest=True)
            im.stretch_to_fit_width(W).stretch_to_fit_height(W / 2).move_to([cx, -0.3, 0])
            mobs.add(im, Rectangle(width=W, height=W / 2, stroke_color=AXIS, stroke_width=1.2).move_to(im))
            k = np.argsort(fld.ravel())[:40]
            jj, ii = np.unravel_index(k, fld.shape)
            for i, j in zip(ii, jj):
                p = im.get_corner(DL) + np.array([(i + 0.5) * W / nx, (j + 0.5) * W / 2 / ny, 0])
                mobs.add(Circle(0.045, stroke_color=BLUE, stroke_width=1.6).move_to(p))
        ratio = DT / w
        key = Group()
        for lab, c in [("10⁻³ max", cols[0]), ("10⁻² ", cols[1]), ("10⁻¹", cols[2]), ("max", cols[3])]:
            sq = Square(0.16, fill_color=c, fill_opacity=1, stroke_color=AXIS, stroke_width=0.8)
            key.add(VGroup(sq, T(lab, 12, MUTED).next_to(sq, RIGHT, buff=0.06)))
        key.add(VGroup(Circle(0.06, stroke_color=BLUE, stroke_width=1.8), T("40 lowest cells", 12, MUTED)).arrange(RIGHT, buff=0.08))
        key.arrange(RIGHT, buff=0.3).move_to([0, -2.6, 0])
        foot = M(f"Both are smallest at the free-end corners and low along the neutral axis; "
                 f"D<sub>T</sub>/w ∈ [{ratio.min():.2f}, {ratio.max():.2f}] here, exactly 6π for ν = 1/3.", 14, MUTED).move_to([0, -3.3, 0])
        self.add(head, mobs, key, foot)


# ---------------------------------------------------------------------------
# Hole nucleation from a full block (computed with ../12d-connections/parity_data/parity2.jl)
# ---------------------------------------------------------------------------

PD12D = Path(__file__).resolve().parents[1] / "12d-connections" / "parity_data"


class NucleationFilmstrip(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "From a solid block: with and without hole nucleation",
            "Shared OpenLSTO-mapping driver on the 40 × 20 cantilever, no initial holes, area target 0.5",
        )
        ks = [10, 30, 60, 100]
        xs = [-5.0, -1.67, 1.67, 5.0]
        W = 3.05
        mobs = Group()
        summ = {}
        p = PD12D / "summary3.txt"
        for line in p.read_text().splitlines():
            if line.startswith("block_"):
                tok = line.split()
                import re
                summ[tok[0]] = dict(re.findall(r"([A-Za-z_]+)=\s*([-+0-9.eE]+)", line))
        for row, (tag, ttl, y) in enumerate([("nohn", "hole_nucleation = false", 1.0),
                                             ("hn", "hole_nucleation = true", -1.85)]):
            mobs.add(rounded_panel([0, y - 0.1, 0], 13.6, 2.55))
            r = summ[f"block_{tag}"]
            mobs.add(M(f"<b>{ttl}</b>   after 100 iterations: area {float(r['area']):.3f}, compliance {float(r['own_obj']):.2f}",
                       15, INK).move_to([0, y + 0.92, 0]))
            for k, cx in zip(ks, xs):
                a = np.loadtxt(PD12D / f"block_{tag}_alpha_it{k}.csv").reshape(20, 40)
                im = cmap_image(a, 0, 1, ["#F8FAFC", "#1E293B"], nearest=True)
                im.stretch_to_fit_width(W).stretch_to_fit_height(W / 2).move_to([cx, y - 0.12, 0])
                mobs.add(im, Rectangle(width=W, height=W / 2, stroke_color=AXIS, stroke_width=1).move_to(im))
                mobs.add(T(f"iteration {k}: area {a.mean():.3f}", 12, MUTED).next_to(im, DOWN, buff=0.06))
        foot = VGroup(
            T("Without nucleation only existing boundaries move; the interior hole at iteration 100 forms when material closes across the left notch.", 12, MUTED),
            T("Nucleation runs only after iteration 5 and while the area exceeds 1.05 × target.", 12, MUTED),
        ).arrange(DOWN, buff=0.06).move_to([0, -3.6, 0])
        self.add(head, mobs, foot)


class WenoUpwindStencilStatic(Storyboard, WenoUpwindStencil):
    story_cols = 2
    story_font_floor = 24


class IterationLoop(Scene):
    """One boundary-evolution iteration as a closed loop (replaces the tall Mermaid column)."""

    def construct(self):
        self.camera.background_color = BG
        head = header("One boundary-evolution iteration", "OpenLSTO-style driver: analyze on the cut cells, then move the zero contour")
        steps = [
            ("φ on\nthe grid", "signed distance", BLUE, False),
            ("marching\nsquares", "boundary points,\nL<sub>j</sub> and α<sub>e</sub>", BLUE, False),
            ("FEA +\nadjoint", "on the area\nfractions α<sub>e</sub>", BLUE, False),
            ("sensitivity\nmapping", "Gauss points\n→ boundary points", BLUE, False),
            ("velocity\nsubproblem", "V<sub>n</sub> at the\nboundary points", ORANGE, False),
            ("hole\nnucleation", "optional; OpenLSTO\nmapping", AXIS, True),
            ("extend V<sub>n</sub>\nto the band", "fast marching", BLUE, False),
            ("upwind\nWENO", "transport of φ", BLUE, False),
            ("reinitialize\nφ", "when triggered or\nevery 20 steps", BLUE, False),
        ]
        W, H = 2.35, 1.85
        pos = snake_positions(len(steps), 5, x_span=11.0, y_top=1.3, row_gap=2.85)
        boxes = []
        for (t, b, c, opt), p in zip(steps, pos):
            boxes.append(step_box(t, b, color=c, width=W, height=H, optional=opt, title_size=21, body_size=18).move_to(p))
        hw, hh = W / 2, H / 2
        arrows = VGroup()
        for i in range(len(steps) - 1):
            a, b = pos[i], pos[i + 1]
            if abs(a[1] - b[1]) < 1e-6:
                s = 1 if b[0] > a[0] else -1
                arrows.add(flow_arrow(a + [s * hw, 0, 0], b - [s * hw, 0, 0]))
            else:
                arrows.add(flow_arrow(a - [0, hh, 0], b + [0, hh, 0]))
        last, first = pos[-1], pos[0]
        arrows.add(elbow_arrow([last - [hw, 0, 0], [first[0], last[1], 0], first - [0, hh, 0]],
                               label="next iteration", label_at=1))
        note = M("dashed: optional step", 18, AXIS).move_to([0, -3.0, 0])
        self.add(head, *boxes, arrows, note)
