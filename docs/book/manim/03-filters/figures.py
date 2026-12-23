"""Manim figures for Chapter 7, "Filters and Projections"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def smooth3x3(field, radius=1):
    arr = np.asarray(field, dtype=float)
    rows, cols = arr.shape
    out = np.zeros_like(arr)
    for r in range(rows):
        for c in range(cols):
            vals = []
            for rr in range(max(0, r - radius), min(rows, r + radius + 1)):
                for cc in range(max(0, c - radius), min(cols, c + radius + 1)):
                    vals.append(arr[rr, cc])
            out[r, c] = float(np.mean(vals))
    return out


def icon_grid(field, center, cell=0.21, spacing=0.24, color_func=density_color, stroke_width=0.9):
    return cell_squares(field, center, cell, spacing, color_func=color_func, stroke_width=stroke_width)


# ---------------------------------------------------------------------------
# 1. Checkerboards and mesh dependence
# ---------------------------------------------------------------------------


class Checkerboard(Scene):
    """Computed half-MBB designs (NumPy SIMP reference): no filter vs density filter."""

    def construct(self):
        self.camera.background_color = BG
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
        from simp88 import simp, halfmbb_bc

        runs = [
            ("No filter, 60 × 20", dict(nelx=60, nely=20, rmin=1.0, filt="none"), ROSE),
            ("Density filter r = 1.5h, 60 × 20", dict(nelx=60, nely=20, rmin=1.5, filt="density"), GREEN),
            ("No filter, 120 × 40", dict(nelx=120, nely=40, rmin=1.0, filt="none"), ROSE),
        ]
        head = header(
            "Checkerboards are a discretization artifact",
            "Half MBB beam, volume fraction 0.5, p = 3: the filter changes the optimization problem, not just the picture",
        )
        out = Group()
        xs = [-4.75, 0.0, 4.75]
        for cx, (title, kw, col) in zip(xs, runs):
            snaps, comps = simp(volfrac=0.5, penal=3.0, bc=halfmbb_bc, maxit=200, record_every=1000, tol=0.01, **kw)
            x = snaps[-1][1]
            out.add(rounded_panel([cx, 0.1, 0], 4.5, 3.6))
            out.add(T(title, 16, col, BOLD).move_to([cx, 1.5, 0]))
            lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
            hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
            sc = max(1, 480 // x.shape[1])
            rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
            im = ImageMobject(np.kron(rgb, np.ones((sc, sc, 1))).astype(np.uint8))
            im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            im.set_width(4.0).move_to([cx, 0.0, 0])
            out.add(im, Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(im))
            out.add(T(f"c = {comps[-1]:.0f}", 14, MUTED).move_to([cx, -1.0, 0]))
        # inset: two elements touching at a corner
        g = VGroup()
        cxi, cyi, a = -5.2, -2.6, 0.5
        g.add(Square(a, fill_color="#1E293B", fill_opacity=1, stroke_color=INK).move_to([cxi - a / 2, cyi + a / 2, 0]))
        g.add(Square(a, fill_color="#1E293B", fill_opacity=1, stroke_color=INK).move_to([cxi + a / 2, cyi - a / 2, 0]))
        g.add(Square(a, fill_color=PANEL, fill_opacity=1, stroke_color=AXIS).move_to([cxi + a / 2, cyi + a / 2, 0]))
        g.add(Square(a, fill_color=PANEL, fill_opacity=1, stroke_color=AXIS).move_to([cxi - a / 2, cyi - a / 2, 0]))
        g.add(Dot([cxi, cyi, 0], color=ROSE, radius=0.07))
        txt = VGroup(
            T("Why: two bilinear elements that touch only at a corner transmit load through one node.", 14, INK),
            T("The element model overestimates that connection's stiffness, so the optimizer exploits it.", 14, INK),
            T("Without a filter, refining the mesh only produces finer checkerboards and thinner members.", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to([0.55, -2.6, 0])
        self.add(head, out, g, txt)


# ---------------------------------------------------------------------------
# 2. Density filter kernel
# ---------------------------------------------------------------------------


class DensityFilterKernel(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("The density filter uses a linear hat kernel")

        left_panel = rounded_panel([-2.65, -0.35, 0], 7.00, 4.65)
        right_panel = rounded_panel([3.95, -0.35, 0], 5.60, 4.65)

        cx, cy = -2.75, -0.50
        rows, cols = 5, 7
        spacing = 0.60
        cell_size = 0.52
        grid = VGroup()
        r_min = 2.15
        for r in range(rows):
            for c in range(cols):
                x = cx + (c - 3) * spacing
                y = cy + (2 - r) * spacing
                dist = np.hypot(c - 3, r - 2)
                w = max(0.0, r_min - dist)
                is_center = (r == 2 and c == 3)
                sq = Square(
                    side_length=cell_size,
                    fill_color="#FEF3C7" if is_center else "#EFF6FF",
                    fill_opacity=1,
                    stroke_color=AMBER_HL if is_center else "#93C5FD",
                    stroke_width=2.4 if is_center else 1.2,
                ).move_to([x, y, 0])
                grid.add(sq)
                if is_center:
                    grid.add(T("i", 22, AMBER, BOLD).move_to([x, y, 0]))
                elif w > 0:
                    radius = 0.045 + 0.105 * (w / r_min)
                    dot = Dot([x, y, 0], radius=radius, color=BLUE, fill_opacity=0.82).set_stroke(BG, width=0.8)
                    grid.add(dot)
        radius_scene = r_min * spacing
        circle = DashedVMobject(
            Circle(radius=radius_scene, color=BLUE, stroke_width=3.0).move_to([cx, cy, 0]),
            num_dashes=48,
            dashed_ratio=0.6,
            color=BLUE,
        )
        grid.add(circle)
        angle = 0.55
        edge = np.array([cx + radius_scene * np.cos(angle), cy + radius_scene * np.sin(angle), 0])
        grid.add(Line([cx, cy, 0], edge, color=BLUE, stroke_width=2.2))
        grid.add(
            M("r<sub>min</sub>", 20, BLUE, BOLD)
            .next_to(edge, UR, buff=0.10)
            .add_background_rectangle(color=BG, opacity=0.85, buff=0.02)
        )

        left_title = T("Neighborhood and weights", 23, INK, BOLD).move_to([-2.65, 1.52, 0])

        right_title = T("Linear hat kernel", 23, INK, BOLD).move_to([3.95, 1.52, 0])
        c2p, axes = make_plot_axes(
            origin=(2.05, -1.55),
            width=4.20,
            height=2.55,
            xlim=(0, 1.25),
            ylim=(0, 1.05),
            xticks=[0, 0.5, 1.0],
            yticks=[0, 0.5, 1.0],
            x_label="distance / r<sub>min</sub>",
            y_label="weight",
            label_font=18,
            tick_font=14,
            x_label_buff=0.48,
            y_label_buff=0.75,
        )
        shade = Polygon(
            c2p(0, 0),
            c2p(0, 1),
            c2p(1, 0),
            fill_color=BLUE,
            fill_opacity=0.12,
            stroke_width=0,
        )
        left_edge = Line(c2p(0, 0), c2p(0, 1), color=BLUE, stroke_width=4.0)
        slope = Line(c2p(0, 1), c2p(1, 0), color=BLUE, stroke_width=4.0)
        zero_tail = Line(c2p(1, 0), c2p(1.25, 0), color=BLUE, stroke_width=4.0)
        drop = DashedLine(c2p(1, 0), c2p(1, 1), color=MUTED, stroke_width=2.0, dash_length=0.06)
        drop_label = M("r<sub>min</sub>", 17, MUTED, BOLD).next_to(c2p(1, 0.55), RIGHT, buff=0.10)
        peak = Dot(c2p(0, 1), color=BLUE, radius=0.07)

        self.add(
            head,
            left_panel,
            right_panel,
            left_title,
            grid,
            right_title,
            axes,
            shade,
            left_edge,
            slope,
            zero_tail,
            drop,
            drop_label,
            peak,
        )


# ---------------------------------------------------------------------------
# 3. Two-stage density filter operator P = B A (animation)
# ---------------------------------------------------------------------------


class TwoStageOperator(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "The two-stage density filter operator  P = B A",
            "Stage A averages incident cells at nodes; stage B averages neighboring nodes at each cell",
        )
        self.play(FadeIn(head), run_time=0.6)

        spacing = 0.85
        cell_size = 0.85
        grid_cy = -0.45
        raw = np.zeros((3, 4))
        raw[1, 1] = 1.0

        node_vals = np.zeros((4, 5))
        for j in range(4):
            for i in range(5):
                incident = []
                for r in range(3):
                    for c in range(4):
                        if c <= i <= c + 1 and r <= j <= r + 1:
                            incident.append(raw[r, c])
                node_vals[j, i] = np.mean(incident) if incident else 0.0

        r_min = 1.55
        filtered = np.zeros((3, 4))
        for r in range(3):
            for c in range(4):
                cx_rs = c + 0.5
                cy_rs = r + 0.5
                num = 0.0
                den = 0.0
                for j in range(4):
                    for i in range(5):
                        d = np.hypot(i - cx_rs, j - cy_rs)
                        w = max(0.0, r_min - d)
                        if w > 0:
                            num += w * node_vals[j, i]
                            den += w
                filtered[r, c] = num / den if den > 0 else 0.0

        # Act 1: raw cells.
        act1 = VGroup()
        act1.add(T("1 · Raw cells", 32, BLUE, BOLD).move_to([0, 1.95, 0]))
        act1.add(cell_squares(raw, [0, grid_cy], cell_size, spacing, stroke_width=1.2))
        act1.add(T("one solid cell  (ρ = 1)", 24, MUTED).move_to([0, -2.15, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.4)

        # Act 2: nodes after stage A.
        act2 = VGroup()
        act2.add(T("2 · Stage A: cell → node", 32, BLUE, BOLD).move_to([0, 1.95, 0]))
        lattice = VGroup()
        for i in range(5):
            x = (i - 2) * spacing
            lattice.add(
                Line([x, grid_cy - 1.5 * spacing, 0], [x, grid_cy + 1.5 * spacing, 0], color=GRID, stroke_width=1.2)
            )
        for j in range(4):
            y = grid_cy + (1.5 - j) * spacing
            lattice.add(Line([-2 * spacing, y, 0], [2 * spacing, y, 0], color=GRID, stroke_width=1.2))
        act2.add(lattice)
        for j in range(4):
            for i in range(5):
                x = (i - 2) * spacing
                y = grid_cy + (1.5 - j) * spacing
                val = node_vals[j, i]
                if val > 0:
                    dot = Dot([x, y, 0], radius=0.14, color=BLUE, fill_opacity=0.9).set_stroke(BG, width=1.2)
                    act2.add(dot)
                    act2.add(T(f"{val:.2f}", 21, BLUE, BOLD).next_to(dot, UR, buff=0.05))
                else:
                    act2.add(Dot([x, y, 0], radius=0.055, color=AXIS, fill_opacity=0.7))
        act2.add(T("average incident cells at each node", 24, MUTED).move_to([0, -2.55, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.4)

        # Act 3: filtered cells after stage B.
        act3 = VGroup()
        act3.add(T("3 · Stage B: node → cell", 32, BLUE, BOLD).move_to([0, 1.95, 0]))
        max_val = filtered.max()

        def filt_color(v):
            return soft_blue_color(v / max_val if max_val > 0 else 0.0)

        act3.add(
            cell_squares(filtered, [0, grid_cy], cell_size, spacing, color_func=filt_color, stroke_width=1.2)
        )
        act3.add(M("Filtered field   ρ̃ = B A ρ", 28, INK, BOLD).move_to([0, -2.15, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.45)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 4. Density filter versus sensitivity filter (animation)
# ---------------------------------------------------------------------------


class DensityVsSensitivity(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Density filter versus sensitivity filter",
            "The density filter smooths the field used by physics; the sensitivity filter smooths only the search direction",
        )
        self.play(FadeIn(head), run_time=0.6)

        raw = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
        filtered = smooth3x3(raw, 1)
        grad = np.array([[0.1, 0.9, 0.2, 0.8], [0.9, 0.2, 0.8, 0.1], [0.2, 0.8, 0.1, 0.9]])
        grad_smooth = smooth3x3(grad, 1)

        cell = 0.54
        spacing = 0.62

        # Act 1: density filter.
        act1 = VGroup()
        act1.add(T("Density filter", 32, BLUE, BOLD).move_to([0, 1.95, 0]))
        act1.add(icon_grid(raw, [-2.6, -0.15], cell, spacing))
        act1.add(icon_grid(filtered, [2.6, -0.15], cell, spacing))
        act1.add(arrow([-1.15, -0.15, 0], [1.15, -0.15, 0], color=BLUE, stroke_width=4.0, tip_length=0.16))
        act1.add(M("P", 24, BLUE, BOLD).next_to([0, -0.15, 0], UP, buff=0.12))
        act1.add(M("raw design  ρ", 22, MUTED).move_to([-2.6, -1.55, 0]))
        act1.add(M("filtered  ρ̃", 22, MUTED).move_to([2.6, -1.55, 0]))
        act1.add(T("Stiffness and volume use the filtered field.", 25, INK).move_to([0, -2.45, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.4)

        # Act 2: sensitivity filter.
        act2 = VGroup()
        act2.add(T("Sensitivity filter", 32, ORANGE, BOLD).move_to([0, 1.95, 0]))
        act2.add(icon_grid(grad, [-2.6, -0.15], cell, spacing))
        act2.add(icon_grid(grad_smooth, [2.6, -0.15], cell, spacing))
        act2.add(arrow([-1.15, -0.15, 0], [1.15, -0.15, 0], color=ORANGE, stroke_width=4.0, tip_length=0.16))
        act2.add(M("P", 24, ORANGE, BOLD).next_to([0, -0.15, 0], UP, buff=0.12))
        act2.add(T("raw gradient", 22, MUTED).move_to([-2.6, -1.55, 0]))
        act2.add(T("smoothed gradient", 22, MUTED).move_to([2.6, -1.55, 0]))
        act2.add(T("Design and physics stay unchanged.", 25, INK).move_to([0, -2.45, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.45)
        self.wait(2.4)

        # Act 3: concise summary.
        act3 = VGroup()
        left_bg = rounded_panel([-3.45, 0.1, 0], 6.1, 3.4, fill="#EFF6FF", stroke="#BFDBFE", radius=0.18)
        right_bg = rounded_panel([3.45, 0.1, 0], 6.1, 3.4, fill=AMBER_BG, stroke=AMBER_STROKE, radius=0.18)
        left = VGroup(
            T("Density filter", 28, BLUE, BOLD),
            T("smooths the analyzed field", 23, INK),
            T("true objective chain rule", 23, MUTED),
        ).arrange(DOWN, buff=0.26)
        left.move_to([-3.45, 0.1, 0])
        right = VGroup(
            T("Sensitivity filter", 28, ORANGE, BOLD),
            T("smooths only the gradient", 23, INK),
            T("heuristic search direction", 23, MUTED),
        ).arrange(DOWN, buff=0.26)
        right.move_to([3.45, 0.1, 0])
        act3.add(left_bg, right_bg, left, right)
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.45)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 5. Projection maps: exponential Heaviside and sigmoid
# ---------------------------------------------------------------------------


class ProjectionMaps(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Projection maps push filtered densities toward 0 or 1")

        def heaviside(x, beta):
            return 1 - np.exp(-beta * x) + x * np.exp(-beta)

        def sigmoid(x, beta):
            slope = beta + 1
            return 1 / (1 + np.exp(-slope * (x - 0.5)))

        # Left: Heaviside
        ltitle = T("Exponential Heaviside", 24, INK, BOLD).move_to([-3.25, 2.25, 0])
        c2p_l, axes_l = make_plot_axes(
            origin=(-5.45, -2.50),
            width=4.5,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="filtered density  x",
            y_label="projected density",
            label_font=19,
            tick_font=16,
            y_label_buff=0.88,
        )
        ident_l = plot_curve(c2p_l, lambda x: x, (0, 1), MUTED, stroke_width=2.6, dashed=True)
        h2 = plot_curve(c2p_l, lambda x: heaviside(x, 2), (0, 1), TEAL, stroke_width=4.0)
        h5 = plot_curve(c2p_l, lambda x: heaviside(x, 5), (0, 1), PURPLE, stroke_width=4.0)
        h10 = plot_curve(c2p_l, lambda x: heaviside(x, 10), (0, 1), ROSE, stroke_width=4.4)
        leg_l = legend_block(
            [
                legend_row(M("identity", 16.5, INK), MUTED, dashed=True, sample_width=0.34),
                legend_row(M("β = 2", 16.5, INK), TEAL, sample_width=0.34),
                legend_row(M("β = 5", 16.5, INK), PURPLE, sample_width=0.34),
                legend_row(M("β = 10", 16.5, INK), ROSE, sample_width=0.34),
            ],
            center=c2p_l(0.76, 0.27),
            buff=0.08,
        )

        # Right: Sigmoid
        rtitle = T("Sigmoid", 24, INK, BOLD).move_to([3.15, 2.25, 0])
        c2p_r, axes_r = make_plot_axes(
            origin=(1.05, -2.50),
            width=4.5,
            height=4.0,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="filtered density  x",
            y_label="projected density",
            label_font=19,
            tick_font=16,
            y_label_buff=0.88,
        )
        ident_r = plot_curve(c2p_r, lambda x: x, (0, 1), MUTED, stroke_width=2.6, dashed=True)
        s4 = plot_curve(c2p_r, lambda x: sigmoid(x, 4), (0, 1), TEAL, stroke_width=4.0)
        s8 = plot_curve(c2p_r, lambda x: sigmoid(x, 8), (0, 1), PURPLE, stroke_width=4.0)
        s16 = plot_curve(c2p_r, lambda x: sigmoid(x, 16), (0, 1), ROSE, stroke_width=4.4)
        leg_r = legend_block(
            [
                legend_row(M("identity", 16.5, INK), MUTED, dashed=True, sample_width=0.34),
                legend_row(M("β = 4", 16.5, INK), TEAL, sample_width=0.34),
                legend_row(M("β = 8", 16.5, INK), PURPLE, sample_width=0.34),
                legend_row(M("β = 16", 16.5, INK), ROSE, sample_width=0.34),
            ],
            center=c2p_r(0.24, 0.76),
            buff=0.08,
        )
        mid = Dot(c2p_r(0.5, 0.5), color=INK, radius=0.07)

        self.add(
            head,
            ltitle,
            rtitle,
            axes_l,
            axes_r,
            ident_l,
            h2,
            h5,
            h10,
            s4,
            s8,
            s16,
            leg_l,
            leg_r,
            mid,
            ident_r,
        )


# ---------------------------------------------------------------------------
# 6. Continuation on beta (animation)
# ---------------------------------------------------------------------------


class ProjectionContinuation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Continuation on β sharpens the transition band",
            "Start mild, increase β in stages, and reuse the previous solution as the starting point",
        )
        self.play(FadeIn(head), run_time=0.6)

        def sigmoid(x, beta):
            slope = beta + 1
            return 1 / (1 + np.exp(-slope * (x - 0.5)))

        rho = np.array([0.02, 0.05, 0.10, 0.18, 0.28, 0.40, 0.52, 0.63, 0.75, 0.85, 0.92, 0.96, 0.98, 0.995])
        betas = [4, 8, 16]
        colors = [TEAL, PURPLE, ROSE]
        cell_size = 0.37
        spacing = 0.41

        def build_stage(index):
            beta = betas[index]
            color = colors[index]
            values = sigmoid(rho, beta)
            n_gray = int(np.sum((values > 0.1) & (values < 0.9)))
            g = VGroup()
            g.add(M(f"β = {beta}", 34, color, BOLD).move_to([0, 2.05, 0]))
            g.add(T("filtered", 23, MUTED).move_to([-4.75, 1.18, 0]))
            g.add(cell_squares(rho.reshape(1, -1), [0, 1.18], cell_size, spacing, stroke_width=0.9))
            g.add(T("projected", 23, INK, BOLD).move_to([-4.75, 0.25, 0]))
            g.add(cell_squares(values.reshape(1, -1), [0, 0.25], cell_size, spacing, stroke_width=0.9))
            g.add(T(f"grayness = {n_gray / len(values):.0%}", 38, color, BOLD).move_to([0, -1.25, 0]))
            g.add(T(f"{n_gray} of {len(values)} cells in (0.1, 0.9)", 22, MUTED).move_to([0, -1.95, 0]))
            return g

        for index in range(3):
            stage = build_stage(index)
            if index == 0:
                self.play(FadeIn(stage, shift=UP * 0.05), run_time=0.8)
                self.wait(2.4)
            else:
                self.play(FadeOut(previous), run_time=0.35)
                self.play(FadeIn(stage, shift=UP * 0.05), run_time=0.45)
                self.wait(2.4 if index < 2 else 4.0)
            previous = stage


# ---------------------------------------------------------------------------
# 7. Robust morphology thresholds
# ---------------------------------------------------------------------------


class RobustMorphology(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Robust morphology: eroded, nominal, and dilated")

        def profile(s):
            return 0.05 + 0.75 * np.exp(-((s / 0.28) ** 2))

        eta_er, eta_nom, eta_dil = 0.60, 0.50, 0.40
        colors = {eta_er: BLUE, eta_nom: INK, eta_dil: ORANGE}
        labels = {
            eta_er: "eroded  (η = 0.60)",
            eta_nom: "nominal  (η = 0.50)",
            eta_dil: "dilated  (η = 0.40)",
        }

        ltitle = T("Filtered density along a slice", 22, INK, BOLD).move_to([-3.05, 2.05, 0])
        c2p, axes = make_plot_axes(
            origin=(-5.65, -2.20),
            width=4.9,
            height=3.35,
            xlim=(-1, 1),
            ylim=(0, 1),
            xticks=[-1, 0, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["−1", "0", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="position s",
            y_label="filtered density ρ̃",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.88,
        )
        prof = plot_curve(c2p, profile, (-1, 1), TEAL, stroke_width=4.5)

        threshold_groups = VGroup()
        for eta in [eta_er, eta_nom, eta_dil]:
            col = colors[eta]
            line = DashedLine(
                c2p(-1, eta),
                c2p(1, eta),
                color=col,
                stroke_width=2.2,
                dash_length=0.07,
                dashed_ratio=0.55,
            )
            threshold_groups.add(line)
        for eta in [eta_er, eta_nom, eta_dil]:
            if eta - 0.05 > 0:
                half = 0.28 * np.sqrt(np.log(0.75 / (eta - 0.05)))
                threshold_groups.add(Dot(c2p(-half, eta), color=colors[eta], radius=0.06))
                threshold_groups.add(Dot(c2p(half, eta), color=colors[eta], radius=0.06))

        legend = legend_block(
            [
                legend_row(M("η = 0.60  eroded", 16.5, INK), BLUE, sample_width=0.34),
                legend_row(M("η = 0.50  nominal", 16.5, INK), INK, sample_width=0.34),
                legend_row(M("η = 0.40  dilated", 16.5, INK), ORANGE, sample_width=0.34),
            ],
            center=c2p(-0.57, 0.82),
            buff=0.08,
        )

        # Right panel: thresholded solid widths.
        rpanel = rounded_panel([4.15, -0.30, 0], 5.25, 4.25)
        rtitle = T("Thresholded solid region", 22, INK, BOLD).move_to([4.15, 1.52, 0])

        bars = VGroup()
        bar_data = [
            (eta_er, 1.88, 0.72),
            (eta_nom, 2.45, -0.10),
            (eta_dil, 3.02, -0.92),
        ]
        for eta, width, y in bar_data:
            col = colors[eta]
            label = M(labels[eta], 17, col, BOLD).move_to([1.72, y + 0.30, 0], aligned_edge=LEFT)
            bar = RoundedRectangle(
                width=width,
                height=0.32,
                corner_radius=0.07,
                fill_color=col,
                fill_opacity=0.85,
                stroke_color=col,
                stroke_width=1.5,
            ).move_to([4.13, y, 0])
            bars.add(label, bar)

        self.add(
            head,
            ltitle,
            axes,
            prof,
            threshold_groups,
            legend,
            rpanel,
            rtitle,
            bars,
        )
