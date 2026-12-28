"""Manim figures for Chapter 7, "Filters and Projections"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    """Computed half-MBB designs (TopOpt.jl + 88-line OC): no filter vs density filter."""

    def construct(self):
        self.camera.background_color = BG
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
        from topopt_simp import halfmbb_bc
        from topopt_simp import simp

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


class ElementOrder(Scene):
    """Computed half-MBB designs without a filter: bilinear Q4 versus biquadratic Q9 elements."""

    def construct(self):
        self.camera.background_color = BG
        import sys as _sys
        from pathlib import Path as _P
        _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
        from topopt_simp import simp

        def checker(x):   # share of 2x2 blocks with a diagonal solid/void pattern
            b = x > 0.5
            a, bb, c, d = b[:-1, :-1], b[:-1, 1:], b[1:, :-1], b[1:, 1:]
            return float(np.mean((a == d) & (bb == c) & (a != bb)))

        runs = [
            ("Q4 (4-node bilinear), p = 3", "halfmbb", 3.0, ROSE),
            ("Q9 (9-node biquadratic), p = 2", "halfmbb_q9", 2.0, ORANGE),
            ("Q9, p = 3", "halfmbb_q9", 3.0, GREEN),
            ("Q9, p = 4", "halfmbb_q9", 4.0, GREEN),
        ]
        head = header(
            "Element order and checkerboards (no filter)",
            "Half MBB beam, 60 × 20 elements, volume fraction 0.5, 88-line OC update, computed with TopOpt.jl",
        )
        out = Group()
        pos = [(-3.45, 1.0), (3.45, 1.0), (-3.45, -2.05), (3.45, -2.05)]
        lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
        hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
        for (cx, cy), (title, bc, p, col) in zip(pos, runs):
            snaps, comps = simp(60, 20, volfrac=0.5, penal=p, rmin=1.0, filt="none", bc=bc, maxit=200,
                                record_every=1000, tol=0.01)
            x = snaps[-1][1]
            gray = float(np.mean((x > 0.1) & (x < 0.9)))
            out.add(rounded_panel([cx, cy, 0], 6.6, 2.9))
            out.add(T(title, 17, col, BOLD).move_to([cx, cy + 1.15, 0]))
            sc = max(1, 480 // x.shape[1])
            rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
            im = ImageMobject(np.kron(rgb, np.ones((sc, sc, 1))).astype(np.uint8))
            im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            im.set_height(1.75).move_to([cx, cy - 0.05, 0])
            out.add(im, Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(im))
            out.add(T(f"checkerboard blocks {100 * checker(x):.1f}%   ·   gray {100 * gray:.0f}%   ·   c = {comps[-1]:.0f}",
                      14, MUTED).move_to([cx, cy - 1.2, 0]))
        self.add(head, out)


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
            y_label_buff=0.6,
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
            TL(r"dot size = weight of each neighbour in the average for element $i$", 16, MUTED).move_to([-2.65, -2.32, 0]),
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
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.6)
        self.wait(3.6)

        # Act 3: filtered cells after stage B.
        act3 = VGroup()
        act3.add(T("3 · Stage B: node → cell", 32, BLUE, BOLD).move_to([0, 1.95, 0]))
        max_val = filtered.max()

        def filt_color(v):
            return soft_blue_color(v / max_val if max_val > 0 else 0.0)

        act3.add(
            cell_squares(filtered, [0, grid_cy - 0.25], 1.3, 1.3, color_func=filt_color, stroke_width=1.2)
        )
        for r in range(3):
            for c in range(4):
                v = filtered[r, c]
                if v > 1e-9:
                    act3.add(T(f"{v:.4g}", 19, INK if v < 0.2 else BG, BOLD).move_to(
                        [(c - 1.5) * 1.3, grid_cy - 0.25 + (1 - r) * 1.3, 0]))
        act3.add(M("Filtered field   ρ̃ = B A ρ", 28, INK, BOLD).move_to([0, -3.2, 0]))
        act3.add(M("0.25 + 4 × 0.125 + 4 × 0.0625 = 1: the filter spreads the cell's mass without losing any",
                   20, MUTED).move_to([0, -3.8, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.6)
        self.wait(8.0)  # formula plus a 20-word sentence


# ---------------------------------------------------------------------------
# 4. Density filter versus sensitivity filter (animation)
# ---------------------------------------------------------------------------


class DensityVsSensitivity(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        d = fd.density_vs_sensitivity()
        gc = fd.gradient_check()
        self.add(header("Density filter versus sensitivity filter (computed)",
                        "Half-MBB 120×40, p = 3, radius 2.5, 88-line OC: both remove checkerboards, only one has a true gradient"))
        w = 5.8
        for cx, f, t, c, it in [(-3.3, d["dens"], "density filter", d["dens_c"], d["dens_it"]),
                                (3.3, d["sens"], "sensitivity filter", d["sens_c"], d["sens_it"])]:
            self.add(framed(f, w, (cx, 1.2), scale=4))
            self.add(T(t, 20, INK, BOLD).move_to([cx, 2.45, 0]))
            self.add(T(f"compliance {c:.1f} after {it} iterations", 15, MUTED).move_to([cx, 0.1, 0]))
        # directional derivative check
        bars = [("finite difference, c(Px)", gc["fd_dens"], BLUE), ("chain rule Pᵀ∂c/∂ρ̃", gc["chain_dens"], BLUE),
                ("finite difference, c(x)", gc["fd_raw"], ORANGE), ("sensitivity-filtered vector", gc["sens"], ROSE)]
        vmax = 12
        x0, y0, bw = -1.0, -0.75, 0.42
        self.add(T("directional derivative along a random direction d (30×10 test design)", 17, INK, BOLD)
                 .move_to([0, -0.5, 0]))
        zero_x = 0.5
        scale = 3.2 / vmax
        self.add(Line([zero_x, y0 - 0.15, 0], [zero_x, y0 - 4 * 0.55 + 0.15, 0], color=AXIS, stroke_width=2))
        for k, (name, v, col) in enumerate(bars):
            y = y0 - 0.35 - k * 0.55
            rect = Rectangle(width=abs(v) * scale, height=bw, fill_color=col, fill_opacity=0.85, stroke_width=0)
            rect.move_to([zero_x + v * scale / 2, y, 0])
            self.add(rect, T(name, 15, INK).move_to([zero_x - 3.6, y, 0], aligned_edge=LEFT).shift(LEFT * 2.2))
            lab_v = T(f"{v:+.3f}", 16, col, BOLD)
            self.add(lab_v.next_to(rect, RIGHT, buff=0.1) if v > 0 else lab_v.move_to([zero_x + 0.1, y, 0], aligned_edge=LEFT))
        self.add(M("density filter: exact gradient of c(Px).  Sensitivity filter: a vector that is not the gradient of "
                   "any objective\n(here it reports a slope of "
                   f"{gc['sens']:.2f} where the true slope is {gc['fd_raw']:.2f}; cosine to the true gradient "
                   f"{gc['cos']:.2f})", 15, MUTED).move_to([0, -3.55, 0]))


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
        import filters_data as fd
        import topopt_simp

        self.camera.background_color = BG
        p = fd.projection_continuation()
        hist = p["hist"]
        nx, ny = 120, 40
        self.add(header("Continuation on β in a real run (computed)",
                        "Half-MBB 120×40, two-stage filter r<sub>min</sub> = 2.5, tanh projection, β = 1 → 2 → 4 → 8 → 16 → 32"))
        w = 6.8
        ctr = (-2.6, 1.25)
        its = [h[0] for h in hist]
        cs = [h[2] for h in hist]
        gs = [topopt_simp.grayness(h[5]) for h in hist]
        n_it = its[-1]
        c2p, ax = make_plot_axes(origin=(-5.7, -3.12), width=5.0, height=1.75, xlim=(0, n_it), ylim=(180, 260),
                                 xticks=[0, n_it // 2, n_it], yticks=[180, 220, 260],
                                 x_label="iteration", y_label="compliance (clipped at 260)", tick_font=13, label_font=15,
                                 y_label_buff=0.7)
        c2q, ax2 = make_plot_axes(origin=(1.2, -3.12), width=5.0, height=1.75, xlim=(0, n_it), ylim=(0, 1),
                                  xticks=[0, n_it // 2, n_it], yticks=[0, 0.5, 1], ytick_labels=["0", "50%", "100%"],
                                  x_label="iteration", y_label="grayness", tick_font=13, label_font=15,
                                  y_label_buff=0.7)
        self.add(ax, ax2)
        box = Rectangle(width=w, height=w / 3, color=AXIS, stroke_width=1.5).move_to([ctr[0], ctr[1], 0])
        cur = None
        tc, tg = VGroup(), VGroup()
        self.add(tc, tg)
        lab = None
        last_b = None
        for k, (it, b, c, x, xt, xp) in enumerate(hist):
            im = field_image(fd.img(xp, nx, ny), w, ctr, scale=4)
            new_lab = VGroup(M(f"β = {b:g}", 34, ROSE, BOLD), T(f"iteration {it}", 20, MUTED),
                             T(f"compliance {c:.1f}", 20, MUTED),
                             T(f"grayness {100 * gs[k]:.0f}%", 20, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
            new_lab.move_to([4.6, 1.25, 0])
            if cur is not None:
                self.remove(cur, lab)
                if cs[k - 1] <= 260 and c <= 260:
                    tc.add(Line(c2p(its[k - 1], cs[k - 1]), c2p(it, c), color=BLUE, stroke_width=3))
                tg.add(Line(c2q(its[k - 1], gs[k - 1]), c2q(it, gs[k]), color=ROSE, stroke_width=3))
            cur, lab = im, new_lab
            self.add(cur, box, lab)
            if b != last_b:
                last_b = b
                self.wait(0.5)
            else:
                self.wait(1 / 12)
        self.add(T("each rise of β gives a downward step in compliance and in grayness", 17, INK)
                 .move_to([0, -0.6, 0]))
        self.wait(5)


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


def field_image(x, width, center, scale=6, cmap="density", vmax=None):
    """ImageMobject of a (rows, cols) array. cmap: density (white->ink) or blue."""
    x = np.asarray(x, float)
    if vmax is not None:
        x = x / vmax
    if cmap == "density":
        lo, hi = np.array([0xF8, 0xFA, 0xFC], float), np.array([0x1E, 0x29, 0x3B], float)
    elif cmap == "rose":
        lo, hi = np.array([0xFF, 0xF1, 0xF2], float), np.array([0xBE, 0x12, 0x3C], float)
    else:
        lo, hi = np.array([0xEF, 0xF6, 0xFF], float), np.array([0x1D, 0x4E, 0xD8], float)
    rgb = lo + np.clip(x, 0, 1)[:, :, None] * (hi - lo)
    im = ImageMobject(np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return im.set_width(width).move_to([center[0], center[1], 0])


def framed(x, width, center, **kw):
    im = field_image(x, width, center, **kw)
    h = width * x.shape[0] / x.shape[1]
    return Group(im, Rectangle(width=width, height=h, color=AXIS, stroke_width=1.4).move_to([center[0], center[1], 0]))


class MeshDependence(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        runs = fd.mesh_dependence()
        self.add(header("Mesh dependence, and the cure (computed)",
                        "Half-MBB, volume fraction 0.5, p = 3; same domain in every column, only the mesh changes"))
        w = 4.1
        xs = [-4.45, 0.0, 4.45]
        for x0, r in zip(xs, runs):
            nx, ny = r["mesh"]
            self.add(T(f"{nx} × {ny}", 22, INK, BOLD).move_to([x0, 2.5, 0]))
            self.add(framed(r["raw"], w, (x0, 1.25), scale=max(1, 480 // nx)))
            self.add(M(f"<b>no filter</b>:  c = {r['raw_c']:.1f}", 16, ROSE).move_to([x0, 0.38, 0]))
            self.add(framed(r["filt"], w, (x0, -1.3), scale=max(1, 480 // nx)))
            self.add(M(f"<b>r<sub>min</sub> = {r['r']:g} elements</b>:  c = {r['filt_c']:.1f}", 16, GREEN)
                     .move_to([x0, -2.17, 0]))
        self.add(M("Bottom row: the radius is 1/40 of the beam length on every mesh. Without a filter each refinement "
                   "brings finer members\nand new checkerboards; with the radius fixed in physical units the layout "
                   "stays nearly the same.", 16, INK).move_to([0, -3.15, 0]))


class FilterFootprints(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        self.add(header("What one filter row and one column look like (computed)",
                        "Unit-square mesh, r<sub>min</sub> = 3. Left pair: one solid cell filtered. Right pair: a cell on the left edge"))
        n = 15
        ctr = fd.eid(7, 7, n)
        Pc = fd.classic_P(n, n, 3.0)
        Pt = fd.two_stage_P(n, n, 3.0)
        a = fd.img(Pc[:, ctr].toarray().ravel(), n, n)
        b = fd.img(Pt[:, ctr].toarray().ravel(), n, n)
        vmax = max(a.max(), b.max())
        w = 2.6
        for cx, f, t in [(-5.0, a, "classic centre-to-centre"), (-1.9, b, "TopOpt.jl two-stage P = BA")]:
            self.add(framed(f[2:13, 2:13], w, (cx, 0.95), cmap="blue", vmax=vmax, scale=20))
            self.add(T(t, 16, INK, BOLD).move_to([cx, 2.45, 0]))
            self.add(T(f"{int((f > 1e-12).sum())} cells, peak {f.max():.3f}", 15, MUTED).move_to([cx, -0.55, 0]))
        # edge cell: column (P e_j) versus row (P^T e_j)
        m = 12
        ej = fd.eid(0, 6, m)
        P = fd.two_stage_P(m, m, 3.0)
        col = fd.img(P[:, ej].toarray().ravel(), m, m)
        row = fd.img(P[ej, :].toarray().ravel(), m, m)
        vm = max(col.max(), row.max())
        for cx, f, t, s in [(1.6, col, "spike in x spread by P", "column of P"),
                            (4.9, row, "spike in ∂c/∂ρ̃ spread by Pᵀ", "row of P")]:
            self.add(framed(f[1:11, 0:10], w, (cx, 0.95), cmap="rose", vmax=vm, scale=20))
            self.add(T(t, 16, INK, BOLD).move_to([cx, 2.45, 0]))
            self.add(T(f"{s}: sum {f.sum():.3f}", 15, MUTED).move_to([cx, -0.55, 0]))
        self.add(Line([0.05, 2.6, 0], [0.05, -1.0, 0], color=GRID, stroke_width=1.5))
        self.add(M("Left pair: the two-stage operator reaches farther than the classic filter with the same r<sub>min</sub> "
                   "(here 45 versus 25 cells).", 17, INK).move_to([0, -1.6, 0]))
        self.add(M("Right pair, at the free edge: the filter row is renormalized over fewer neighbours, so the forward spread "
                   "(column)\nand the gradient pullback (row) differ. In the interior they coincide.", 17, INK)
                 .move_to([0, -2.6, 0]))


class FilterOnShapes(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        nx, ny = 40, 20
        r = 3.0
        x = np.zeros((ny, nx))
        x[9, 3:37] = 1.0              # one-element-thick bar
        x[2:8, 26:38] = 1.0           # block with sharp corners
        x[14:19, 4:16] = 1.0
        x[14:16, 16:26] = 1.0         # L-shaped corner
        P = fd.two_stage_P(nx, ny, r)
        xt = fd.img(P @ fd.flat(x), nx, ny)
        self.add(header("The filter smears thin bars and rounds corners (computed)",
                        "TopOpt.jl two-stage filter, r<sub>min</sub> = 3 on a 40×20 unit mesh"))
        w = 5.8
        self.add(framed(x, w, (-3.2, 0.6), scale=12), T("raw design ρ", 20, INK, BOLD).move_to([-3.2, 2.35, 0]))
        self.add(framed(xt, w, (3.2, 0.6), scale=12), T("filtered ρ̃ = Pρ", 20, INK, BOLD).move_to([3.2, 2.35, 0]))
        # mark the cut (column 20, rows 4..15) on both images
        for cx in (-3.2, 3.2):
            xc = cx - w / 2 + w * (20.5 / nx)
            yt, yb = 0.6 + w / 4 - w / 2 * (4 / ny), 0.6 + w / 4 - w / 2 * (16 / ny)
            self.add(DashedLine([xc, yt, 0], [xc, yb, 0], color=BLUE, stroke_width=3, dash_length=0.08))
            self.add(T("cut", 14, BLUE, BOLD).next_to([xc, yb, 0], DOWN, buff=0.04))
        # profile across the bar at column 20
        c2p, ax = make_plot_axes(origin=(-5.4, -3.4), width=5.2, height=1.6, xlim=(4, 15), ylim=(0, 1),
                                 xticks=[5, 9, 13], yticks=[0, 0.5, 1], xtick_labels=["row 5", "9", "13"],
                                 x_label=None, y_label="density", tick_font=13, label_font=15, y_label_buff=0.6)
        self.add(ax)
        rows = np.arange(4, 16)
        self.add(VMobject().set_points_as_corners([c2p(rr, x[rr, 20]) for rr in rows]).set_stroke(INK, 3))
        self.add(VMobject().set_points_as_corners([c2p(rr, xt[rr, 20]) for rr in rows]).set_stroke(BLUE, 3.5))
        band = int(((xt[:, 20] > 0.1) & (xt[:, 20] < 0.9)).sum())
        t1 = M(f"cut at column 20 (black: raw, blue: filtered);\nthe one-element bar peaks at only {xt[9, 20]:.2f}", 15, BLUE)
        t2 = M("a thin bar becomes a low gray band about 2r<sub>min</sub> wide:\nthe filter sets a minimum length "
               "scale and,\nby itself, creates gray", 15, MUTED)
        for t, y in ((t1, -2.15), (t2, -3.15)):
            t.move_to([0, y, 0])
            t.shift(RIGHT * (0.5 - t.get_left()[0]))
            self.add(t)


class FilterFrequency(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        self.add(header("A filter is a low-pass operator (computed)",
                        "A checkerboard is the highest frequency a mesh can carry; the filter removes it and keeps smooth variation"))
        # transfer functions from the actual operators (interior row, kx only)
        n = 41
        k = np.linspace(0, np.pi, 200)
        curves = []
        for name, P, col, dashed in [("TopOpt.jl, r = 1.5", fd.two_stage_P(n, n, 1.5), BLUE, False),
                                     ("TopOpt.jl, r = 3", fd.two_stage_P(n, n, 3.0), PURPLE, False),
                                     ("classic, r = 1.5", fd.classic_P(n, n, 1.5), ORANGE, True)]:
            row = fd.img(P[fd.eid(20, 20, n), :].toarray().ravel(), n, n)
            wx = row.sum(axis=0)
            offs = np.arange(n) - 20
            H = np.array([np.sum(wx * np.cos(kk * offs)) for kk in k])
            curves.append((name, H, col, dashed))
        c2p, ax = make_plot_axes(origin=(-6.2, -2.9), width=5.4, height=4.6, xlim=(0, np.pi), ylim=(-0.2, 1),
                                 xticks=[0, np.pi / 2, np.pi], yticks=[0, 0.5, 1], xtick_labels=["0", "π/2", "π"],
                                 x_label="wavenumber × element size", y_label="amplitude kept", tick_font=15,
                                 label_font=18, y_label_buff=0.7)
        self.add(ax, DashedLine(c2p(0, 0), c2p(np.pi, 0), color=GRID, stroke_width=1.5, dash_length=0.05))
        rows = []
        for name, H, col, dashed in curves:
            line = VMobject().set_points_as_corners([c2p(a, b) for a, b in zip(k, H)]).set_stroke(col, 3.5)
            self.add(DashedVMobject(line, num_dashes=40) if dashed else line)
            rows.append(legend_row(name, col, dashed=dashed, font_size=15))
        self.add(legend_block(rows, center=c2p(2.45, 0.86), buff=0.06))
        self.add(T("checkerboard", 15, ROSE, BOLD).move_to(c2p(2.75, 0.2)))
        self.add(Arrow(c2p(2.85, 0.13), c2p(3.1, 0.01), buff=0, color=ROSE, stroke_width=3, tip_length=0.1))
        # signal through P
        m = 24
        yy, xx = np.mgrid[0:m, 0:m]
        smooth = 0.5 + 0.3 * np.sin(2 * np.pi * xx / m) * np.cos(np.pi * yy / m)
        cheq = 0.2 * ((xx + yy) % 2 * 2 - 1)
        inp = smooth + cheq
        P = fd.two_stage_P(m, m, 1.5)
        out = fd.img(P @ fd.flat(inp), m, m)
        w = 2.5
        for cx, f, t in [(1.25, inp, "smooth + checkerboard"), (4.25, out, "filtered, r = 1.5"),
                         (5.9, None, None)]:
            if f is None:
                continue
            self.add(framed(f, w, (cx, 0.6), scale=10), T(t, 16, INK, BOLD).move_to([cx, 2.15, 0]))
        self.add(Arrow([2.6, 0.6, 0], [2.95, 0.6, 0], buff=0, color=MUTED, stroke_width=4, tip_length=0.14))
        err = np.abs(out - (fd.img(P @ fd.flat(smooth), m, m)))[2:-2, 2:-2].max()
        self.add(M(f"Away from the edges the output equals the filtered smooth part\nto {err:.0e}: the checkerboard "
                   "(amplitude 0.2) is removed\nexactly, and the smooth wave survives slightly flattened.",
                   15, MUTED).move_to([2.75, -1.45, 0]))
        self.add(VGroup(M(r"In 1D the weights $(\frac14, \frac12, \frac14)$ multiply $e^{ikx}$ by $\cos^2(kh/2)$,", 16, INK),
                        M(r"which is 0 at the checkerboard frequency $kh = \pi$.", 16, INK))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to([2.75, -2.85, 0]))


class GradientGate(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        d = fd.density_vs_sensitivity()
        xt = d["dens"]
        self.add(header("Projection gates the gradient (computed)",
                        "dρ̂/dρ = diag(Π′(ρ̃)) P: only cells in the gray band pass a signal; tanh projection, η = 0.5"))
        c2p, ax = make_plot_axes(origin=(-6.2, -2.6), width=3.3, height=4.4, xlim=(0, 1), ylim=(0, 17),
                                 xticks=[0, 0.5, 1], yticks=[0, 4, 8, 12, 16], x_label="filtered density ρ̃",
                                 y_label="Π′(ρ̃)", tick_font=14, label_font=18, y_label_buff=0.6)
        self.add(ax)
        betas = [(1, TEAL), (8, PURPLE), (32, ROSE)]
        rows = []
        for b, col in betas:
            self.add(plot_curve(c2p, lambda x, b=b: min(17, fd.tanh_dproj(x, b)), (0, 1), col, stroke_width=3.6))
            rows.append(legend_row(f"β = {b}  (peak {fd.tanh_dproj(0.5, b):.1f})", col, font_size=15))
        self.add(legend_block(rows, center=[3.9, -1.4, 0], buff=0.08))
        w = 2.8
        for k, (b, col) in enumerate(betas):
            g = fd.tanh_dproj(xt, b)
            frac = float((g > 0.1 * g.max()).mean())
            cx = -0.9 + k * 3.05
            self.add(framed(g / g.max(), w, (cx, 1.0), cmap="rose", scale=3))
            self.add(M(f"Π′(ρ̃), β = {b}", 17, col, BOLD).move_to([cx, 1.9, 0]))
            self.add(T(f"{100 * frac:.0f}% of cells above\n10% of the peak", 13, MUTED).move_to([cx, 0.0, 0]))
        self.add(framed(xt, w, (-0.9, -1.6), scale=3), T("ρ̃ (density-filtered half-MBB)", 13, MUTED)
                 .move_to([-0.9, -2.35, 0]))
        self.add(M("each map is normalized by its own peak", 13, MUTED).move_to([2.15, -0.5, 0]))
        self.add(M("large β from the start: almost no cell\nfeels the objective; late in a run, a few\ngray cells "
                   "get very large derivatives", 14, INK).move_to([3.9, -2.6, 0]))


class PlotVsAnalysis(Scene):
    def construct(self):
        import filters_data as fd
        import topopt_simp

        self.camera.background_color = BG
        p = fd.projection_continuation()
        nx, ny = 120, 40
        x, xt, xp = fd.img(p["x"], nx, ny), fd.img(p["xt"], nx, ny), fd.img(p["xp"], nx, ny)
        self.add(header("Three fields of the same design (computed)",
                        f"Half-MBB 120×40, two-stage filter r<sub>min</sub> = 2.5, tanh projection β = {p['beta']:g}"))
        w = 6.4
        for cx, cy, f, t, s in [(-3.4, 1.15, x, "design variables x (raw)", "what the optimizer stores"),
                                (3.4, 1.15, xt, "filtered ρ̃ = P x", "blurred by the filter"),
                                (0.0, -1.85, xp, "projected ρ̂ = Π(ρ̃)", "what the stiffness, volume and plots must use")]:
            self.add(framed(f, w, (cx, cy), scale=4))
            self.add(T(t, 19, INK, BOLD).move_to([cx, cy + 1.3, 0]))
            self.add(T(f"{s};  grayness {100 * topopt_simp.grayness(f):.0f}%,  mean {f.mean():.3f}", 15, MUTED)
                     .move_to([cx, cy - 1.3, 0]))


class RobustProjections(Scene):
    def construct(self):
        import filters_data as fd

        self.camera.background_color = BG
        p = fd.projection_continuation()
        nx, ny = 120, 40
        xt = fd.img(p["xt"], nx, ny)
        self.add(header("Eroded, nominal and dilated designs (computed)",
                        "Final ρ̃ of the β-continuation run, projected with tanh β = 32 at three thresholds (not a robust optimization)"))
        w = 6.0
        for k, (eta, name, col) in enumerate([(0.7, "eroded", BLUE), (0.5, "nominal", INK), (0.3, "dilated", ORANGE)]):
            f = fd.tanh_proj(xt, 32, eta)
            cx, cy = [(-3.4, 1.0), (3.4, 1.0), (-3.4, -2.0)][k]
            self.add(framed(f, w, (cx, cy), scale=4))
            self.add(M(f"<b>{name}</b>, η = {eta}", 19, col).move_to([cx, cy + 1.2, 0]))
            self.add(T(f"volume fraction {f.mean():.3f}", 15, MUTED).move_to([cx, cy - 1.2, 0]))
        self.add(M("Thin members that only just reach ρ̃ = 0.5\nvanish or break in the eroded design.\n"
                   "A robust formulation optimizes all three\nat once, so no member is that thin.", 17, INK)
                 .move_to([3.4, -2.0, 0]))


class TwoStageOperatorStatic(Storyboard, TwoStageOperator):
    story_cols = 3
    story_font_floor = 24


class DensityPipeline(Scene):
    """From design variables to the physical density, in two rows (replaces the tall Mermaid column)."""

    def construct(self):
        self.camera.background_color = BG
        head = header("From design variables to physical density",
                      "the order TopOpt.jl applies fixed cells, filter and projection")
        W, H = 2.75, 1.55
        top = [("design variables x", "the optimizer's vector", BLUE, False),
               ("fixed-element\nprojector", "pins black and\nwhite cells", BLUE, False),
               ("pre-projection", "optional, off\nby default", AXIS, True),
               ("density filter P", "weighted average\nover r<sub>min</sub>", BLUE, False)]
        bot = [("projection Π", "Heaviside / tanh, β", BLUE, False),
               ("re-apply fixed cells", "and the mask", BLUE, False),
               ("physical density ρ", "what the analysis sees", ORANGE, False)]
        xs = np.linspace(-5.25, 5.25, 4)
        y1, y2 = 1.4, -1.5
        pt = [np.array([x, y1, 0]) for x in xs]
        pb = [np.array([x, y2, 0]) for x in xs[:3]]
        boxes = [step_box(t, b, color=c, width=W, height=H, optional=o, title_size=21, body_size=18).move_to(p)
                 for (t, b, c, o), p in zip(top + bot, pt + pb)]
        hw, hh = W / 2, H / 2
        arrows = VGroup(*[flow_arrow(pt[i] + [hw, 0, 0], pt[i + 1] - [hw, 0, 0]) for i in range(3)])
        ymid = 0.3
        arrows.add(elbow_arrow([pt[3] - [0, hh, 0], [pt[3][0], ymid, 0], [pb[0][0], ymid, 0], pb[0] + [0, hh, 0]]))
        arrows.add(flow_arrow(pb[0] + [hw, 0, 0], pb[1] - [hw, 0, 0]))
        arrows.add(flow_arrow(pb[1] + [hw, 0, 0], pb[2] - [hw, 0, 0]))
        outs = [("stiffness", "via the penalty g"), ("volume", "constraint"), ("plots", "and reports")]
        ob = []
        for k, (t, b) in enumerate(outs):
            o = step_box(t, b, color=GREEN, width=2.4, height=0.95, title_size=20, body_size=17)
            o.move_to([xs[3] + 0.1, y2 + 1.0 - k * 1.1, 0])
            ob.append(o)
            arrows.add(flow_arrow(pb[2] + [hw, 0, 0], o[0].get_left(), color=GREEN))
        self.add(head, *boxes, *ob, arrows)


class FilterCatalogue(Scene):
    """Every DensityFilterFun kernel on one problem, plus the original sensitivity filter."""

    def construct(self):
        import filters_data as fd
        import topopt_simp as ts

        self.camera.background_color = BG
        r = fd.filter_catalogue()
        nx, ny = r["mesh"]
        self.add(header("One switch, the filters of the literature (computed with TopOpt.jl)",
                        f"Half-MBB {nx} × {ny}, volume fraction 0.5, p = 3, r<sub>min</sub> = {r['rmin']:g}, OC update; "
                        "top: the filtered field of one solid element"))
        names = {"two_stage": "two-stage (default)", "cone": "cone", "gaussian": "Gaussian, σ = R/3",
                 "constant": "constant", "helmholtz": "Helmholtz (PDE)"}
        xs = [-5.6, -2.8, 0.0, 2.8, 5.6]
        w = 2.55
        for x0, k in zip(xs, fd.CATALOGUE_KERNELS):
            col = r["columns"][k]
            cx, cy = nx // 2, ny // 2
            crop = col[cy - 4:cy + 5, cx - 6:cx + 7]
            self.add(T(names[k], 16, INK, BOLD).move_to([x0, 2.5, 0]))
            self.add(framed(crop / crop.max(), 2.1, (x0, 1.55), cmap="blue", scale=16))
            reach = int((col > 0.01 * col.max()).sum())
            self.add(T(f"{reach} cells > 1% of peak", 13, MUTED).move_to([x0, 0.65, 0]))
            d = r["designs"][k]
            self.add(framed(d["x"], w, (x0, -0.3), scale=max(1, 300 // nx)))
            self.add(M(f"c = {d['c']:.1f}, gray {100 * ts.grayness(d['x']):.0f}%", 15, INK)
                     .move_to([x0, -1.1, 0]))
        d = r["designs"]["sigmund"]
        self.add(framed(d["x"], 3.0, (-3.0, -2.5), scale=max(1, 300 // nx)))
        self.add(M(f"<b>sensitivity filter</b>, cone weights, scheme :sigmund\n"
                   f"(the 99/88-line filter): c = {d['c']:.1f}, gray {100 * ts.grayness(d['x']):.0f}%",
                   15, INK).move_to([1.6, -2.5, 0]))
