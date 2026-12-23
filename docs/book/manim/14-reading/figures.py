"""Manim figures for Chapter 27, "Reading a Result"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


def mini_grid(pattern, center, cell=0.26, spacing=0.28, on_color="#93C5FD", stroke=GRID):
    arr = np.asarray(pattern, dtype=float)
    rows, cols = arr.shape
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            x = center[0] + (c - (cols - 1) / 2) * spacing
            y = center[1] + ((rows - 1) / 2 - r) * spacing
            sq = Square(
                side_length=cell,
                fill_color=on_color if arr[r, c] > 0.5 else "#F8FAFC",
                fill_opacity=1,
                stroke_color=stroke,
                stroke_width=1.0,
            ).move_to([x, y, 0])
            g.add(sq)
    return g


# ---------------------------------------------------------------------------
# 1. Four basic checks dashboard (animation)
# ---------------------------------------------------------------------------


class VerificationDashboard(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header("Four basic checks on a returned design", None)
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: grayness.
        act1 = VGroup()
        act1.add(T("1 · Grayness", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        field = np.array(
            [
                [0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.55, 1.0, 0.0],
                [0.0, 1.0, 0.30, 1.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
            ]
        )
        grid_center = [0.0, -0.35]
        grid1 = cell_squares(field, grid_center, 0.55, 0.60, stroke_width=1.3)
        highlights = VGroup()
        for r in range(field.shape[0]):
            for c in range(field.shape[1]):
                if 0.1 < field[r, c] < 0.9:
                    cx = grid_center[0] + (c - 2) * 0.60
                    cy = grid_center[1] + (1.5 - r) * 0.60
                    highlights.add(
                        Square(
                            side_length=0.60,
                            fill_opacity=0,
                            stroke_color=AMBER_HL,
                            stroke_width=3.2,
                        ).move_to([cx, cy, 0])
                    )
        act1.add(grid1, highlights)
        act1.add(M("count 0.1 &lt; ρ̂ &lt; 0.9 on the physical field", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.0)

        # Act 2: mesh dependence.
        act2 = VGroup()
        act2.add(T("2 · Mesh dependence", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        coarse = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=float)
        fine = np.zeros((5, 8))
        for r in range(5):
            center_col = 0.8 + 1.55 * r
            for c in range(8):
                if abs(c - center_col) <= 1.15:
                    fine[r, c] = 1.0
        coarse_grid = mini_grid(coarse, [-1.40, -0.20, 0], cell=0.42, spacing=0.46)
        fine_grid = mini_grid(fine, [1.20, -0.20, 0], cell=0.22, spacing=0.24)
        mesh_arrow = arrow([-0.38, -0.20, 0], [0.12, -0.20, 0], color=MUTED, stroke_width=3.4, tip_length=0.12)
        lab_coarse = T("coarse", 20, MUTED, BOLD).move_to([-1.40, -1.38, 0])
        lab_fine = T("refined", 20, MUTED, BOLD).move_to([1.20, -1.38, 0])
        act2.add(coarse_grid, fine_grid, mesh_arrow, lab_coarse, lab_fine)
        act2.add(T("members and contours persist under refinement", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.35)
        self.wait(2.0)

        # Act 3: feasibility.
        act3 = VGroup()
        act3.add(T("3 · Feasibility", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        bar_x0, bar_w = -2.4, 4.8
        vol_label = M("volume  V<sub>f</sub> = 0.47 ≤ 0.50", 20, GREEN, BOLD).move_to([bar_x0, 0.78, 0], aligned_edge=LEFT)
        vol_track = RoundedRectangle(
            width=bar_w,
            height=0.42,
            corner_radius=0.10,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=GRID,
            stroke_width=1.3,
        ).move_to([bar_x0 + bar_w / 2, 0.28, 0])
        vol_w = bar_w * (0.47 / 0.60)
        vol_fill = RoundedRectangle(
            width=vol_w, height=0.42, corner_radius=0.10, fill_color=GREEN, fill_opacity=0.85, stroke_width=0
        ).move_to([bar_x0 + vol_w / 2, 0.28, 0])
        vol_bound_x = bar_x0 + bar_w * (0.50 / 0.60)
        vol_bound = DashedLine(
            [vol_bound_x, 0.0, 0],
            [vol_bound_x, 0.56, 0],
            color=INK,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        stress_label = M("stress  g = 1.02 &gt; 1.00", 20, ROSE, BOLD).move_to([bar_x0, -0.48, 0], aligned_edge=LEFT)
        st_track = RoundedRectangle(
            width=bar_w,
            height=0.42,
            corner_radius=0.10,
            fill_color="#E2E8F0",
            fill_opacity=1,
            stroke_color=GRID,
            stroke_width=1.3,
        ).move_to([bar_x0 + bar_w / 2, -0.98, 0])
        st_w = bar_w * (1.02 / 1.15)
        st_fill = RoundedRectangle(
            width=st_w, height=0.42, corner_radius=0.10, fill_color=ROSE, fill_opacity=0.85, stroke_width=0
        ).move_to([bar_x0 + st_w / 2, -0.98, 0])
        st_bound_x = bar_x0 + bar_w * (1.00 / 1.15)
        st_bound = DashedLine(
            [st_bound_x, -1.26, 0],
            [st_bound_x, -0.70, 0],
            color=INK,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        act3.add(
            vol_label,
            vol_track,
            vol_fill,
            vol_bound,
            stress_label,
            st_track,
            st_fill,
            st_bound,
        )
        act3.add(T("recheck every constraint on the returned design", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.35)
        self.wait(2.0)

        # Act 4: path dependence.
        act4 = VGroup()
        act4.add(T("4 · Path dependence", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        pattern_a = np.array([[1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 1, 1]], dtype=float)
        pattern_b = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]], dtype=float)
        grid_a = mini_grid(pattern_a, [-1.55, -0.15, 0], cell=0.42, spacing=0.46)
        grid_b = mini_grid(pattern_b, [1.05, -0.15, 0], cell=0.42, spacing=0.46)
        lab_a = T("start A", 20, MUTED, BOLD).move_to([-1.55, -1.12, 0])
        lab_b = T("start B", 20, MUTED, BOLD).move_to([1.05, -1.12, 0])
        path_note = M("near-equal c, different topology", 20, AMBER, BOLD).move_to([0, -1.65, 0])
        act4.add(grid_a, grid_b, lab_a, lab_b, path_note)
        act4.add(T("try another start; report competing optima", 23, INK, BOLD).move_to([0, -2.55, 0]))
        self.play(FadeOut(act3), run_time=0.35)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.35)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# 2. Reading an optimization history
# ---------------------------------------------------------------------------


class HistoryDiagnostics(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "What an optimization history reveals",
            "Illustrative histories that expose what the final design hides",
        )
        self.play(FadeIn(head), run_time=0.6)

        x = np.linspace(2, 100, 400)
        obj = 1.0 + 0.62 * np.exp(-x / 38) + 0.055 * np.exp(-x / 80) * np.sin(x / 2.8)
        obj = obj + 0.12 * (x >= 62) * np.exp(-(x - 62) / 12)
        viol = 0.34 * np.exp(-x / 20) * (1 + 0.35 * np.sin(x / 2.2))
        viol = np.maximum(viol, 0.0)
        gray = 0.18 + 0.38 / (1 + np.exp((x - 28) / 2.2)) + 0.22 / (1 + np.exp((x - 62) / 2.2))

        def label(text, size, color, point):
            return T(text, size, color, BOLD).move_to(point).add_background_rectangle(
                color=BG, opacity=0.88, buff=0.04
            )

        # Act 1: objective history.
        act1 = VGroup()
        act1.add(T("1 · Objective history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p1, axes1 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(0.85, 1.80),
            xticks=[0, 50, 100],
            yticks=[1.0, 1.6],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["1.0", "1.6"],
            x_label="iteration",
            y_label="objective c",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        obj_curve = plot_curve(c2p1, lambda t: np.interp(t, x, obj), (2, 100), BLUE, stroke_width=4.2)
        obj_osc_lab = label("oscillatory steps", 20, MUTED, c2p1(22, 1.70))
        obj_jump_lab = label("continuation jump", 20, MUTED, c2p1(80, 1.56))
        obj_jump_arrow = arrow(c2p1(74, 1.47), c2p1(65, 1.30), color=MUTED, stroke_width=2.6, tip_length=0.11)
        act1.add(axes1, obj_curve, obj_osc_lab, obj_jump_lab, obj_jump_arrow)

        # Act 2: constraint history.
        act2 = VGroup()
        act2.add(T("2 · Constraint history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p2, axes2 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(-0.12, 0.42),
            xticks=[0, 50, 100],
            yticks=[0.0, 0.3],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["0", "0.3"],
            x_label="iteration",
            y_label="violation",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        bound_line = Line(c2p2(0, 0), c2p2(100, 0), color=MUTED, stroke_width=2.2)
        viol_curve = plot_curve(c2p2, lambda t: np.interp(t, x, viol), (2, 100), ROSE, stroke_width=4.2)
        infeas_lab = label("infeasible", 20, ROSE, c2p2(19, 0.35))
        feas_lab = label("feasible", 20, GREEN, c2p2(80, -0.065))
        act2.add(axes2, bound_line, viol_curve, infeas_lab, feas_lab)

        # Act 3: grayness history.
        act3 = VGroup()
        act3.add(T("3 · Grayness history", 30, BLUE, BOLD).move_to([0, 2.15, 0]))
        c2p3, axes3 = make_plot_axes(
            origin=(-5.4, -2.35),
            width=10.8,
            height=3.55,
            xlim=(0, 100),
            ylim=(0.0, 1.0),
            xticks=[0, 50, 100],
            yticks=[0.0, 0.4, 0.8],
            xtick_labels=["0", "50", "100"],
            ytick_labels=["0", "0.4", "0.8"],
            x_label="iteration",
            y_label="grayness",
            tick_font=17,
            label_font=22,
            x_label_buff=0.62,
            y_label_buff=0.95,
        )
        gray_curve = plot_curve(c2p3, lambda t: np.interp(t, x, gray), (2, 100), PURPLE, stroke_width=4.2)
        gray_early_lab = label("gray during continuation", 20, PURPLE, c2p3(28, 0.90))
        gray_final_lab = label("final physical field", 20, PURPLE, c2p3(72, 0.48))
        gray_arrow = arrow(c2p3(91, 0.40), c2p3(97, 0.22), color=PURPLE, stroke_width=2.6, tip_length=0.11)
        act3.add(axes3, gray_curve, gray_early_lab, gray_final_lab, gray_arrow)

        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(2.4)
        self.play(FadeOut(act1), run_time=0.35)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.35)
        self.wait(2.4)
        self.play(FadeOut(act2), run_time=0.35)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.35)
        self.wait(4.0)


# ---------------------------------------------------------------------------
# Computed galleries (NumPy SIMP reference runs, see data14.py)
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data14 import load as _load_runs, mnd as _mnd  # noqa: E402


def _dimg(x, width):
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    scale = max(1, int(round(480 / x.shape[1])))
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    im = ImageMobject(rgb.astype(np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.set_width(width)
    return VGroup(), im


def _framed(x, width, center):
    _, im = _dimg(x, width)
    im.move_to(center)
    fr = Rectangle(width=im.width, height=im.height, stroke_color=AXIS, stroke_width=1.2).move_to(center)
    return im, fr


def _gray(x):
    return float(((x > 0.1) & (x < 0.9)).mean())


class MeshGallery(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "Filter radius fixed in elements vs in length",
            "Cantilever, volume fraction 0.5, p = 3, density filter; the 60 × 20 design is the same in both rows",
        )
        cols = [(-4.6, 60, "60 × 20"), (0.0, 120, "120 × 40"), (4.6, 240, "240 × 80")]
        rows = [(0.95, "elem", "r = 2 elements at every mesh", BLUE), (-1.75, "phys", "r = 2 elements of the 60 × 20 mesh (physical length fixed)", GREEN)]
        out = Group()
        for cy, tag, rlab, col in rows:
            out.add(T(rlab, 16, col, BOLD).move_to([0, cy + 1.0, 0]))
            for cx, nx, _ in cols:
                key = f"{nx}_{tag}" if nx != 60 else "60_elem"
                im, fr = _framed(d[key], 4.1, [cx, cy - 0.05, 0])
                c = d[key + "_c"]
                out.add(im, fr)
                r = 2.0 if tag == "elem" else 2.0 * nx / 60
                out.add(T(f"{nx} × {nx // 3}:  r = {r:g}h   c = {c[-1]:.1f}   gray {100 * _gray(d[key]):.0f}%", 14, MUTED).move_to([cx, cy - 0.9, 0]))
        foot = T("Top row: new, thinner members appear as the mesh is refined (mesh dependence). Bottom row: the same layout, only smoother.", 14, INK).move_to([0, -3.4, 0])
        self.add(head, out, foot)


class PitfallsGallery(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "Recognizable failure patterns",
            "Same 120 × 40 cantilever and volume fraction 0.5; only the settings marked change",
        )
        specs = [
            (-3.5, 1.0, "good", "Reference: p = 3, r = 3h", "crisp members, few gray elements", GREEN),
            (3.5, 1.0, "nofilt", "No filter (p = 3)", "checkerboards and one-node hinges: add a filter", ROSE),
            (-3.5, -1.9, "p1", "No penalization (p = 1)", "gray mush; low c is not a real 0/1 design: use p ≈ 3", ORANGE),
            (3.5, -1.9, "blur", "Filter too large (r = 12h)", "thick blurred members, high c: reduce r", PURPLE),
        ]
        out = Group()
        for cx, cy, key, t1, t2, col in specs:
            out.add(T(t1, 17, col, BOLD).move_to([cx, cy + 1.05, 0]))
            im, fr = _framed(d[key], 5.4, [cx, cy - 0.05, 0])
            out.add(im, fr)
            out.add(T(f"{t2}   (c = {d[key + '_c'][-1]:.0f}, gray {100 * _gray(d[key]):.0f}%)", 13, MUTED).move_to([cx, cy - 1.12, 0]))
        self.add(head, out)


class StartDependence(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "Different starting designs, different local optima",
            "Same problem and settings (120 × 40, p = 3, r = 3h). Top: initial density; bottom: optimized design",
        )
        nx, ny = 120, 40
        X, Y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="xy")
        holes0 = np.ones((ny, nx))
        for cx in [20, 50, 80, 110]:
            for cy in [10, 30]:
                holes0[(X - cx) ** 2 + (Y - cy) ** 2 < 81] = 0.05
        holes0 = np.clip(holes0 * 0.5 / holes0.mean(), 0, 1)
        rng = np.random.default_rng(1)
        rand0 = np.clip(0.5 + 0.3 * rng.standard_normal(nx * ny), 0.05, 1)
        rand0 = np.clip(rand0 * 0.5 / rand0.mean(), 0, 1).reshape(nx, ny).T
        specs = [
            (-4.6, "uniform 0.5", np.full((ny, nx), 0.5), "good"),
            (0.0, "random perturbation", rand0, "rand"),
            (4.6, "eight holes", holes0, "holes"),
        ]
        out = Group()
        for cx, lab, x0, key in specs:
            out.add(T(lab, 17, INK, BOLD).move_to([cx, 2.15, 0]))
            im, fr = _framed(x0, 3.9, [cx, 1.0, 0])
            out.add(im, fr)
            im, fr = _framed(d[key], 3.9, [cx, -1.25, 0])
            out.add(im, fr)
            out.add(T(f"c = {d[key + '_c'][-1]:.1f}", 15, INK).move_to([cx, -2.1, 0]))
        cs = [d[k + "_c"][-1] for k in ["good", "rand", "holes"]]
        foot = T(f"Compliances differ by {100 * (max(cs) - min(cs)) / min(cs):.0f}% and the member layouts differ: the problem is nonconvex.", 15, MUTED).move_to([0, -2.95, 0])
        self.add(head, out, foot)


class DensityHistograms(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "Look at the histogram, not only a grayness number",
            "Reference cantilever: design variables, filtered densities, and a projection of the filtered field",
        )
        raw = d["good_raw"].ravel()
        phys = d["good"].ravel()
        beta, eta = 8.0, 0.5
        proj = (np.tanh(beta * eta) + np.tanh(beta * (phys - eta))) / (np.tanh(beta * eta) + np.tanh(beta * (1 - eta)))
        specs = [(-4.6, "design variables x", raw, BLUE), (0.0, "filtered x̃ (physical)", phys, ORANGE), (4.6, "projected, β = 8, η = 0.5", proj, PURPLE)]
        out = Group()
        bins = np.linspace(0, 1, 21)
        for cx, lab, v, col in specs:
            out.add(rounded_panel([cx, -0.45, 0], 4.45, 4.9))
            out.add(T(lab, 17, col, BOLD).move_to([cx, 1.65, 0]))
            h, _ = np.histogram(v, bins=bins)
            h = h / v.size
            c2p, ax = make_plot_axes(origin=(cx - 1.75, -1.9), width=3.6, height=2.8, xlim=(0, 1), ylim=(0, 0.6),
                                     xticks=[0, 0.5, 1], yticks=[0, 0.2, 0.4, 0.6], ytick_labels=["0", "20%", "40%", "60%"],
                                     x_label="density", label_font=14, tick_font=12, x_label_buff=0.4)
            out.add(ax)
            for i in range(20):
                hh = min(h[i], 0.6)
                if hh <= 0:
                    continue
                p0 = c2p(bins[i], 0)
                p1 = c2p(bins[i + 1], hh)
                out.add(Rectangle(width=p1[0] - p0[0] - 0.02, height=p1[1] - p0[1], stroke_width=0, fill_color=col, fill_opacity=0.8).move_to((p0 + p1) / 2))
                if h[i] > 0.6:
                    out.add(T(f"{100 * h[i]:.0f}%", 12, col).next_to(p1, UP, buff=0.04))
            out.add(T(f"gray (0.1–0.9): {100 * _gray(v):.0f}%    M_nd = {100 * _mnd(v):.0f}%", 13, INK).move_to([cx, -2.6, 0]))
        foot = T("M_nd = 4 Σ ρ(1 − ρ) / n is 0 for a 0/1 design and 100% when every element is 0.5 (Sigmund 2007).", 14, MUTED).move_to([0, -3.25, 0])
        self.add(head, out, foot)


class RealHistory(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "A real optimization history",
            "Reference cantilever (120 × 40, p = 3, r = 3h, OC update, stop when max change &lt; 0.005)",
        )
        c = d["good_c"]
        g = d["good_g"]
        m = d["good_m"]
        n = c.size
        out = Group()
        out.add(rounded_panel([-3.55, -0.45, 0], 6.75, 4.9), rounded_panel([3.55, -0.45, 0], 6.75, 4.9))
        out.add(T("Compliance", 18, BLUE, BOLD).move_to([-3.55, 1.65, 0]))
        c2p, ax = make_plot_axes(origin=(-6.3, -2.1), width=5.5, height=3.2, xlim=(0, n), ylim=(np.log10(180), np.log10(2000)),
                                 xticks=[0, 50, 100, 150, 200], yticks=[np.log10(v) for v in [200, 500, 1000, 2000]],
                                 ytick_labels=["200", "500", "1000", "2000"], x_label="iteration", label_font=15, tick_font=12, x_label_buff=0.42)
        pts = [c2p(i + 1, np.log10(min(max(v, 180), 2000))) for i, v in enumerate(c)]
        out.add(ax, VMobject(color=BLUE, stroke_width=3.4).set_points_as_corners(pts))
        i90 = int(np.argmax(c <= c[-1] * 1.05))
        out.add(DashedLine(c2p(i90 + 1, np.log10(180)), c2p(i90 + 1, np.log10(2000)), color=AXIS, stroke_width=1.6, dash_length=0.06))
        out.add(T(f"within 5% of final c at iteration {i90 + 1}", 13, MUTED).move_to(c2p(n * 0.62, np.log10(1300))))
        out.add(T(f"final c = {c[-1]:.1f} after {n} iterations", 13, INK).move_to(c2p(n * 0.62, np.log10(900))))
        out.add(T("Gray fraction and non-discreteness", 18, ORANGE, BOLD).move_to([3.55, 1.65, 0]))
        c2q, ax2 = make_plot_axes(origin=(0.8, -2.1), width=5.5, height=3.2, xlim=(0, n), ylim=(0, 1),
                                  xticks=[0, 50, 100, 150, 200], yticks=[0, 0.25, 0.5, 0.75, 1], ytick_labels=["0", "25%", "50%", "75%", "100%"],
                                  x_label="iteration", label_font=15, tick_font=12, x_label_buff=0.42)
        gp = [c2q(i + 1, v) for i, v in enumerate(g)]
        mp = [c2q(i + 1, v) for i, v in enumerate(m)]
        out.add(ax2, VMobject(color=ORANGE, stroke_width=3.4).set_points_as_corners(gp[: n]), VMobject(color=PURPLE, stroke_width=3.4).set_points_as_corners(mp[: n]))
        leg = VGroup(legend_row("elements with 0.1 &lt; ρ &lt; 0.9", ORANGE, font_size=13), legend_row("M_nd = 4 mean ρ(1 − ρ)", PURPLE, font_size=13)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c2q(n * 0.62, 0.85))
        out.add(leg)
        foot = T("Compliance and gray fraction plateau after about 40 iterations; the remaining iterations only polish the design.", 14, MUTED).move_to([0, -3.25, 0])
        self.add(head, out, foot)
