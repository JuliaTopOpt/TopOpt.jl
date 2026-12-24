"""Static and animated Manim figures for Chapter 15, "Optimizers: Other Algorithms and Practical Guide"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. BESO update: volume schedule and sensitivity threshold (animation)
# ---------------------------------------------------------------------------


class BESOUpdate(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "BESO updates a binary topology by sensitivity ranking",
            "Target volume falls geometrically; bisection keeps the top-sensitivity cells",
        )
        self.play(FadeIn(head), run_time=0.6)

        # Act 1: evolutionary volume schedule.
        a1 = VGroup()
        a1.add(T("1 · Lower the temporary volume target", 28, BLUE, BOLD).move_to([0, 2.02, 0]))
        a1.add(rounded_panel([0, -0.65, 0], 11.8, 4.5))
        c2p_r, axes_r = make_plot_axes(
            origin=(-4.35, -2.10),
            width=8.70,
            height=3.05,
            xlim=(0, 8),
            ylim=(0.4, 1.05),
            xticks=[0, 2, 4, 6, 8],
            yticks=[0.5, 0.75, 1.0],
            ytick_labels=["0.50", "0.75", "1.00"],
            x_label="iteration t",
            y_label="volume fraction V<sup>(t)</sup>",
            tick_font=16,
            label_font=20,
            x_label_buff=0.52,
            y_label_buff=0.88,
        )
        er = 0.1
        target = 0.5
        volumes = [max((1.0 - er) ** t, target) for t in range(9)]
        pts = [c2p_r(t, volumes[t]) for t in range(9)]
        target_line = DashedLine(
            c2p_r(0, target),
            c2p_r(8, target),
            color=MUTED,
            stroke_width=2.2,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        schedule = VGroup()
        for a, b in zip(pts[:-1], pts[1:]):
            schedule.add(Line(a, b, color=BLUE, stroke_width=4.5))
        pts_dots = VGroup(*[Dot(p, color=BLUE, radius=0.07).set_stroke(BG, width=1.2) for p in pts])
        target_lab = M("V<sub>target</sub> = 0.50", 18, MUTED, BOLD).move_to(c2p_r(2.85, 0.57))
        er_lab = T("er = 0.1", 18, BLUE, BOLD).move_to(c2p_r(4.35, 0.81))
        a1.add(axes_r, target_line, schedule, pts_dots, target_lab, er_lab)

        self.play(FadeIn(a1, shift=UP * 0.05), run_time=0.8)
        self.wait(3.6)

        # Act 2: threshold update at one iteration.
        a2 = VGroup()
        a2.add(T("2 · Keep the top-sensitivity cells", 28, BLUE, BOLD).move_to([0, 2.02, 0]))
        a2.add(rounded_panel([0, -0.65, 0], 11.8, 4.5))
        c2p_l, axes_l = make_plot_axes(
            origin=(-4.35, -2.10),
            width=8.70,
            height=3.05,
            xlim=(0, 40),
            ylim=(0, 1.05),
            xticks=[0, 10, 20, 30, 40],
            yticks=[0, 0.25, 0.5, 0.75, 1.0],
            ytick_labels=["0", "0.25", "0.5", "0.75", "1.0"],
            x_label="elements sorted by filtered sensitivity",
            y_label="filtered sensitivity",
            tick_font=16,
            label_font=20,
            x_label_buff=0.52,
            y_label_buff=0.88,
        )

        n_elem = 40
        n_keep = 20
        idx = np.arange(1, n_elem + 1)
        sens = 0.95 * (1.0 - 0.78 * (idx - 1) / (n_elem - 1)) ** 2
        threshold = sens[n_keep - 1]
        basin_y = c2p_l(0, 0)[1]
        scale_y = c2p_l(0, 1)[1] - basin_y
        bar_w = 0.13
        bars = VGroup()
        for i, s in enumerate(sens, start=1):
            x = c2p_l(i - 0.5, 0)[0]
            h = s * scale_y
            col = BLUE if i <= n_keep else "#CBD5E1"
            bars.add(Rectangle(width=bar_w, height=h, fill_color=col, fill_opacity=1, stroke_width=0).move_to([x, basin_y + h / 2, 0]))

        thresh_line = DashedLine(
            c2p_l(0, threshold),
            c2p_l(40, threshold),
            color=INK,
            stroke_width=2.4,
            dash_length=0.07,
            dashed_ratio=0.55,
        )
        thresh_lab = M("s<sub>th</sub>", 18, INK, BOLD).move_to(c2p_l(34.5, threshold + 0.09))

        def sample_bar(color):
            return Rectangle(width=0.40, height=0.15, fill_color=color, fill_opacity=1, stroke_width=0)

        leg = VGroup(
            VGroup(sample_bar(BLUE), T("solid: top 20", 18, INK, BOLD)).arrange(RIGHT, buff=0.15),
            VGroup(sample_bar("#CBD5E1"), T("void: remaining 20", 18, MUTED)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(c2p_l(30.5, 0.82))
        a2.add(axes_l, bars, thresh_line, thresh_lab, leg)

        self.play(FadeOut(a1), run_time=0.5)
        self.play(FadeIn(a2, shift=UP * 0.05), run_time=0.6)
        self.wait(5.5)


# ---------------------------------------------------------------------------
# 2. GESO sensitivity classes and genetic updates (animation)
# ---------------------------------------------------------------------------


class GESOClasses(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "GESO: sensitivity classes and genetic updates",
            "A stochastic BESO variant with bitstring crossover and directional mutation",
        )
        self.play(FadeIn(head), run_time=0.6)

        def bit_row(bits, center, color, cell=0.32, gap=0.08, font=15):
            row = VGroup()
            total = len(bits) * cell + (len(bits) - 1) * gap
            for j, bit in enumerate(bits):
                x = center[0] - total / 2 + cell / 2 + j * (cell + gap)
                sq = Square(
                    side_length=cell,
                    fill_color=color if bit else "#FFFFFF",
                    fill_opacity=1,
                    stroke_color=color if bit else "#94A3B8",
                    stroke_width=1.8,
                ).move_to([x, center[1], 0])
                row.add(sq)
                if bit:
                    row.add(T("1", font, BG, BOLD).move_to([x, center[1], 0]))
            return row

        # Act 1: sensitivity classes.
        act1 = VGroup()
        act1.add(T("1 · Sort elements into sensitivity classes", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        n_bars = 18
        centers_x = np.linspace(-2.55, 2.55, n_bars)
        baseline = -0.30
        class_cols = [GREEN] * 5 + [BLUE] * 8 + [ORANGE] * 5
        heights = 0.45 + 1.15 * (1.0 - np.arange(n_bars) / (n_bars - 1)) ** 1.15
        act1.add(Line([-2.80, baseline, 0], [2.80, baseline, 0], color=AXIS, stroke_width=2.0))
        for x, h, col in zip(centers_x, heights, class_cols):
            act1.add(
                RoundedRectangle(
                    width=0.20,
                    height=h,
                    corner_radius=0.035,
                    fill_color=col,
                    fill_opacity=0.9,
                    stroke_width=0,
                ).move_to([x, baseline + h / 2, 0])
            )
        sep_xs = [0.5 * (centers_x[4] + centers_x[5]), 0.5 * (centers_x[12] + centers_x[13])]
        for x in sep_xs:
            act1.add(
                DashedLine([x, baseline - 0.22, 0], [x, baseline + 1.15, 0], color=MUTED, stroke_width=2.0, dash_length=0.08, dashed_ratio=0.5)
            )
        act1.add(
            M("high", 22, GREEN, BOLD).move_to([float(np.mean(centers_x[0:5])), baseline - 0.50, 0]),
            M("mid", 22, BLUE, BOLD).move_to([float(np.mean(centers_x[5:13])), baseline - 0.50, 0]),
            M("low", 22, ORANGE, BOLD).move_to([float(np.mean(centers_x[13:18])), baseline - 0.50, 0]),
            T("sorted by filtered compliance sensitivity", 21, MUTED).move_to([0, -1.25, 0]),
        )
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(3.6)

        # Act 2: progress controls probabilities.
        act2 = VGroup()
        act2.add(T("2 · Progress sets update probabilities", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        act2.add(M("P<sub>rg</sub>", 30, BLUE, BOLD).move_to([0, 0.95, 0]))
        track = RoundedRectangle(
            width=7.6,
            height=0.42,
            corner_radius=0.21,
            fill_color=PANEL,
            fill_opacity=1,
            stroke_color=AXIS,
            stroke_width=1.8,
        ).move_to([0, 0.20, 0])
        fill_bar = RoundedRectangle(
            width=4.9,
            height=0.34,
            corner_radius=0.17,
            fill_color=BLUE,
            fill_opacity=0.85,
            stroke_width=0,
        ).move_to([-3.8 + 4.9 / 2, 0.20, 0])
        act2.add(track, fill_bar)
        act2.add(T("progress toward the volume target", 23, INK).move_to([0, -0.75, 0]))
        act2.add(M("P<sub>c</sub> and P<sub>m</sub> vary between configured limits", 21, MUTED).move_to([0, -1.40, 0]))
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.6)
        self.wait(5.2)

        # Act 3: crossover.
        act3 = VGroup()
        act3.add(T("3 · Crossover swaps bit tails at a cut", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        px, cx = -2.15, 2.15
        act3.add(M("A  high", 22, GREEN, BOLD).move_to([px, 0.90, 0]))
        act3.add(bit_row([1, 0, 0, 1], [px, 0.25, 0], GREEN, cell=0.42, gap=0.09, font=17))
        act3.add(M("B  mid", 22, BLUE, BOLD).move_to([cx, 0.90, 0]))
        act3.add(bit_row([0, 1, 1, 1], [cx, 0.25, 0], BLUE, cell=0.42, gap=0.09, font=17))
        act3.add(M("A′  tail from B", 20, INK).move_to([px, -0.62, 0]))
        act3.add(bit_row([1, 0, 1, 1], [px, -1.25, 0], GREEN, cell=0.42, gap=0.09, font=17))
        act3.add(M("B′  tail from A", 20, INK).move_to([cx, -0.62, 0]))
        act3.add(bit_row([0, 1, 0, 1], [cx, -1.25, 0], BLUE, cell=0.42, gap=0.09, font=17))
        for x in (px, cx):
            act3.add(DashedLine([x, 0.00, 0], [x, 0.50, 0], color=INK, stroke_width=2.4, dash_length=0.07, dashed_ratio=0.5))
        act3.add(T("swap tails", 21, MUTED).move_to([0, -0.10, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.6)
        self.wait(4.8)

        # Act 4: directional mutation.
        act4 = VGroup()
        act4.add(T("4 · Directional mutation", 30, BLUE, BOLD).move_to([0, 2.05, 0]))
        # High class: 0 -> 1.
        act4.add(M("high class: 0 → 1", 24, GREEN, BOLD).move_to([0, 0.95, 0]))
        act4.add(bit_row([0, 0, 1, 1], [-1.45, 0.35, 0], GREEN, cell=0.40, gap=0.07, font=16))
        act4.add(arrow([-0.36, 0.35, 0], [0.36, 0.35, 0], color=MUTED, stroke_width=3.0, tip_length=0.11))
        act4.add(bit_row([0, 1, 1, 1], [1.45, 0.35, 0], GREEN, cell=0.40, gap=0.07, font=16))
        # Mid/low class: 1 -> 0.
        act4.add(M("mid / low class: 1 → 0", 24, ORANGE, BOLD).move_to([0, -0.65, 0]))
        act4.add(bit_row([0, 1, 0, 1], [-1.45, -1.25, 0], ORANGE, cell=0.40, gap=0.07, font=16))
        act4.add(arrow([-0.36, -1.25, 0], [0.36, -1.25, 0], color=MUTED, stroke_width=3.0, tip_length=0.11))
        act4.add(bit_row([0, 0, 0, 1], [1.45, -1.25, 0], ORANGE, cell=0.40, gap=0.07, font=16))
        self.play(FadeOut(act3), run_time=0.5)
        self.play(FadeIn(act4, shift=UP * 0.05), run_time=0.6)
        self.wait(4.5)


# ---------------------------------------------------------------------------
# 3. Stopping too early (computed) and canonical history diagnostics
# ---------------------------------------------------------------------------


def density_image(x, scale=8):
    """RGB image of a density array (row 0 = top), light = void, dark = solid."""
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


def mbb_history():
    import simp88

    snaps, comps = simp88.simp(60, 20, volfrac=0.5, penal=3.0, rmin=1.5, bc=simp88.halfmbb_bc,
                               maxit=300, record_every=1, tol=0.0)
    designs = {it: xp for it, xp in snaps}
    return designs, np.array(comps), simp88.grayness


class StoppedTooEarly(Scene):
    def construct(self):
        self.camera.background_color = BG
        designs, comps, grayness = mbb_history()
        head = header(
            "A loose tolerance stops on an unfinished design",
            "Half MBB, 60 × 20, SIMP p = 3: one run, stopped by three tolerances on the relative objective change",
        )
        rel = np.abs(np.diff(comps)) / comps[1:]
        stops = []
        for tol, col in [(5e-2, ROSE), (1e-2, ORANGE)]:
            k = int(np.argmax(rel < tol)) + 1  # comps index of the stopping iterate
            stops.append((tol, k, col))
        stops.append((None, len(comps) - 1, GREEN))

        cards = Group()
        for tol, k, col in stops:
            it = k + 1
            img = density_image(designs[it], scale=5)
            img.set_width(3.9)
            lab = "tolerance 10⁻² " if tol == 1e-2 else ("tolerance 5·10⁻² " if tol else "converged ")
            t1 = T(f"{lab}→ stops at iteration {it}", 15, col, BOLD)
            t2 = T(f"c = {comps[k]:.1f}   grayness {100 * grayness(designs[it]):.0f}%", 14, INK)
            card = Group(t1, img, t2).arrange(DOWN, buff=0.12)
            cards.add(card)
        cards.arrange(RIGHT, buff=0.45).move_to([0, 0.45, 0])

        c2p, axes = make_plot_axes(
            origin=(-5.2, -3.25), width=10.4, height=1.55,
            xlim=(0, 300), ylim=(np.log10(200), np.log10(1100)),
            xticks=[0, 50, 100, 150, 200, 250, 300], yticks=[np.log10(v) for v in (200, 400, 800)],
            ytick_labels=["200", "400", "800"],
            x_label=None, y_label="compliance (log)",
            label_font=15, tick_font=12.5, y_label_buff=0.75,
        )
        pts = [c2p(i, np.log10(v)) for i, v in enumerate(comps)]
        curve = VMobject(color=BLUE, stroke_width=3.2).set_points_as_corners(pts)
        marks = VGroup()
        for tol, k, col in stops:
            marks.add(Dot(c2p(k, np.log10(comps[k])), color=col, radius=0.075).set_stroke(BG, width=1.1))
        xl = T("iteration", 14, INK).next_to(axes, RIGHT, buff=0.1).shift(0.75 * DOWN)
        self.add(head, cards, axes, curve, marks, xl)


class HistoryDiagnostics(Scene):
    def construct(self):
        self.camera.background_color = BG
        designs, comps, _ = mbb_history()
        head = header(
            "Reading an optimization history",
            "Four canonical patterns of objective (blue) and constraint violation (orange) and what they usually mean",
        )
        centers = [(-3.52, 0.75), (3.52, 0.75), (-3.52, -2.05), (3.52, -2.05)]
        titles = [
            ("Healthy convergence (computed)", GREEN),
            ("Oscillation (schematic)", ROSE),
            ("Infeasible stall (schematic)", ROSE),
            ("Premature stop (computed)", ROSE),
        ]
        notes = [
            "objective flattens, violation ≈ 0, design stops changing",
            "move limits or asymptotes too loose; filter missing → reduce move, keep_best",
            "constraint cannot be met or is badly scaled → rescale, check feasibility",
            "relative-change test met while still improving → tighten tol, check design change",
        ]
        it = np.arange(0, 120)
        h_obj = comps[3:123]
        osc = 220 + 60 * np.exp(-it / 25) + 14 * np.sin(it * 1.3) * np.exp(-it / 400)
        stall_obj = 300 - 80 * (1 - np.exp(-it / 15))
        stall_v = 0.35 * np.exp(-it / 12) + 0.15
        early = comps[3:24]
        series = [
            (h_obj, np.zeros_like(h_obj), len(h_obj)),
            (osc, 0.04 * np.abs(np.sin(it * 1.3)), 120),
            (stall_obj, stall_v, 120),
            (early, np.zeros_like(early), 21),
        ]
        g = Group()
        for (cx, cy), (title, tcol), note, (obj, vio, n) in zip(centers, titles, notes, series):
            top = max(380.0, float(np.max(obj[:n])) * 1.02)
            panel = rounded_panel([cx, cy, 0], 6.65, 2.6)
            tt = T(title, 17, tcol, BOLD).move_to([cx, cy + 1.03, 0])
            c2p, axes = make_plot_axes(
                origin=(cx - 2.9, cy - 0.75), width=5.8, height=1.45,
                xlim=(0, 120), ylim=(180, top), xticks=[0, 60, 120], yticks=[],
                x_label=None, y_label=None, tick_font=11.5,
            )
            ob = VMobject(color=BLUE, stroke_width=3).set_points_as_corners(
                [c2p(i, v) for i, v in enumerate(obj[:n])])
            vv = VMobject(color=ORANGE, stroke_width=3).set_points_as_corners(
                [c2p(i, 180 + (top - 180) * v) for i, v in enumerate(vio[:n])])
            parts = [panel, tt, axes, ob, vv]
            if n < 120:
                parts.append(DashedLine(c2p(n - 1, 180), c2p(n - 1, top), color=ROSE, stroke_width=2, dash_length=0.06))
                parts.append(T("stop", 12, ROSE, BOLD).next_to(c2p(n - 1, top - 10), RIGHT, buff=0.06))
            nt = T(note, 12.5, MUTED)
            if nt.width > 6.25:  # keep the note inside the 6.65-wide card
                nt.scale_to_fit_width(6.25)
            nt.move_to([cx, cy - 1.12, 0])
            parts.append(nt)
            g.add(*parts)
        self.add(head, g)


class BESORun(Scene):
    """A real BESO run (NumPy transcription of TopOpt.jl's loop, beso_data.py)."""

    def construct(self):
        from beso_data import cached

        self.camera.background_color = BG
        d = cached()
        frames, comps, vols = d["frames"], d["comps"], d["vols"]
        n = len(frames)
        self.add(header("A real BESO run on the cantilever",
                        "80×40 elements, V<sub>target</sub> = 0.5, er = 0.02, r<sub>min</sub> = 3, p = 3, "
                        "averaged sensitivities"))

        def design_img(fr):
            rgb = np.where(fr[..., None] > 0.5, np.array([30, 41, 59]), np.array([248, 250, 252])).astype(np.uint8)
            img = ImageMobject(np.kron(rgb, np.ones((8, 8, 1), dtype=np.uint8)))
            img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            img.width = 6.4
            return img.move_to([-3.35, 0.0, 0])

        box = Rectangle(width=6.45, height=3.25, stroke_color=PANEL_STROKE, stroke_width=1.5).move_to([-3.35, 0, 0])
        support = VGroup(*[Line([-6.6, y, 0], [-6.78, y - 0.14, 0], color=MUTED, stroke_width=2)
                           for y in np.linspace(-1.5, 1.5, 9)])
        load = arrow([-0.12, 0.6, 0], [-0.12, 0.02, 0], ORANGE, 4, 0.14)
        self.add(box, support, load)

        cmax = float(np.max(comps)) * 1.1
        c2p_c, ax_c = make_plot_axes((1.35, 0.55), 4.6, 1.75, (0, n), (0, cmax),
                                     [0, 20, 40, 60], [0, round(cmax / 2), round(cmax)],
                                     x_label=None, y_label="compliance c", y_label_buff=0.75, tick_font=14, label_font=16)
        c2p_v, ax_v = make_plot_axes((1.35, -2.35), 4.6, 1.75, (0, n), (0.4, 1.0),
                                     [0, 20, 40, 60], [0.5, 0.75, 1.0], ["0", "20", "40", "60"],
                                     x_label="iteration", y_label="volume", y_label_buff=0.75, tick_font=14, label_font=16)
        self.add(ax_c, ax_v, dashed_segment(c2p_v, 0, 0.5, n, 0.5, ORANGE),
                 M("target 0.5", 14, ORANGE).move_to(c2p_v(n * 0.85, 0.56)))

        img = design_img(frames[0])
        self.add(img)
        curve_c, curve_v, lab = VGroup(), VGroup(), VGroup()
        self.add(curve_c, curve_v, lab)
        for i in range(n):
            new = design_img(frames[i])
            self.remove(img)
            img = new
            self.add(img)
            self.remove(curve_c, curve_v, lab)
            pts_c = [c2p_c(j + 1, comps[j]) for j in range(i + 1)]
            pts_v = [c2p_v(j + 1, vols[j]) for j in range(i + 1)]
            curve_c = VGroup(Dot(pts_c[-1], color=BLUE, radius=0.05))
            curve_v = VGroup(Dot(pts_v[-1], color=TEAL, radius=0.05))
            if i:
                curve_c.add(VMobject(color=BLUE, stroke_width=3).set_points_as_corners(pts_c))
                curve_v.add(VMobject(color=TEAL, stroke_width=3).set_points_as_corners(pts_v))
            lab = VGroup(
                M(f"iteration {i + 1}", 20, INK, BOLD),
                M(f"c = {comps[i]:.1f}    volume = {vols[i]:.3f}", 18, MUTED),
            ).arrange(RIGHT, buff=0.5).move_to([-3.35, -2.25, 0])
            self.add(curve_c, curve_v, lab)
            self.wait(0.12 if i < n - 1 else 0.1)
        note = M(f"Volume reached at iteration {int(np.argmax(vols <= 0.5 + 1e-9)) + 1}; "
                 f"stopped at iteration {n} when the last 10 compliances changed by less than 0.01%. "
                 f"Final c = {float(d['cfinal']):.1f}.", 16, INK).move_to([0, -3.45, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(8.0)  # about 25 words


class BinaryComparison(Scene):
    """BESO, two GESO seeds and SIMP+MMA on the same half MBB beam (TopOpt.jl, data/runs1.jl)."""

    def construct(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
        from plotkit import field_image
        self.camera.background_color = BG
        D = Path(__file__).resolve().parent / "data"
        self.add(header("Hard-kill and density methods on one beam",
                        "half MBB 120 × 40, V = 0.5, filter radius 3; every c evaluated with E_min = 10⁻³ (computed with TopOpt.jl)"))
        cases = [("bin_beso.txt", "BESO", "c = 170.4, 67 analyses"),
                 ("bin_geso1.txt", "GESO, seed 1", "c = 174.0, 29 analyses"),
                 ("bin_geso2.txt", "GESO, seed 2", "c = 174.2, 62 analyses"),
                 ("bin_simp.txt", "SIMP + MMA87 (filtered densities)", "c = 196.1 gray; 171.8 after thresholding at 0.5")]
        w = 5.6
        for i, (f, title, note) in enumerate(cases):
            a = np.loadtxt(D / f).reshape(40, 120)[::-1]
            cx = -3.2 + 6.4 * (i % 2); cy = 1.05 - 2.75 * (i // 2)
            self.add(field_image(a, w, (cx, cy), cmap="density", vmin=0, vmax=1, scale=4))
            self.add(M(title, 17, INK, BOLD).move_to([cx, cy + w / 6 + 0.25, 0]))
            self.add(M(note, 15, MUTED).move_to([cx, cy - w / 6 - 0.22, 0]))
        self.add(M("The binary designs differ by about 2% (170.4 to 174.2); the thresholded SIMP design (171.8) uses volume 0.506, not 0.5.", 16, INK).move_to([0, -3.65, 0]))


# ---------------------------------------------------------------------------
# BESO with and without sensitivity averaging (computed)
# ---------------------------------------------------------------------------


class BESOAveraging(Scene):
    def construct(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
        from beso_data import averaging_study
        from plotkit import field_image

        self.camera.background_color = BG
        d = averaging_study()
        self.add(header("Why BESO averages sensitivities with the previous iteration",
                        "80×40 cantilever, V = 0.5, er = 0.02, r<sub>min</sub> = 3; averaging on (TopOpt default) vs off (computed)"))
        i = 50  # iteration 51 of the averaged run
        R, A = d["raws_on"][i], d["avgs_on"][i]
        n = int(round(d["vols_on"][i] * R.size))
        prev = d["frames_on"][i - 1].T.ravel() > 0.5
        grid = lambda v: v.reshape(80, 40).T[::-1]
        lo, hi = 1e-4, float(max(R.max(), A.max()))
        W = 3.2
        cx = (-5.0, -1.55)
        self.add(M(f"iteration {i + 1} of the averaged run", 16, INK, BOLD).move_to([-3.28, 2.25, 0]))
        for k, (v, title) in enumerate(((R, "raw filtered sensitivity"), (A, "averaged (½ new + ½ previous)"))):
            self.add(field_image(grid(np.clip(v, lo, None)), W, (cx[k], 1.0), cmap="seq", vmin=np.log10(lo), vmax=np.log10(hi), log=True, scale=6))
            self.add(M(title, 14, INK).move_to([cx[k], 1.98, 0]))
            th = np.sort(v)[::-1][n - 1]
            nxt = v >= th
            rgb = np.full((R.size, 3), 248)
            rgb[prev & nxt] = (148, 163, 184)
            rgb[prev & ~nxt] = (225, 29, 72)
            rgb[~prev & nxt] = (21, 128, 61)
            img = ImageMobject(np.kron(grid_rgb(rgb), np.ones((6, 6, 1))).astype(np.uint8))
            img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            img.set_width(W).move_to([cx[k], -1.0, 0])
            self.add(img, Rectangle(width=img.width, height=img.height, color=AXIS, stroke_width=1.4).move_to(img.get_center()))
            rem, add = int((prev & ~nxt).sum()), int((~prev & nxt).sum())
            self.add(M(f"next design: {rem} removed, {add} added", 14, INK).move_to([cx[k], -0.02, 0]))
        self.add(M("sensitivity: light = low, dark = high (log scale, 10⁻⁴ to max)", 12, MUTED).move_to([-3.28, -2.45, 0]))
        self.add(legend_block([legend_row("kept", "#94A3B8", font_size=13), legend_row("removed", ROSE, font_size=13), legend_row("added", GREEN, font_size=13)], (0, 0))
                 .arrange(RIGHT, buff=0.35).move_to([-3.28, -2.05, 0]))
        # right: flips and compliance histories
        def flips(F):
            B = F > 0.5
            return (B[1:] != B[:-1]).reshape(len(B) - 1, -1).sum(1)
        nmax = max(len(d["frames_on"]), len(d["frames_off"]))
        c2p, ax = make_plot_axes((1.3, 0.35), 5.0, 1.75, (0, 80), (0, 320), [0, 20, 40, 60, 80], [0, 100, 200, 300],
                                 x_label=None, y_label="elements flipped", tick_font=12, label_font=14, y_label_buff=0.55)
        c2q, axq = make_plot_axes((1.3, -2.35), 5.0, 1.75, (0, 80), (35, 70), [0, 20, 40, 60, 80], [40, 50, 60, 70],
                                  x_label="iteration", y_label="compliance", tick_font=12, label_font=14, y_label_buff=0.55)
        self.add(ax, axq)
        for tag, col in (("off", ORANGE), ("on", BLUE)):
            fl = flips(d[f"frames_{tag}"])
            self.add(VMobject(stroke_color=col, stroke_width=2.2).set_points_as_corners([c2p(j + 2, min(v, 320)) for j, v in enumerate(fl)]))
            cs = d[f"comps_{tag}"]
            self.add(VMobject(stroke_color=col, stroke_width=2.2).set_points_as_corners([c2q(j + 1, min(max(v, 35), 70)) for j, v in enumerate(cs)]))
        st = {}
        for tag in ("on", "off"):
            fl = flips(d[f"frames_{tag}"])
            st[tag] = (int(d[f"iters_{tag}"]), float(d[f"cfinal_{tag}"]), float(fl[39:].mean()))
        self.add(legend_block([legend_row(f"averaging on: {st['on'][0]} iterations, c = {st['on'][1]:.2f}, {st['on'][2]:.1f} flips/iteration after it. 40", BLUE, font_size=13),
                               legend_row(f"averaging off: {st['off'][0]} iterations, c = {st['off'][1]:.2f}, {st['off'][2]:.1f} flips/iteration after it. 40", ORANGE, font_size=13)], (0, 0))
                 .move_to([2.3, -3.45, 0]))


def grid_rgb(rgb):
    return rgb.reshape(80, 40, 3).transpose(1, 0, 2)[::-1]
