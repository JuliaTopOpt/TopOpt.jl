"""Manim figures for Chapter 32, "Reading a Result"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# Computed galleries (TopOpt.jl SIMP runs with the 88-line OC update, see data14.py)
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
            (-3.5, 1.0, "good", "Reference: p = 3, r = 3h", "clear members; the gray is the filtered edge band", GREEN),
            (3.5, 1.0, "nofilt", "No filter (p = 3)", "checkerboards and one-node hinges: add a filter", ROSE),
            (-3.5, -1.9, "p1", "No penalization (p = 1)", "gray mush; low c is not a real 0/1 design: use p ≈ 3", ORANGE),
            (3.5, -1.9, "blur", "Filter too large (r = 12h)", "thick blurred members, high c: reduce r", PURPLE),
        ]
        out = Group()
        for cx, cy, key, t1, t2, col in specs:
            out.add(T(t1, 17, col, BOLD).move_to([cx, cy + 1.05, 0]))
            im, fr = _framed(d[key], 5.4, [cx, cy - 0.05, 0])
            out.add(im, fr)
            out.add(VGroup(T(t2, 13, MUTED), T(f"(c = {d[key + '_c'][-1]:.0f}, gray {100 * _gray(d[key]):.0f}%)", 13, MUTED))
                    .arrange(DOWN, buff=0.05).move_to([cx, cy - 1.25, 0]))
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
            c2p, ax = make_plot_axes(origin=(cx - 1.5, -1.9), width=3.4, height=2.8, xlim=(0, 1), ylim=(0, 0.6),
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
        c2p, ax = make_plot_axes(origin=(-6.05, -2.1), width=5.35, height=3.2, xlim=(0, n), ylim=(np.log10(180), np.log10(2000)),
                                 xticks=list(range(0, n + 1, 50)), yticks=[np.log10(v) for v in [200, 500, 1000, 2000]],
                                 ytick_labels=["200", "500", "1000", "2000"], x_label="iteration", label_font=15, tick_font=12, x_label_buff=0.42)
        pts = [c2p(i + 1, np.log10(min(max(v, 180), 2000))) for i, v in enumerate(c)]
        out.add(ax, VMobject(color=BLUE, stroke_width=3.4).set_points_as_corners(pts))
        i90 = int(np.argmax(c <= c[-1] * 1.05))
        out.add(DashedLine(c2p(i90 + 1, np.log10(180)), c2p(i90 + 1, np.log10(2000)), color=AXIS, stroke_width=1.6, dash_length=0.06))
        out.add(T(f"dashed: within 5% of final c (iteration {i90 + 1})", 14, MUTED).move_to(c2p(n * 0.62, np.log10(1300))))
        out.add(T(f"final c = {c[-1]:.1f} after {n} iterations", 14, INK).move_to(c2p(n * 0.62, np.log10(900))))
        out.add(T("Gray fraction and non-discreteness", 18, ORANGE, BOLD).move_to([3.55, 1.65, 0]))
        c2q, ax2 = make_plot_axes(origin=(1.05, -2.1), width=5.35, height=3.2, xlim=(0, n), ylim=(0, 1),
                                  xticks=list(range(0, n + 1, 50)), yticks=[0, 0.25, 0.5, 0.75, 1], ytick_labels=["0", "25%", "50%", "75%", "100%"],
                                  x_label="iteration", label_font=15, tick_font=12, x_label_buff=0.42)
        gp = [c2q(i + 1, v) for i, v in enumerate(g)]
        mp = [c2q(i + 1, v) for i, v in enumerate(m)]
        out.add(ax2, VMobject(color=ORANGE, stroke_width=3.4).set_points_as_corners(gp[: n]), VMobject(color=PURPLE, stroke_width=3.4).set_points_as_corners(mp[: n]))
        leg = VGroup(legend_row("elements with 0.1 &lt; ρ &lt; 0.9", ORANGE, font_size=13), legend_row("M_nd = 4 mean ρ(1 − ρ)", PURPLE, font_size=13)).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(c2q(n * 0.62, 0.85))
        out.add(leg)
        foot = T("Compliance and gray fraction plateau after about 40 iterations; the remaining iterations only polish the design.", 14, MUTED).move_to([0, -3.25, 0])
        self.add(head, out, foot)


# ---------------------------------------------------------------------------
# Computed replacements for the schematic dashboard and history animations,
# and the local-minima gallery (data14b.py; TopOpt.jl runs in ../15-examples/runs)
# ---------------------------------------------------------------------------

from data14b import mesh_check as _mesh_check, gradcheck as _gradcheck, load as _load_b, phys_compliance as _phys_c, TOPOPT_RUNS as _RUNS  # noqa: E402


def _panel_title(text, center, color=INK):
    return T(text, 17, color, BOLD).move_to(center)


class VerificationDashboardComputed(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_runs()
        head = header(
            "Five checks on one returned design",
            "Reference cantilever 120 × 40, volume fraction 0.5, p = 3, r = 3h, OC update; every number is computed",
        )
        out = Group()
        # top row: 3 panels; bottom row: 2 panels
        P = [(-4.75, 0.75, 4.35, 3.2), (0.0, 0.75, 4.95, 3.2), (4.75, 0.75, 4.35, 3.2), (-3.4, -2.35, 6.6, 2.75), (3.4, -2.35, 6.6, 2.75)]
        for cx, cy, w, h in P:
            out.add(rounded_panel([cx, cy, 0], w, h))
        good = d["good"]
        # 1 grayness
        cx, cy = P[0][:2]
        out.add(_panel_title("1  Grayness (physical field)", [cx, cy + 1.35, 0], BLUE))
        im, fr = _framed(good, 3.3, [cx, cy + 0.45, 0])
        out.add(im, fr)
        bins = np.linspace(0, 1, 11)
        hh, _ = np.histogram(good.ravel(), bins=bins)
        hh = hh / good.size
        base = np.array([cx - 1.95, cy - 1.3, 0])
        for i in range(10):
            bh = 0.85 * hh[i] / hh.max()
            out.add(Rectangle(width=0.17, height=max(bh, 0.01), stroke_width=0, fill_color=BLUE if 1 <= i <= 8 else AXIS, fill_opacity=0.85).move_to(base + np.array([0.19 * i + 0.095, bh / 2, 0])))
        out.add(Line(base, base + np.array([1.9, 0, 0]), color=AXIS, stroke_width=1.2))
        out.add(T("0", 13, MUTED).next_to(base, DOWN, buff=0.05), T("1", 13, MUTED).next_to(base + np.array([1.9, 0, 0]), DOWN, buff=0.05),
                T("density", 13, MUTED).next_to(base + np.array([0.95, 0, 0]), DOWN, buff=0.05))
        col1 = VGroup(T(f"gray (0.1–0.9): {100 * _gray(good):.0f}%", 13, INK),
                      TL(rf"$M_{{nd}}$ = {100 * _mnd(good):.0f}\%", 13, INK),
                      TL(r"(mean of $4\rho(1-\rho)$)", 13, MUTED),
                      T("caused by the filter", 13, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        col1.scale_to_fit_width(min(col1.width, 1.95))  # keep it clear of the histogram and inside the panel
        out.add(col1.move_to([cx + 1.1, cy - 0.88, 0]))
        # 2 mesh dependence (radius fixed in length)
        cx, cy = P[1][:2]
        out.add(_panel_title("2  Mesh refinement, r fixed in length", [cx, cy + 1.35, 0], GREEN))
        mc = _mesh_check()
        for k, (nx, r) in enumerate([(60, "1.5h"), (120, "3h"), (240, "6h")]):
            x = good if nx == 120 else mc[f"m{nx}"]
            c = d["good_c"][-1] if nx == 120 else mc[f"m{nx}_c"][-1]
            yy = cy + 0.75 - 0.78 * k
            im, fr = _framed(x, 1.85, [cx - 1.15, yy, 0])
            out.add(im, fr)
            out.add(VGroup(T(f"{nx} × {nx // 3}, r = {r}", 13, INK), T(f"c = {c:.1f}", 13, INK)).arrange(DOWN, buff=0.04).move_to([cx + 1.15, yy, 0]))
        out.add(T("same layout on every mesh", 12, MUTED).move_to([cx, cy - 1.36, 0]))
        # 3 feasibility and the 0/1 check
        cx, cy = P[2][:2]
        out.add(_panel_title("3  Constraints, re-evaluated", [cx, cy + 1.35, 0], ORANGE))
        vf = float(good.mean())
        b = (good > 0.5).astype(float)
        cb = _phys_c(b)
        cg = _phys_c(good)
        rows = [
            ("volume fraction (bound 0.5)", f"{vf:.3f}"),
            ("compliance, filtered field", f"{cg:.1f}"),
            ("thresholded at 0.5: volume", f"{b.mean():.3f}"),
            ("thresholded at 0.5: compliance", f"{cb:.1f}"),
        ]
        for k, (a, v) in enumerate(rows):
            yy = cy + 0.75 - 0.42 * k
            out.add(T(a, 13, INK).move_to([cx - 0.45, yy, 0]))
            out.add(T(v, 14, ORANGE, BOLD).move_to([cx + 1.65, yy, 0]))
        out.add(VGroup(T(f"The 0/1 design uses {100 * (b.mean() / 0.5 - 1):.1f}% more", 11, MUTED),
                       T("material than allowed: report", 11, MUTED), T("both, or project instead.", 11, MUTED))
                .arrange(DOWN, buff=0.04).move_to([cx, cy - 1.12, 0]))
        # 4 start dependence
        cx, cy = P[3][:2]
        out.add(_panel_title("4  Second and third starting designs", [cx, cy + 1.15, 0], PURPLE))
        for k, (lab, key) in enumerate([("uniform", "good"), ("random", "rand"), ("holes", "holes")]):
            xx = cx - 2.15 + 2.15 * k
            im, fr = _framed(d[key], 1.95, [xx, cy + 0.2, 0])
            out.add(im, fr)
            out.add(T(f"{lab}: c = {d[key + '_c'][-1]:.1f}", 13, INK).move_to([xx, cy - 0.6, 0]))
        cs = [d[k + "_c"][-1] for k in ["good", "rand", "holes"]]
        out.add(VGroup(T(f"different layouts within {100 * (max(cs) - min(cs)) / min(cs):.0f}% in compliance:", 12, MUTED), T("report the non-uniqueness", 12, MUTED))
                .arrange(DOWN, buff=0.04).move_to([cx, cy - 1.02, 0]))
        # 5 gradient check
        cx, cy = P[4][:2]
        out.add(_panel_title("5  Gradient check (adjoint vs finite differences)", [cx, cy + 1.15, 0], ROSE))
        gc = _gradcheck(d["good_raw"].T.ravel())
        c2p, ax = make_plot_axes(origin=(cx - 2.2, cy - 0.78), width=3.3, height=1.55, xlim=(-10, -1), ylim=(-11, 0.5),
                                 xticks=[-10, -7, -4, -1], yticks=[-10, -5, 0], xtick_labels=["1e-10", "1e-7", "1e-4", "0.1"],
                                 ytick_labels=["1e-10", "1e-5", "1"], tick_font=10, label_font=12, x_label="step h", x_label_buff=0.46)  # raised: the label sat on the panel border
        out.add(ax)
        lh = np.log10(gc["h"])
        for key, col in [("central", BLUE), ("forward", ORANGE)]:
            v = np.log10(np.maximum(gc[key], 1e-11))
            out.add(VMobject(color=col, stroke_width=3).set_points_as_corners([c2p(a, b) for a, b in zip(lh, v)]))
        i = int(np.argmin(gc["central"]))
        out.add(Dot(c2p(lh[i], np.log10(gc["central"][i])), radius=0.05, color=BLUE))
        col5 = VGroup(legend_row("central", BLUE, font_size=12), legend_row("forward", ORANGE, font_size=12),
                      T("best central error", 12, INK), T(f"{gc['central'][i]:.0e} at h = {gc['h'][i]:.0e}", 12, INK),
                      T("y: relative error along", 11, MUTED), T("a random unit direction", 11, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        col5.scale_to_fit_width(min(col5.width, 1.8))  # right of the plot, inside the panel
        out.add(col5.move_to([cx + 1.32, cy - 0.15, 0], aligned_edge=LEFT))
        self.add(head, out)


class LocalMinimaGallery(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _load_b()
        head = header(
            "One problem, six local optima",
            "Half MBB beam 120 × 40, volume fraction 0.5, p = 3, r = 3h, OC; only the start or the schedule changes",
        )
        specs = [
            ("mbb_uniform", "uniform start 0.5"),
            ("mbb_rand1", "random start, seed 1"),
            ("mbb_rand2", "random start, seed 2"),
            ("mbb_holes", "start with eight holes"),
            ("mbb_cont", "continuation p = 1 → 3"),
            ("mbb_move", "move limit 0.05 (not 0.2)"),
        ]
        cs = [d[k + "_c"][-1] for k, _ in specs]
        cmin = min(cs)
        out = Group()
        for i, (key, lab) in enumerate(specs):
            cx = -4.6 + 4.6 * (i % 3)
            cy = 1.05 - 2.75 * (i // 3)
            out.add(T(lab, 16, INK, BOLD).move_to([cx, cy + 0.95, 0]))
            im, fr = _framed(d[key], 4.2, [cx, cy - 0.05, 0])
            out.add(im, fr)
            c = d[key + "_c"][-1]
            out.add(T(f"c = {c:.1f}   (+{100 * (c - cmin) / cmin:.1f}%)", 14, MUTED).move_to([cx, cy - 0.95, 0]))
        foot = T(f"Compliances span {100 * (max(cs) - cmin) / cmin:.1f}%: 'the optimum' is really a family of nearly equal local optima.", 15, INK).move_to([0, -3.45, 0])
        self.add(head, out, foot)


def _runs_arr(name):
    a = np.loadtxt(_RUNS / name)
    return a.T[::-1, :]


class HistoryDiagnosticsComputed(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "What a history reveals: one healthy run and two failures",
            "Computed: TopOpt.jl MMA87 (left, right) and OC with TopOpt.jl solves (middle), all on the 60 × 20 cantilever",
        )
        out = Group()
        for cx in (-4.75, 0.0, 4.75):
            out.add(rounded_panel([cx, -0.45, 0], 4.55, 5.75))
        # (a) continuation with KKT residual
        cx = -4.75
        h5 = np.loadtxt(_RUNS / "step5_hist.txt")
        marks = np.atleast_1d(np.loadtxt(_RUNS / "step5_marks.txt")).astype(int)
        kkt = np.loadtxt(_RUNS / "step5_kkt.txt")
        n = len(h5)
        out.add(T("Continuation p = 1 → 3", 16, BLUE, BOLD).move_to([cx, 2.15, 0]))
        xt = list(range(0, n + 1, 250))
        c2p, ax = make_plot_axes(origin=(cx - 1.6, -0.1), width=3.5, height=1.45, xlim=(0, n), ylim=(np.log10(130), np.log10(230)),
                                 xticks=xt, xtick_labels=[None] * len(xt), yticks=[np.log10(v) for v in (150, 200)],
                                 ytick_labels=["150", "200"], tick_font=10)
        out.add(ax)
        out.add(VMobject(color=BLUE, stroke_width=2.6).set_points_as_corners([c2p(i + 1, np.log10(np.clip(v, 130, 230))) for i, v in enumerate(h5[:, 0])]))
        c2k, axk = make_plot_axes(origin=(cx - 1.6, -2.45), width=3.5, height=2.1, xlim=(0, n), ylim=(-4, 3),
                                  xticks=xt, yticks=[-4, -2, 0, 2], ytick_labels=["1e-4", "0.01", "1", "100"],
                                  x_label="MMA iteration", label_font=13, tick_font=10, x_label_buff=0.47)
        out.add(axk)
        kk = np.log10(np.maximum(kkt, 1e-4))
        out.add(VMobject(color=ROSE, stroke_width=2.0).set_points_as_corners([c2k(i + 1, np.clip(v, -4, 3)) for i, v in enumerate(kk)]))
        for m in marks[:-1]:
            out.add(DashedLine(c2p(m + 0.5, np.log10(130)), c2p(m + 0.5, np.log10(230)), color=AXIS, stroke_width=1.1, dash_length=0.05))
            out.add(DashedLine(c2k(m + 0.5, -4), c2k(m + 0.5, 3), color=AXIS, stroke_width=1.1, dash_length=0.05))
        # labels added after the dashed p-steps, on a panel-coloured backing so no dash runs through them
        # top-right corners, right of the last p-step: the stages are narrower than the labels
        for lab in (T("compliance", 11, BLUE).move_to(c2p(n, np.log10(221)), aligned_edge=RIGHT).shift(RIGHT * 0.2),
                    T("KKT residual", 11, ROSE).move_to(c2k(n, 2.4), aligned_edge=RIGHT).shift(RIGHT * 0.2)):
            lab.add_background_rectangle(color=PANEL, opacity=1, buff=0.04)
            out.add(lab)
        out.add(VGroup(T("dashed: p raised; only the last", 10, MUTED), T("stage meets kkt ≤ 1e-4", 10, MUTED)).arrange(DOWN, buff=0.04).move_to([cx, 1.7, 0]))
        # (b) OC oscillation
        cx = 0.0
        d = _load_b()
        ok, osc = d["oc_ok_c"], d["oc_osc_c"]
        out.add(T("Oscillation: step too aggressive", 16, ORANGE, BOLD).move_to([cx, 2.15, 0]))
        c2q, ax2 = make_plot_axes(origin=(cx - 1.5, -2.55), width=3.45, height=3.6, xlim=(0, len(ok)), ylim=(2, 10),
                                  xticks=[0, 20, 40, 60], yticks=[2, 4, 6, 8, 10], ytick_labels=["100", "1e4", "1e6", "1e8", "1e10"],
                                  x_label="OC iteration", y_label="compliance", y_label_buff=0.62, label_font=13, tick_font=10, x_label_buff=0.47)
        out.add(ax2)
        for arr, col in [(osc, ORANGE), (ok, GREEN)]:
            out.add(VMobject(color=col, stroke_width=2.6).set_points_as_corners([c2q(i + 1, np.clip(np.log10(v), 2, 10)) for i, v in enumerate(arr)]))
        out.add(VGroup(legend_row("move 0.2, η = 0.5", GREEN, font_size=11), legend_row("move 1.0, η = 2", ORANGE, font_size=11)).arrange(DOWN, aligned_edge=LEFT, buff=0.04).move_to([cx, 1.35, 0]))
        out.add(T(f"final c: {ok[-1]:.0f} vs {osc[-1]:.0e}, still jumping".replace("e+0", "e"), 11, MUTED).move_to([cx, 1.8, 0]))  # between title and legend, clear of the spikes
        # (c) infeasible
        cx = 4.75
        inf = np.loadtxt(_RUNS / "path_infeas.txt")
        fea = np.loadtxt(_RUNS / "path_feas.txt")
        csolid = 107.39892641483789
        out.add(T("Infeasible: bound below the solid's c", 16, ROSE, BOLD).move_to([cx, 2.15, 0]))
        nn = max(len(inf), len(fea))
        c2r, ax3 = make_plot_axes(origin=(cx - 1.5, -2.55), width=3.45, height=3.2, xlim=(0, nn), ylim=(-0.6, 0.6),
                                  xticks=[0, 50, 100, 150], yticks=[-0.5, 0, 0.5], ytick_labels=["−0.5", "0", "0.5"],
                                  x_label="MMA iteration", label_font=13, tick_font=10, x_label_buff=0.47)
        out.add(ax3, DashedLine(c2r(0, 0), c2r(nn, 0), color=AXIS, stroke_width=1.2, dash_length=0.05))
        for arr, cmax, col in [(inf, 0.8 * csolid, ROSE), (fea, 2.0 * csolid, GREEN)]:
            g = arr[:, 2] / cmax - 1
            out.add(VMobject(color=col, stroke_width=2.6).set_points_as_corners([c2r(i + 1, np.clip(v, -0.6, 0.6)) for i, v in enumerate(g)]))
        out.add(VGroup(legend_row("c ≤ 2 c_solid (feasible)", GREEN, font_size=11), legend_row("c ≤ 0.8 c_solid", ROSE, font_size=11)).arrange(DOWN, aligned_edge=LEFT, buff=0.04).move_to([cx + 0.45, 1.45, 0]))
        out.add(T("constraint c / c_max − 1 (≤ 0 is feasible)", 11, MUTED).move_to([cx + 0.1, 0.92, 0]))
        self.add(head, out)
