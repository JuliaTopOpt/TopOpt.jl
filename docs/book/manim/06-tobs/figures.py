"""Static Manim figures for Chapter 16, "Binary Optimization with TOBS"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Target relaxation
# ---------------------------------------------------------------------------


class TOBSTargetRelaxation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Target relaxation bounds each linearized constraint step",
            "Target is flat far from g and tracks the bound near g; illustrative ε₁ = 0.25, ε₂ = 0.35",
        )

        panel = rounded_panel([0, -0.35, 0], 10.0, 4.55)
        c2p, axes = make_plot_axes(
            origin=(-3.95, -1.95),
            width=7.90,
            height=3.35,
            xlim=(0, 2),
            ylim=(-0.45, 0.50),
            xticks=[0, 0.5, 1.0, 1.5, 2.0],
            yticks=[-0.4, -0.2, 0, 0.2, 0.4],
            ytick_labels=["−0.4", "−0.2", "0", "0.2", "0.4"],
            x_label="bound ratio  ḡ / g",
            y_label="target ratio  Δg / g",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.85,
        )
        eps1, eps2 = 0.25, 0.35
        r_lo, r_hi = 1.0 - eps1, 1.0 + eps2

        def rect_region(x0, x1, col, op):
            x_left = c2p(x0, -0.45)[0]
            x_right = c2p(x1, -0.45)[0]
            y_bottom = c2p(0, -0.45)[1]
            y_top = c2p(0, 0.50)[1]
            return Rectangle(
                width=x_right - x_left,
                height=y_top - y_bottom,
                fill_color=col,
                fill_opacity=op,
                stroke_width=0,
            ).move_to([(x_left + x_right) / 2, (y_bottom + y_top) / 2, 0])

        shades = VGroup(
            rect_region(0.0, r_lo, ROSE, 0.07),
            rect_region(r_lo, r_hi, BLUE, 0.06),
            rect_region(r_hi, 2.0, GREEN, 0.07),
        )

        seg1 = Line(c2p(0.0, -eps1), c2p(r_lo, -eps1), color=INK, stroke_width=4.6)
        seg2 = Line(c2p(r_lo, -eps1), c2p(r_hi, eps2), color=INK, stroke_width=4.6)
        seg3 = Line(c2p(r_hi, eps2), c2p(2.0, eps2), color=INK, stroke_width=4.6)
        bp1 = Dot(c2p(r_lo, -eps1), color=INK, radius=0.075).set_stroke(BG, width=1.2)
        bp2 = Dot(c2p(r_hi, eps2), color=INK, radius=0.075).set_stroke(BG, width=1.2)
        guide1 = dashed_segment(c2p, r_lo, -0.45, r_lo, -eps1, color=GRID)
        guide2 = dashed_segment(c2p, r_hi, -0.45, r_hi, eps2, color=GRID)

        lab1 = T("strongly violated", 19, ROSE, BOLD).move_to(c2p(0.375, 0.22))
        lab2 = T("near the bound", 19, BLUE, BOLD).move_to(c2p(1.05, -0.30))
        lab3 = VGroup(
            T("comfortably", 18, GREEN, BOLD),
            T("feasible", 18, GREEN, BOLD),
        ).arrange(DOWN, buff=0.04).move_to(c2p(1.68, 0.14))

        self.add(head, panel, axes, shades, guide1, guide2, seg1, seg2, seg3, bp1, bp2, lab1, lab2, lab3)


# ---------------------------------------------------------------------------
# 2. Move caps on a schematic binary design
# ---------------------------------------------------------------------------


class TOBSMoveCaps(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Move caps limit how many elements flip per iteration",
            "Separate addition and removal caps keep each binary MILP step local",
        )

        panel = rounded_panel([0, -0.35, 0], 11.5, 4.65)

        design = np.array(
            [
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
                [1, 1, 1, 0, 0, 0, 1, 1, 1, 0],
                [1, 1, 1, 1, 0, 0, 0, 1, 1, 1],
                [1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            ],
            dtype=float,
        )
        rows, cols = design.shape
        cell = 0.33
        spacing = 0.37
        grid_cx, grid_cy = -3.45, -0.35

        def bin_color(v):
            return ManimColor("#334155") if v > 0.5 else ManimColor("#F8FAFC")

        grid = cell_squares(
            design,
            [grid_cx, grid_cy],
            cell_size=cell,
            spacing=spacing,
            color_func=bin_color,
            stroke_color=GRID,
            stroke_width=1.1,
        )

        def cell_xy(r, c):
            x = grid_cx + (c - (cols - 1) / 2) * spacing
            y = grid_cy + ((rows - 1) / 2 - r) * spacing
            return x, y

        markers = VGroup()
        for r, c in [(0, 7), (2, 4), (8, 8)]:
            x, y = cell_xy(r, c)
            markers.add(
                Circle(radius=0.115, fill_color=GREEN_BG, fill_opacity=1, stroke_color=GREEN, stroke_width=2.0).move_to([x, y, 0]),
                T("+", 15, GREEN, BOLD).move_to([x, y, 0]),
            )
        for r, c in [(4, 9), (6, 3), (9, 4)]:
            x, y = cell_xy(r, c)
            markers.add(
                Circle(radius=0.115, fill_color="#FFF1F2", fill_opacity=1, stroke_color=ROSE, stroke_width=2.0).move_to([x, y, 0]),
                T("−", 15, ROSE, BOLD).move_to([x, y, 0]),
            )

        gnote = T("schematic 10×10 binary design", 18, MUTED).move_to([grid_cx, -2.5, 0])

        xcol = 1.95

        def plus_icon():
            return VGroup(
                Circle(radius=0.14, fill_color=GREEN_BG, fill_opacity=1, stroke_color=GREEN, stroke_width=2.0),
                T("+", 18, GREEN, BOLD),
            ).arrange(ORIGIN)

        def minus_icon():
            return VGroup(
                Circle(radius=0.14, fill_color="#FFF1F2", fill_opacity=1, stroke_color=ROSE, stroke_width=2.0),
                T("−", 18, ROSE, BOLD),
            ).arrange(ORIGIN)

        add_head = VGroup(plus_icon(), T("Addition cap", 22, GREEN, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, 0.85, 0])
        add_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, 0.25, 0])
        rem_head = VGroup(minus_icon(), T("Removal cap", 22, ROSE, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, -0.65, 0])
        rem_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, -1.25, 0])
        note = M("β<sub>a</sub> = β<sub>r</sub> = 0.1", 20, MUTED).move_to([xcol, -2.05, 0])

        self.add(head, panel, grid, markers, gnote, add_head, add_txt, rem_head, rem_txt, note)


# ---------------------------------------------------------------------------
# 3. Target relaxation versus removal cap: iteration count
# ---------------------------------------------------------------------------


class TOBSIterationCount(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Target relaxation, not the removal cap, sets the pace",
            "a real TOBS run on the two schedules (left) and on the target rule (right), computed",
        )

        panel = rounded_panel([0, -0.35, 0], 13.4, 4.75)
        c2p, axes = make_plot_axes(
            origin=(-5.3, -1.95),
            width=6.0,
            height=3.35,
            xlim=(0, 80),
            ylim=(0.4, 1.05),
            xticks=[0, 20, 40, 60, 80],
            yticks=[0.5, 0.75, 1.0],
            ytick_labels=["0.50", "0.75", "1.00"],
            x_label="iteration k",
            y_label="constraint value g<sub>k</sub>",
            label_font=17,
            tick_font=14,
            x_label_buff=0.52,
            y_label_buff=0.92,
        )
        target_line = DashedLine(
            c2p(0, 0.5),
            c2p(80, 0.5),
            color=MUTED,
            stroke_width=2.2,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        target_lab = M("bound ḡ = 0.50", 17, MUTED, BOLD).move_to(c2p(34, 0.55))

        curve_target = plot_curve(c2p, lambda k: 0.99**k, (0.0, 80.0), TEAL, stroke_width=4.4)
        curve_cap = plot_curve(c2p, lambda k: 1.0 - 0.1 * k, (0.0, 5.8), ORANGE, stroke_width=3.8, dashed=True)

        k_cap = 5.0
        k_target = np.log(0.5) / np.log(0.99)
        dot_cap = Dot(c2p(k_cap, 0.5), color=ORANGE, radius=0.075).set_stroke(BG, width=1.2)
        lab_cap = M("k = 5", 18, ORANGE, BOLD).move_to(c2p(12.0, 0.60))
        dot_target = Dot(c2p(k_target, 0.5), color=TEAL, radius=0.075).set_stroke(BG, width=1.2)
        lab_target = M("k ≈ 69", 18, TEAL, BOLD).move_to(c2p(65.5, 0.58))

        legend = VGroup(
            legend_row(M("target-limited  (1−ε₁)<sup>k</sup>", 14, INK), TEAL, sample_width=0.38),
            legend_row(M("cap-limited  1 − kβ<sub>r</sub>", 14, INK), ORANGE, dashed=True, sample_width=0.38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(c2p(52.0, 0.9))

        h = _tobs_run()
        vol = h["vol"][:81]
        run_dots = VGroup(*[Dot(c2p(k, v), radius=0.035, color=ROSE) for k, v in enumerate(vol)])
        legend.add(legend_row(M("real TOBS run (80 × 50 cantilever)", 14, INK), ROSE, sample_width=0.38))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(c2p(52.0, 0.9))
        self.add(head, panel, axes, target_line, target_lab, curve_target, curve_cap, dot_cap, lab_cap, dot_target, lab_target, legend, run_dots)
        # inset: the target-relaxation rule itself, with the run's steps on it
        q2p, ax2 = make_plot_axes(origin=(2.0, -1.95), width=4.0, height=3.0, xlim=(0.4, 1.6), ylim=(-0.03, 0.03),
                                  xticks=[0.5, 1.0, 1.5], yticks=[-0.02, -0.01, 0, 0.01, 0.02],
                                  ytick_labels=["−0.02", "−0.01", "0", "0.01", "0.02"],
                                  x_label="bound ratio ḡ / g", y_label="target Δg / g",
                                  label_font=15, tick_font=12, x_label_buff=0.45, y_label_buff=0.8)
        e1 = e2 = 0.01
        rule = VMobject(color=INK, stroke_width=4).set_points_as_corners(
            [q2p(0.4, -e1), q2p(1 - e1, -e1), q2p(1 + e2, e2), q2p(1.6, e2)])
        g = h["vol"][:len(h["dg"])]
        pts = VGroup(*[Dot(q2p(0.5 / gk, dgk / gk), radius=0.04, color=ROSE) for gk, dgk in zip(g, h["dg"])])
        inset_t = M("the rule, ε<sub>1</sub> = ε<sub>2</sub> = 0.01", 14, INK, BOLD).move_to([4.0, 1.75, 0])
        notes = VGroup(M("strongly violated: Δg = −ε<sub>1</sub>g", 12, ROSE),
                       M("comfortably feasible: Δg = +ε<sub>2</sub>g", 12, GREEN)).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        notes.move_to([4.15, 1.25, 0])
        self.add(ax2, rule, pts, inset_t, notes)



# ---------------------------------------------------------------------------
# 4. Binary design, filtered field, and the accuracy of the linear model
# ---------------------------------------------------------------------------


def density_image(x, scale=6):
    lo = np.array([0xF8, 0xFA, 0xFC], dtype=float)
    hi = np.array([0x1E, 0x29, 0x3B], dtype=float)
    rgb = lo[None, None, :] + np.clip(x, 0, 1)[:, :, None] * (hi - lo)[None, None, :]
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))
    return ImageMobject(rgb.astype(np.uint8))


def tobs_linearization_data():
    """Binary 80x50 cantilever (thresholded SIMP design), its filtered field, and
    predicted vs actual compliance changes for k flips chosen by sensitivity."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import simp88 as S

    nelx, nely, p, rmin, emin = 80, 50, 3.0, 3.0, 1e-9
    KE = S.element_stiffness()
    edof = S._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = S.cantilever_bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    H, Hs = S._filter_matrix(nelx, nely, rmin)

    def evalc(x):
        xP = (H @ x) / Hs
        sK = (KE.ravel()[None, :] * (emin + xP[:, None] ** p * (1 - emin))).ravel()
        K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = (K + K.T) / 2
        U = np.zeros(ndof)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        Ue = U[edof]
        ce = np.einsum("ij,jk,ik->i", Ue, KE, Ue)
        c = float(((emin + xP ** p * (1 - emin)) * ce).sum())
        dc = -p * (1 - emin) * xP ** (p - 1) * ce
        return c, H @ (dc / Hs), xP

    _, _, info = S.simp(nelx, nely, 0.5, 3.0, rmin, S.cantilever_bc, maxit=150, return_info=True, tol=0.005)
    order = np.argsort(-info["x"])
    xb = np.zeros_like(info["x"])
    xb[order[: xb.size // 2]] = 1.0
    c0, g, xP = evalc(xb)
    solid = np.where(xb == 1)[0]
    rs = solid[np.argsort(-g[solid])]
    ks = [1, 10, 40, 100, 200, 400]
    pred, act = [], []
    for k in ks:
        dx = np.zeros_like(xb)
        dx[rs[:k]] = -1
        c1, _, _ = evalc(xb + dx)
        pred.append(float(g @ dx))
        act.append(c1 - c0)
    to_img = lambda v: v.reshape(nelx, nely).T
    return to_img(xb), to_img(xP), c0, ks, pred, act


class TOBSFilteredLinear(Scene):
    def construct(self):
        self.camera.background_color = BG
        xb, xP, c0, ks, pred, act = tobs_linearization_data()
        head = header(
            "Binary design, gray physics, and when the linear model holds",
            "80 × 50 cantilever with 4000 elements, density filter r = 3: removing the k least important solid elements",
        )
        imgs = Group()
        for arr, lab in [(xb, "binary design x (what the MILP sees)"), (xP, "filtered field ρ = Px (what the FEA sees)")]:
            im = density_image(arr, scale=6)
            im.set_width(3.3)
            imgs.add(Group(T(lab, 14, INK, BOLD), im).arrange(DOWN, buff=0.12))
        imgs.arrange(DOWN, buff=0.35).move_to([-4.15, -0.55, 0])

        c2p, axes = make_plot_axes(
            origin=(-0.9, -2.55), width=6.9, height=3.55,
            xlim=(0, 2.7), ylim=(-2, 2),
            xticks=[0, 1, 2, np.log10(400)], yticks=[-2, -1, 0, 1, 2],
            xtick_labels=["1", "10", "100", "400"],
            ytick_labels=["0.01", "0.1", "1", "10", "100"],
            x_label="number of removed elements k (log)",
            y_label="compliance increase (log)",
            label_font=15, tick_font=13, x_label_buff=0.5, y_label_buff=0.85,
        )
        lx = [np.log10(k) for k in ks]
        lp = [np.log10(v) for v in pred]
        la = [np.log10(v) for v in act]
        pl = VMobject(color=BLUE, stroke_width=3.4).set_points_as_corners([c2p(a, b) for a, b in zip(lx, lp)])
        al = VMobject(color=ROSE, stroke_width=3.4).set_points_as_corners([c2p(a, b) for a, b in zip(lx, la)])
        dots = VGroup(*[Dot(c2p(a, b), color=BLUE, radius=0.06) for a, b in zip(lx, lp)],
                      *[Dot(c2p(a, b), color=ROSE, radius=0.06) for a, b in zip(lx, la)])
        cap = DashedLine(c2p(np.log10(100), -2), c2p(np.log10(100), 2), color=MUTED, stroke_width=2, dash_length=0.06)
        cap_lab = T("2.5% of elements", 12.5, MUTED).next_to(c2p(np.log10(100), -1.75), LEFT, buff=0.08)
        leg = legend_block(
            [
                legend_row(M("predicted  ∇J · Δx", 14.5, INK), BLUE, sample_width=0.34),
                legend_row(M("actual  J(x + Δx) − J(x)", 14.5, INK), ROSE, sample_width=0.34),
            ],
            center=c2p(0.85, 1.45), buff=0.08,
        )
        r100 = act[ks.index(100)] / pred[ks.index(100)]
        r400 = act[-1] / pred[-1]
        note = T(f"actual/predicted: {r100:.2f} at k = 100,  {r400:.1f} at k = 400", 14, INK, BOLD).move_to([2.55, -3.45, 0])
        self.add(head, imgs, axes, pl, al, dots, cap, cap_lab, leg, note)


# ---------------------------------------------------------------------------
# Computed additions: a real TOBS run (manim/06-tobs/tobs_data.py)
# ---------------------------------------------------------------------------


def _tobs_cache(name, fn):
    import os
    import tempfile
    path = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / f"topopt-book-06-{name}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    d = fn()
    np.savez(path, **d)
    return d


def _tobs_run():
    def make():
        from tobs_data import run
        m, h = run()
        return h
    return _tobs_cache("tobs-run", make)


def _flip_image(prev, cur, nelx=80, nely=50, scale=6):
    """Solid dark, void light; elements added in this step green, removed red."""
    rgb = np.zeros((nely, nelx, 3))
    P = np.asarray(prev).reshape(nelx, nely).T
    C = np.asarray(cur).reshape(nelx, nely).T
    rgb[:] = np.array([0xF8, 0xFA, 0xFC]) / 255
    rgb[C > 0.5] = np.array([0x1E, 0x29, 0x3B]) / 255
    rgb[(C > 0.5) & (P < 0.5)] = np.array([0x16, 0xA3, 0x4A]) / 255
    rgb[(C < 0.5) & (P > 0.5)] = np.array([0xE1, 0x1D, 0x48]) / 255
    img = ImageMobject(np.kron((rgb * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return img


class TOBSRun(Scene):
    """Animation: a real TOBS run with every flip highlighted."""

    def construct(self):
        self.camera.background_color = BG
        h = _tobs_run()
        X, vol, c, add, rem = h["x"], h["vol"], h["c"], h["add"], h["rem"]
        n = len(vol) - 1
        self.add(header("A real TOBS run: every element is 0 or 1 at every iteration",
                        "80 × 50 cantilever, r<sub>min</sub> = 6, linear stiffness, ε₁ = ε₂ = 0.01, β<sub>a</sub> = β<sub>r</sub> = 0.1 (computed)"))
        self.add(rounded_panel([-2.95, -0.45, 0], 6.9, 5.7), rounded_panel([3.75, -0.45, 0], 5.4, 5.7))
        pos = np.array([-2.95, -0.1, 0])
        w = 5.6
        img = _flip_image(X[0], X[0]).move_to(pos)
        img.width = w
        self.add(img)
        self.add(M("<span foreground='#16A34A'>green: added</span> this step,  <span foreground='#E11D48'>red: removed</span>", 15, INK)
                 .move_to([-2.95, -2.35, 0]))
        c2p, ax = make_plot_axes(origin=(1.65, 0.05), width=4.3, height=1.95, xlim=(0, n), ylim=(0.45, 1.02),
                                 xticks=[0, 25, 50, 75, 100], yticks=[0.5, 0.75, 1.0], y_label="volume",
                                 tick_font=12, label_font=14, y_label_buff=0.55)
        q2p, ax2 = make_plot_axes(origin=(1.65, -2.75), width=4.3, height=1.95, xlim=(0, n), ylim=(20, 50),
                                  xticks=[0, 25, 50, 75, 100], yticks=[20, 30, 40, 50], x_label="iteration",
                                  y_label="compliance", tick_font=12, label_font=14, x_label_buff=0.4, y_label_buff=0.55)
        self.add(ax, ax2)
        self.add(VMobject(color=TEAL, stroke_width=2.5).set_points_as_corners(
            [c2p(k, max(0.99 ** k, 0.5)) for k in range(n + 1)]).set_fill(opacity=0))
        self.add(M("target schedule max((1−ε₁)<sup>k</sup>, 0.5)", 12, TEAL).move_to(c2p(66, 0.93)))
        lab = M("iteration 0", 17, INK, BOLD).move_to([-2.95, 2.1, 0])
        stat = M(" ", 14, INK).move_to([-2.95, -2.75, 0])
        self.add(lab, stat)
        vc = VMobject(color=ROSE, stroke_width=3.5).set_fill(opacity=0)
        cc = VMobject(color=ORANGE, stroke_width=3.5).set_fill(opacity=0)
        self.add(vc, cc)
        self.wait(2.5)
        for k in range(1, n + 1):
            new = _flip_image(X[k - 1], X[k]).move_to(pos)
            new.width = w
            pts_v = [c2p(i, vol[i]) for i in range(k + 1)]
            pts_c = [q2p(i, c[i]) for i in range(k + 1)]
            self.remove(img)
            img = new
            self.add(img)
            vc.set_points_as_corners(pts_v)
            cc.set_points_as_corners(pts_c)
            lab.become(M(f"iteration {k}", 17, INK, BOLD).move_to([-2.95, 2.1, 0]))
            stat.become(M(f"added {add[k - 1]},  removed {rem[k - 1]},  volume {vol[k]:.3f},  compliance {c[k]:.1f}", 14, INK)
                        .move_to([-2.95, -2.75, 0]))
            self.wait(0.15 if k < 90 else 0.3)
        self.add(M("After the volume reaches 0.5 (iteration 68) each step swaps up to 400 elements in and 400 out:"
                   " compliance oscillates until the iteration limit.", 13, MUTED).move_to([0.4, -3.6, 0]))
        self.wait(8)


def _knapsack_data():
    from tobs_data import Cantilever, target, tobs_step
    h = _tobs_run()
    m = Cantilever()
    x = h["x"][30]
    c, dc, vol, dv, rho = m.analyze(x)
    dg = target(vol, 0.5, 0.01, 0.01)
    out = dict(x=x, dc=dc, dv=dv, dg=dg, vol=vol)
    for beta, key in [(0.1, "b10"), (0.02, "b02")]:
        z, res = tobs_step(x, dc, dv, dg, beta, beta)
        z1 = z
        c1 = m.analyze(z1)[0]
        out[key] = z1
        out[key + "_c"] = c1
    out["c0"] = c
    return out


class TOBSKnapsack(Scene):
    """The binary LP at one iteration: sorted sensitivity per unit volume and the cut."""

    def construct(self):
        self.camera.background_color = BG
        d = _tobs_cache("knapsack", _knapsack_data)
        x, dc, dv, dg = d["x"], d["dc"], d["dv"], float(d["dg"])
        self.add(header("With only a volume constraint the binary LP is a knapsack",
                        "iteration 30 of the run: sensitivity per unit volume of every element, sorted (computed)"))
        self.add(rounded_panel([0, -0.45, 0], 12.8, 5.7))
        ratio = -dc / dv                       # stiffness value per unit volume (>= 0)
        z = d["b10"]
        solid = np.where(x > 0.5)[0]
        void = np.where(x < 0.5)[0]
        rs, rv = np.sort(ratio[solid]), np.sort(ratio[void])[::-1]
        lo, hi = np.log10(max(ratio.min(), 1e-3)), np.log10(ratio.max())
        c2p, ax = make_plot_axes(origin=(-5.6, -2.5), width=6.9, height=3.9, xlim=(0, len(x)), ylim=(lo, hi),
                                 xticks=[0, 1000, 2000, 3000, 4000], yticks=list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1)),
                                 x_label="elements, sorted", y_label="log<sub>10</sub>( −∂c/∂x<sub>e</sub> per unit volume )",
                                 tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.5)
        self.add(ax)
        allr = np.concatenate([rs, rv])
        flag = np.concatenate([np.isin(solid[np.argsort(ratio[solid])], np.where(z < 0.5)[0]),
                               np.isin(void[np.argsort(ratio[void])[::-1]], np.where(z > 0.5)[0])])
        kind = np.concatenate([np.zeros(len(rs)), np.ones(len(rv))])
        for i in range(0, len(allr), 4):
            col = (ROSE if kind[i] == 0 else GREEN) if flag[i] else (INK if kind[i] == 0 else "#94A3B8")
            self.add(Line(c2p(i, lo), c2p(i, np.log10(max(allr[i], 10 ** lo))), color=col, stroke_width=1.2))
        self.add(DashedLine(c2p(len(rs), lo), c2p(len(rs), hi), color=MUTED))
        self.add(M("solid elements (ascending):\nleast useful first", 13, INK).move_to(c2p(len(rs) * 0.3, hi - 0.25)))
        self.add(M("void elements\n(descending)", 13, MUTED).move_to(c2p(len(rs) + len(rv) * 0.6, hi - 0.25)))
        nr, na = int(((x > 0.5) & (z < 0.5)).sum()), int(((x < 0.5) & (z > 0.5)).sum())
        self.add(VGroup(M(f"volume {d['vol']:.3f}, target Δg = {dg:+.4f}", 14, INK),
                        M(f"<span foreground='{ROSE}'>removed: {nr}</span> solids, mostly the least valuable", 14, INK),
                        M(f"<span foreground='{GREEN}'>added: {na}</span> voids, the most valuable", 14, INK),
                        M("The LP spends the volume budget like a knapsack:\nremove cheap solids, add valuable voids,\nuntil Δg and the caps are used up.", 14, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.95, -0.3, 0]))


class TOBSStepCaps(Scene):
    """One TOBS step with the default 10% caps and with 2% caps."""

    def construct(self):
        self.camera.background_color = BG
        d = _tobs_cache("knapsack", _knapsack_data)
        x = d["x"]
        self.add(header("One TOBS step, before and after",
                        "iteration 30 of the run, the same linearization solved with flip caps β = 0.1 and β = 0.02 (computed)"))
        for k, (key, title) in enumerate([(None, "before (iteration 30)"), ("b10", "after, β = 0.1"), ("b02", "after, β = 0.02")]):
            cx = -4.45 + 4.45 * k
            self.add(rounded_panel([cx, -0.45, 0], 4.25, 5.7))
            self.add(T(title, 17, INK, BOLD).move_to([cx, 1.95, 0]))
            z = x if key is None else d[key]
            img = _flip_image(x, z).move_to([cx, 0.2, 0])
            img.width = 3.9
            self.add(img)
            if key is None:
                txt = [f"compliance {float(d['c0']):.2f}", f"volume {float(d['vol']):.3f}"]
            else:
                na, nr = int(((x < 0.5) & (z > 0.5)).sum()), int(((x > 0.5) & (z < 0.5)).sum())
                txt = [f"added {na}, removed {nr}", f"compliance {float(d[key + '_c']):.2f}"]
            self.add(VGroup(*[M(t, 15, INK) for t in txt]).arrange(DOWN, buff=0.08).move_to([cx, -1.9, 0]))
        self.add(M("<span foreground='#16A34A'>green: added</span>,  <span foreground='#E11D48'>red: removed</span>.  "
                   "Both steps meet the same volume target; the 2% step flips far fewer elements and lowers the compliance more,\nbecause the linear model is accurate only for small steps.",
                   14, MUTED).move_to([0, -3.65, 0]))


class TOBSBinaryCube(Scene):
    """Three binary variables: the integer LP as a choice among cube vertices."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("The integer LP picks a vertex of the cube",
                        "three binary variables, current design x = (1, 1, 0); toy numbers (schematic, solved by enumeration)"))
        self.add(rounded_panel([-2.6, -0.45, 0], 7.6, 5.7), rounded_panel([4.15, -0.45, 0], 4.6, 5.7))
        df = np.array([-1.0, -3.0, -2.0])      # objective gradient (adding material lowers compliance)
        dv = np.array([1.0, 1.0, 1.0]) / 3
        x0 = np.array([1, 1, 0])
        dg = -1 / 3 + 1e-9                     # remove one element's worth of volume
        cap = 1                                # at most one flip in each direction
        o = np.array([-2.6, -1.0, 0])
        e1, e2, e3 = np.array([2.6, -0.6, 0]), np.array([1.2, 0.9, 0]), np.array([0, 2.4, 0])
        P = lambda v: o + v[0] * e1 + v[1] * e2 + v[2] * e3 - (e1 + e2 + e3) / 2
        verts = [np.array([a, b, c]) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        for a in verts:
            for b in verts:
                if (a < b).sum() == 1 and (a <= b).all():
                    self.add(Line(P(a), P(b), color=GRID, stroke_width=2))
        best, bestval = None, np.inf
        rows = []
        for v in verts:
            dx = v - x0
            vol_ok = dv @ dx <= dg
            cap_ok = ((dx > 0).sum() <= cap) and ((dx < 0).sum() <= cap)
            val = df @ dx
            if vol_ok and cap_ok and val < bestval:
                best, bestval = v, val
            rows.append((v, vol_ok, cap_ok, val))
        for v, vol_ok, cap_ok, val in rows:
            col = GREEN if (vol_ok and cap_ok) else "#CBD5E1"
            if (v == x0).all():
                col = BLUE
            self.add(Dot(P(v), radius=0.1, color=col))
            # clear the dot (and the optimum ring, radius 0.2) so the label never sits on them
            lbuf = 0.24 if (v == best).all() else 0.12
            self.add(M(f"{tuple(int(t) for t in v)}", 12, INK if col != "#CBD5E1" else MUTED).next_to(P(v), UR, buff=lbuf))
        self.add(Circle(radius=0.2, color=ROSE, stroke_width=4).move_to(P(best)))
        self.add(arrow(P(x0), P(best), color=ROSE, stroke_width=3.5, tip_length=0.12))
        self.add(VGroup(M("∇J = (−1, −3, −2)", 15, INK),
                        M("volume: each element 1/3,\ntarget Δg = −1/3 (remove one net)", 14, INK),
                        M("caps: at most one addition\nand one removal", 14, INK),
                        M("<span foreground='#2563EB'>●</span> current design (1, 1, 0)", 14, INK),
                        M("<span foreground='#16A34A'>●</span> feasible vertices", 14, INK),
                        M(f"<span foreground='#E11D48'>○</span> LP optimum {tuple(int(t) for t in best)}, ∇J·Δx = {bestval:+.0f}", 14, INK),
                        M("Element 1 is the least useful solid,\nso it is removed.", 13, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.15, -0.45, 0]))


# ---------------------------------------------------------------------------
# Branch and bound on one TOBS subproblem (HiGHS log from bnb_log.py)
# ---------------------------------------------------------------------------


def _bnb_rows():
    import re
    rows = []
    for line in open(Path(__file__).resolve().parent / "bnb_highs.log"):
        m = re.match(r"^\s*([A-Z]?)\s+\d+\s+\d+\s+\d+\s+[\d.]+%\s+(\S+)\s+(\S+)\s+(\S+)\s+\d+\s+\d+\s+\d+\s+\d+\s+([\d.]+)s", line)
        if m:
            bound, inc = float(m.group(2)), m.group(3)
            rows.append((float(m.group(5)), bound, None if inc == "inf" else float(inc)))
    return rows


class TOBSBranchBound(Scene):
    def construct(self):
        self.camera.background_color = BG
        rows = _bnb_rows()
        d = _tobs_cache("knapsack", _knapsack_data)
        fb = float(d["dc"] @ d["b10"])
        self.add(header("Incumbent and bound in one TOBS subproblem",
                        "iteration 30 of the run, 4000 binaries, β = 0.1; HiGHS log with a 30 s limit (computed)"))
        self.add(rounded_panel([-2.1, -0.45, 0], 8.6, 5.7), rounded_panel([4.45, -0.45, 0], 4.3, 5.7))
        tmax = 5.5
        c2p, ax = make_plot_axes(origin=(-5.6, -2.2), width=7.0, height=3.7, xlim=(0, tmax), ylim=(-92, -86),
                                 xticks=[0, 1, 2, 3, 4, 5], yticks=[-92, -90, -88, -86],
                                 x_label="wall-clock time (s)", y_label="linearized objective ∂c·z",
                                 tick_font=12, label_font=14, x_label_buff=0.42, y_label_buff=0.7)
        t_pre = rows[0][0]
        self.add(Rectangle(width=c2p(t_pre, 0)[0] - c2p(0, 0)[0], height=3.7, stroke_width=0, fill_color=GRID,
                           fill_opacity=0.35).move_to([(c2p(0, 0)[0] + c2p(t_pre, 0)[0]) / 2, c2p(0, -89)[1], 0]))
        self.add(M("presolve and root LP:\nno integer point yet", 13, MUTED).move_to(c2p(3.4, -87.2)))
        self.add(ax)
        # the 1 s label sits left of its line so it does not run into the 2 s line
        for tl, lab, side in ((1.0, "TOBSAlg default\ntimeLimit = 1 s", LEFT), (2.0, "limit used in\nthe run (2 s)", RIGHT)):
            self.add(DashedLine(c2p(tl, -92), c2p(tl, -86), color=ROSE, stroke_width=2))
            self.add(M(lab, 11, ROSE).next_to(c2p(tl, -91.2), side, buff=0.08))
        tb = [r[0] for r in rows]
        bounds = [r[1] for r in rows]
        bpts = []
        for k, (t, b) in enumerate(zip(tb, bounds)):
            bpts.append(c2p(t, b))
            nxt = tb[k + 1] if k + 1 < len(tb) else tmax
            bpts.append(c2p(nxt, b))
        self.add(VMobject(color=BLUE, stroke_width=4).set_points_as_corners(bpts))
        inc = [(t, v) for t, _, v in rows if v is not None]
        ipts = []
        for k, (t, v) in enumerate(inc):
            ipts.append(c2p(t, v))
            nxt = inc[k + 1][0] if k + 1 < len(inc) else tmax
            ipts.append(c2p(nxt, v))
        self.add(VMobject(color=ORANGE, stroke_width=4).set_points_as_corners(ipts))
        for t, v in inc:
            self.add(Dot(c2p(t, v), radius=0.06, color=ORANGE))
        self.add(legend_block([legend_row(M("best bound (LP relaxations)", 13, INK), BLUE),
                               legend_row(M("incumbent (best integer point)", 13, INK), ORANGE)], [-2.1, 1.75, 0]))
        b0, bend, vend = rows[0][1], rows[-1][1], inc[-1][1]
        self.add(VGroup(
            M("what the log shows", 15, INK, BOLD),
            M(f"first bound {b0:.2f}", 13, BLUE),
            M(f"first incumbent {inc[0][1]:.3f} (gap {100 * (inc[0][1] - b0) / abs(inc[0][1]):.2f}%)", 13, ORANGE),
            M(f"after one node: bound {bend:.3f}", 13, BLUE),
            M(f"gap {100 * (vend - bend) / abs(vend):.4f}%: optimal", 13, INK, BOLD),
            M(f"total {rows[-1][0]:.1f} s, mostly presolve", 13, INK),
            M("rounded LP (the run's fallback):", 13, INK),
            M(f"{fb:.3f}, the same point", 13, GREEN, BOLD),
            M("With a 1–2 s limit this solve", 13, MUTED),
            M("stops before any incumbent.", 13, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([4.45, -0.45, 0]))
