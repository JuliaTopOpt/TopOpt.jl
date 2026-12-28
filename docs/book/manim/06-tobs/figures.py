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

        add_head = VGroup(plus_icon(), T("Addition cap", 22, GREEN, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, 0.95, 0])
        add_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, 0.45, 0])
        add_here = T("here: 3 void cells become solid", 16, MUTED).move_to([xcol, 0.07, 0])
        rem_head = VGroup(minus_icon(), T("Removal cap", 22, ROSE, BOLD)).arrange(RIGHT, buff=0.22).move_to([xcol, -0.5, 0])
        rem_txt = T("≤ 10 of 100 cells", 21, INK).move_to([xcol, -1.0, 0])
        rem_here = T("here: 3 solid cells become void", 16, MUTED).move_to([xcol, -1.38, 0])
        note = VGroup(M("β<sub>a</sub> = β<sub>r</sub> = 0.1:", 20, MUTED), M("at most 10% added, 10% removed", 17, MUTED)).arrange(DOWN, buff=0.1).move_to([xcol, -2.15, 0])

        self.add(head, panel, grid, markers, gnote, add_head, add_txt, add_here, rem_head, rem_txt, rem_here, note)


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
        dkey = VGroup(Dot(radius=0.05, color=ROSE), M("real run:\none dot per iteration", 12, ROSE)).arrange(RIGHT, buff=0.08)
        dkey.next_to(q2p(1.04, -0.016), RIGHT, buff=0)
        self.add(ax2, rule, pts, inset_t, notes, dkey)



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
    """Final binary design of the TopOpt.jl run and predicted vs actual compliance
    changes for removing the k least useful solid elements (julia_out/linearization.txt)."""
    L = np.loadtxt(JL / "linearization.txt")
    h = _tobs_run()
    xb = h["x"][-1].reshape(NELX, NELY).T
    return xb, float(h["c"][-1]), L[:, 0].astype(int).tolist(), L[:, 1].tolist(), L[:, 3].tolist()


def _density_filter_run():
    lines = open(JL / "density_filter_run.txt").read().splitlines()
    H = np.array([[float(v) for v in l.split()] for l in lines[1:-1]])
    return H, _img_to_vec(lines[-1]).reshape(NELX, NELY).T


class TOBSFilteredLinear(Scene):
    """The final binary design and the accuracy of the linear model."""

    def construct(self):
        self.camera.background_color = BG
        xb, c0, ks, pred, act = tobs_linearization_data()
        head = header(
            "A binary design and when the linear model holds",
            "final design of the TopOpt.jl run (80 × 50, p = 3): removing the k least important solid elements",
        )
        im = density_image(xb, scale=6)
        im.set_width(4.6)
        left = Group(T("binary design x (what the FEA sees)", 15, INK, BOLD), im,
                     T(f"compliance {c0:.2f}", 14, INK)).arrange(DOWN, buff=0.15).move_to([-4.0, -0.4, 0])
        c2p, axes = make_plot_axes(
            origin=(-0.6, -2.55), width=6.6, height=3.55,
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
        cap = DashedLine(c2p(np.log10(400), -2), c2p(np.log10(400), 2), color=MUTED, stroke_width=2, dash_length=0.06)
        cap_lab = T("10% cap (400 elements)", 12.5, MUTED).next_to(c2p(np.log10(400), -1.75), LEFT, buff=0.08)
        leg = legend_block(
            [
                legend_row(M("predicted  ∇c · Δx", 14.5, INK), BLUE, sample_width=0.34),
                legend_row(M("actual  c(x + Δx) − c(x)", 14.5, INK), ROSE, sample_width=0.34),
            ],
            center=c2p(0.85, 1.45), buff=0.08,
        )
        i80 = ks.index(80)
        note = T(f"actual/predicted: {act[i80] / pred[i80]:.2f} at k = 80,  {act[-1] / pred[-1]:.2f} at k = 400",
                 14, INK, BOLD).move_to([2.7, -3.45, 0])
        self.add(head, left, axes, pl, al, dots, cap, cap_lab, leg, note)


class TOBSFilterChoice(Scene):
    """Filtering the design versus filtering the sensitivities, both with TopOpt.jl."""

    def construct(self):
        self.camera.background_color = BG
        h = _tobs_run()
        Hd, xd = _density_filter_run()
        self.add(header("Filter the sensitivities, not the design",
                        "the same TOBS problem in TopOpt.jl with two regularizations (80 × 50 cantilever, p = 3, volume 0.5, β = 0.1)"))
        cases = [(xd, "density filter r = 6 (final binary x)", Hd[:, 1], "compliance of the filtered (gray) field", ROSE),
                 (h["x"][-1].reshape(NELX, NELY).T, "sensitivity filter r = 3 (final binary x)", h["c"],
                  "compliance of the binary design", BLUE)]
        for k, (img_arr, title, hist, ylab, col) in enumerate(cases):
            y0 = 0.75 - 3.0 * k
            self.add(rounded_panel([0, y0, 0], 13.4, 2.8))
            im = density_image(img_arr, scale=6)
            im.set_height(2.0)
            self.add(Group(T(title, 15, INK, BOLD), im).arrange(DOWN, buff=0.1).move_to([-4.2, y0, 0]))
            n = len(hist) - 1
            lo, hi = 20, 60
            c2p, ax = make_plot_axes(origin=(-0.4, y0 - 0.82), width=6.4, height=1.67, xlim=(0, n), ylim=(lo, hi),
                                     xticks=[0, 50, 100, 150], yticks=[20, 40, 60],
                                     x_label="iteration", y_label="compliance",
                                     tick_font=11, label_font=13, x_label_buff=0.3, y_label_buff=0.5)
            self.add(ax, VMobject(color=col, stroke_width=2.6).set_points_as_corners(
                [c2p(i, min(max(v, lo), hi)) for i, v in enumerate(hist)]))
            tail = hist[-20:]
            self.add(M(f"{ylab};\nlast 20 iterations: {tail.min():.1f} to {tail.max():.1f}", 12, col)
                     .move_to(c2p(n * 0.68, 30 if tail.mean() > 45 else 50)))


# ---------------------------------------------------------------------------
# Computed additions: a real TOBS run with TopOpt.jl (manim/06-tobs/tobs_run.jl
# writes julia_out/; the files are committed)
# ---------------------------------------------------------------------------

JL = Path(__file__).resolve().parent / "julia_out"
NELX, NELY = 80, 50


def _img_to_vec(line):
    """A design written as an image (rows from the top) to the element order used
    by _flip_image: elx major, ely fastest, ely = 0 at the top."""
    img = np.array([c == "1" for c in line.strip()], dtype=float).reshape(NELY, NELX)
    return img.T.ravel()


def _field_to_vec(line):
    return np.array([float(v) for v in line.split()]).reshape(NELY, NELX).T.ravel()


def target(g, gbar, e1=0.01, e2=0.01):
    """Eq. (4) target relaxation (also NonconvexTOBS._constraint_rhs)."""
    if gbar < (1 - e1) * g:
        return -e1 * g
    if gbar > (1 + e2) * g:
        return e2 * g
    return gbar - g


def _tobs_run():
    X = np.array([_img_to_vec(l) for l in open(JL / "run_x.txt")])
    H = np.loadtxt(JL / "run_hist.txt")
    vol = H[:, 2]
    return dict(x=X, c=H[:, 1], vol=vol, add=H[1:, 3].astype(int), rem=H[1:, 4].astype(int),
                dg=np.array([target(v, 0.5) for v in vol[:-1]]))


def _iter30():
    lines = open(JL / "iter30.txt").read().splitlines()
    head = lines[0].split()
    c0, vol, dg = float(head[2]), float(head[4]), float(head[6])
    x = _img_to_vec(lines[1])
    h = _tobs_run()
    return dict(x=x, dc=_field_to_vec(lines[2]), dc_true=_field_to_vec(lines[3]),
                dv=np.full(x.size, 1.0 / x.size), dg=dg, vol=vol, c0=c0, z=h["x"][31], c1=h["c"][31])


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
                        "TopOpt.jl TOBSAlg: 80 × 50 cantilever, p = 3, sensitivity filter r<sub>min</sub> = 3, ε₁ = ε₂ = 0.01, β<sub>a</sub> = β<sub>r</sub> = 0.1"))
        self.add(rounded_panel([-2.95, -0.45, 0], 6.9, 5.7), rounded_panel([3.75, -0.45, 0], 5.4, 5.7))
        pos = np.array([-2.95, -0.1, 0])
        w = 5.6
        img = _flip_image(X[0], X[0]).move_to(pos)
        img.width = w
        self.add(img)
        self.add(M("<span foreground='#16A34A'>green: added</span> this step,  <span foreground='#E11D48'>red: removed</span>", 15, INK)
                 .move_to([-2.95, -2.35, 0]))
        c2p, ax = make_plot_axes(origin=(2.0, 0.05), width=4.0, height=1.95, xlim=(0, n), ylim=(0.45, 1.02),
                                 xticks=[0, 50, 100, 150], yticks=[0.5, 1.0], y_label="volume",
                                 tick_font=12, label_font=14, y_label_buff=0.62)
        q2p, ax2 = make_plot_axes(origin=(2.0, -2.75), width=4.0, height=1.95, xlim=(0, n), ylim=(20, 40),
                                  xticks=[0, 50, 100, 150], yticks=[20, 25, 30, 35, 40], x_label="iteration",
                                  y_label="compliance", tick_font=12, label_font=14, x_label_buff=0.4, y_label_buff=0.62)
        self.add(ax, ax2)
        self.add(VMobject(color=TEAL, stroke_width=2.5).set_points_as_corners(
            [c2p(k, max(0.99 ** k, 0.5)) for k in range(n + 1)]).set_fill(opacity=0))
        self.add(VGroup(M("target schedule", 12, TEAL), M("max((1−ε₁)<sup>k</sup>, 0.5)", 12, TEAL)).arrange(DOWN, buff=0.05).move_to(c2p(105, 0.88)))
        self.add(M("TOBS run", 12, ROSE).move_to(c2p(105, 0.58)))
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
            self.wait(0.15 if k < 80 else 0.08)
        k_v = int(np.argmax(vol <= 0.5 + 1e-4))
        tail = c[k_v + 10:]
        self.add(M(f"The volume reaches 0.5 at iteration {k_v}. Afterwards each step swaps a few dozen boundary elements in and out,\n"
                   f"and the compliance stays between {tail.min():.2f} and {tail.max():.2f}; the layout no longer changes.", 13, MUTED)
                 .move_to([0.4, -3.62, 0]))
        self.wait(8)


class TOBSKnapsack(Scene):
    """The binary LP at one iteration: sorted sensitivity per unit volume and the cut."""

    def construct(self):
        self.camera.background_color = BG
        d = _iter30()
        x, dc, dv, dg = d["x"], d["dc"], d["dv"], float(d["dg"])
        self.add(header("With only a volume constraint the binary LP is a knapsack",
                        "iteration 30 of the TopOpt.jl run: filtered sensitivity per unit volume of every element, sorted"))
        self.add(rounded_panel([0, -0.45, 0], 12.8, 5.7))
        ratio = -dc / dv                       # stiffness value per unit volume (>= 0)
        z = d["z"]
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
            col = INK if kind[i] == 0 else "#94A3B8"
            self.add(Line(c2p(i, lo), c2p(i, np.log10(max(allr[i], 10 ** lo))), color=col, stroke_width=1.2))
        self.add(DashedLine(c2p(len(rs), lo), c2p(len(rs), hi), color=MUTED))
        # every flipped element is drawn (not subsampled), on top
        for i in np.where(flag)[0]:
            col = ROSE if kind[i] == 0 else GREEN
            self.add(Line(c2p(i, lo), c2p(i, np.log10(max(allr[i], 10 ** lo))), color=col, stroke_width=2.4))
        self.add(M("← removed (red)", 13, "#FFFFFF", BOLD).next_to(c2p(60, 0.6), RIGHT, buff=0.05))
        ia = int(np.where(flag & (kind == 1))[0].max()) if (flag & (kind == 1)).any() else len(rs)
        self.add(M("← added (green)", 13, GREEN, BOLD).next_to(c2p(ia, 1.75), RIGHT, buff=0.05))
        self.add(M("solid elements (ascending):\nleast useful first", 13, INK).move_to(c2p(len(rs) * 0.3, hi - 0.25)))
        self.add(M("void elements\n(descending)", 13, MUTED).move_to(c2p(len(rs) + len(rv) * 0.6, hi - 0.25)))
        nr, na = int(((x > 0.5) & (z < 0.5)).sum()), int(((x < 0.5) & (z > 0.5)).sum())
        self.add(VGroup(M(f"volume {d['vol']:.3f}, target Δg = {dg:+.4f}", 14, INK),
                        M(f"<span foreground='{ROSE}'>removed: {nr}</span> solids, mostly the least valuable", 14, INK),
                        M(f"<span foreground='{GREEN}'>added: {na}</span> voids, the most valuable", 14, INK),
                        M("The LP spends the volume budget like a\nknapsack: remove cheap solids, add\nvaluable voids, until Δg and the caps\nare used up.", 14, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.95, -0.3, 0]))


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
            if vol_ok and cap_ok and not (v == x0).all():
                self.add(M(f"∇J·Δx = {val:+.0f}", 12, GREEN).next_to(P(v), LEFT, buff=0.26 if (v == best).all() else 0.16))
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


class TobsLoop(Scene):
    """The TOBS iteration as a closed loop (replaces the Mermaid strip)."""

    def construct(self):
        self.camera.background_color = BG
        head = header("One TOBS iteration", "every design along the way is binary; the integer LP picks which elements flip")
        W, H = 4.6, 1.75
        pos = [np.array(p) for p in ([-3.2, 1.45, 0], [3.2, 1.45, 0], [3.2, -1.15, 0], [-3.2, -1.15, 0])]
        boxes = [
            step_box("1 · Analyze the binary design x<sub>k</sub>",
                     "FE solve; objective, constraints\nand their sensitivities", width=W, height=H),
            step_box("2 · Linearize around x<sub>k</sub>",
                     r"each element may change by" "\n" r"$\Delta x_e \in \{-x_e,\ 1 - x_e\}$", width=W, height=H),
            step_box("3 · Integer LP", "minimize the linearized objective\nwithin relaxed constraint targets\nand the flip limit β",
                     color=ORANGE, width=W, height=H),
            step_box("4 · Flip the chosen elements", "x<sub>k+1</sub> = x<sub>k</sub> + Δx", width=W, height=H),
        ]
        for b, p in zip(boxes, pos):
            b.move_to(p)
        hw, hh = W / 2, H / 2
        arrows = VGroup(
            flow_arrow(pos[0] + [hw, 0, 0], pos[1] - [hw, 0, 0]),
            flow_arrow(pos[1] - [0, hh, 0], pos[2] + [0, hh, 0]),
            flow_arrow(pos[2] - [hw, 0, 0], pos[3] + [hw, 0, 0]),
            flow_arrow(pos[3] + [0, hh, 0], pos[0] - [0, hh, 0], label="not converged", label_side=LEFT),
        )
        done = step_box("binary design", None, color=GREEN, width=2.6, height=0.8).move_to([-3.2, -3.3, 0])
        exit_ = flow_arrow(pos[3] - [0, hh, 0], done[0].get_top(), color=GREEN, label="converged", label_side=RIGHT,
                           label_color=GREEN)
        self.add(head, *boxes, arrows, done, exit_)
