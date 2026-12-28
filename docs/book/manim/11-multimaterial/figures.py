"""Static and animated Manim figures for Chapter 27, "Multi-Material Design"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

PHASE_COLORS = ["#CBD5E1", "#60A5FA", "#FDBA74"]
PHASE_STROKES = ["#94A3B8", "#3B82F6", "#F97316"]


def stacked_bar(x0, widths, y, height, colors, labels=None, font_size=20):
    g = VGroup()
    x = x0
    for i, (w, col) in enumerate(zip(widths, colors)):
        rect = Rectangle(
            width=w,
            height=height,
            fill_color=col,
            fill_opacity=1,
            stroke_color=BG,
            stroke_width=1.4,
        ).move_to([x + w / 2, y, 0])
        g.add(rect)
        if labels is not None and labels[i]:
            color = INK if i == 0 else ("#0F172A" if i != 2 else "#431407")
            g.add(T(labels[i], font_size, color, BOLD).move_to(rect.get_center()))
        x += w
    return g


def fraction_stack_cell(center, fracs, cell_size=1.12, bar_width=0.74, height_scale=None):
    values = np.asarray(fracs, dtype=float)
    total = float(values.sum())
    if height_scale is None:
        height_scale = cell_size
    g = VGroup()
    g.add(
        Square(side_length=cell_size, fill_color="#FFFFFF", fill_opacity=1, stroke_width=0).move_to(
            [center[0], center[1], 0]
        )
    )
    y_base = center[1] - 0.5 * height_scale * total
    for val, col, stroke in zip(values, PHASE_COLORS, PHASE_STROKES):
        h = float(val) * height_scale
        if h < 1e-4:
            continue
        seg = Rectangle(
            width=bar_width,
            height=h,
            fill_color=col,
            fill_opacity=1,
            stroke_color=stroke,
            stroke_width=0.8,
        ).move_to([center[0], y_base + h / 2, 0])
        g.add(seg)
        y_base += h
    invalid = abs(total - 1.0) > 0.03
    g.add(
        Square(
            side_length=cell_size,
            fill_opacity=0,
            stroke_color=ROSE if invalid else GRID,
            stroke_width=3.2 if invalid else 1.5,
        ).move_to([center[0], center[1], 0])
    )
    return g


# ---------------------------------------------------------------------------
# 1. Stick-breaking logistic map
# ---------------------------------------------------------------------------


class StickBreaking(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Stick-breaking parameterization of simplex fractions",
            "Cut a unit stick recursively with n<sub>m</sub> − 1 unconstrained variables",
        )

        bar_x0 = -4.6
        bar_w = 9.2
        row1_y = 1.05
        cut1_x = bar_x0 + bar_w / 3
        row1 = VGroup()
        row1.add(M("r<sub>1</sub> = 1", 20, MUTED, BOLD).move_to([bar_x0 + 0.55, 1.74, 0]))
        row1.add(M("z<sub>1</sub> = 1/3", 20, BLUE, BOLD).move_to([cut1_x - 0.62, 1.74, 0]))
        row1.add(
            stacked_bar(
                bar_x0,
                [bar_w / 3, 2 * bar_w / 3],
                row1_y,
                0.72,
                [PHASE_COLORS[0], "#E2E8F0"],
                ["m₁ = 1/3", "r₂ = 2/3 remaining"],
                font_size=22,
            )
        )

        row2_x0 = cut1_x
        row2_w = 2 * bar_w / 3
        row2_y = -0.38
        row2 = VGroup()
        row2.add(M("z<sub>2</sub> = 1/2", 20, BLUE, BOLD).move_to([row2_x0 + row2_w / 2, 0.26, 0]))
        row2.add(
            stacked_bar(
                row2_x0,
                [row2_w / 2, row2_w / 2],
                row2_y,
                0.72,
                [PHASE_COLORS[1], PHASE_COLORS[2]],
                ["m₂ = 1/3", "m₃ = 1/3"],
                font_size=22,
            )
        )
        cut_line = DashedLine(
            [cut1_x, 1.42, 0],
            [cut1_x, 0.26, 0],
            color=BLUE,
            stroke_width=2.2,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        sum_note = VGroup(M("m<sub>1</sub> + m<sub>2</sub> + m<sub>3</sub> = 1 automatically", 21, INK, BOLD),
                          M("z<sub>j</sub> ∈ (0, 1): fraction of the remaining stick cut off at stage j,", 17, MUTED),
                          M("the logistic function of an unconstrained variable y<sub>j</sub>", 17, MUTED)).arrange(DOWN, buff=0.12).move_to([0, -1.9, 0])

        content = VGroup(row1, cut_line, row2, sum_note).shift(DOWN * 0.55)
        self.add(head, content)


# ---------------------------------------------------------------------------
# 2. Material interpolation: penalized stiffness, linear mass
# ---------------------------------------------------------------------------


class MaterialInterpolation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Stiffness is penalized; physical mass is linear",
            "E<sub>soft</sub> = 1, E<sub>stiff</sub> = 4; the penalized curve dips to <span foreground='#E11D48'>0.44 at m = 1/3, below E<sub>soft</sub></span> (red dot)",
        )

        left_panel = rounded_panel([-3.25, -0.35, 0], 6.1, 4.55)
        right_panel = rounded_panel([3.25, -0.35, 0], 6.1, 4.55)

        # Left: stiffness of soft-stiff mixture.
        lt = T("Stiffness", 22, INK, BOLD).move_to([-3.25, 1.55, 0])
        c2p, axes = make_plot_axes(
            origin=(-5.30, -1.85),
            width=4.35,
            height=2.65,
            xlim=(0, 1),
            ylim=(0, 4.2),
            xticks=[0, 0.5, 1],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="stiff fraction m",
            y_label="element modulus E",
            label_font=18,
            tick_font=15,
            x_label_buff=0.47,
            y_label_buff=0.74,
        )
        penalized = plot_curve(c2p, lambda m: (1 - m) ** 3 + 4.0 * m**3, (0, 1), BLUE, stroke_width=4.2)
        chord = plot_curve(c2p, lambda m: (1 - m) + 4.0 * m, (0, 1), ORANGE, stroke_width=3.2, dashed=True)
        mid_line = DashedLine(c2p(0.5, 0), c2p(0.5, 2.5), color=MUTED, stroke_width=1.8, dash_length=0.06, dashed_ratio=0.55)
        dot_pen = Dot(c2p(0.5, 0.625), radius=0.075, color=BLUE)
        dot_lin = Dot(c2p(0.5, 2.5), radius=0.075, color=ORANGE)
        lab_pen = M("0.625", 16, BLUE, BOLD).next_to(dot_pen, DR, buff=0.08)
        lab_lin = M("2.5", 16, ORANGE, BOLD).next_to(dot_lin, DR, buff=0.08)
        legend = legend_block(
            [
                legend_row(M("penalized p = 3", 16, INK), BLUE, sample_width=0.36),
                legend_row(M("linear p = 1", 16, INK), ORANGE, dashed=True, sample_width=0.36),
                legend_row(M("E<sub>soft</sub> = 1", 16, INK), ROSE, dashed=True, sample_width=0.36),
            ],
            center=c2p(0.28, 3.25),
            buff=0.08,
        )

        # Right: linear physical density.
        rt = T("Mass", 22, INK, BOLD).move_to([3.25, 1.55, 0])
        c2pr, axes_r = make_plot_axes(
            origin=(1.35, -1.85),
            width=4.25,
            height=2.65,
            xlim=(0, 1),
            ylim=(0, 1.2),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="stiff fraction m",
            y_label="density ϱ",
            label_font=18,
            tick_font=15,
            x_label_buff=0.47,
            y_label_buff=0.74,
        )
        mass_line = plot_curve(c2pr, lambda m: 0.5 * (1 - m) + 1.0 * m, (0, 1), TEAL, stroke_width=4.4)
        soft_dot = Dot(c2pr(0, 0.5), radius=0.075, color=TEAL)
        stiff_dot = Dot(c2pr(1, 1.0), radius=0.075, color=TEAL)
        soft_lab = M("soft 0.5", 16, TEAL, BOLD).move_to(c2pr(0.14, 0.72))
        stiff_lab = M("stiff 1.0", 16, TEAL, BOLD).move_to(c2pr(0.72, 1.10))

        mmin = 1.0 / 3.0
        emin = (1 - mmin) ** 3 + 4.0 * mmin**3
        dip = VGroup(
            Dot(c2p(mmin, emin), radius=0.07, color=ROSE),
            DashedLine(c2p(0, 1.0), c2p(1, 1.0), color=ROSE, stroke_width=1.6, dash_length=0.06),
        )
        ratio = VGroup(
            M("stiffness per mass E/ϱ:", 14, INK, BOLD),
            M("soft 1/0.5 = 2,  stiff 4/1 = 4:", 14, INK),
            M("the soft phase is dominated here", 14, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ratio.next_to(c2pr(0.2, 0.42), DOWN, buff=0, aligned_edge=UL)
        extra = VGroup(dip, ratio)
        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            axes,
            penalized,
            chord,
            mid_line,
            dot_pen,
            dot_lin,
            lab_pen,
            lab_lin,
            legend,
            rt,
            axes_r,
            mass_line,
            soft_dot,
            stiff_dot,
            soft_lab,
            stiff_lab,
            extra,
        )


# ---------------------------------------------------------------------------
# 3. Filtering preserves the simplex; componentwise projection does not (animation)
# ---------------------------------------------------------------------------


class FilterPreservesSimplex(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Filtering preserves the simplex; projection does not",
            None,
        )
        self.play(FadeIn(head), run_time=0.8)
        self.wait(1.0)

        raw = np.array(
            [
                [0.70, 0.20, 0.10],
                [0.10, 0.70, 0.20],
                [0.20, 0.10, 0.70],
                [0.55, 0.35, 0.10],
                [0.15, 0.55, 0.30],
                [0.10, 0.25, 0.65],
                [0.40, 0.40, 0.20],
                [0.25, 0.20, 0.55],
                [0.60, 0.10, 0.30],
            ]
        )
        blocks = raw.reshape(3, 3, 3)
        filtered_blocks = np.zeros_like(blocks)
        for r in range(3):
            for c in range(3):
                vals = []
                for rr in range(max(0, r - 1), min(3, r + 2)):
                    for cc in range(max(0, c - 1), min(3, c + 2)):
                        vals.append(blocks[rr, cc])
                filtered_blocks[r, c] = np.mean(vals, axis=0)
        projected_blocks = 1.0 / (1.0 + np.exp(-8.0 * (blocks - 0.35)))

        def build_grid(data, spacing=1.78, cy=-0.48):
            grid = VGroup()
            for r in range(3):
                for c in range(3):
                    center = [(c - 1) * spacing, cy + (1 - r) * spacing, 0]
                    grid.add(fraction_stack_cell(center, data[r, c]))
            return grid

        # Act 1: raw fractions.
        act1 = VGroup()
        act1.add(T("1 · Raw fractions", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act1.add(build_grid(blocks))
        act1.add(M("each element row sums to 1", 24, INK, BOLD).move_to([0, -3.42, 0]))
        act1.add(M("<span foreground='#CBD5E1'>■</span> phase 1  <span foreground='#60A5FA'>■</span> phase 2  "
                   "<span foreground='#FDBA74'>■</span> phase 3;  box height = 1", 20, MUTED).move_to([0, -3.95, 0]))
        self.play(FadeIn(act1, shift=UP * 0.05), run_time=0.8)
        self.wait(4.0)

        # Act 2: filtered fractions.
        act2 = VGroup()
        act2.add(T("2 · Filter with row-stochastic P", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act2.add(build_grid(filtered_blocks))
        act2.add(M("rows still sum to 1", 24, BLUE, BOLD).move_to([0, -3.42, 0]))
        act2.add(M("each bar still fills its box", 20, MUTED).move_to([0, -3.95, 0]))
        self.play(FadeOut(act1), run_time=0.5)
        self.play(FadeIn(act2, shift=UP * 0.05), run_time=0.8)
        self.wait(4.5)

        # Act 3: componentwise projection.
        act3 = VGroup()
        act3.add(T("3 · Project each fraction separately", 28, BLUE, BOLD).move_to([0, 2.58, 0]))
        act3.add(build_grid(projected_blocks))
        act3.add(M("componentwise projection leaves the simplex", 24, ROSE, BOLD).move_to([0, -3.42, 0]))
        act3.add(M("red box: the bar no longer fills it exactly (sum ≠ 1)", 20, ROSE).move_to([0, -3.95, 0]))
        self.play(FadeOut(act2), run_time=0.5)
        self.play(FadeIn(act3, shift=UP * 0.05), run_time=0.8)
        self.wait(6.0)


# ---------------------------------------------------------------------------
# 4. Parameterizations of the 3-phase simplex and the penalized stiffness
# ---------------------------------------------------------------------------


def _logistic(t):
    return 1.0 / (1.0 + np.exp(-t))


def stick3(y1, y2):
    z1 = _logistic(y1 - np.log(2.0))
    z2 = _logistic(y2)
    return np.array([z1, (1 - z1) * z2, (1 - z1) * (1 - z2)])


def stick3_reversed(y1, y2):
    m = stick3(y1, y2)
    return m[::-1]


def softmax3(y1, y2):
    w = np.exp(np.array([y1, y2, 0.0]))
    return w / w.sum()


class SimplexMaps(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Three ways to land on the simplex",
            "Image of the grid −4 ≤ y₁, y₂ ≤ 4 (spacing 0.5); the dot is y = 0. Phase 1 = void, 2 = soft, 3 = stiff",
        )
        maps = [
            ("stick-breaking (TopOpt.jl order)", stick3),
            ("stick-breaking, reversed order", stick3_reversed),
            ("softmax with reference logit y₃ = 0", softmax3),
        ]
        g = Group()
        xs = [-4.6, 0.0, 4.6]
        for (title, f), cx in zip(maps, xs):
            V = np.array([[cx - 1.9, -2.1, 0], [cx + 1.9, -2.1, 0], [cx, 1.2, 0]])

            def to_pt(m, V=V):
                return m[0] * V[0] + m[1] * V[1] + m[2] * V[2]

            tri = Polygon(*V, color=AXIS, stroke_width=2.4, fill_color=PANEL, fill_opacity=1)
            lines = VGroup()
            ts = np.linspace(-4, 4, 81)
            for c in np.arange(-4, 4.01, 0.5):
                lines.add(VMobject(color=BLUE, stroke_width=1.4, stroke_opacity=0.8).set_points_smoothly([to_pt(f(c, t)) for t in ts]))
                lines.add(VMobject(color=ORANGE, stroke_width=1.4, stroke_opacity=0.8).set_points_smoothly([to_pt(f(t, c)) for t in ts]))
            ctr = Dot(to_pt(f(0.0, 0.0)), color=INK, radius=0.07)
            labs = VGroup(
                T("1 void", 14, INK, BOLD).next_to(V[0], DOWN, buff=0.1),
                T("2 soft", 14, INK, BOLD).next_to(V[1], DOWN, buff=0.1),
                T("3 stiff", 14, INK, BOLD).next_to(V[2], UP, buff=0.1),
            )
            tt = T(title, 15.5, INK, BOLD).move_to([cx, 1.95, 0])
            g.add(tri, lines, ctr, labs, tt)
        leg = legend_block(
            [legend_row(M("y₁ = const", 14, INK), BLUE, sample_width=0.34),
             legend_row(M("y₂ = const", 14, INK), ORANGE, sample_width=0.34)],
            center=[0, -3.15, 0], buff=0.08,
        ).arrange(RIGHT, buff=0.6).move_to([0, -3.2, 0])
        self.add(head, g, leg)


class SimplexStiffness(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Penalization makes mixtures inefficient, so corners win",
            "Ratio of penalized stiffness Σ m³ⱼ Eⱼ to the linear mixture Σ mⱼ Eⱼ over the 3-phase simplex (E = 10⁻³, 1, 4)",
        )
        Es = np.array([1e-3, 1.0, 4.0])
        g = Group()
        for cx, p, title in [(-3.3, 1.0, "p = 1 (no penalty)"), (3.3, 3.0, "p = 3")]:
            W, Hh = 420, 365
            img = np.full((Hh, W, 4), 255, dtype=np.uint8)
            img[..., 3] = 0
            # barycentric over pixel grid; vertices: void bottom-left, soft bottom-right, stiff top
            for r in range(Hh):
                for c in range(W):
                    X = c / (W - 1)
                    Y = 1 - r / (Hh - 1)
                    m3 = Y
                    m2 = X - 0.5 * Y
                    m1 = 1 - m2 - m3
                    if min(m1, m2, m3) < -1e-9:
                        continue
                    m = np.clip(np.array([m1, m2, m3]), 0, 1)
                    ratio = (m**p @ Es) / (m @ Es)
                    lo = np.array([0xFF, 0xF7, 0xED], float)
                    hi = np.array([0x1E, 0x40, 0xAF], float)
                    col = lo + ratio * (hi - lo)
                    img[r, c, :3] = col.astype(np.uint8)
                    img[r, c, 3] = 255
            im = ImageMobject(img)
            im.set_width(4.6)
            im.move_to([cx, -0.55, 0])
            V = [im.get_corner(DL), im.get_corner(DR), im.get_top()]
            tri = Polygon(*V, color=AXIS, stroke_width=2.4)
            labs = VGroup(
                T("void", 14, INK, BOLD).next_to(V[0], DOWN, buff=0.1),
                T("soft", 14, INK, BOLD).next_to(V[1], DOWN, buff=0.1),
                T("stiff", 14, INK, BOLD).next_to(V[2], UP, buff=0.1),
            )
            mid = np.array([1 / 3, 1 / 3, 1 / 3])
            rmid = (mid**p @ Es) / (mid @ Es)
            tt = T(title, 18, INK, BOLD).move_to([cx, 2.05, 0])
            note = T(f"equal mix: {100 * rmid:.0f}% of the linear stiffness", 14, MUTED).move_to([cx, -3.15, 0])
            g.add(im, tri, labs, tt, note)
        # colour bar
        bar = Rectangle(width=0.25, height=3.0).move_to([0, -0.55, 0])
        bar.set_fill(color=["#1E40AF", "#FFF7ED"], opacity=1).set_stroke(AXIS, 1.2)
        b1 = T("0", 13, MUTED).next_to(bar, UP, buff=0.06)
        b0 = T("1", 13, MUTED).next_to(bar, DOWN, buff=0.06)
        bt = VGroup(T("penalized /", 16, MUTED), T("linear", 16, MUTED)).arrange(DOWN, buff=0.04).next_to(b1, UP, buff=0.1)
        self.add(head, g, bar, b1, b0, bt)


class SimplexFilterProjection(Scene):
    """Three elements' fraction vectors on the simplex: filtering keeps them on it,
    componentwise projection does not."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Filtering stays on the simplex; projection leaves it",
                        "3 neighbouring elements, 3 phases; filter weights ½ (self), ¼, ¼; tanh projection η = 0.5, β = 8 (computed)"))
        m = np.array([[0.6, 0.3, 0.1], [0.4, 0.35, 0.25], [0.1, 0.2, 0.7]])
        W = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]])
        mf = W @ m
        beta, eta = 8.0, 0.5
        proj = lambda x: (np.tanh(beta * eta) + np.tanh(beta * (x - eta))) / (np.tanh(beta * eta) + np.tanh(beta * (1 - eta)))
        mp = proj(m)
        self.add(rounded_panel([-4.0, -0.45, 0], 5.4, 5.7), rounded_panel([2.85, -0.45, 0], 7.6, 5.7))
        self.add(TL(r"the simplex $m_1+m_2+m_3=1$", 16, INK, BOLD).move_to([-4.0, 1.95, 0]))
        V = [np.array([-6.0, -1.75, 0]), np.array([-2.0, -1.75, 0]), np.array([-4.0, 1.3, 0])]
        P = lambda q: q[0] * V[0] + q[1] * V[1] + q[2] * V[2]
        self.add(Polygon(*V, color=INK, stroke_width=2.5, fill_color="#EFF6FF", fill_opacity=1))
        for k, lab in enumerate(["phase 1", "phase 2", "phase 3"]):
            self.add(M(lab, 16, MUTED).next_to(V[k], [DOWN, DOWN, UP][k], buff=0.1))
        cols = [BLUE, ORANGE, PURPLE]
        for i in range(3):
            self.add(Dot(P(m[i]), radius=0.08, color=cols[i]))
            self.add(Dot(P(mf[i]), radius=0.08, color=cols[i]).set_fill(opacity=0).set_stroke(cols[i], 3))
            self.add(Arrow(P(m[i]), P(mf[i]), buff=0.1, color=cols[i], stroke_width=2.5, tip_length=0.12))
        self.add(VGroup(M("colour: element; filled: original, open: filtered", 16, MUTED),
                        M("filtering averages neighbours, so the", 16, MUTED),
                        M("points stay inside the triangle", 16, MUTED)).arrange(DOWN, buff=0.05).move_to([-4.0, -2.8, 0]))
        # right: table of sums
        self.add(T("fraction vectors (m₁, m₂, m₃) and their sums", 16, INK, BOLD).move_to([2.85, 1.95, 0]))
        rows = [M("element", 16, INK, BOLD), M("original", 16, INK, BOLD), M("filtered", 16, INK, BOLD), M("projected", 16, INK, BOLD)]
        fmt = lambda v: "(" + ", ".join(f"{x:.2f}" for x in v) + ")"
        grid = [rows]
        for i in range(3):
            grid.append([M(str(i + 1), 16, cols[i], BOLD), M(fmt(m[i]), 16, INK), M(fmt(mf[i]), 16, INK), M(fmt(mp[i]), 16, ROSE)])
            grid.append([M("sum", 16, MUTED), M(f"{m[i].sum():.2f}", 16, INK), M(f"{mf[i].sum():.2f}", 16, GREEN, BOLD),
                         M(f"{mp[i].sum():.2f}", 16, ROSE, BOLD)])
        tbl = VGroup(*[VGroup(*r) for r in grid])
        xs = [-0.3, 1.45, 3.4, 5.35]
        for r, row in enumerate(tbl):
            for c, cell in enumerate(row):
                cell.move_to([xs[c], 1.35 - 0.47 * r + (-0.12 if r else 0), 0])
        self.add(tbl)
        self.add(VGroup(M("No projected vector sums to one (0.87, 0.27, 0.97):", 16, MUTED),
                        M("element 2 loses three quarters of its material.", 16, MUTED)).arrange(DOWN, buff=0.05).move_to([2.85, -2.75, 0]))


# ---------------------------------------------------------------------------
# A real three-phase run in TopOpt.jl (multimaterial_run.jl)
# ---------------------------------------------------------------------------

PHASE_RGB = np.array([[255, 255, 255], [245, 158, 11], [30, 41, 59]], float)   # void, soft, stiff


def _mm_load(name):
    path = Path(__file__).resolve().parent / "julia_out" / f"mm_{name}.txt"
    with open(path) as fh:
        head = fh.readline()
    a = np.loadtxt(path)
    comp = float(head.split("compliance=")[1].split()[0])
    nx, ny = int(round(a[:, 0].max() + 0.5)), int(round(a[:, 1].max() + 0.5))
    img = np.zeros((ny, nx, 3))
    ix, iy = np.floor(a[:, 0]).astype(int), np.floor(a[:, 1]).astype(int)
    img[ny - 1 - iy, ix] = a[:, 2:] @ PHASE_RGB
    return a[:, 2:], img, comp


class MultiMaterialRun(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("A real three-phase cantilever: void, soft, stiff",
                        "TopOpt.jl, 80 × 20, E = (10⁻⁵, 1, 4), p = 3, r<sub>min</sub> = 2, mass ≤ 0.4, MMA from y = 0 (computed)"))
        cases = [("tutorial", "soft density 0.5 (tutorial): soft E/ϱ = 2 &lt; stiff 4", 117),
                 ("lightsoft", "soft density 0.2: soft E/ϱ = 5 &gt; stiff 4", 39)]
        cols = [GRID, ORANGE, INK]
        self.add(M(f'design colours: white = void, <span foreground="{ORANGE}">orange = soft</span>, dark = stiff', 16, MUTED).move_to([0, 2.45, 0]))
        for r, (name, lab, its) in enumerate(cases):
            cy = 0.85 - 2.95 * r
            m, img, comp = _mm_load(name)
            self.add(rounded_panel([0, cy - 0.1, 0], 13.4, 2.8))
            self.add(M(lab, 14, INK, BOLD).move_to([-2.9, cy + 0.95, 0]))
            rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255.0)], axis=-1).astype(np.uint8)
            im = ImageMobject(np.kron(rgba, np.ones((6, 6, 1), dtype=np.uint8)))
            im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            im.width = 6.0
            im.move_to([-3.1, cy - 0.08, 0])
            self.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im)
            mean = m.mean(axis=0)
            self.add(M(f"compliance {comp:.1f}, {its} MMA iterations;\nmean fractions void {mean[0]:.2f}, soft {mean[1]:.2f}, stiff {mean[2]:.2f}",
                       12, MUTED).move_to([-3.1, cy - 1.2, 0]))
            # histograms of each phase fraction
            c2p, ax = make_plot_axes(origin=(2.6, cy - 0.8), width=3.6, height=1.5, xlim=(0, 1), ylim=(0, 1),
                                     xticks=[0, 0.5, 1], yticks=[], x_label="phase fraction in an element",
                                     tick_font=11, label_font=12, x_label_buff=0.48)
            self.add(ax)
            bins = np.linspace(0, 1, 21)
            H = [np.histogram(m[:, k], bins)[0] for k in range(3)]
            top = max(h.max() for h in H)
            for k in range(3):
                pts = []
                for i, h in enumerate(H[k]):
                    y = np.log1p(h) / np.log1p(top)
                    pts += [c2p(bins[i], y), c2p(bins[i + 1], y)]
                self.add(VMobject(color=cols[k] if k else "#94A3B8", stroke_width=2.5).set_points_as_corners([c2p(0, 0)] + pts + [c2p(1, 0)]))
            self.add(M(f'count (log):  <span foreground="#94A3B8">void</span>,  <span foreground="{ORANGE}">soft</span>,  <span foreground="{INK}">stiff</span>',
                       12, MUTED, BOLD).move_to([4.4, cy + 0.95, 0]))


class FilterPreservesSimplexStatic(Storyboard, FilterPreservesSimplex):
    story_cols = 3
    story_font_floor = 24
