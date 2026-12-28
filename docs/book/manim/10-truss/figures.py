"""Static Manim figures for Chapter 26, "Truss Optimization"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

import json  # noqa: E402

DATA = Path(__file__).resolve().parent / "julia_out"  # TopOpt.jl results (truss_topopt.jl)


def _data(name):
    return json.loads((DATA / name).read_text())


def support_marker(point, side="left"):
    x, y = point[0], point[1]
    g = VGroup()
    dx = -0.20 if side == "left" else 0.20
    g.add(Line([x + dx, y - 0.28, 0], [x + dx, y + 0.28, 0], color=INK, stroke_width=4))
    for yy in np.linspace(y - 0.22, y + 0.22, 4):
        g.add(
            Line(
                [x + dx, yy, 0],
                [x + dx + (-0.18 if side == "left" else 0.18), yy - 0.13, 0],
                color=INK,
                stroke_width=2.2,
            )
        )
    return g


# ---------------------------------------------------------------------------
# 1. Ground structure versus selected topology
# ---------------------------------------------------------------------------


class TrussGroundStructure(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Ground structure: candidates and active bars",
            "29 candidates on a 4 × 3 grid; the optimal layout for one load, solved exactly as a linear program (computed)",
        )

        cols, rows = 4, 3
        sx, sy = 1.10, 0.86
        cy = -0.35
        centers = [-3.25, 3.25]
        panels = VGroup(
            rounded_panel([centers[0], -0.35, 0], 6.05, 4.55),
            rounded_panel([centers[1], -0.35, 0], 6.05, 4.55),
        )

        candidate_edges = []
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    candidate_edges.append(((c, r), (c + 1, r)))
                if r + 1 < rows:
                    candidate_edges.append(((c, r), (c, r + 1)))
                if c + 1 < cols and r + 1 < rows:
                    candidate_edges.append(((c, r), (c + 1, r + 1)))
                    candidate_edges.append(((c, r + 1), (c + 1, r)))

        def node_pos(c, r, xc):
            return np.array([xc + (c - 1.5) * sx, cy + (1 - r) * sy, 0.0])

        from truss_data import ground_4x3, plastic_layout
        g_nodes, g_bars, g_fixed, g_f = ground_4x3()
        N, A, V, _ = plastic_layout(g_nodes, g_bars, g_fixed, g_f)
        amax = A.max()
        active = [(e, N[e], A[e]) for e in range(len(g_bars)) if A[e] > 1e-6 * amax]
        node_cr = lambda k: (int(round(g_nodes[k, 0])), 2 - int(round(g_nodes[k, 1])))   # (c, r) with r = 0 on top

        # Left panel: all candidate bars.
        xl = centers[0]
        left_t = T("Candidate bars", 22, INK, BOLD).move_to([xl, 1.50, 0])
        left_s = T("nearest-neighbor and diagonal connections", 15, MUTED).move_to([xl, 1.12, 0])
        left_graph = VGroup()
        for a, b in candidate_edges:
            left_graph.add(Line(node_pos(*a, xl), node_pos(*b, xl), color=GRID, stroke_width=2.1))
        for r in range(rows):
            for c in range(cols):
                left_graph.add(Dot(node_pos(c, r, xl), radius=0.065, color=INK))
        left_load = arrow(
            [xl + 1.5 * sx, cy + 0.58, 0],
            [xl + 1.5 * sx, cy + 0.12, 0],
            color=ORANGE,
            stroke_width=4.4,
            tip_length=0.14,
        )
        left_load_lab = T("F", 19, ORANGE, BOLD).move_to([xl + 1.5 * sx + 0.28, cy + 0.38, 0])
        left_sup = VGroup(support_marker(node_pos(0, 0, xl)), support_marker(node_pos(0, 2, xl)))
        left_count = T("29 candidate bars", 17, MUTED).move_to([xl, -1.88, 0])

        # Right panel: active members after optimization.
        xr = centers[1]
        right_t = T("Active subset", 22, INK, BOLD).move_to([xr, 1.50, 0])
        right_s = T("line width proportional to the optimal area", 15, MUTED).move_to([xr, 1.12, 0])
        right_graph = VGroup()
        active_nodes = set()
        for e, n_e, a_e in active:
            ca, cb = node_cr(g_bars[e, 0]), node_cr(g_bars[e, 1])
            active_nodes |= {ca, cb}
            right_graph.add(Line(node_pos(*ca, xr), node_pos(*cb, xr), color=BLUE if n_e > 0 else ROSE,
                                 stroke_width=1.5 + 9.0 * a_e / amax))
        for c, r in active_nodes:
            right_graph.add(Dot(node_pos(c, r, xr), radius=0.065, color=INK))
        right_load = arrow(
            [xr + 1.5 * sx, cy + 0.58, 0],
            [xr + 1.5 * sx, cy + 0.12, 0],
            color=ORANGE,
            stroke_width=4.4,
            tip_length=0.14,
        )
        right_load_lab = T("F", 19, ORANGE, BOLD).move_to([xr + 1.5 * sx + 0.28, cy + 0.38, 0])
        right_sup = VGroup(support_marker(node_pos(0, 0, xr)), support_marker(node_pos(0, 2, xr)))
        right_count = M(f"{len(active)} active bars:  <span foreground='{BLUE}'>tension</span>,  <span foreground='{ROSE}'>compression</span>;  volume {V:.0f}", 16, MUTED).move_to([xr, -1.88, 0])

        self.add(
            head,
            panels,
            left_t,
            left_s,
            left_graph,
            left_load,
            left_load_lab,
            left_sup,
            left_count,
            right_t,
            right_s,
            right_graph,
            right_load,
            right_load_lab,
            right_sup,
            right_count,
        )


# ---------------------------------------------------------------------------
# 2. Bar geometry, local axes, and rank-one stiffness
# ---------------------------------------------------------------------------


class TrussBarModel(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "A truss bar resists axial extension only",
            "One spring mode between two end nodes; transverse motion needs other bars",
        )

        left_panel = rounded_panel([-3.28, -0.30, 0], 6.0, 4.55)
        right_panel = rounded_panel([3.28, -0.30, 0], 6.0, 4.55)

        # Left panel geometry.
        lt = T("Geometry", 22, INK, BOLD).move_to([-3.28, 1.48, 0])
        p1 = np.array([-4.75, -0.40, 0.0])
        p2 = np.array([-1.80, 0.25, 0.0])
        u1 = np.array([-0.08, -0.32, 0.0])
        u2 = np.array([0.22, 0.28, 0.0])
        q1, q2 = p1 + u1, p2 + u2

        undeformed = DashedLine(p1, p2, color=MUTED, stroke_width=2.4, dash_length=0.09, dashed_ratio=0.55)
        deformed = Line(q1, q2, color=BLUE, stroke_width=5.4)
        nodes = VGroup(
            Dot(p1, radius=0.075, color=INK),
            Dot(p2, radius=0.075, color=INK),
            Dot(q1, radius=0.07, color=BLUE),
            Dot(q2, radius=0.07, color=BLUE),
        )
        disp1 = arrow(p1, q1, color=ORANGE, stroke_width=3.8, tip_length=0.12)
        disp2 = arrow(p2, q2, color=ORANGE, stroke_width=3.8, tip_length=0.12)
        lab_u1 = M("u<sub>1</sub>", 19, ORANGE, BOLD).next_to(disp1, DL, buff=0.10)
        lab_u2 = M("u<sub>2</sub>", 19, ORANGE, BOLD).next_to(disp2, UR, buff=0.08)
        lab_x1 = M("x<sub>1</sub>", 19, INK, BOLD).next_to(p1, LEFT, buff=0.16)
        lab_x2 = M("x<sub>2</sub>", 19, INK, BOLD).next_to(p2, RIGHT, buff=0.12)

        rdir = (p2 - p1)[:2]
        rdir = rdir / np.linalg.norm(rdir)
        mid = (p1 + p2) / 2
        r_arrow = arrow(
            mid - 0.50 * np.array([*rdir, 0]),
            mid + 0.58 * np.array([*rdir, 0]),
            color=BLUE,
            stroke_width=3.8,
            tip_length=0.13,
        )
        r_lab = M("r<sub>e</sub>", 20, BLUE, BOLD).next_to(r_arrow, DOWN, buff=0.12)
        sdir = np.array([-rdir[1], rdir[0], 0.0])
        s_arrow = DashedLine(
            mid + 0.25 * np.array([*rdir, 0]),
            mid + 0.25 * np.array([*rdir, 0]) + 0.85 * sdir,
            color=PURPLE,
            stroke_width=3.0,
            dash_length=0.08,
            dashed_ratio=0.55,
        )
        s_lab = M("t<sub>e,1</sub>", 19, PURPLE, BOLD).next_to(s_arrow, RIGHT, buff=0.10)
        L_line = Line([p1[0], -1.00, 0], [p2[0], -1.00, 0], color=MUTED, stroke_width=2.0)
        L_ticks = VGroup(
            Line([p1[0], -1.10, 0], [p1[0], -0.90, 0], color=MUTED, stroke_width=2.0),
            Line([p2[0], -1.10, 0], [p2[0], -0.90, 0], color=MUTED, stroke_width=2.0),
        )
        L_lab = M("L<sub>e</sub>", 20, MUTED, BOLD).move_to([(p1[0] + p2[0]) / 2, -1.35, 0])
        ext_lab = M("Δ<sub>e</sub> = r<sub>e</sub> · (u<sub>2</sub> − u<sub>1</sub>)", 21, BLUE, BOLD).move_to([-3.28, -1.88, 0])

        # Right panel: local stiffness and rank-one form.
        rt = T("Local stiffness", 22, INK, BOLD).move_to([3.28, 1.48, 0])
        mat_center = np.array([3.90, 0.22, 0.0])
        cell = 0.54
        entries = [["1", "−1"], ["−1", "1"]]
        matrix = VGroup()
        for rr in range(2):
            for cc in range(2):
                sq = Square(
                    side_length=cell,
                    fill_color="#EFF6FF",
                    fill_opacity=1,
                    stroke_color="#93C5FD",
                    stroke_width=1.5,
                ).move_to(mat_center + np.array([(cc - 0.5) * cell, (0.5 - rr) * cell, 0]))
                matrix.add(sq)
                matrix.add(T(entries[rr][cc], 22, INK, BOLD).move_to(sq.get_center()))
        mat_prefix = M("k<sub>local</sub> = (EA/L) ·", 20, INK, BOLD).next_to(matrix, LEFT, buff=0.18)
        rank_formula = M(
            "K<sub>e</sub><sup>0</sup> = (E<sub>e</sub>A<sub>e</sub><sup>0</sup>/L<sub>e</sub>) a<sub>e</sub>a<sub>e</sub><sup>T</sup>",
            22,
            BLUE,
            BOLD,
        ).move_to([3.28, -0.62, 0])

        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            undeformed,
            deformed,
            L_line,
            L_ticks,
            L_lab,
            r_arrow,
            r_lab,
            s_arrow,
            s_lab,
            disp1,
            disp2,
            lab_u1,
            lab_u2,
            lab_x1,
            lab_x2,
            nodes,
            ext_lab,
            rt,
            matrix,
            mat_prefix,
            rank_formula,
            VGroup(TL(r"$a_e=(-r_e;\,r_e)$: axial element vector", 16, MUTED),
                   TL(r"$r_e$ axial, $t_{e,1}$ transverse unit vectors", 16, MUTED),
                   TL("dashed: undeformed bar; solid blue: deformed", 16, MUTED)).arrange(DOWN, buff=0.1).move_to([3.28, -1.6, 0]),
        )


# ---------------------------------------------------------------------------
# 3. Stress singularity and epsilon-relaxation
# ---------------------------------------------------------------------------


class TrussStressRelaxation(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "ε-relaxation removes the zero-area stress singularity",
            "A vanishing bar stays feasible while its microscopic stress can remain finite",
        )

        ltitle = T("Relaxed constraint", 22, INK, BOLD).move_to([-3.25, 2.22, 0])
        rtitle = T("Allowed stress ratio", 22, INK, BOLD).move_to([3.25, 2.22, 0])

        eps_colors = [(0.05, TEAL), (0.10, BLUE), (0.20, ROSE)]
        legend = VGroup(
            *[legend_row(M(f"ε = {eps:.2f}", 17, INK), col, sample_width=0.42) for eps, col in eps_colors]
        ).arrange(RIGHT, buff=0.55)
        legend.move_to([0, 1.72, 0])

        # Left: relaxed constraint vs rho for stress ratio 2.
        c2pl, axes_l = make_plot_axes(
            origin=(-5.55, -2.20),
            width=4.55,
            height=3.30,
            xlim=(0, 1),
            ylim=(-0.25, 1.0),
            xticks=[0, 0.5, 1],
            yticks=[-0.2, 0, 0.4, 0.8],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["−0.2", "0", "0.4", "0.8"],
            x_label="bar scale ρ",
            y_label="constraint g",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.80,
        )
        feasible = Rectangle(
            width=4.55,
            height=3.30 * (0.25 / 1.25),
            fill_color=GREEN,
            fill_opacity=0.07,
            stroke_width=0,
        ).move_to([-5.55 + 4.55 / 2, -2.20 + 3.30 * (0.25 / 1.25) / 2, 0])
        zero_line = Line(c2pl(0, 0), c2pl(1, 0), color=MUTED, stroke_width=2.0)
        l_curves = VGroup(
            *[plot_curve(c2pl, lambda rho, e=eps: rho - e, (0, 1), col, stroke_width=4.0) for eps, col in eps_colors]
        )
        l_dots = VGroup(*[Dot(c2pl(0, -eps), radius=0.07, color=col) for eps, col in eps_colors])
        feas_note = M("feasible region  g ≤ 0", 16, GREEN, BOLD).move_to(c2pl(0.62, -0.13))

        # Right: allowed stress ratio 1 + eps/rho.
        c2pr, axes_r = make_plot_axes(
            origin=(1.05, -2.20),
            width=4.55,
            height=3.30,
            xlim=(0, 1),
            ylim=(0, 4.5),
            xticks=[0, 0.5, 1],
            yticks=[0, 1, 2, 3, 4],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "1", "2", "3", "4"],
            x_label="bar scale ρ",
            y_label="allowed stress / σ<sub>lim</sub>",
            label_font=18,
            tick_font=15,
            x_label_buff=0.52,
            y_label_buff=0.90,
        )
        ref_line = DashedLine(c2pr(0, 1), c2pr(1, 1), color=MUTED, stroke_width=2.2, dash_length=0.08, dashed_ratio=0.55)
        r_curves = VGroup(
            *[
                plot_curve(
                    c2pr,
                    lambda rho, e=eps: 1.0 + e / np.maximum(rho, 1e-3),
                    (eps / 3.5, 1),
                    col,
                    stroke_width=4.0,
                )
                for eps, col in eps_colors
            ]
        )

        self.add(
            head,
            ltitle,
            rtitle,
            legend,
            axes_l,
            feasible,
            zero_line,
            l_curves,
            l_dots,
            feas_note,
            axes_r,
            ref_line,
            r_curves,
            M("g = ρ(σ/σ<sub>lim</sub> − 1) − ε, a bar at σ = 2σ<sub>lim</sub>", 14, MUTED).move_to(c2pl(0.5, 1.0) + UP * 0.12),
            M("g ≤ 0  ⇔  σ/σ<sub>lim</sub> ≤ 1 + ε/ρ", 14, MUTED).move_to(c2pr(0.55, 4.5) + UP * 0.12),
            M("dashed: no relaxation, limit 1", 13, MUTED).next_to(c2pr(1, 1), DOWN, buff=0.1, aligned_edge=RIGHT),
        )


# ---------------------------------------------------------------------------
# 4. Two parallel bars: non-unique optimum
# ---------------------------------------------------------------------------


class TrussRedundantOptimum(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Parallel bars make the optimum non-unique",
            "Compliance and volume depend only on the sum ρ₁ + ρ₂",
        )

        left_panel = rounded_panel([-3.42, -0.35, 0], 5.85, 4.40)
        right_panel = rounded_panel([3.42, -0.35, 0], 5.85, 4.40)

        # Left: two parallel bars sharing extension.
        lt = T("Two parallel bars", 22, INK, BOLD).move_to([-3.42, 1.38, 0])
        top_y = 0.78
        beam = Line([-5.55, top_y, 0], [-1.30, top_y, 0], color=INK, stroke_width=4.8)
        hatches = VGroup()
        for xx in np.linspace(-5.35, -1.50, 9):
            hatches.add(Line([xx, top_y, 0], [xx - 0.14, top_y + 0.20, 0], color=INK, stroke_width=2.2))
        bar1_x, bar2_x = -4.75, -2.30
        load_y = -0.48
        bar1 = Line([bar1_x, top_y, 0], [bar1_x, load_y, 0], color=BLUE, stroke_width=6.0)
        bar2 = Line([bar2_x, top_y, 0], [bar2_x, load_y, 0], color=TEAL, stroke_width=8.5)
        bar1_lab = M("k<sub>1</sub>", 22, BLUE, BOLD).move_to([bar1_x - 0.42, 0.10, 0])
        bar2_lab = M("k<sub>2</sub>", 22, TEAL, BOLD).move_to([bar2_x + 0.44, 0.10, 0])
        crossbar = Line([-5.05, load_y, 0], [-1.95, load_y, 0], color=INK, stroke_width=6.2)
        load_arrow = arrow([-3.42, load_y - 0.12, 0], [-3.42, load_y - 0.72, 0], color=ORANGE, stroke_width=4.6, tip_length=0.16)
        load_lab = T("F", 21, ORANGE, BOLD).next_to(load_arrow, RIGHT, buff=0.14)
        shared_note = T("shared extension u", 16, MUTED).move_to([-3.42, -1.66, 0])

        # Right: constant-sum volume budget.
        rt = M("Volume budget  ρ<sub>1</sub> + ρ<sub>2</sub> = 1", 21, INK, BOLD).move_to([3.42, 1.38, 0])
        c2p, axes = make_plot_axes(
            origin=(1.45, -1.82),
            width=4.15,
            height=2.85,
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xtick_labels=["0", "0.5", "1"],
            ytick_labels=["0", "0.5", "1"],
            x_label="ρ₁",
            y_label="ρ₂",
            label_font=18,
            tick_font=15,
            x_label_buff=0.46,
            y_label_buff=0.68,
        )
        budget = Line(c2p(0, 1), c2p(1, 0), color=BLUE, stroke_width=5.0)
        pts = [(0.5, 0.5), (0.2, 0.8), (0.8, 0.2)]
        dots = VGroup(*[Dot(c2p(x, y), radius=0.075, color=ORANGE) for x, y in pts])
        same_label = M("same c, same V", 17, BLUE, BOLD).move_to(c2p(0.54, 0.80))

        self.add(
            head,
            left_panel,
            right_panel,
            lt,
            beam,
            hatches,
            bar1,
            bar2,
            bar1_lab,
            bar2_lab,
            crossbar,
            load_arrow,
            load_lab,
            shared_note,
            rt,
            axes,
            budget,
            dots,
            same_label,
        )


# ---------------------------------------------------------------------------
# Computed additions
# ---------------------------------------------------------------------------


class TrussRefinement(Scene):
    """Ground-structure refinement toward a Michell-type layout."""

    def construct(self):
        from truss_data import cantilever_case, plastic_layout
        self.camera.background_color = BG
        self.add(header("Richer ground structures approach a Michell layout",
                        "13 × 9 nodes, left column pinned, unit load at the right; minimum-volume layout by LP (computed)"))
        res = []
        for k, lev in enumerate((1, 2, 4)):
            nodes, bars, fixed, f = cantilever_case(13, 9, lev)
            N, A, V, L = plastic_layout(nodes, bars, fixed, f)
            res.append((lev, len(bars), N, A, V, nodes, bars))
        V1 = res[0][4]
        for k, (lev, nb, N, A, V, nodes, bars) in enumerate(res):
            cx = -4.45 + 4.45 * k
            self.add(rounded_panel([cx, -0.35, 0], 4.25, 5.5))
            self.add(T(f"connectivity level {lev}", 17, INK, BOLD).move_to([cx, 1.95, 0]))
            self.add(M(f"{nb} candidate bars", 14, MUTED).move_to([cx, 1.6, 0]))
            s = 3.5 / 12
            org = np.array([cx - 1.75, -0.45 - 4 * s, 0])
            P = lambda q: org + np.array([q[0] * s, q[1] * s, 0])
            amax = A.max()
            grp = VGroup()
            for e in np.argsort(A):
                if A[e] < 1e-4 * amax:
                    continue
                grp.add(Line(P(nodes[bars[e, 0]]), P(nodes[bars[e, 1]]), color=BLUE if N[e] > 0 else ROSE,
                             stroke_width=0.8 + 6.0 * A[e] / amax))
            self.add(grp)
            self.add(Line(P((0, -0.3)), P((0, 8.3)), color=INK, stroke_width=4))
            tip = P((12, 4))
            self.add(arrow(tip + UP * 0.02, tip + DOWN * 0.5, color=ORANGE, stroke_width=3.5, tip_length=0.12))
            nact = int((A > 1e-4 * amax).sum())
            self.add(VGroup(M(f"{nact} active bars", 14, INK),
                            M(f"volume {V:.2f}  ({100 * (V / V1 - 1):+.1f}% vs level 1)" if k else f"volume {V:.2f}", 14, INK))
                     .arrange(DOWN, buff=0.08).move_to([cx, -2.55, 0]))
        self.add(M(f"<span foreground='{BLUE}'>tension</span>  /  <span foreground='{ROSE}'>compression</span>;  line width ∝ area.  "
                   "Longer candidate bars let the layout form\nthe curved, crossing tension and compression families of Michell's solution.",
                   13, MUTED).move_to([0, -3.58, 0]))


class TrussConvexity(Scene):
    """Two-bar compliance contours for p = 1 (convex) and p = 3 (nonconvex)."""

    def construct(self):
        conv = _data("convexity.json")
        self.camera.background_color = BG
        self.add(header("Linear truss compliance is convex; penalization breaks it",
                        "two bars meeting at a loaded node; compliance c(ρ<sub>1</sub>, ρ<sub>2</sub>) with stiffness ∝ ρ<sup>p</sup> (computed)"))
        for k, p in enumerate((1.0, 3.0)):
            cx = -3.55 + 7.1 * k
            self.add(rounded_panel([cx, -0.45, 0], 6.7, 5.7))
            self.add(M(f"p = {p:g}", 18, INK, BOLD).move_to([cx, 1.95, 0]))
            c2p, axes = make_plot_axes(origin=(cx - 2.5, -2.1), width=3.0, height=3.2, xlim=(0, 1), ylim=(0, 1),
                                       xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], x_label="ρ<sub>1</sub>", y_label="ρ<sub>2</sub>",
                                       tick_font=12, label_font=15, x_label_buff=0.4, y_label_buff=0.68)
            self.add(axes)
            dp = conv[str(int(p))]
            for contour in dp["contours"]:
                pts = contour["points"]
                if len(pts) > 1:
                    self.add(VMobject(color=MUTED, stroke_width=2).set_points_smoothly([c2p(a, b) for a, b in pts]))
            self.add(DashedLine(c2p(0.05, 0.95), c2p(0.95, 0.05), color=ORANGE, stroke_width=3))
            # compliance along the volume line rho1 + rho2 = 1
            t, cl = np.array(dp["t"]), np.array(dp["c_line"])
            q2p, ax2 = make_plot_axes(origin=(cx + 1.15, -2.1), width=1.8, height=3.2, xlim=(0, 1),
                                      ylim=(0, float(np.percentile(cl, 90))), xticks=[0, 0.5, 1], yticks=[],
                                      x_label="ρ<sub>1</sub> on the line", y_label="c", tick_font=12, label_font=14,
                                      x_label_buff=0.4, y_label_buff=0.25)
            self.add(ax2)
            ok = cl <= np.percentile(cl, 90)
            self.add(VMobject(color=ORANGE, stroke_width=3.5).set_points_as_corners([q2p(a, b) for a, b in zip(t[ok], cl[ok])]))
            i = int(np.argmin(cl))
            self.add(Dot(q2p(t[i], cl[i]), radius=0.06, color=ROSE), Dot(c2p(t[i], 1 - t[i]), radius=0.07, color=ROSE))
            note = ("convex: c along the line curves upward\neverywhere; one minimum" if p == 1
                    else "nonconvex: c along the line bends the\nother way near both ends (concave there)")
            self.add(M(note, 13, MUTED).move_to([cx, -2.98, 0]))
        self.add(M("grey: compliance contours;  dashed orange: equal-volume line ρ<sub>1</sub> + ρ<sub>2</sub> = 1;  red dot: best design on it",
                   13, INK).move_to([0, -3.75, 0]))


class TrussMechanism(Scene):
    """A node held by two collinear bars is a mechanism under a transverse load."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("Why ground structures need diagonals",
                        "a node held by two collinear bars has no transverse stiffness (computed 2 × 2 stiffness)"))
        for k, (title, sup) in enumerate([("two collinear bars: a mechanism", [(-1, 0), (1, 0)]),
                                          ("add a diagonal bar: stable", [(-1, 0), (1, 0), (-1, -1)])]):
            cx = -3.55 + 7.1 * k
            self.add(rounded_panel([cx, -0.45, 0], 6.7, 5.7))
            self.add(T(title, 18, INK, BOLD).move_to([cx, 1.95, 0]))
            Kn = np.zeros((2, 2))
            s = 1.6
            c = np.array([cx, 0.55, 0])
            for q in sup:
                d = -np.array(q, float)
                e = d / np.linalg.norm(d)
                Kn += np.outer(e, e) / np.linalg.norm(d)
                self.add(Line(c + s * np.array([*q, 0]), c, color=BLUE, stroke_width=6))
                self.add(Triangle(color=INK, fill_opacity=1).scale(0.13).move_to(c + s * np.array([*q, 0]) + DOWN * 0.12))
            self.add(Dot(c, radius=0.09, color=INK))
            self.add(arrow(c + UP * 0.9, c + UP * 0.12, color=ORANGE, stroke_width=4, tip_length=0.13))
            w, V = np.linalg.eigh(Kn)
            ok = w[0] > 1e-9
            self.add(VGroup(M("nodal stiffness eigenvalues (EA = 1, horizontal bars of length 1):", 14, INK),
                            M(f"{w[0]:.3f}  and  {w[1]:.3f}", 15, INK, BOLD),
                            M("transverse direction has zero stiffness:\nK is singular, the vertical load cannot be carried" if not ok
                              else "both directions are stiff:\nK is positive definite", 14, ROSE if not ok else GREEN))
                     .arrange(DOWN, buff=0.1).move_to([cx, -2.45, 0]))


def _threshold():
    d = _data("threshold.json")
    out = {k: np.array(v, dtype=float) for k, v in d.items() if k not in ("bars", "c_thr", "n_thr")}
    out["bars"] = np.array(d["bars"], dtype=int)
    out["n_thr"] = np.array(d["n_thr"], dtype=int)
    out["c_thr"] = np.array([np.inf if c is None else c for c in d["c_thr"]])  # None: mechanism
    out["c"] = float(d["c"])
    return out


class TrussThreshold(Scene):
    """Bar-area histogram of a continuous minimum-compliance truss, and what
    thresholding does to the layout and the compliance."""

    def construct(self):
        self.camera.background_color = BG
        d = _threshold()
        A, nodes, bars, c0 = d["A"], d["nodes"], d["bars"], float(d["c"])
        rel, cthr, nthr = d["rel"], d["c_thr"], d["n_thr"]
        self.add(header("Thresholding: which small bars carry load?",
                        "13 × 9 nodes, level 2 (748 bars), p = 1, volume 40, optimality criteria; areas then cut at t · A<sub>max</sub> (computed)"))
        self.add(rounded_panel([-4.55, -0.45, 0], 4.3, 5.7))
        self.add(T("bar areas", 16, INK, BOLD).move_to([-4.55, 1.95, 0]))
        la = np.log10(A / A.max())
        bins = np.arange(-10, 0.01, 0.5)
        H = np.histogram(np.clip(la, -9.99, 0), bins)[0]
        c2p, ax = make_plot_axes(origin=(-5.8, -1.75), width=3.1, height=3.0, xlim=(-10, 0), ylim=(0, np.log10(H.max() + 1) * 1.2),
                                 xticks=[-10, -8, -6, -4, -2, 0], yticks=[0, 1, 2],
                                 ytick_labels=["1", "10", "100"], x_label="log<sub>10</sub>(A / A<sub>max</sub>)",
                                 y_label="number of bars", tick_font=13, label_font=16, x_label_buff=0.55, y_label_buff=0.75)
        self.add(ax)
        for b0, h in zip(bins[:-1], H):
            if h:
                y = np.log10(h + 1)
                self.add(Rectangle(width=c2p(0.5, 0)[0] - c2p(0, 0)[0], height=c2p(0, y)[1] - c2p(0, 0)[1],
                                   stroke_width=0.5, stroke_color=BG, fill_color=BLUE, fill_opacity=0.8)
                         .move_to([(c2p(b0, 0)[0] + c2p(b0 + 0.5, 0)[0]) / 2, (c2p(0, 0)[1] + c2p(0, y)[1]) / 2, 0]))
        for t, col in ((1e-3, GREEN), (3e-2, ROSE)):
            self.add(DashedLine(c2p(np.log10(t), 0), c2p(np.log10(t), 2.9), color=col, stroke_width=2))
        self.add(VGroup(M(f"tall left bar: {int((A < 1e-8 * A.max()).sum())} bars at the", 16, MUTED), M("area floor A = 10⁻⁹", 16, MUTED)
                        ).arrange(DOWN, buff=0.04).move_to([-4.55, 1.5, 0]))
        self.add(VGroup(M("dashed: the two cuts t", 16, MUTED), M("(bars to the left are removed)", 16, MUTED)).arrange(DOWN, buff=0.04).move_to([-4.55, -2.85, 0]))
        cases = [(1e-3, GREEN), (3e-2, ROSE)]
        for k, (t, col) in enumerate(cases):
            cx = -0.05 + 4.45 * k
            i = int(np.argmin(np.abs(rel - t)))
            ct, n = float(cthr[i]), int(nthr[i])
            self.add(rounded_panel([cx, -0.45, 0], 4.3, 5.7))
            self.add(M(f"cut at t = {t:g}", 16, col, BOLD).move_to([cx, 1.95, 0]))
            s = 3.6 / 12
            org = np.array([cx - 1.8, -0.2 - 4 * s, 0])
            P = lambda q: org + np.array([q[0] * s, q[1] * s, 0])
            keep = A >= t * A.max()
            grp = VGroup()
            for e in np.argsort(A):
                if A[e] < 1e-6 * A.max():
                    continue
                if keep[e]:
                    grp.add(Line(P(nodes[bars[e, 0]]), P(nodes[bars[e, 1]]), color=INK, stroke_width=0.6 + 5.0 * A[e] / A.max()))
                elif A[e] >= 1e-4 * A.max():
                    grp.add(Line(P(nodes[bars[e, 0]]), P(nodes[bars[e, 1]]), color=col, stroke_width=1.6))
            self.add(grp, Line(P((0, -0.3)), P((0, 8.3)), color=INK, stroke_width=4))
            tip = P((12, 4))
            self.add(arrow(tip + UP * 0.02, tip + DOWN * 0.5, color=ORANGE, stroke_width=3.5, tip_length=0.12))
            self.add(VGroup(M(f"black: {n} bars kept", 16, INK),
                            M("colour: removed bars (only those", 16, col), M("with A ≥ 10<sup>−4</sup>A<sub>max</sub> drawn)", 16, col),
                            M(f"compliance {c0:.2f} → {ct:.2f} ({100 * (ct / c0 - 1):+.2f}%)", 16, col, BOLD))
                     .arrange(DOWN, buff=0.05).move_to([cx, -2.45, 0]))
        rows = "   ".join(f"t = {t:g}: {('mechanism' if not np.isfinite(c) else f'{100 * (c / c0 - 1):+.1f}%')}"
                          for t, c in zip(rel, cthr))
        self.add(M("compliance change: " + rows, 14, INK).move_to([0, -3.62, 0]))
