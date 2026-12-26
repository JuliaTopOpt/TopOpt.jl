"""Static Manim figures for Chapter 25, "Heat Conduction"."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403


# ---------------------------------------------------------------------------
# 1. Steady heat conduction: boundary conditions and equation
# ---------------------------------------------------------------------------


class HeatBoundaryProblem(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Steady heat conduction is scalar diffusion",
            "boundary flux, volumetric source, and a prescribed-temperature sink",
        )

        lpanel = rounded_panel([-3.45, -0.35, 0], 6.25, 4.55)
        rpanel = rounded_panel([3.45, -0.35, 0], 6.25, 4.55)
        ltitle = T("Boundary conditions", 20, INK, BOLD).move_to([-3.45, 1.55, 0])
        rtitle = T("Equation and discretization", 20, INK, BOLD).move_to([3.45, 1.55, 0])

        xL, xR = -5.25, -1.65
        yB, yT = -1.35, 0.45
        bands = VGroup()
        n_bands = 7
        for i in range(n_bands):
            t = i / (n_bands - 1)
            col = interpolate_color(ManimColor("#FFF7ED"), ManimColor("#EFF6FF"), t)
            y0 = yT - (i + 1) * (yT - yB) / n_bands
            bands.add(
                Rectangle(
                    width=xR - xL,
                    height=(yT - yB) / n_bands + 0.01,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([(xL + xR) / 2, y0 + (yT - yB) / (2 * n_bands), 0])
            )
        domain = Rectangle(
            width=xR - xL,
            height=yT - yB,
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.4,
        ).move_to([(xL + xR) / 2, (yT + yB) / 2, 0])

        flux = VGroup()
        for xx in np.linspace(xL + 0.35, xR - 0.35, 5):
            flux.add(arrow([xx, yT + 0.32, 0], [xx, yT + 0.04, 0], color=ORANGE, stroke_width=3.4, tip_length=0.11))
        flux_lab = M("flux  q<sub>N</sub>", 17, ORANGE, BOLD).move_to([-3.45, 1.02, 0])

        sink = VGroup(Line([xL, yB, 0], [xR, yB, 0], color=BLUE, stroke_width=5.0))
        for xx in np.linspace(xL + 0.15, xR - 0.15, 8):
            sink.add(Line([xx, yB, 0], [xx - 0.13, yB - 0.17, 0], color=BLUE, stroke_width=2.0))
        sink_lab = M("T = T<sub>D</sub>  (sink)", 17, BLUE, BOLD).move_to([-3.45, -1.82, 0])

        side_l = DashedLine([xL, yB, 0], [xL, yT, 0], color=AXIS, stroke_width=3.0, dash_length=0.10)
        side_r = DashedLine([xR, yB, 0], [xR, yT, 0], color=AXIS, stroke_width=3.0, dash_length=0.10)
        ins_l = T("insulated", 14.5, MUTED).move_to([xL - 0.32, (yT + yB) / 2, 0]).rotate(PI / 2)
        ins_r = T("insulated", 14.5, MUTED).move_to([xR + 0.32, (yT + yB) / 2, 0]).rotate(PI / 2)

        src_c = Circle(radius=0.22, fill_color="#FEF3C7", fill_opacity=1, stroke_color=ORANGE, stroke_width=2.2).move_to(
            [-4.15, -0.15, 0]
        )
        src_q = T("q", 19, ORANGE, BOLD).move_to([-4.15, -0.15, 0])
        src_lab = M("source q(x)", 16.5, INK, BOLD).move_to([-3.50, -0.60, 0])

        # Right panel: two equations only.
        lbl1 = T("strong form", 16, MUTED).move_to([3.45, 1.17, 0])
        box1 = rounded_panel([3.45, 0.60, 0], 5.30, 0.72, fill=PANEL, stroke=PANEL_STROKE, radius=0.14)
        eq1 = M("−∇·(k ∇T) = q", 28, INK, BOLD).move_to([3.45, 0.60, 0])
        lbl2 = T("finite-element form", 16, MUTED).move_to([3.45, -0.12, 0])
        box2 = rounded_panel([3.45, -0.80, 0], 5.30, 0.72, fill="#FFF7ED", stroke=AMBER_STROKE, radius=0.14)
        eq2 = M("K(ρ) T = Q", 28, INK, BOLD).move_to([3.45, -0.80, 0])
        note = T("one scalar temperature DOF per node", 16.5, MUTED).move_to([3.45, -1.62, 0])

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            rtitle,
            bands,
            domain,
            flux,
            flux_lab,
            sink,
            sink_lab,
            side_l,
            side_r,
            ins_l,
            ins_r,
            src_c,
            src_q,
            src_lab,
            lbl1,
            box1,
            eq1,
            lbl2,
            box2,
            eq2,
            note,
        )


# ---------------------------------------------------------------------------
# 2. Thermal compliance and the Dirichlet lift
# ---------------------------------------------------------------------------


class ThermalComplianceLift(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Thermal compliance is external work, not full energy",
            "with nonzero prescribed temperatures, Q<sup>T</sup>T and T<sup>T</sup>K T differ by the boundary term T<sub>D</sub><sup>T</sup> r<sub>D</sub>",
        )

        panel = rounded_panel([0, -0.35, 0], 11.8, 4.55)

        # Heated bar: hot Dirichlet data on the left, cold sink on the right.
        xL, xR = -4.6, 4.6
        yC = 0.55
        hbar = 0.50
        nseg = 10
        segs = VGroup()
        for i in range(nseg):
            t = (i + 0.5) / nseg
            col = interpolate_color(ManimColor("#FED7AA"), ManimColor("#BFDBFE"), t)
            segs.add(
                Rectangle(
                    width=(xR - xL) / nseg,
                    height=hbar,
                    fill_color=col,
                    fill_opacity=1,
                    stroke_width=0,
                ).move_to([xL + (i + 0.5) * (xR - xL) / nseg, yC, 0])
            )
        bar_outline = Rectangle(
            width=xR - xL, height=hbar, fill_opacity=0, stroke_color=INK, stroke_width=2.4
        ).move_to([(xL + xR) / 2, yC, 0])
        left_hot = Line([xL, yC - hbar / 2, 0], [xL, yC + hbar / 2, 0], color=ORANGE, stroke_width=5.5)
        right_cold = Line([xR, yC - hbar / 2, 0], [xR, yC + hbar / 2, 0], color=BLUE, stroke_width=5.5)
        hot_lab = M("T<sub>D</sub> = 100", 16, ORANGE, BOLD).move_to([-4.0, 1.20, 0])
        cold_lab = M("T<sub>D</sub> = 0", 16, BLUE, BOLD).move_to([4.0, 1.20, 0])
        flux_arrs = VGroup()
        for xx in [0.0]:
            flux_arrs.add(arrow([xx, 1.24, 0], [xx, yC + hbar / 2 + 0.08, 0], color=ORANGE, stroke_width=3.0, tip_length=0.11))
        flux_lab = M("flux Q at the middle node", 16, ORANGE, BOLD).move_to([0, 1.62, 0])
        flow = arrow([-3.9, yC, 0], [3.9, yC, 0], color=INK, stroke_width=2.4, tip_length=0.11)

        divider = Line([-5.4, -0.05, 0], [5.4, -0.05, 0], color=GRID, stroke_width=1.4)

        # Energy comparison bars (computed for this bar: k1 = k2 = 1, Q = 10 at the middle node).
        k1 = k2 = 1.0
        Qm = 10.0
        T1 = (100 * k1 + Qm) / (k1 + k2)
        JT = Qm * T1
        TKT = k1 * (100 - T1) ** 2 + k2 * T1 ** 2
        lift = 100 * k1 * (100 - T1)
        e_title = M(f"Energy accounting (computed: k<sub>1</sub> = k<sub>2</sub> = 1, Q = 10, so T<sub>1</sub> = {T1:.0f})",
                    16, INK, BOLD).move_to([-1.2, -0.48, 0])
        x0 = -2.80
        wmax = 4.6
        wa, wb = wmax * JT / TKT, wmax
        row_a_lab = M("J<sub>T</sub> = Q<sup>T</sup>T", 19, BLUE, BOLD).move_to([-5.15, -1.10, 0], aligned_edge=LEFT)
        row_a_bar = Rectangle(width=wa, height=0.40, fill_color=BLUE, fill_opacity=0.85, stroke_width=0
                              ).move_to([x0 + wa / 2, -1.10, 0])
        row_a_note = M(f"{JT:.0f}: external work of Q", 15.5, MUTED).next_to(row_a_bar, RIGHT, buff=0.2)
        row_b_lab = M("T<sup>T</sup>K T", 19, ROSE, BOLD).move_to([-5.15, -1.75, 0], aligned_edge=LEFT)
        row_b_bar = Rectangle(width=wb, height=0.40, fill_color=ROSE, fill_opacity=0.80, stroke_width=0
                              ).move_to([x0 + wb / 2, -1.75, 0])
        row_b_note = M(f"{TKT:.0f} = {JT:.0f} + {lift:.0f}  (lift T<sub>D</sub> r<sub>D</sub>)", 15.5, MUTED
                       ).next_to(row_b_bar, RIGHT, buff=0.2)
        axis_line = Line([x0, -0.72, 0], [x0, -2.02, 0], color=AXIS, stroke_width=1.5)
        self.add(
            head,
            panel,
            segs,
            bar_outline,
            left_hot,
            right_cold,
            hot_lab,
            cold_lab,
            flux_arrs,
            flux_lab,
            flow,
            divider,
            e_title,
            axis_line,
            row_a_lab,
            row_a_bar,
            row_a_note,
            row_b_lab,
            row_b_bar,
            row_b_note,
        )


# ---------------------------------------------------------------------------
# 3. The heat-tree and heat-sink benchmarks
# ---------------------------------------------------------------------------


def _pattern_grid(rows):
    return np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in rows])


def _pattern_cells(arr, center, spacing, cell):
    rows, cols = arr.shape
    cx, cy = center
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            col = interpolate_color(ManimColor("#EDF2F7"), ManimColor("#1E293B"), arr[r, c])
            sq = Square(
                side_length=cell,
                fill_color=col,
                fill_opacity=1,
                stroke_color="#FFFFFF",
                stroke_width=1.0,
            )
            sq.move_to([cx + (c - (cols - 1) / 2) * spacing, cy + ((rows - 1) / 2 - r) * spacing, 0])
            g.add(sq)
    return g


class HeatBenchmarks(Scene):
    """Computed designs and temperature fields for the two tutorial benchmarks."""

    def construct(self):
        import os
        import tempfile

        from heat88 import run, sink_bc, tree_bc

        self.camera.background_color = BG
        cache = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-09-heat-benchmarks.npz"
        if cache.exists():
            d = dict(np.load(cache))
        else:
            rt = run(80, 40, 0.3, tree_bc)
            rs = run(60, 30, 0.5, sink_bc)
            d = {f"{k}_{n}": v for n, r in (("tree", rt), ("sink", rs)) for k, v in r.items() if k != "K"}
            np.savez(cache, **d)
        self.add(header("Two heat-conduction benchmarks, computed",
                        "Density-filtered SIMP (r<sub>min</sub> = 2, k<sub>min</sub> = 10<sup>-3</sup>, p = 1 → 2 → 3) "
                        "with the tutorials' boundary conditions"))

        def field_image(a, cmap, w):
            a = np.asarray(a, float)
            rgb = np.zeros(a.shape + (3,), dtype=np.uint8)
            for i in range(a.shape[0]):
                for j in range(a.shape[1]):
                    c = ManimColor(cmap(a[i, j])).to_rgb()
                    rgb[i, j] = (np.array(c) * 255).astype(np.uint8)
            img = ImageMobject(np.kron(rgb, np.ones((6, 6, 1), dtype=np.uint8)))
            img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            img.width = w
            return img

        heat = lambda t: interpolate_color(ManimColor("#FFF7ED"), ManimColor("#B91C1C"), float(np.clip(t, 0, 1)))
        for cx, key, title, top, left, right, bottom in [
            (-3.55, "tree", "Heat tree (80×40, volume 0.3)", "flux q = 1", "insulated", "insulated", "T = 0"),
            (3.55, "sink", "Heat sink (60×30, volume 0.5)", "flux 100", "T = 100", "T = 0", "insulated"),
        ]:
            x, T = d[f"x_{key}"], d[f"T_{key}"]
            w = 4.6
            self.add(T_(title, cx))
            dimg = field_image(x, density_color, w).move_to([cx, 0.9, 0])
            timg = field_image(T / T.max(), heat, w).move_to([cx, -2.0, 0])
            self.add(dimg, timg)
            self.add(M(top, 15, ORANGE).next_to(dimg, UP, buff=0.05))
            self.add(M(left, 14, ORANGE if left.startswith("T") else MUTED).rotate(PI / 2).next_to(dimg, LEFT, buff=0.06))
            self.add(M(right, 14, BLUE if right.startswith("T") else MUTED).rotate(-PI / 2).next_to(dimg, RIGHT, buff=0.06))
            bcol = "#2563EB" if bottom.startswith("T") else "#475569"
            self.add(M(f"design ρ̃  ·  bottom edge: <span foreground='{bcol}'>{bottom}</span>", 15, MUTED)
                     .next_to(dimg, DOWN, buff=0.08))
            self.add(M(f"temperature T, from 0 (white) to {T.max():.0f} (red)", 15, MUTED).next_to(timg, DOWN, buff=0.08))
            c = float(d[f"c_{key}"])
            self.add(M(f"c = f<sup>T</sup>T = {c:.4g},  gray (0.1–0.9): {100 * float(d[f'gray_{key}']):.0f}%", 15, INK)
                     .move_to([cx, -3.72, 0]))


def T_(title, cx):
    return T(title, 20, INK, BOLD).move_to([cx, 2.48, 0])

class DesignDependentConvection(Scene):
    def construct(self):
        self.camera.background_color = BG
        head = header(
            "Fixed versus design-dependent convection",
            "changing the wetted surface adds a boundary sensitivity term",
        )

        lpanel = rounded_panel([-3.45, -0.35, 0], 6.25, 4.55)
        rpanel = rounded_panel([3.45, -0.35, 0], 6.25, 4.55)
        ltitle = T("Fixed boundary", 21, INK, BOLD).move_to([-3.45, 1.52, 0])
        lsub = M("h and T<sub>∞</sub> on a fixed surface Γ<sub>c</sub>", 15.5, MUTED).move_to([-3.45, 1.15, 0])

        # Left: solid block with a fixed wetted right face.
        bx, by, bw, bh = -4.05, -0.65, 3.00, 1.65
        block = Rectangle(
            width=bw, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_color=INK, stroke_width=2.2
        ).move_to([bx, by, 0])
        face_x = bx + bw / 2
        wetted = Line([face_x, by - bh / 2, 0], [face_x, by + bh / 2, 0], color=TEAL, stroke_width=5.5)
        gamma_lab = M("Γ<sub>c</sub>", 18, TEAL, BOLD).move_to([face_x + 0.26, by + bh / 2 + 0.18, 0])
        fluid = VGroup()
        for yy in np.linspace(by - bh / 2 + 0.20, by + bh / 2 - 0.20, 4):
            fluid.add(
                arrow([face_x + 0.55, yy, 0], [face_x + 0.08, yy, 0], color=TEAL, stroke_width=2.6, tip_length=0.09)
            )
        fluid_lab = M("fluid  T<sub>∞</sub>,  h", 16, TEAL, BOLD).move_to([-1.30, by, 0])
        heat_arr = arrow([bx - 0.85, by, 0], [bx + 0.78, by, 0], color=ORANGE, stroke_width=3.4, tip_length=0.12)
        heat_lab = T("heat", 15.5, ORANGE, BOLD).move_to([bx, by - 0.38, 0])

        # Right: design A with fin, design B after removing it.
        rtitle = T("Design-dependent boundary", 21, INK, BOLD).move_to([3.45, 1.52, 0])
        rsub = M("removing material changes Γ<sub>c</sub>", 15.5, MUTED).move_to([3.45, 1.15, 0])

        ay = -0.65
        axL, axR, bh = 0.78, 2.20, 0.95
        fin_w, fin_h = 0.42, 0.56
        fin_x2 = axR + fin_w
        fin_y_top, fin_y_bot = ay + fin_h / 2, ay - fin_h / 2

        ablock = Rectangle(
            width=axR - axL, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([(axL + axR) / 2, ay, 0])
        afin = Rectangle(
            width=fin_w, height=fin_h, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([axR + fin_w / 2, ay, 0])
        a_outline = Polygon(
            [axL, ay - bh / 2, 0],
            [axR, ay - bh / 2, 0],
            [axR, fin_y_bot, 0],
            [fin_x2, fin_y_bot, 0],
            [fin_x2, fin_y_top, 0],
            [axR, fin_y_top, 0],
            [axR, ay + bh / 2, 0],
            [axL, ay + bh / 2, 0],
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.2,
        )
        a_wetted = VGroup(
            Line([axR, ay - bh / 2, 0], [axR, fin_y_bot, 0], color=TEAL, stroke_width=5.0),
            Line([axR, fin_y_bot, 0], [fin_x2, fin_y_bot, 0], color=TEAL, stroke_width=5.0),
            Line([fin_x2, fin_y_bot, 0], [fin_x2, fin_y_top, 0], color=TEAL, stroke_width=5.0),
            Line([fin_x2, fin_y_top, 0], [axR, fin_y_top, 0], color=TEAL, stroke_width=5.0),
            Line([axR, fin_y_top, 0], [axR, ay + bh / 2, 0], color=TEAL, stroke_width=5.0),
        )
        a_lab = T("with fin", 15.5, MUTED).move_to([(axL + fin_x2) / 2, -1.38, 0])

        bxL, bxR = 4.18, 5.60
        bblock = Rectangle(
            width=bxR - bxL, height=bh, fill_color="#CBD5E1", fill_opacity=1, stroke_width=0
        ).move_to([(bxL + bxR) / 2, ay, 0])
        b_outline = Rectangle(
            width=bxR - bxL,
            height=bh,
            fill_opacity=0,
            stroke_color=INK,
            stroke_width=2.2,
        ).move_to([(bxL + bxR) / 2, ay, 0])
        b_face = Line([bxR, ay - bh / 2, 0], [bxR, ay + bh / 2, 0], color=TEAL, stroke_width=5.0)
        removed_fin = DashedVMobject(
            Rectangle(width=fin_w, height=fin_h, fill_opacity=0, stroke_color=ROSE, stroke_width=2.2).move_to(
                [bxR + fin_w / 2, ay, 0]
            ),
            num_dashes=14,
            dashed_ratio=0.55,
            color=ROSE,
        )
        b_lab = T("fin removed", 15.5, MUTED).move_to([(bxL + bxR) / 2, -1.38, 0])
        move_arrow = arrow([2.78, ay, 0], [3.98, ay, 0], color=MUTED, stroke_width=3.0, tip_length=0.12)

        self.add(
            head,
            lpanel,
            rpanel,
            ltitle,
            lsub,
            block,
            wetted,
            gamma_lab,
            fluid,
            fluid_lab,
            heat_arr,
            heat_lab,
            rtitle,
            rsub,
            ablock,
            afin,
            a_outline,
            a_wetted,
            a_lab,
            bblock,
            b_outline,
            b_face,
            removed_fin,
            b_lab,
            move_arrow,
        )


# ---------------------------------------------------------------------------
# Computed additions: plate flux field, penalty comparison, bounds, tree growth
# ---------------------------------------------------------------------------

def _cached(name, fn):
    import os
    import tempfile
    path = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / f"topopt-book-09-{name}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    d = fn()
    np.savez(path, **d)
    return d


_HEAT = lambda t: interpolate_color(ManimColor("#FFF7ED"), ManimColor("#B91C1C"), float(np.clip(t, 0, 1)))


def _img(a, cmap, w):
    a = np.asarray(a, float)
    rgb = np.zeros(a.shape + (3,), dtype=np.uint8)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            rgb[i, j] = (np.array(ManimColor(cmap(a[i, j])).to_rgb()) * 255).astype(np.uint8)
    img = ImageMobject(np.kron(rgb, np.ones((6, 6, 1), dtype=np.uint8)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.width = w
    return img


def _plate_data():
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from heat88 import KE, _enodes, run, tree_bc
    nelx, nely = 40, 20
    en = _enodes(nelx, nely)
    n = (nelx + 1) * (nely + 1)
    f, fixed, Td = tree_bc(nelx, nely)
    iK = np.kron(en, np.ones((4, 1), int)).ravel()
    jK = np.kron(en, np.ones((1, 4), int)).ravel()
    K = sp.coo_matrix((np.tile(KE.ravel(), nelx * nely), (iK, jK)), shape=(n, n)).tocsc()
    free = np.setdiff1d(np.arange(n), fixed)
    T = np.zeros(n)
    T[free] = spla.spsolve(K[free][:, free], f[free])
    # element-centre flux q = -grad T (unit square elements; y up)
    Te = T[en]                     # nodes: bottom-left, bottom-right, top-right, top-left
    gx = 0.5 * ((Te[:, 1] + Te[:, 2]) - (Te[:, 0] + Te[:, 3]))
    gy = 0.5 * ((Te[:, 2] + Te[:, 3]) - (Te[:, 0] + Te[:, 1]))
    r1 = run(80, 40, 0.3, tree_bc, ps=(1.0,), iters=(200,))
    r3 = run(80, 40, 0.3, tree_bc)
    return dict(T=T.reshape(nelx + 1, nely + 1).T, qx=(-gx).reshape(nelx, nely).T, qy=(-gy).reshape(nelx, nely).T,
                c_solid=float(f[free] @ T[free]), x1=r1["x"], c1=r1["c"], g1=r1["gray"], x3=r3["x"], c3=r3["c"], g3=r3["gray"])


class HeatPlatePenalty(Scene):
    """Solid-plate temperature and flux, and the effect of the penalty exponent."""

    def construct(self):
        self.camera.background_color = BG
        d = _cached("plate-penalty", _plate_data)
        self.add(header("Heat flux in a solid plate, and what the penalty does",
                        "unit flux on the top edge, T = 0 on the bottom edge, insulated sides (computed)"))
        # left: temperature + flux arrows
        self.add(rounded_panel([-3.7, -0.45, 0], 6.6, 5.7))
        self.add(T("solid plate (40 × 20): temperature and flux", 16, INK, BOLD).move_to([-3.7, 1.95, 0]))
        T_ = d["T"]
        w = 5.8
        img = _img(T_ / T_.max(), _HEAT, w).move_to([-3.7, -0.1, 0])
        self.add(img)
        h = w / 40
        qx, qy = d["qx"], d["qy"]
        qmax = np.hypot(qx, qy).max()
        x0, y0 = img.get_left()[0], img.get_top()[1]
        arrows = VGroup()
        for i in range(1, 20, 3):
            for j in range(1, 40, 4):
                c = np.array([x0 + (j + 0.5) * h, y0 - (i + 0.5) * h, 0])
                v = np.array([qx[i, j], qy[i, j], 0]) / qmax * 0.55
                if np.linalg.norm(v) > 0.05:
                    arrows.add(Arrow(c - v / 2, c + v / 2, buff=0, color=INK, stroke_width=2.2,
                                     max_tip_length_to_length_ratio=0.35, tip_length=0.09))
        self.add(arrows)
        # captions go below the arrows, which reach past the bottom of the image
        below = Group(img, arrows)
        self.add(M("flux arrows q = −k∇T: straight down, as in a 1D bar", 14, MUTED).next_to(below, DOWN, buff=0.12))
        self.add(M(f"T from 0 (bottom) to {T_.max():.1f} (top);  J<sub>T</sub> = {d['c_solid']:.1f} at full volume", 14, INK)
                 .next_to(below, DOWN, buff=0.48))
        # right: p = 1 vs continuation
        self.add(rounded_panel([3.45, -0.45, 0], 7.0, 5.7))
        self.add(T("80 × 40, volume 0.3: penalty p = 1 versus p = 1 → 2 → 3", 16, INK, BOLD).move_to([3.45, 1.95, 0]))
        for k, (key, lab) in enumerate([("1", "p = 1 (200 iterations)"), ("3", "p = 1 → 2 → 3 (40 + 40 + 120)")]):
            y = 0.75 - 2.35 * k
            im = _img(d[f"x{key}"], density_color, 3.3).move_to([1.95, y, 0])
            self.add(im)
            self.add(VGroup(M(lab, 14, INK, BOLD),
                            M(f"J<sub>T</sub> = {float(d[f'c{key}']):.1f}", 14, INK),
                            M(f"gray (0.1–0.9): {100 * float(d[f'g{key}']):.0f}%", 14, INK))
                     .arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(im, RIGHT, buff=0.25))
        self.add(M("With p = 1 the uniform gray start is already optimal (k is linear in ρ, so\nspreading material costs nothing) and nothing moves; p = 3 makes gray\ninefficient and forces a 0/1 design. Each J<sub>T</sub> uses its own interpolation.",
                   12, MUTED).move_to([3.45, -2.95, 0]))


class HeatConductivityBounds(Scene):
    """Effective conductivity of two-phase mixtures versus SIMP."""

    def construct(self):
        self.camera.background_color = BG
        self.add(header("How conductive can a mixture of solid and void be?",
                        "effective conductivity of a two-phase material, k<sub>solid</sub> = 1, k<sub>void</sub> = 0.01 (formulas, plotted)"))
        self.add(rounded_panel([0, -0.45, 0], 12.6, 5.7))
        k1, k0 = 1.0, 0.01
        rho = np.linspace(0, 1, 201)
        par = rho * k1 + (1 - rho) * k0
        ser = 1 / (rho / k1 + (1 - rho) / k0)
        # 2D Hashin-Shtrikman bounds
        hs_up = k1 + (1 - rho) / (1 / (k0 - k1) + rho / (2 * k1))
        simp3 = k0 + (k1 - k0) * rho ** 3
        c2p, axes = make_plot_axes(origin=(-5.4, -2.6), width=5.4, height=4.2, xlim=(0, 1), ylim=(0, 1),
                                   xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1],
                                   x_label="solid fraction ρ", y_label="effective conductivity k<sub>eff</sub>",
                                   tick_font=13, label_font=16, x_label_buff=0.45, y_label_buff=0.6)
        self.add(axes)
        curves = [(par, BLUE, "parallel laminate (upper bound, layers along the flux)"),
                  (hs_up, TEAL, "Hashin–Shtrikman upper bound (isotropic)"),
                  (simp3, ORANGE, "SIMP, p = 3"),
                  (ser, ROSE, "series laminate (lower bound, layers across the flux)")]
        for y, col, _ in curves:
            self.add(VMobject(color=col, stroke_width=4).set_points_as_corners([c2p(a, b) for a, b in zip(rho, y)]))
        self.add(legend_block([legend_row(M(lab, 13, INK), col) for _, col, lab in curves], [3.45, 1.2, 0]))
        i = 100
        self.add(VGroup(M("at ρ = 0.5:", 15, INK, BOLD),
                        M(f"parallel {par[i]:.3f},  Hashin–Shtrikman {hs_up[i]:.3f}", 14, INK),
                        M(f"SIMP p = 3: {simp3[i]:.3f},  series {ser[i]:.3f}", 14, INK),
                        M("SIMP lies below the isotropic bound, so a gray\nelement is worse value per volume than solid:\nthat is what drives the design to 0/1.", 14, MUTED))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.3, -1.5, 0]))


class VolumeToPointTree(Scene):
    """Animation: the classic volume-to-point conduction tree growing."""

    def construct(self):
        self.camera.background_color = BG

        def make():
            from heat88 import run, vtp_bc
            r = run(60, 60, 0.3, vtp_bc, rmin=1.5, snap_every=5)
            return dict(snaps=np.array(r["snaps"]), x=r["x"], T=r["T"], hist=r["hist"], c=r["c"], gray=r["gray"])

        d = _cached("vtp", make)
        snaps, hist = d["snaps"], d["hist"]
        self.add(header("The volume-to-point conduction tree",
                        "60 × 60, uniform heat generation, 6-element sink (T = 0) on the left edge, volume 0.3 (computed)"))
        self.add(rounded_panel([-2.6, -0.45, 0], 5.6, 5.7), rounded_panel([3.4, -0.45, 0], 5.8, 5.7))
        w = 4.3
        pos = np.array([-2.6, -0.55, 0])
        sink = Line([pos[0] - w / 2 - 0.05, pos[1] - 3 / 60 * w, 0], [pos[0] - w / 2 - 0.05, pos[1] + 3 / 60 * w, 0],
                    color=BLUE, stroke_width=8)
        self.add(sink, M("sink", 14, BLUE, BOLD).next_to(sink, LEFT, buff=0.08))
        img = _img(snaps[0], density_color, w).move_to(pos)
        self.add(img)
        lo, hi = np.log10(hist[:, 1].min()), np.log10(hist[:, 1].max())
        yt = [round(v, 1) for v in np.arange(np.ceil(lo * 2) / 2, hi + 0.1, 0.5)]
        c2p, axes = make_plot_axes(origin=(1.2, -2.4), width=4.4, height=3.6, xlim=(0, len(hist)), ylim=(np.log10(hist[:, 1].min()) - 0.1, np.log10(hist[:, 1].max()) + 0.1),
                                   xticks=[0, 40, 80, 120, 160, 200], yticks=yt, x_label="iteration",
                                   y_label="log<sub>10</sub> J<sub>T</sub>", tick_font=12, label_font=15,
                                   x_label_buff=0.4, y_label_buff=0.35)
        self.add(axes)
        for k0, k1 in [(40, 40), (80, 80)]:
            self.add(dashed_segment(c2p, k0, np.log10(hist[:, 1].min()) - 0.1, k1, np.log10(hist[:, 1].max()) + 0.1, color=MUTED))
        self.add(M("p = 1", 12, MUTED).move_to(c2p(20, np.log10(hist[:, 1].max()))),
                 M("p = 2", 12, MUTED).move_to(c2p(60, np.log10(hist[:, 1].max()))),
                 M("p = 3", 12, MUTED).move_to(c2p(140, np.log10(hist[:, 1].max()))))
        lab = M("iteration 0", 16, INK, BOLD).move_to([-2.6, 2.05, 0])
        self.add(lab)
        curve = VMobject(color=ORANGE, stroke_width=3.5)
        self.add(curve)
        self.wait(2.5)
        for k in range(1, len(snaps)):
            it = min(5 * k + 1, len(hist))
            new_img = _img(snaps[k], density_color, w).move_to(pos)
            new_lab = M(f"iteration {it}", 16, INK, BOLD).move_to(lab)
            pts = [c2p(i, np.log10(hist[i, 1])) for i in range(it)]
            new_curve = VMobject(color=ORANGE, stroke_width=3.5).set_points_as_corners(pts if len(pts) > 1 else pts * 2)
            self.play(FadeIn(new_img), Transform(lab, new_lab), Transform(curve, new_curve), run_time=0.35)
            self.remove(img)
            img = new_img
        Tn = d["T"] / d["T"].max()
        timg = _img(Tn, _HEAT, w).move_to(pos)
        self.play(FadeIn(timg), run_time=1.0)
        self.add(M(f"final temperature, 0 (white) to {d['T'].max():.3g} (red)", 14, MUTED).next_to(timg, DOWN, buff=0.1))
        self.wait(3.0)
        self.add(M("Branches merge as they approach the sink, because\nthe heat they carry grows toward it.", 14, MUTED).move_to([3.4, 2.0, 0]))
        self.wait(7.0)


# ---------------------------------------------------------------------------
# A computed fin with design-dependent convection (fin_data.py)
# ---------------------------------------------------------------------------


def _fin():
    import fin_data as fd
    out = {}
    for key, fin, h in (("thin", (19, 21), 0.05), ("thick", (17, 23), 0.5)):
        s = fd.fin_design(fin=fin)
        d = fd.removal_map(s, h)
        nx, ny = s.shape[1], s.shape[0]
        T = d["T"].reshape(ny + 1, nx + 1)
        Te = 0.25 * (T[:-1, :-1] + T[1:, :-1] + T[:-1, 1:] + T[1:, 1:])
        out[key + "_s"], out[key + "_Te"], out[key + "_dQ"] = s, Te, d["dQ"]
        out[key + "_Q"] = d["Q"]
        out[key + "_Q0"] = fd.solve(fd.fin_design(height=4), h)[1]
    return out


def _rgb_img(rgb, w):
    img = ImageMobject(np.kron(rgb.astype(np.uint8), np.ones((8, 8, 1), dtype=np.uint8)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.width = w
    return img


def _hex(c):
    return np.array(ManimColor(c).to_rgb()) * 255


class HeatFinConvection(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _cached("fin", _fin)
        self.add(header("A fin: removing material changes the wetted surface",
                        "k = 1, base edge at T = 1, convection to T<sub>∞</sub> = 0 on every exposed edge (computed, 40 × 30 Q4)"))
        s, Te, dQ = d["thin_s"], d["thin_Te"], d["thin_dQ"]
        ny, nx = s.shape
        # left: temperature
        self.add(rounded_panel([-4.4, -0.45, 0], 4.4, 5.7), rounded_panel([0.25, -0.45, 0], 4.6, 5.7),
                 rounded_panel([4.75, -0.45, 0], 4.1, 5.7))
        self.add(T("temperature, h = 0.05", 15, INK, BOLD).move_to([-4.4, 1.95, 0]))
        lo, hi = _hex("#FFF7ED"), _hex("#B91C1C")
        rgb = np.where(s[..., None], lo + np.clip(Te, 0, 1)[..., None] * (hi - lo), _hex("#E0F2FE"))[::-1]
        im = _rgb_img(rgb, 3.8).move_to([-4.4, -0.2, 0])
        self.add(SurroundingRectangle(im, buff=0, color=GRID, stroke_width=1), im)
        self.add(M(f"heat removed Q = {d['thin_Q']:.3f}\nwithout the fin: {d['thin_Q0']:.3f}", 13, INK).move_to([-4.4, -2.35, 0]))
        self.add(M("bottom edge: T = 1;  light blue: fluid", 12, MUTED).move_to([-4.4, -1.75, 0]))
        # middle: change of Q when one boundary element flips
        self.add(T("ΔQ when one element flips", 15, INK, BOLD).move_to([0.25, 1.95, 0]))
        S = 0.015
        neg, pos, mid = _hex(BLUE), _hex(ROSE), np.array([255.0, 255, 255])
        t = np.clip(np.nan_to_num(dQ) / S, -1, 1)[..., None]
        col = np.where(t < 0, mid + (-t) * (neg - mid), mid + t * (pos - mid))
        base = np.where(s[..., None], _hex("#94A3B8"), _hex("#E0F2FE"))
        rgb = np.where(np.isnan(dQ)[..., None], base, col)[::-1]
        im2 = _rgb_img(rgb, 3.8).move_to([0.25, -0.2, 0])
        self.add(SurroundingRectangle(im2, buff=0, color=GRID, stroke_width=1), im2)
        self.add(VGroup(M("solid boundary element removed, or", 12, INK),
                        M("fluid element next to the solid filled;", 12, INK),
                        M(f"red: Q rises (up to +{np.nanmax(dQ):.3f}); colours clipped at ±{S}", 12, ROSE),
                        M(f"blue: Q falls (down to {np.nanmin(dQ):.3f})", 12, BLUE))
                 .arrange(DOWN, aligned_edge=LEFT, buff=0.05).move_to([0.25, -2.45, 0]))
        # right: what the numbers say
        self.add(T("what this shows", 15, INK, BOLD).move_to([4.75, 1.95, 0]))
        fin_rem = dQ[4:24, 19:21]
        self.add(VGroup(
            M("Thin fin (2 elements), h = 0.05:", 13, INK, BOLD),
            M(f"the fin raises Q by {100 * (d['thin_Q'] / d['thin_Q0'] - 1):.0f}%;", 13, INK),
            M("removing a fin element lowers Q", 13, BLUE),
            M(f"(by up to {-np.nanmin(fin_rem):.4f}): less conduction", 13, BLUE),
            M("and less wetted area.", 13, BLUE),
            M("Notching a flat surface raises Q:", 13, ROSE),
            M("the staircase adds exposed edges.", 13, ROSE),
            M("Thick fin (6), h = 0.5:", 13, INK, BOLD),
            M(f"Q = {d['thick_Q']:.3f} vs {d['thick_Q0']:.3f} without it;", 13, INK),
            M("Biot number ht/(2k) = 1.5 &gt; 1:", 13, INK),
            M("conduction along the fin is the", 13, INK),
            M("bottleneck, and the fin hurts.", 13, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to([4.75, -0.45, 0]))
