"""Static Manim figures for the "Manufacturability" chapter.

The fields and the three measures are computed by `diagnostics.jl` with
TopOpt.jl's `PerimeterFun`, `grayness` and `checkerboard_measure` and stored
in `julia_out/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"
NX, NY = 24, 12
TITLES = {
    "binary": "binary bar with a hole",
    "blurred": "the same bar, density-filtered",
    "checker": "with a checkerboard patch",
    "strut": "with a one-element strut",
}


def _fields():
    out = []
    for line in (DATA / "fields.txt").read_text().splitlines():
        parts = line.split()
        name, per, gray, cb = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        x = np.array([float(v) for v in parts[4:]])
        out.append((name, per, gray, cb, x))
    return out


class ManufacturabilityDiagnostics(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("What the three measures see",
                        "perimeter (PerimeterFun, unnormalized), grayness and checkerboard_measure on four 24 × 12 fields (computed)"))
        fields = _fields()
        base = {f[0]: f for f in fields}["binary"]
        centers = [(-3.5, 1.05), (3.5, 1.05), (-3.5, -2.0), (3.5, -2.0)]
        cs = 0.17
        for (name, per, gray, cb, x), (cx, cy) in zip(fields, centers):
            panel = rounded_panel([cx, cy - 0.15], 6.85, 2.85)
            title = T(TITLES[name], 19, INK, BOLD).move_to([cx, cy + 0.95, 0])
            fx0 = cx - 3.2
            cells = VGroup()
            for j in range(NY):
                for i in range(NX):
                    v = x[i + j * NX]
                    sq = Square(side_length=cs, fill_color=density_color(v), fill_opacity=1, stroke_width=0)
                    sq.move_to([fx0 + (i + 0.5) * cs, cy - 1.3 + (j + 0.5) * cs, 0])
                    cells.add(sq)
            frame = Rectangle(width=NX * cs, height=NY * cs, stroke_color=GRID, stroke_width=1.2).move_to(
                [fx0 + NX * cs / 2, cy - 1.3 + NY * cs / 2, 0])

            def colored(val, ref, fmt):
                col = INK if abs(val - ref) < 1e-9 else ROSE
                return M(fmt.format(val), 19, col, BOLD)

            rows = VGroup(
                VGroup(T("perimeter", 17, MUTED), colored(per, base[1], "{:.2f}")).arrange(DOWN, buff=0.06),
                VGroup(T("grayness", 17, MUTED), colored(gray, base[2], "{:.3f}")).arrange(DOWN, buff=0.06),
                VGroup(T("checkerboard", 17, MUTED), colored(cb, base[3], "{:.3f}")).arrange(DOWN, buff=0.06),
            ).arrange(DOWN, buff=0.18).move_to([cx + 2.25, cy - 0.3, 0])
            self.add(panel, title, cells, frame, rows)
        self.add(T("red: the value differs from the binary bar's", 16, MUTED).move_to([0, -3.75, 0]))


# ---------------------------------------------------------------------------
# Perimeter as a sum over the facet graph, symmetry orbits and perimeter
# bounds. Data: perimeter_symmetry.jl (TopOpt.jl), stored in julia_out/.

import json  # noqa: E402


def _json(name):
    return json.loads((DATA / name).read_text())


def _cell_center(c, nx, origin, cs):
    i, j = c % nx, c // nx  # 0-based; Ferrite's cell order is x-fastest
    return np.array([origin[0] + (i + 0.5) * cs, origin[1] + (j + 0.5) * cs, 0.0])


class PerimeterFacets(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _json("facets.json")
        nx, ny, x = d["nx"], d["ny"], d["x"]
        eps = d["eps"]
        self.add(header("The perimeter is a sum over shared facets",
                        "PerimeterFun on a 10 × 6 field: every interior facet carries "
                        "w<sub>f</sub> φ(ρ<sub>i</sub> − ρ<sub>j</sub>), ε = 0.05 (computed)"))
        cs = 0.62
        origin = np.array([-6.55, -1.75])
        self.add(rounded_panel([origin[0] + nx * cs / 2, origin[1] + ny * cs / 2 - 0.55],
                               nx * cs + 0.6, ny * cs + 2.15))
        cells = VGroup()
        for c in range(nx * ny):
            sq = Square(side_length=cs, fill_color=density_color(x[c]), fill_opacity=1,
                        stroke_color=GRID, stroke_width=0.8)
            sq.move_to(_cell_center(c, nx, origin, cs))
            cells.add(sq)
        self.add(cells)
        jmax = max(d["jumps"])
        facets = VGroup()
        for a, b, w, jmp in zip(d["pair_i"], d["pair_j"], d["weights"], d["jumps"]):
            pa = _cell_center(a - 1, nx, origin, cs)
            pb = _cell_center(b - 1, nx, origin, cs)
            mid = (pa + pb) / 2
            t = pb - pa
            n = np.array([-t[1], t[0], 0.0]) / np.linalg.norm(t) * cs / 2
            if jmp < 1e-9:
                continue
            col = interpolate_color(ManimColor("#FED7AA"), ManimColor(ORANGE), jmp / jmax)
            facets.add(Line(mid - n, mid + n, color=col, stroke_width=2 + 7 * jmp / jmax))
            facets.add(Dot(mid, radius=0.035, color=col))
        self.add(facets)
        self.add(VGroup(M(f"𝒫 = Σ<sub>f</sub> w<sub>f</sub> φ(ρ<sub>i</sub> − ρ<sub>j</sub>) = {d['P']:.2f}", 18, INK),
                        M(f"({d['npairs']} interior facets, w<sub>f</sub> = 1;  cells: black ρ = 1, grey ½, white 0)", 15, MUTED)).arrange(DOWN, buff=0.06)
                 .move_to([origin[0] + nx * cs / 2, origin[1] - 0.47, 0]))
        lx = origin[0] + nx * cs / 2
        leg = VGroup(VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.42, color=ORANGE, stroke_width=9), T("jump 1", 16, MUTED)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.42, color=interpolate_color(ManimColor("#FED7AA"), ManimColor(ORANGE), 0.5),
                        stroke_width=5.5), T("jump ½", 16, MUTED)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.4), T("no line: equal neighbors, or the mesh boundary", 16, MUTED)
        ).arrange(DOWN, buff=0.1).move_to([lx, origin[1] - 1.2, 0])
        self.add(leg)

        # right: the smoothed absolute value
        c2p, ax = make_plot_axes((1.35, -2.6), 5.2, 4.0, (-1, 1), (0, 1),
                                 [-1, -0.5, 0, 0.5, 1], [0, 0.5, 1],
                                 x_label="jump δ = ρᵢ − ρⱼ", y_label="cost")
        self.add(ax)
        self.add(plot_curve(c2p, lambda s: abs(s), (-1, 1), MUTED, stroke_width=3, dashed=True))
        self.add(plot_curve(c2p, lambda s: np.sqrt(s * s + 0.2 ** 2) - 0.2, (-1, 1), BLUE, stroke_width=3.5))
        self.add(plot_curve(c2p, lambda s: np.sqrt(s * s + eps ** 2) - eps, (-1, 1), ORANGE))
        self.add(legend_block([
            legend_row("|δ|, exact total variation", MUTED, dashed=True),
            legend_row("φ(δ), ε = 0.05", ORANGE),
            legend_row("φ(δ), ε = 0.2", BLUE),
        ], [c2p(0, 1)[0] - 0.2, c2p(0, 1)[1] + 0.35]))


ORBIT_COLORS = ["#BFDBFE", "#FED7AA", "#BBF7D0", "#DDD6FE", "#FECDD3", "#A5F3FC", "#FDE68A", "#E2E8F0"]


class SymmetryOrbits(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _json("orbits.json")
        nx, ny = d["nx"], d["ny"]
        self.add(header("Symmetry orbits share one design variable",
                        "SymmetricDensityRepresentation on an 8 × 4 mesh; cells with the same number "
                        "and colour form one orbit (computed)"))
        cs = 0.5
        specs = [("x", "axes = (1,)", "mirror in x", [1]),
                 ("y", "axes = (2,)", "mirror in y", [2]),
                 ("xy", "axes = (1, 2)", "mirror in x and y", [1, 2])]
        for k, (key, title, sub, axes) in enumerate(specs):
            cx = -4.6 + 4.6 * k
            origin = np.array([cx - nx * cs / 2, -1.2])
            self.add(rounded_panel([cx, -0.15], 4.3, 4.3))
            orbit_of = {}
            for o, members in enumerate(d[key]["orbits"]):
                for e in members:
                    orbit_of[e - 1] = o
            for c in range(nx * ny):
                o = orbit_of[c]
                sq = Square(side_length=cs, fill_color=ORBIT_COLORS[o % len(ORBIT_COLORS)],
                            fill_opacity=1, stroke_color="#FFFFFF", stroke_width=2)
                p = _cell_center(c, nx, origin, cs)
                sq.move_to(p)
                self.add(sq, T(str(o + 1), 15, INK).move_to(p))
            if 1 in axes:
                self.add(DashedLine([cx, origin[1] - 0.15, 0], [cx, origin[1] + ny * cs + 0.15, 0],
                                    color=ROSE, stroke_width=3, dash_length=0.1))
            if 2 in axes:
                ym = origin[1] + ny * cs / 2
                self.add(DashedLine([origin[0] - 0.15, ym, 0], [origin[0] + nx * cs + 0.15, ym, 0],
                                    color=ROSE, stroke_width=3, dash_length=0.1))
            self.add(T(title, 21, INK, BOLD).move_to([cx, 1.55, 0]),
                     T(sub, 17, MUTED).move_to([cx, 1.15, 0]),
                     M(f"<b>{d[key]['ndesign']}</b> variables for {nx * ny} cells", 18, INK)
                     .move_to([cx, -1.85, 0]))
        self.add(T("dashed red: mirror plane through the middle of the bounding box", 17, MUTED)
                 .move_to([0, -2.8, 0]))


class PerimeterBounds(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _json("perim_runs.json")
        nx, ny = d["nx"], d["ny"]
        self.add(header("Tightening a perimeter bound",
                        f"cantilever {nx} × {ny}, SIMP p = 3, density filter r<sub>min</sub> = 1.5, V ≤ 0.5, "
                        "MMA, 𝒫 normalized, ε = 0.05 (computed)"))
        cs = 0.088
        runs = d["runs"]
        for k, r in enumerate(runs):
            cx = -4.65 + 4.65 * k
            self.add(rounded_panel([cx, -0.35], 4.45, 4.9))
            title = "no perimeter bound" if r["Pmax"] is None else f"𝒫 ≤ {r['Pmax']:g}"
            self.add(T(title, 21, INK, BOLD).move_to([cx, 1.65, 0]))
            ox, oy = cx - nx * cs / 2, 0.25
            x = r["rho"]
            cells = VGroup()
            for c in range(nx * ny):
                i, j = c % nx, c // nx
                cells.add(Square(side_length=cs, fill_color=density_color(x[c]), fill_opacity=1,
                                 stroke_width=0).move_to([ox + (i + 0.5) * cs, oy + (j + 0.5) * cs - ny * cs / 2, 0]))
            self.add(cells, Rectangle(width=nx * cs, height=ny * cs, stroke_color=GRID, stroke_width=1.2)
                     .move_to([cx, oy, 0]))
            rows = VGroup(
                M(f"compliance  <b>{r['c']:.1f}</b>", 18, INK),
                M(f"perimeter 𝒫  <b>{r['P']:.3f}</b>", 18, INK),
                M(f"grayness  <b>{r['gray']:.2f}</b>", 18, INK),
            ).arrange(DOWN, buff=0.1, aligned_edge=LEFT).move_to([cx, -1.75, 0])
            self.add(rows)
            if not r["converged"]:
                self.add(T(f"stopped at {r['iter']} iterations", 15, ROSE).move_to([cx, -2.48, 0]))
