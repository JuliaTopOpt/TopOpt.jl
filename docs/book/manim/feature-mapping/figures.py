"""Static Manim figure for the "Feature Mapping" chapter.

The element densities are computed by `capsule_map.jl` with TopOpt.jl's
`CapsuleDensityMap` and stored in `julia_out/`; the profile curves are the
formulas of the chapter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

DATA = Path(__file__).resolve().parent / "julia_out"
P, Q, R, W = np.array([3.0, 2.0]), np.array([13.0, 6.0]), 1.5, 1.0
NX, NY = 16, 8


def quintic(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t**2)


def capsule_points(radius, to_scene, n=40):
    d = (Q - P) / np.linalg.norm(Q - P)
    nrm = np.array([-d[1], d[0]])
    ang0 = np.arctan2(nrm[1], nrm[0])
    pts = []
    for th in np.linspace(ang0, ang0 + np.pi, n):  # around P (left cap)
        pts.append(P + radius * np.array([np.cos(th), np.sin(th)]))
    for th in np.linspace(ang0 + np.pi, ang0 + 2 * np.pi, n):  # around Q (right cap)
        pts.append(Q + radius * np.array([np.cos(th), np.sin(th)]))
    return [to_scene(p) for p in pts]


class CapsuleMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("From a capsule to element densities",
                        "CapsuleDensityMap on a 16 × 8 mesh: P = (3, 2), Q = (13, 6), r = 1.5, w = 1, quintic profile (computed)"))
        rho = np.loadtxt(DATA / "coarse_quintic.txt")
        cs, ox, oy = 0.42, -6.51, -2.25  # cell size and lower-left corner of the mesh

        def to_scene(p):
            return np.array([ox + cs * p[0], oy + cs * p[1], 0])

        panel_l = rounded_panel([-3.15, -0.75], 7.5, 5.2)
        cells = VGroup()
        for j in range(NY):
            for i in range(NX):
                v = rho[i + j * NX]
                sq = Square(side_length=cs, fill_color=density_color(v), fill_opacity=1, stroke_color=GRID, stroke_width=0.8)
                sq.move_to(to_scene([i + 0.5, j + 0.5]))
                cells.add(sq)
        inner = DashedVMobject(Polygon(*capsule_points(R - W, to_scene), stroke_color=ORANGE, stroke_width=2.4), num_dashes=40)
        outer = DashedVMobject(Polygon(*capsule_points(R + W, to_scene), stroke_color=ORANGE, stroke_width=2.4), num_dashes=60)
        bound = Polygon(*capsule_points(R, to_scene), stroke_color=ORANGE, stroke_width=4.0)
        seg = Line(to_scene(P), to_scene(Q), color=BLUE, stroke_width=3)
        dP = Dot(to_scene(P), radius=0.07, color=BLUE)
        dQ = Dot(to_scene(Q), radius=0.07, color=BLUE)
        lP = M("P", 22, BLUE, BOLD).next_to(dP, DOWN + LEFT, buff=0.08)
        lQ = M("Q", 22, BLUE, BOLD).next_to(dQ, UP + RIGHT, buff=0.08)
        xc = np.array([8.5, 5.5])
        hi = Square(side_length=cs, stroke_color=ROSE, stroke_width=4, fill_opacity=0).move_to(to_scene(xc))
        lab = M("ρ = 0.759", 20, ROSE, BOLD).move_to(to_scene([8.5, 8.75]))
        lab_line = Line(lab.get_bottom(), hi.get_top(), color=ROSE, stroke_width=2)
        leg = VGroup(
            legend_row(M("capsule boundary  s = 0", 16, INK), ORANGE),
            legend_row(M("band edges  s = ±w", 16, INK), ORANGE, dashed=True),
        ).arrange(RIGHT, buff=0.5).move_to([-3.15, -2.95, 0])
        self.add(panel_l, cells, outer, inner, bound, seg, dP, dQ, lP, lQ, hi, lab_line, lab, leg)

        # right: the two boundary profiles against the signed distance
        panel_r = rounded_panel([3.85, -0.75], 5.9, 5.2)
        c2p, axg = make_plot_axes((1.95, -2.2), 4.15, 2.9, (-2, 2), (0, 1), [-2, -1, 0, 1, 2], [0, 0.5, 1],
                                  x_label="signed distance s", y_label="density ψ", tick_font=16, label_font=19,
                                  y_label_buff=0.7)
        band = Polygon(c2p(-W, 0), c2p(W, 0), c2p(W, 1), c2p(-W, 1), fill_color=AMBER_BG, fill_opacity=1, stroke_width=0)
        lin = plot_curve(c2p, lambda z: np.clip((z + W) / (2 * W), 0, 1), (-2, 2), MUTED, stroke_width=3,
                         dashed=True, num_dashes=40)
        qui = plot_curve(c2p, lambda z: quintic((z + W) / (2 * W)), (-2, 2), BLUE, stroke_width=4)
        s0 = R - 1.2070
        pt = Dot(c2p(s0, quintic((s0 + W) / (2 * W))), radius=0.07, color=ROSE)
        bl = M("band  −w ≤ s ≤ w", 17, AMBER).move_to(c2p(0, 1.14))
        leg2 = VGroup(
            legend_row(M("quintic", 16, INK), BLUE),
            legend_row(M("linear", 16, INK), MUTED, dashed=True),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(c2p(1.45, 0.32))
        outside = T("outside", 15, MUTED).move_to(c2p(-1.5, 0.12))
        inside = T("inside", 15, MUTED).move_to(c2p(1.5, 0.9))
        self.add(panel_r, band, axg, lin, qui, pt, bl, leg2, outside, inside)


# ---------------------------------------------------------------------------
# Moving morphable components (data from mmc_component.jl, mmc_run.jl and
# compare.jl, all computed with TopOpt.jl).

LIGHT = np.array([0xF8, 0xFA, 0xFC], dtype=float)
DARK = np.array([0x1E, 0x29, 0x3B], dtype=float)


def density_image(rho, width, scale=4):
    """An image of a density field given with rows from the top."""
    rgb = LIGHT + np.clip(rho, 0, 1)[..., None] * (DARK - LIGHT)
    rgb = np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8)
    im = ImageMobject(rgb)
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.scale_to_fit_width(width)
    return im


def tdf_image(phi, width, scale=2):
    """A diverging image of a TDF: blue inside (φ > 0), orange outside."""
    v = np.clip(phi, -1, 1)[..., None]
    blue = np.array([0x25, 0x63, 0xEB], dtype=float)
    orange = np.array([0xEA, 0x58, 0x0C], dtype=float)
    white = np.array([255.0, 255.0, 255.0])
    rgb = np.where(v > 0, white + v * (blue - white), white - v * (orange - white))
    rgb = np.kron(rgb, np.ones((scale, scale, 1))).astype(np.uint8)
    im = ImageMobject(rgb)
    im.scale_to_fit_width(width)
    return im


def component_outline(d, n=120, p=6):
    """Points of the zero contour of one MMC component d = (x0, y0, L, t1, t2, θ)."""
    x0, y0, L, t1, t2, th = d
    xl = L * np.sin(np.linspace(-np.pi / 2, np.pi / 2, n))
    l = (t1 + t2) / 2 + (t2 - t1) / (2 * L) * xl
    yl = l * np.clip(1 - (xl / L) ** p, 0, None) ** (1 / p)
    loc = np.concatenate([np.stack([xl, yl], 1), np.stack([xl[::-1], -yl[::-1]], 1)])
    c, s = np.cos(th), np.sin(th)
    return np.stack([x0 + c * loc[:, 0] - s * loc[:, 1], y0 + s * loc[:, 0] + c * loc[:, 1]], 1)


def _rows(path):
    return np.array([[float(v) for v in line.split()] for line in open(path) if line.strip()])


class MMCComponent(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = [1.0, 0.5, 0.7, 0.08, 0.2, 0.35]
        self.add(header("One moving morphable component",
                        "x₀ = 1, y₀ = 0.5, L = 0.7, t₁ = 0.08, t₂ = 0.2, θ = 0.35 on the 2 × 1 domain (computed with MorphableComponentDensityMap)"))
        phi = _rows(DATA / "component_phi.txt")
        rho = _rows(DATA / "component_rho.txt")
        w = 6.3
        # left: the TDF at the nodes of a 200 × 100 mesh, with the geometry
        panel_l = rounded_panel([-3.45, -0.55], 6.9, 5.6)
        im = tdf_image(phi, w).move_to([-3.45, -0.25, 0])
        ox, oy = im.get_left()[0], im.get_bottom()[1]
        sc = w / 2.0

        def to_scene(p):
            return np.array([ox + sc * p[0], oy + sc * p[1], 0])

        outline = Polygon(*[to_scene(p) for p in component_outline(d)], stroke_color=INK, stroke_width=3)
        x0, y0, L, t1, t2, th = d
        u = np.array([np.cos(th), np.sin(th)])
        nrm = np.array([-u[1], u[0]])
        c0 = np.array([x0, y0])
        axis = DashedLine(to_scene(c0 - L * u), to_scene(c0 + L * u), color=INK, stroke_width=2, dash_length=0.08)
        dot = Dot(to_scene(c0), radius=0.06, color=INK)
        lc = M("(x₀, y₀)", 18, INK).next_to(dot, DOWN, buff=0.12)
        lL = M("L", 20, INK, BOLD).move_to(to_scene(c0 + 0.8 * L * u - 0.07 * nrm))
        def lw(xl):
            return (t1 + t2) / 2 + (t2 - t1) / (2 * L) * xl

        # the half-width l(x′) halfway to each end, where the outline is within 0.3% of it
        t1l = Line(to_scene(c0 - 0.5 * L * u), to_scene(c0 - 0.5 * L * u + lw(-0.5 * L) * nrm), color=ROSE, stroke_width=3)
        t2l = Line(to_scene(c0 + 0.5 * L * u), to_scene(c0 + 0.5 * L * u + lw(0.5 * L) * nrm), color=ROSE, stroke_width=3)
        lt1 = M("l(x′)", 17, ROSE, BOLD).next_to(t1l, UP + LEFT, buff=0.04)
        lt2 = M("l(x′)", 17, ROSE, BOLD).next_to(t2l, UP, buff=0.06)
        arc = Arc(radius=0.5, start_angle=0, angle=th, arc_center=to_scene(c0), color=PURPLE, stroke_width=2.5)
        href = DashedLine(to_scene(c0), to_scene(c0 + np.array([0.3, 0])), color=PURPLE, stroke_width=2, dash_length=0.06)
        lth = M("θ", 19, PURPLE, BOLD).move_to(to_scene(c0 + np.array([0.33, 0.06])))
        leg = VGroup(
            legend_row(M("φ &gt; 0  inside", 16, INK), BLUE),
            legend_row(M("φ &lt; 0  outside", 16, INK), ORANGE),
            legend_row(M("φ = 0  boundary", 16, INK), INK),
            legend_row(M("l(x′): half-width at x′", 16, INK), ROSE),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.4, 0.1), col_alignments="ll").move_to([-3.45, -2.6, 0])
        self.add(panel_l, im, outline, axis, dot, lc, lL, t1l, t2l, lt1, lt2, arc, href, lth, leg)

        # right top: the smoothed Heaviside function
        panel_r = rounded_panel([3.75, -0.55], 6.1, 5.6)
        eps, alpha = 0.2, 0.0

        def heav(z):
            z = np.clip(z, -eps, eps)
            return 3 * (1 - alpha) / 4 * (z / eps - z**3 / (3 * eps**3)) + (1 + alpha) / 2

        c2p, axg = make_plot_axes((1.55, 0.1), 4.6, 1.6, (-0.5, 0.5), (0, 1), [-0.4, -0.2, 0, 0.2, 0.4], [0, 1],
                                  x_label="φ", y_label="H(φ)", tick_font=14, label_font=18,
                                  x_label_buff=0.42, y_label_buff=0.5)
        band = Polygon(c2p(-eps, 0), c2p(eps, 0), c2p(eps, 1), c2p(-eps, 1), fill_color=AMBER_BG, fill_opacity=1, stroke_width=0)
        hc = plot_curve(c2p, heav, (-0.5, 0.5), BLUE, stroke_width=4)
        bl = M("−ε ≤ φ ≤ ε", 16, AMBER).move_to(c2p(0, 1.12))
        # right bottom: element densities on a 40 × 20 mesh
        im2 = density_image(rho, 4.2, scale=6).move_to([3.85, -2.2, 0])
        ox2, oy2 = im2.get_left()[0], im2.get_bottom()[1]
        sc2 = 4.2 / 2.0
        outline2 = Polygon(*[np.array([ox2 + sc2 * p[0], oy2 + sc2 * p[1], 0]) for p in component_outline(d)],
                           stroke_color=ORANGE, stroke_width=2.5)
        cap2 = T("element densities, 40 × 20 mesh: mean of nodal H(φ)", 15, MUTED).next_to(im2, UP, buff=0.12)
        self.add(panel_r, band, axg, hc, bl, im2, outline2, cap2)


def _history(name):
    rows = [list(map(float, l.split())) for l in open(DATA / f"{name}_hist.txt") if not l.startswith("#")]
    return np.array(rows)


def _xs(name):
    return [np.array(list(map(float, l.split()))) for l in open(DATA / f"{name}_x.txt") if l.strip()]


def _snapshots(name):
    out = []
    for line in open(DATA / f"{name}_rho.txt"):
        parts = line.split()
        out.append((int(parts[0]), np.array(list(map(float, parts[1:]))).reshape(100, 200)))
    return out


def run_figure(scene, name, title, subtitle, ref=None):
    scene.camera.background_color = BG
    scene.add(header(title, subtitle))
    hist = _history(name)
    xs = _xs(name)
    snaps = _snapshots(name)
    w = 3.1
    for col, (k, rho) in enumerate(snaps):
        cx = -5.15 + col * 3.43
        im = density_image(rho, w, scale=2).move_to([cx, 1.35, 0])
        frame = Rectangle(width=w, height=w / 2, stroke_color=GRID, stroke_width=1.2).move_to(im)
        lab = "final" if k == len(xs) - 1 else f"iteration {k}"
        cap = T(f"{lab}: c = {hist[k, 1]:.1f}", 16, INK).next_to(im, DOWN, buff=0.1)
        scene.add(im, frame, cap)
    # history: compliance (log scale) and volume fraction
    ks = hist[:, 0]
    kmax = ks[-1]
    lc = np.log10(hist[:, 1])
    lo, hi = np.floor(lc.min() * 2) / 2, np.ceil(lc.max() * 2) / 2
    yt = [v for v in [10, 30, 100, 300, 1000, 3000, 10000] if lo <= np.log10(v) <= hi]
    xstep = 50 if kmax > 120 else 20
    xt = list(range(0, int(kmax) + 1, xstep))
    c2p, axg = make_plot_axes((-5.4, -2.9), 5.2, 2.1, (0, kmax), (lo, hi), xt, [np.log10(v) for v in yt],
                              ytick_labels=[f"{v:g}" for v in yt], x_label="iteration", y_label="compliance",
                              tick_font=14, label_font=17, x_label_buff=0.45, y_label_buff=0.8)
    pts = [c2p(k, v) for k, v in zip(ks, lc)]
    curve = VMobject(stroke_color=BLUE, stroke_width=3).set_points_as_corners(pts)
    scene.add(axg, curve)
    if ref is not None:
        rl = DashedLine(c2p(0, np.log10(ref[0])), c2p(kmax, np.log10(ref[0])), color=MUTED, stroke_width=2, dash_length=0.08)
        rt = T(ref[1], 14, MUTED).next_to(c2p(kmax, np.log10(ref[0])), DOWN, buff=0.08).shift(LEFT * 1.2)
        scene.add(rl, rt)
    c2v, axv = make_plot_axes((1.45, -2.9), 5.0, 2.1, (0, kmax), (0.3, 0.6), xt, [0.3, 0.4, 0.5, 0.6],
                              x_label="iteration", y_label="volume fraction", tick_font=14, label_font=17,
                              x_label_buff=0.45, y_label_buff=0.7)
    vpts = [c2v(k, min(max(v, 0.3), 0.6)) for k, v in zip(ks, hist[:, 2])]
    vcurve = VMobject(stroke_color=TEAL, stroke_width=3).set_points_as_corners(vpts)
    vl = DashedLine(c2v(0, 0.4), c2v(kmax, 0.4), color=MUTED, stroke_width=2, dash_length=0.08)
    vlt = T("dashed: bound 0.4", 16, MUTED).next_to(c2v(kmax, 0.6), DOWN, buff=0.05, aligned_edge=RIGHT)
    scene.add(axv, vcurve, vl, vlt)


class MMCRun(Scene):
    def construct(self):
        h = _history("mmc")
        run_figure(self, "mmc", "Moving morphable components on the MMC2d cantilever",
                   f"16 components, 2 × 1 domain, 200 × 100 elements, volume ≤ 0.4; final compliance {h[-1, 1]:.2f} after {int(h[-1, 0])} iterations",
                   ref=(73.85, "Du et al. 2022: 73.85"))


class MMVRun(Scene):
    def construct(self):
        h = _history("mmv")
        run_figure(self, "mmv", "Moving morphable voids: the components are holes",
                   f"16 void components, same cantilever and volume bound; final compliance {h[-1, 1]:.2f} after {int(h[-1, 0])} iterations")


class RepresentationCompare(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("One cantilever, four design representations",
                        "80 × 40 elements, volume ≤ 0.4; c = compliance of the black-and-white design (density > 0.5 solid)"))
        rows = [l.strip().split("|") for l in open(DATA / "compare.txt") if not l.startswith("#")]
        rhos = [np.array(list(map(float, l.split()))).reshape(40, 80) for l in open(DATA / "compare_rho.txt") if l.strip()]
        titles = {"density": "element densities (SIMP)", "level set": "level set (boundary evolution)",
                  "capsules": "capsules (CapsuleDensityMap)", "MMC": "components (MorphableComponentDensityMap)"}
        w = 4.6
        for idx, (r, rho) in enumerate(zip(rows, rhos)):
            name, nv, it, sec, c, v, g = r
            cx = -2.9 + (idx % 2) * 5.8
            cy = 1.1 - (idx // 2) * 3.25
            im = density_image(rho, w, scale=6).move_to([cx, cy, 0])
            frame = Rectangle(width=w, height=w / 2, stroke_color=GRID, stroke_width=1.2).move_to(im)
            t = T(titles.get(name, name), 17, INK, BOLD).next_to(im, UP, buff=0.1)
            info = T(f"{int(nv)} variables · {int(it)} iterations · c = {float(c):.1f} · gray {100 * float(g):.0f}%",
                     15, MUTED).next_to(im, DOWN, buff=0.1)
            self.add(im, frame, t, info)


def voxel_faces(solid, view, shades):
    """Visible faces of a boolean voxel array solid[i, j, k] (unit cubes) seen
    from direction `view` (pointing to the viewer), sorted far to near."""
    nx, ny, nz = solid.shape
    pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=bool)
    pad[1:-1, 1:-1, 1:-1] = solid
    faces = []
    dirs = [(np.array([1, 0, 0]), 0), (np.array([-1, 0, 0]), 0), (np.array([0, 1, 0]), 1),
            (np.array([0, -1, 0]), 1), (np.array([0, 0, 1]), 2), (np.array([0, 0, -1]), 2)]
    for n, axis in dirs:
        if n @ view <= 0:
            continue
        nb = np.roll(pad, -1, axis=axis) if n[axis] > 0 else np.roll(pad, 1, axis=axis)
        exposed = pad & ~nb
        idx = np.argwhere(exposed[1:-1, 1:-1, 1:-1])
        # the four corners of the face of the unit cube at idx with outward normal n
        a, b = [k for k in range(3) if k != axis]
        for i, j, k in idx:
            c = np.array([i, j, k], dtype=float) + 0.5 + 0.5 * n
            ea, eb = np.zeros(3), np.zeros(3)
            ea[a], eb[b] = 0.5, 0.5
            quad = [c - ea - eb, c + ea - eb, c + ea + eb, c - ea + eb]
            faces.append((c @ view, quad, shades[axis]))
    faces.sort(key=lambda f: f[0])
    return faces


def iso_render(solid, origin, scale, view, e1, e2):
    shades = {0: "#64748B", 1: "#334155", 2: "#CBD5E1"}
    grp = VGroup()
    for _, quad, col in voxel_faces(solid, view, shades):
        pts = [np.array([origin[0] + scale * (q @ e1), origin[1] + scale * (q @ e2), 0]) for q in quad]
        grp.add(Polygon(*pts, fill_color=col, fill_opacity=1, stroke_color="#1E293B", stroke_width=0.25))
    return grp


def _mbb_full(rho_quarter, nx=60, ny=10, nz=20):
    """Mirror the quarter MBB model (x = 0 and y = 0.5 are symmetry planes) to the full beam."""
    q = rho_quarter.reshape(nz, ny, nx).transpose(2, 1, 0)  # q[i, j, k]
    half = np.concatenate([q[::-1], q], axis=0)  # mirror in x about x = 0
    return np.concatenate([half, half[:, ::-1]], axis=1)  # mirror in y about y = 0.5


class MMC3DRun(Scene):
    def construct(self):
        self.camera.background_color = BG
        hist = _history("mmc3d")
        rhos = [np.array(list(map(float, l.split()))) for l in open(DATA / "mmc3d_rho.txt") if l.strip()]
        self.add(header("Moving morphable components in 3D: the MMC3d MBB beam",
                        f"24 components (216 variables), quarter model 60 × 10 × 20, volume ≤ 0.25; "
                        f"final c = {hist[-1, 1]:.2f} after {int(hist[-1, 0])} iterations"))
        view = np.array([0.45, -1.0, 0.55])
        view = view / np.linalg.norm(view)
        e1 = np.cross([0, 0, 1], view)
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(view, e1)
        # one scale for both panels: the projected width of the full 120 × 20 × 20 box
        box = np.array([[i, j, k] for i in (0, 120) for j in (0, 20) for k in (0, 20)], dtype=float)
        u, w = box @ e1, box @ e2
        sc = 6.3 / (u.max() - u.min())
        for col, (rho, title) in enumerate(zip(rhos, ["start design", "final design"])):
            solid = _mbb_full(rho) > 0.5
            g = iso_render(solid, (0, 0), sc, view, e1, e2)
            # place by the box, not by the solid, so both designs share a frame
            cx, cy = sc * (u.max() + u.min()) / 2, sc * (w.max() + w.min()) / 2
            g.shift(np.array([-3.45 + 6.9 * col - cx, 0.55 - cy, 0]))
            t = T(f"{title} (full beam, mirrored)", 18, INK, BOLD).move_to([-3.45 + 6.9 * col, 0.55 + sc * (w.max() - w.min()) / 2 + 0.3, 0])
            self.add(g, t)
        ks = hist[:, 0]
        kmax = ks[-1]
        lc = np.log10(hist[:, 1])
        lo, hi = np.floor(lc.min() * 2) / 2, np.ceil(lc.max() * 2) / 2
        yt = [v for v in [10, 30, 100, 300, 1000, 3000, 10000] if lo <= np.log10(v) <= hi]
        xt = list(range(0, int(kmax) + 1, 50 if kmax > 120 else 20))
        c2p, axg = make_plot_axes((-5.4, -3.0), 5.2, 1.6, (0, kmax), (lo, hi), xt, [np.log10(v) for v in yt],
                                  ytick_labels=[f"{v:g}" for v in yt], x_label="iteration", y_label="compliance",
                                  tick_font=14, label_font=17, x_label_buff=0.45, y_label_buff=0.8)
        curve = VMobject(stroke_color=BLUE, stroke_width=3).set_points_as_corners([c2p(k, v) for k, v in zip(ks, lc)])
        rl = DashedLine(c2p(0, np.log10(40.76)), c2p(kmax, np.log10(40.76)), color=MUTED, stroke_width=2, dash_length=0.08)
        c2v, axv = make_plot_axes((1.45, -3.0), 5.0, 1.6, (0, kmax), (0.1, 0.4), xt, [0.1, 0.25, 0.4],
                                  x_label="iteration", y_label="volume fraction", tick_font=14, label_font=17,
                                  x_label_buff=0.45, y_label_buff=0.7)
        vcurve = VMobject(stroke_color=TEAL, stroke_width=3).set_points_as_corners(
            [c2v(k, min(max(v, 0.1), 0.4)) for k, v in zip(ks, hist[:, 2])])
        vl = DashedLine(c2v(0, 0.25), c2v(kmax, 0.25), color=MUTED, stroke_width=2, dash_length=0.08)
        rlt = T("dashed: Du et al. 2022, 40.76", 16, MUTED).next_to(c2p(kmax, hi), DOWN, buff=0.05, aligned_edge=RIGHT)
        vlt = T("dashed: bound 0.25", 16, MUTED).next_to(c2v(kmax, 0.4), DOWN, buff=0.05, aligned_edge=RIGHT)
        self.add(axg, curve, rl, axv, vcurve, vl, rlt, vlt)


# ---------------------------------------------------------------------------
# Combining overlapping capsules and the sensitivity fields of one capsule.
# Data: combine_sens.jl (TopOpt.jl CapsuleDensityMap + Zygote), julia_out/.

import json  # noqa: E402


def _json(name):
    return json.loads((DATA / name).read_text())


def _capsule_outline(x, radius, to_scene, color, n=36, stroke_width=2.0, dashed=False):
    p, q = np.array(x[0:2]), np.array(x[2:4])
    d = (q - p) / np.linalg.norm(q - p)
    nrm = np.array([-d[1], d[0]])
    a0 = np.arctan2(nrm[1], nrm[0])
    pts = [p + radius * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(a0, a0 + np.pi, n)]
    pts += [q + radius * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(a0 + np.pi, a0 + 2 * np.pi, n)]
    poly = Polygon(*[to_scene(v) for v in pts], color=color, stroke_width=stroke_width, fill_opacity=0)
    return DashedVMobject(poly, num_dashes=60) if dashed else poly


def _field(values, nx, ny, origin, cs, color_func):
    g = VGroup()
    for c, v in enumerate(values):
        i, j = c % nx, c // nx
        g.add(Square(side_length=cs, fill_color=color_func(v), fill_opacity=1, stroke_width=0)
              .move_to([origin[0] + (i + 0.5) * cs, origin[1] + (j + 0.5) * cs, 0]))
    return g


class CapsuleCombine(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _json("combine.json")
        nx, ny, f = d["nx"], d["ny"], d["fields"]
        self.add(header("Where capsules overlap, the combination decides",
                        "two capsules (r = 3, w = 1.5) on a 60 × 36 mesh, CapsuleDensityMap with "
                        "the max and p-norm combinations (computed)"))
        cs = 0.055
        col = 44  # the slice: element column with centroid x = 44.5
        specs = [("max", "maximum", BLUE), ("p4", "p-norm, p = 4", ORANGE), ("p1", "clamped sum, p = 1", PURPLE)]
        titles = {"max": "maximum: ρ", "p4": "p = 4: extra over the maximum", "p1": "p = 1: extra over the maximum"}
        dmax = max(a - b for a, b in zip(f["p1"], f["max"]))
        for k, (key, title, colr) in enumerate(specs):
            cx = -4.65 + 4.65 * k
            origin = np.array([cx - nx * cs / 2, 0.0])
            self.add(rounded_panel([cx, origin[1] + ny * cs / 2 + 0.2], 4.4, ny * cs + 0.95))
            if key == "max":
                self.add(_field(f[key], nx, ny, origin, cs, density_color))
            else:  # what this combination adds on top of the maximum
                diff = [a - b for a, b in zip(f[key], f["max"])]
                self.add(_field(diff, nx, ny, origin, cs,
                                lambda v, c=colr: interpolate_color(ManimColor("#FFFFFF"), ManimColor(c),
                                                                    float(np.clip(v / dmax, 0, 1)))))
                self.add(Rectangle(width=nx * cs, height=ny * cs, stroke_color=GRID, stroke_width=1.2)
                         .move_to([cx, origin[1] + ny * cs / 2, 0]))
                self.add(T(f"white = 0, full colour = +{dmax:.2f}", 15, MUTED).move_to([cx, -0.55, 0]))
            to_scene = lambda v, o=origin: np.array([o[0] + v[0] * cs, o[1] + v[1] * cs, 0])
            for xc in (d["xA"], d["xB"]):
                self.add(_capsule_outline(xc, xc[4], to_scene, AXIS, stroke_width=1.4, dashed=True))
            x0 = origin[0] + (col + 0.5) * cs
            self.add(Line([x0, origin[1], 0], [x0, origin[1] + ny * cs, 0], color=colr, stroke_width=3))
            if k == 0:
                self.add(T("line: the slice x = 44.5, plotted below", 15, MUTED).move_to([cx, -0.55, 0]))
            self.add(T(titles[key], 19, colr, BOLD).move_to([cx, origin[1] + ny * cs + 0.38, 0]))

        # slice plot
        ys = np.arange(ny) + 0.5
        c2p, ax = make_plot_axes((-5.4, -3.3), 7.2, 2.2, (8, 26), (0, 1),
                                 [8, 12, 16, 20, 24], [0, 0.5, 1],
                                 x_label="y of the element centroid at x = 44.5", y_label="ρ",
                                 x_label_buff=0.45, y_label_buff=0.55)
        self.add(ax)

        def series(vals, color, dashed=False, dots=True):
            pts = [c2p(y, vals[col + j * nx]) for j, y in enumerate(ys) if 8 <= y <= 26]
            g = VGroup()
            line = VMobject(color=color, stroke_width=3.2).set_points_as_corners(pts)
            g.add(DashedVMobject(line, num_dashes=40) if dashed else line)
            if dots:
                g.add(*[Dot(p, radius=0.035, color=color) for p in pts])
            return g

        self.add(series(f["A"], GRID, dashed=True, dots=False), series(f["B"], AXIS, dashed=True, dots=False))
        for key, _, colr in reversed(specs):  # maximum on top: it is the lowest curve
            self.add(series(f[key], colr))
        self.add(legend_block([
            legend_row("each capsule alone", AXIS, dashed=True),
            legend_row("maximum", BLUE),
            legend_row("p-norm, p = 4", ORANGE),
            legend_row("clamped sum, p = 1", PURPLE),
        ], [4.3, -2.2]))


def _diverging(v, vmax):
    t = float(np.clip(v / vmax, -1, 1))
    if t >= 0:
        return interpolate_color(ManimColor("#FFFFFF"), ManimColor(ORANGE), t)
    return interpolate_color(ManimColor("#FFFFFF"), ManimColor(BLUE), -t)


class CapsuleSensitivity(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = _json("sens.json")
        nx, ny, x, w = d["nx"], d["ny"], d["x"], d["w"]
        self.add(header("What each capsule parameter can change",
                        "columns of the Jacobian ∂ρ<sub>e</sub>/∂θ of CapsuleDensityMap for one capsule, "
                        "from Zygote through its rrule (computed)"))
        cs = 0.068
        vmax = max(max(abs(v) for v in d[k]) for k in ("dQx", "dQy", "dr"))
        specs = [("dQx", "∂ρ / ∂Q<sub>x</sub>", np.array([1.0, 0.0])),
                 ("dQy", "∂ρ / ∂Q<sub>y</sub>", np.array([0.0, 1.0])),
                 ("dr", "∂ρ / ∂r", None)]
        for k, (key, title, dirn) in enumerate(specs):
            cx = -4.65 + 4.65 * k
            origin = np.array([cx - nx * cs / 2, -1.25])
            self.add(rounded_panel([cx, origin[1] + ny * cs / 2 + 0.2], 4.4, ny * cs + 1.0))
            self.add(_field(d[key], nx, ny, origin, cs, lambda v: _diverging(v, vmax)))
            to_scene = lambda v, o=origin: np.array([o[0] + v[0] * cs, o[1] + v[1] * cs, 0])
            self.add(Rectangle(width=nx * cs, height=ny * cs, stroke_color=GRID, stroke_width=1.2)
                     .move_to([cx, origin[1] + ny * cs / 2, 0]))
            self.add(_capsule_outline(x, x[4], to_scene, INK, stroke_width=1.6))
            q = to_scene(x[2:4])
            p = to_scene(x[0:2])
            self.add(Dot(p, radius=0.05, color=INK), Dot(q, radius=0.05, color=INK),
                     T("P", 16, INK, BOLD).next_to(p, DL, buff=0.05), T("Q", 16, INK, BOLD).next_to(q, UR, buff=0.05))
            if dirn is not None:
                self.add(Arrow(q, q + 0.75 * np.array([dirn[0], dirn[1], 0]), buff=0, color=ROSE,
                               stroke_width=5, max_tip_length_to_length_ratio=0.35))
            self.add(M(title, 22, INK, BOLD).move_to([cx, origin[1] + ny * cs + 0.42, 0]))
        # colour key
        bar = VGroup(*[Rectangle(width=0.06, height=0.22, stroke_width=0,
                                 fill_color=_diverging(v, 1), fill_opacity=1)
                       for v in np.linspace(-1, 1, 61)]).arrange(RIGHT, buff=0).move_to([0, -2.6, 0])
        self.add(bar,
                 T(f"−{vmax:.2f}", 16, MUTED).next_to(bar, LEFT, buff=0.15),
                 T(f"+{vmax:.2f}", 16, MUTED).next_to(bar, RIGHT, buff=0.15),
                 T("density falls as θ grows", 16, BLUE).next_to(bar, LEFT, buff=0.95),
                 T("density rises as θ grows", 16, ORANGE).next_to(bar, RIGHT, buff=0.9))
