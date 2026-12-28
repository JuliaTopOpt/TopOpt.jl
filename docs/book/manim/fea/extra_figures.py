"""Additional computed FEA figures (review items 900 and 902).

Q4Eigenmodes: the eight eigenvectors of the plane-stress Q4 element
stiffness (unit square, E = 1, nu = 0.3, 2x2 Gauss points), drawn in the
canonical basis of each eigenspace, with the energy that a 1x1 rule assigns.

StressRecovery: a 40x8 cantilever (88-line element and supports, unit tip
load). Element-centroid, Gauss-point and nodal-averaged bending stress through
the thickness, compared with beam theory, and the element-constant versus
nodal-averaged stress fields. Render with manim from this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
from book_style import *  # noqa: E402,F403
import simp88  # noqa: E402
from plotkit import field_image, colorbar, polyline  # noqa: E402

E, NU = 1.0, 0.3
C = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
XY = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
G = 1 / np.sqrt(3)
XI = np.array([-1, 1, 1, -1.0])
ETA = np.array([-1, -1, 1, 1.0])


def b_matrix(xi, eta, xy=XY):
    dM = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                          [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
    J = dM @ xy
    dN = np.linalg.solve(J, dM)
    B = np.zeros((3, 8))
    for a in range(4):
        B[0, 2 * a] = dN[0, a]
        B[1, 2 * a + 1] = dN[1, a]
        B[2, 2 * a] = dN[1, a]
        B[2, 2 * a + 1] = dN[0, a]
    return B, np.linalg.det(J)


def element_stiffness(rule=2):
    pts, w = ((-G, G), 1.0) if rule == 2 else ((0.0,), 2.0)
    K = np.zeros((8, 8))
    for xi in pts:
        for eta in pts:
            B, dj = b_matrix(xi, eta)
            K += w * w * B.T @ C @ B * dj
    return K


def _vec(ux, uy):
    v = np.zeros(8)
    v[0::2], v[1::2] = ux, uy
    return v / np.linalg.norm(v)


MODES = [
    ("translation x", _vec(np.ones(4), 0 * XI)),
    ("translation y", _vec(0 * XI, np.ones(4))),
    ("rotation", _vec(-ETA, XI)),
    ("hourglass x", _vec(XI * ETA, 0 * XI)),
    ("hourglass y", _vec(0 * XI, XI * ETA)),
    ("shear", _vec(ETA, XI)),
    ("stretch", _vec(XI, -ETA)),
    ("dilatation", _vec(XI, ETA)),
]


class Q4Eigenmodes(Scene):
    def construct(self):
        self.camera.background_color = BG
        K2, K1 = element_stiffness(2), element_stiffness(1)
        self.add(header("The eight deformation modes of a Q4 element",
                        "eigenvectors of K<sub>e</sub>: unit square, plane stress, E = 1, ν = 0.3 (computed)"))
        side, amp = 1.05, 0.2
        for k, (name, v) in enumerate(MODES):
            lam = v @ K2 @ v
            assert np.linalg.norm(K2 @ v - lam * v) < 1e-12
            e1 = v @ K1 @ v
            cx = -5.25 + 3.5 * (k % 4)
            cy = 1.0 - 2.95 * (k // 4)
            corners = [np.array([cx + side * (XY[a, 0] - 0.5), cy + side * (XY[a, 1] - 0.5), 0]) for a in range(4)]
            self.add(Polygon(*corners, color=GRID, stroke_width=2, fill_opacity=0).set_stroke(opacity=1))
            d = v / np.abs(v).max() * amp

            def warp(s, t, d=d, cx=cx, cy=cy):
                # bilinear interpolation of nodal displacements on the reference square
                N = 0.25 * np.array([(1 - s) * (1 - t), (1 + s) * (1 - t), (1 + s) * (1 + t), (1 - s) * (1 + t)])
                x = cx + side * (0.25 * (1 + s) * 2 - 0.5) + side * (N @ d[0::2])
                y = cy + side * (0.25 * (1 + t) * 2 - 0.5) + side * (N @ d[1::2])
                return np.array([x, y, 0])

            ts = np.linspace(-1, 1, 21)
            edge = [warp(s, -1) for s in ts] + [warp(1, t) for t in ts] + \
                   [warp(s, 1) for s in ts[::-1]] + [warp(-1, t) for t in ts[::-1]]
            col = MUTED if lam < 1e-9 else (ORANGE if e1 < 1e-9 else BLUE)
            self.add(Polygon(*edge, color=col, stroke_width=3, fill_color=col, fill_opacity=0.12))
            for a in range(4):
                self.add(Dot(warp(XI[a], ETA[a]), radius=0.05, color=col))
            self.add(T(name, 19, INK, BOLD).move_to([cx, cy + 1.02, 0]))
            self.add(M(f"energy λ, 2×2 rule: {abs(lam):.4f}", 16, col).move_to([cx, cy - 0.98, 0]))
            self.add(M(f"1×1 rule: {abs(e1):.4f}", 16, MUTED).move_to([cx, cy - 1.28, 0]))
        self.add(M("<span foreground='#475569'>gray</span>: rigid-body modes, zero energy;   "
                   "<span foreground='#EA580C'>orange</span>: energy only with 2×2 points (hourglass, zero for the 1×1 rule);   "
                   "<span foreground='#2563EB'>blue</span>: seen by both rules", 15, INK).move_to([0, -3.75, 0]))


# --------------------------------------------------------------------------------------
# stress recovery
# --------------------------------------------------------------------------------------

NELX, NELY = 40, 8


def stress_data():
    KE = simp88.element_stiffness()
    edof = simp88._edof(NELX, NELY)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    fixed, F = simp88.cantilever_bc(NELX, NELY)
    free = np.setdiff1d(np.arange(F.size), fixed)
    K = sp.coo_matrix((np.tile(KE.ravel(), NELX * NELY), (iK, jK)), shape=(F.size,) * 2).tocsc()
    U = np.zeros(F.size)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    I = NELY**3 / 12

    def sxx(elx, ely, xi, eta):
        B, _ = b_matrix(xi, eta)
        return (C @ B @ U[edof[elx * NELY + ely]])[0]

    # centroid and Gauss values; nodal values by extrapolating the 2x2 Gauss values
    cen = np.zeros((NELY, NELX))
    nod_sum = np.zeros((NELY + 1, NELX + 1))
    nod_cnt = np.zeros((NELY + 1, NELX + 1))
    for elx in range(NELX):
        for ely in range(NELY):
            cen[ely, elx] = sxx(elx, ely, 0, 0)
            gv = np.array([sxx(elx, ely, G * XI[a], G * ETA[a]) for a in range(4)])
            # bilinear through the Gauss values, evaluated at the corners (xi, eta = +-1)
            for a in range(4):
                N = 0.25 * (1 + XI * XI[a] * np.sqrt(3)) * (1 + ETA * ETA[a] * np.sqrt(3))
                val = N @ gv
                # local node a -> (row from top, column)
                r = ely + (1 if ETA[a] < 0 else 0)
                c = elx + (1 if XI[a] > 0 else 0)
                nod_sum[r, c] += val
                nod_cnt[r, c] += 1
    nod = nod_sum / nod_cnt
    col = 19
    gauss = []
    for ely in range(NELY):
        yc = (NELY - ely - 0.5) - NELY / 2
        for eta in (-G, G):
            for xi in (-G, G):
                x = col + 0.5 + 0.5 * xi
                gauss.append((yc + 0.5 * eta, sxx(col, ely, xi, eta) / ((NELX - x) / I)))
    cent = [((NELY - ely - 0.5) - NELY / 2, cen[ely, col] / ((NELX - col - 0.5) / I)) for ely in range(NELY)]
    xn = col + 1
    nodal = [(NELY / 2 - r, nod[r, xn] / ((NELX - xn) / I)) for r in range(NELY + 1)]
    return dict(cen=cen, nod=nod, gauss=np.array(gauss), cent=np.array(cent), nodal=np.array(nodal))


def smooth_image(nod, sub=8):
    ny, nx = nod.shape[0] - 1, nod.shape[1] - 1
    out = np.zeros((ny * sub, nx * sub))
    t = (np.arange(sub) + 0.5) / sub
    for r in range(ny):
        for c in range(nx):
            a, b, cc, d = nod[r, c], nod[r, c + 1], nod[r + 1, c], nod[r + 1, c + 1]
            T_, S_ = np.meshgrid(t, t, indexing="ij")
            out[r * sub:(r + 1) * sub, c * sub:(c + 1) * sub] = \
                (1 - T_) * ((1 - S_) * a + S_ * b) + T_ * ((1 - S_) * cc + S_ * d)
    return out


class StressRecovery(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = stress_data()
        self.add(header("Where to read the stress of a Q4 element",
                        "40×8 cantilever, unit tip load, 88-line element and supports; bending stress σ<sub>xx</sub> (computed)"))
        vmax = np.abs(d["nod"]).max()
        w = 6.6
        self.add(T("element centroid values (one per element)", 17, INK, BOLD).move_to([-3.35, 2.25, 0]))
        self.add(field_image(d["cen"], w, (-3.35, 1.3), cmap="div", vmax=vmax, scale=8))
        self.add(T("Gauss values extrapolated to nodes and averaged", 17, INK, BOLD).move_to([-3.35, 0.05, 0]))
        self.add(field_image(smooth_image(d["nod"]), w, (-3.35, -0.9), cmap="div", vmax=vmax, scale=1))
        self.add(colorbar((-3.35, -2.25), 3.0, "compression", "tension", cmap="div", size=14))
        xs = -3.35 - w / 2 + w * (19.5 / NELX)
        self.add(DashedLine([xs, 1.3 - w / 10 - 0.08, 0], [xs, 1.3 + w / 10 + 0.08, 0], color=INK, stroke_width=1.6))
        self.add(M("section of the plot", 14, MUTED).move_to([xs, 1.3 - w / 10 - 0.25, 0]))

        c2p, ax = make_plot_axes((1.6, -3.0), 4.6, 5.0, (-4.6, 4.6), (-4, 4), [-4, -2, 0, 2, 4], [-4, -2, 0, 2, 4],
                                 x_label="σ<sub>xx</sub> / (M(x)/I)", y_label="height y above the axis",
                                 y_label_buff=0.7, tick_font=14, label_font=16)
        self.add(ax)
        for y, s in d["cent"]:
            self.add(Line(c2p(s, y - 0.5), c2p(s, y + 0.5), color=ORANGE, stroke_width=4))
        nd = d["nodal"]
        self.add(polyline(c2p, nd[:, 1], nd[:, 0], TEAL, 2.4))
        for y, s in nd:
            self.add(Square(0.11, color=TEAL, fill_color=TEAL, fill_opacity=1).move_to(c2p(s, y)))
        for y, s in d["gauss"]:
            self.add(Dot(c2p(s, y), radius=0.05, color=BLUE))
        # beam theory on top: it coincides with the nodal averages and would be hidden under them
        self.add(DashedLine(c2p(-4.4, -4.4), c2p(4.4, 4.4), color=INK, stroke_width=2.0, dash_length=0.1))
        self.add(T("Gauss points and nodal\naverages lie on the\nbeam-theory line", 13, MUTED)
                 .next_to(c2p(-4.4, 3.9), DR, buff=0))
        top_c = d["cent"][0][1]
        top_n = nd[0][1]
        key = VGroup(
            VGroup(DashedLine(ORIGIN, RIGHT * 0.4, color=INK, stroke_width=2.0), T("beam theory: σ = M y / I", 14, INK)).arrange(RIGHT, buff=0.12),
            VGroup(Line(UP * 0.12, DOWN * 0.12, color=ORANGE, stroke_width=4), T(f"element centroid (top: {top_c:.2f})", 14, INK)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.05, color=BLUE), T("Gauss points", 14, INK)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.11, color=TEAL, fill_color=TEAL, fill_opacity=1), T(f"nodal average (top: {top_n:.2f})", 14, INK)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(c2p(2.0, -2.6))
        self.add(key)
