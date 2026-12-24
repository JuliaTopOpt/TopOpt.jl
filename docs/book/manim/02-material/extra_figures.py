"""Additional computed figures for 02-material (review item 153).

RampConcavitySlice: compliance of a 40x20 cantilever along a volume-preserving
line through the uniform design rho = 0.5, for RAMP penalties of increasing p,
with a void stiffness E_min = 0.1 E (contrast 10) so that the turn-over is
visible at moderate p. Render with manim from this folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "05-optimizers"))
from book_style import *  # noqa: E402,F403
from plotkit import polyline  # noqa: E402
import simp88  # noqa: E402

NELX, NELY, EMIN = 40, 20, 0.1


def _setup():
    KE = simp88.element_stiffness()
    edof = simp88._edof(NELX, NELY)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = simp88.cantilever_bc(NELX, NELY)
    free = np.setdiff1d(np.arange(F.size), fixed)
    return KE, edof, iK, jK, F, free


def ramp_slice_data(qs=(0, 2, 5, 9, 20), ts=np.linspace(-0.9, 0.9, 37)):
    KE, edof, iK, jK, F, free = _setup()
    n = NELX * NELY

    def comp(rho, q):
        E = EMIN + (1 - EMIN) * rho / (1 + q * (1 - rho))
        K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK)), shape=(F.size, F.size)).tocsc()
        U = np.zeros(F.size)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        return float(F @ U)

    rng = np.random.default_rng(0)
    d = rng.standard_normal(n)
    d -= d.mean()
    d /= 2 * np.abs(d).max()          # sum(d) = 0 (volume kept), |d| <= 0.5 keeps rho in [0, 1]
    rho0 = np.full(n, 0.5)
    slices = {q: np.array([comp(rho0 + t * d, q) for t in ts]) for q in qs}
    # second direction: move material towards high strain-energy cells of the q = 0 solution
    E0 = np.full(n, 0.5 * (1 - EMIN) + EMIN)
    K = sp.coo_matrix(((KE.ravel()[None, :] * E0[:, None]).ravel(), (iK, jK)), shape=(F.size, F.size)).tocsc()
    U = np.zeros(F.size)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof])
    d2 = ce - ce.mean()
    d2 /= 2 * np.abs(d2).max()
    qgrid = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20])
    h = 0.1
    curv = {}
    for name, dd in (("random", d), ("energy", d2)):
        cv = []
        for q in qgrid:
            c = [comp(rho0 + s * dd, q) for s in (-h, 0, h)]
            cv.append((c[0] - 2 * c[1] + c[2]) / h**2 / c[1])
        curv[name] = np.array(cv)
    return ts, slices, qgrid, curv


class RampConcavitySlice(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.add(header("RAMP: the compliance turns concave as p grows",
                        "40×20 cantilever, E<sub>min</sub> = 0.1, lines ρ = 0.5 + t·d with Σd = 0 (volume kept); computed"))
        ts, slices, qgrid, curv = ramp_slice_data()
        cols = [AXIS, BLUE, TEAL, ORANGE, ROSE]
        # left: normalized slices c(t)/c(0) - 1
        ys = {q: v / v[len(v) // 2] - 1 for q, v in slices.items()}
        lo = min(v.min() for v in ys.values())
        hi = max(v.max() for v in ys.values())
        c2p, ax = make_plot_axes((-5.9, -2.6), 5.2, 4.2, (-0.9, 0.9), (lo * 1.1, hi * 1.1),
                                 [-0.8, -0.4, 0, 0.4, 0.8], [round(lo, 2), 0, round(hi, 2)],
                                 x_label="step t along d", y_label="c(t)/c(0) − 1",
                                 y_label_buff=0.95)
        self.add(ax)
        # end labels, nudged apart so that close curves do not overprint
        ends = sorted(((c2p(ts[-1], y[-1])[1], q, col) for (q, y), col in zip(ys.items(), cols)), reverse=True)
        placed = []
        for ypos, q, col in ends:
            if placed and placed[-1] - ypos < 0.3:
                ypos = placed[-1] - 0.3
            placed.append(ypos)
            self.add(M(f"p = {q:g}", 16, col).move_to(
                [c2p(ts[-1], 0)[0] + 0.12, ypos, 0], aligned_edge=LEFT))
        for (q, y), col in zip(ys.items(), cols):
            self.add(polyline(c2p, ts, y, col, 3.4))
        # right: curvature vs q
        cmax = max(max(abs(v).max() for v in curv.values()), 1e-9)
        c2q, ax2 = make_plot_axes((1.4, -2.6), 5.2, 4.2, (0, 20), (-cmax * 1.15, cmax * 1.15),
                                  [0, 5, 9, 15, 20], [-round(cmax, 2), 0, round(cmax, 2)],
                                  x_label="RAMP parameter p", y_label="curvature c″(0)/c(0)")
        self.add(ax2)
        self.add(DashedLine(c2q(0, 0), c2q(20, 0), color=GRID, stroke_width=2))
        self.add(M("sign change of the curvature:", 15, MUTED).move_to(c2q(7.5, cmax * 0.98), aligned_edge=LEFT))
        for (name, cv), col, lab, yl in zip(curv.items(), (INK, PURPLE),
                                            ("random direction", "towards stiff load path"), (0.78, 0.58)):
            self.add(polyline(c2q, qgrid, cv, col, 3.6))
            for q, k in zip(qgrid, cv):
                self.add(Dot(c2q(q, k), radius=0.05, color=col))
            qz = np.interp(0, -cv, qgrid)
            self.add(DashedLine(c2q(qz, -cmax * 1.1), c2q(qz, cmax * 1.1), color=col, stroke_width=1.6))
            self.add(M(f"{lab}: p ≈ {qz:.1f}", 15, col).move_to(c2q(7.5, cmax * yl), aligned_edge=LEFT))
        self.add(M("convex (curves up)", 15, BLUE).move_to(c2q(7.5, cmax * 0.3), aligned_edge=LEFT))
        self.add(M("concave (curves down)", 15, ROSE).move_to(c2q(7.5, -cmax * 0.85), aligned_edge=LEFT))
