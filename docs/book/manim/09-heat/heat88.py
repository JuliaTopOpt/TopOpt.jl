"""Minimal heat-conduction SIMP (Q4, density filter, OC) for the computed
benchmark figure. It mirrors the two tutorials' boundary conditions:

* heat tree: unit flux on the top edge, T = 0 on the bottom edge, insulated
  sides, 80 x 40 elements, volume fraction 0.3;
* heat sink: flux 100 on the top edge, T = 100 on the left edge, T = 0 on the
  right edge, insulated bottom, 60 x 30 elements, volume fraction 0.5.

Both use k_min = 1e-3, a density filter with rmin = 2 and the penalty
continuation p = 1, 2, 3 of the heat-tree tutorial. The objective is the
thermal compliance f^T T over the free nodes; with nonzero prescribed
temperatures its gradient is -lambda_e^T K_e^0 T_e g'(rho_e) with
K_ff lambda = f_f.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simp88 import _filter_matrix  # noqa: E402

KE = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]) / 6.0


def _enodes(nelx, nely):
    e = np.zeros((nelx * nely, 4), dtype=int)
    for ex in range(nelx):
        for ey in range(nely):
            n1 = (nely + 1) * ex + ey          # top-left
            n2 = (nely + 1) * (ex + 1) + ey    # top-right
            e[ey + ex * nely] = [n1 + 1, n2 + 1, n2, n1]  # counter-clockwise from bottom-left
    return e


def node(ix, iy, nely):
    return (nely + 1) * ix + iy  # iy = 0 is the top edge


def tree_bc(nelx, nely):
    n = (nelx + 1) * (nely + 1)
    f = np.zeros(n)
    for ix in range(nelx + 1):
        f[node(ix, 0, nely)] += 1.0 * (0.5 if ix in (0, nelx) else 1.0)
    fixed = np.array([node(ix, nely, nely) for ix in range(nelx + 1)])
    return f, fixed, np.zeros(fixed.size)


def sink_bc(nelx, nely):
    n = (nelx + 1) * (nely + 1)
    f = np.zeros(n)
    for ix in range(nelx + 1):
        f[node(ix, 0, nely)] += 100.0 * (0.5 if ix in (0, nelx) else 1.0)
    left = [node(0, iy, nely) for iy in range(nely + 1)]
    right = [node(nelx, iy, nely) for iy in range(nely + 1)]
    return f, np.array(left + right), np.array([100.0] * len(left) + [0.0] * len(right))


def vtp_bc(nelx, nely, sink=6):
    """Volume-to-point problem: unit heat generation per unit area everywhere,
    T = 0 on a short segment of `sink` elements at the middle of the left edge,
    all other edges insulated."""
    n = (nelx + 1) * (nely + 1)
    f = np.zeros(n)
    for e in _enodes(nelx, nely):
        f[e] += 0.25
    mid = nely // 2
    fixed = np.array([node(0, iy, nely) for iy in range(mid - sink // 2, mid + sink // 2 + 1)])
    return f, fixed, np.zeros(fixed.size)


def run(nelx, nely, volfrac, bc, rmin=2.0, kmin=1e-3, ps=(1.0, 2.0, 3.0), iters=(40, 40, 120), move=0.1, snap_every=0):
    en = _enodes(nelx, nely)
    iK = np.kron(en, np.ones((4, 1), int)).ravel()
    jK = np.kron(en, np.ones((1, 4), int)).ravel()
    f, fixed, Td = bc(nelx, nely)
    n = f.size
    free = np.setdiff1d(np.arange(n), fixed)
    H, Hs = _filter_matrix(nelx, nely, rmin)
    x = np.full(nelx * nely, volfrac)
    hist = []
    snaps = []
    for p, nit in zip(ps, iters):
        for _ in range(nit):
            xp = (H @ x) / Hs
            E = kmin + (1 - kmin) * xp ** p
            K = sp.coo_matrix(((KE.ravel()[None] * E[:, None]).ravel(), (iK, jK)), shape=(n, n)).tocsc()
            T = np.zeros(n)
            T[fixed] = Td
            Kff = K[free][:, free]
            T[free] = spla.spsolve(Kff, f[free] - K[free][:, fixed] @ Td)
            lam = np.zeros(n)
            lam[free] = spla.spsolve(Kff, f[free])
            c = float(f[free] @ T[free])
            ce = np.einsum("ij,jk,ik->i", lam[en], KE, T[en])
            dc = -(1 - kmin) * p * xp ** (p - 1) * ce
            dc = H @ (dc / Hs)
            dv = H @ (np.ones_like(x) / Hs)
            l1, l2 = 1e-12, 1e12
            while (l2 - l1) / (l1 + l2) > 1e-6:
                lm = np.sqrt(l1 * l2)
                xn = np.clip(x * np.sqrt(np.maximum(-dc, 1e-12) / dv / lm),
                             np.maximum(0, x - move), np.minimum(1, x + move))
                if ((H @ xn) / Hs).mean() > volfrac:
                    l1 = lm
                else:
                    l2 = lm
            x = xn
            hist.append((p, c))
            if snap_every and (len(hist) % snap_every == 1 or snap_every == 1):
                snaps.append(((H @ x) / Hs).reshape(nelx, nely).T.copy())
    xp = (H @ x) / Hs
    return dict(x=xp.reshape(nelx, nely).T, T=T.reshape(nelx + 1, nely + 1).T, hist=np.array(hist),
                c=hist[-1][1], vol=float(xp.mean()), gray=float(((xp > 0.1) & (xp < 0.9)).mean()), snaps=snaps, f=f, fixed=fixed, Td=Td, K=K)


if __name__ == "__main__":
    for name, args in [("tree", (80, 40, 0.3, tree_bc)), ("sink", (60, 30, 0.5, sink_bc))]:
        r = run(*args)
        print(name, "c =", r["c"], "vol =", r["vol"], "gray =", r["gray"])
