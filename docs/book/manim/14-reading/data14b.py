"""Extra computed runs for the Chapter 32 figures (TopOpt.jl with the 88-line OC update, topopt_simp.py).

* local-minima gallery: half-MBB from six starts/schedules;
* OC update with a healthy and an over-aggressive step (oscillating history),
  in NumPy (`oc_run`), because it changes the damping exponent of the update.

Results are cached in $TOPO_OPT_CACHE (default: the system temp directory).
The TopOpt.jl runs used by the same figures are read from text files written
by ``ladder.jl``/``extra.jl`` (see ``TOPOPT_RUNS`` below).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simp88 import _edof, _filter_matrix, cantilever_bc, element_stiffness, halfmbb_bc  # noqa: E402
from topopt_simp import simp  # noqa: E402

CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-b.npz"
TOPOPT_RUNS = Path(os.environ.get("TOPOPT_RUNS", Path(__file__).resolve().parents[1] / "15-examples" / "runs"))


def oc_run(nelx, nely, move, eta, maxit=60, rmin=2.0, penal=3.0, vf=0.5):
    """OC with a configurable move limit and damping exponent eta (simp88 uses 0.2 and 0.5)."""
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(F.size), fixed)
    H, Hs = _filter_matrix(nelx, nely, rmin)
    x = np.full(nelx * nely, vf)
    xP = H @ x / Hs
    cs, chg = [], []
    for _ in range(maxit):
        E = 1e-9 + xP ** penal * (1 - 1e-9)
        K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK))).tocsc()
        U = np.zeros(F.size)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof])
        cs.append(float((E * ce).sum()))
        dc = H @ ((-penal * xP ** (penal - 1) * ce) / Hs)
        dv = H @ (np.ones_like(x) / Hs)
        l1, l2 = 0.0, 1e9
        while (l2 - l1) / (l1 + l2) > 1e-4:
            lm = 0.5 * (l1 + l2)
            xn = np.clip(x * (np.maximum(-dc, 0) / dv / lm) ** eta, np.maximum(0, x - move), np.minimum(1, x + move))
            if (H @ xn / Hs).mean() > vf:
                l1 = lm
            else:
                l2 = lm
        chg.append(float(np.abs(xn - x).max()))
        x = xn
        xP = H @ x / Hs
    return np.array(cs), np.array(chg)


def _compute():
    out = {}
    nx, ny = 120, 40
    common = dict(volfrac=0.5, rmin=3.0, bc=halfmbb_bc, record_every=1000, tol=0.005)
    s, c = simp(nx, ny, penal=3.0, maxit=300, **common)
    out["mbb_uniform"], out["mbb_uniform_c"] = s[-1][1], np.array(c)
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        x0 = np.clip(0.5 + 0.3 * rng.standard_normal(nx * ny), 0.05, 1)
        x0 = np.clip(x0 * 0.5 / x0.mean(), 0, 1)
        s, c = simp(nx, ny, penal=3.0, maxit=300, x0=x0, **common)
        out[f"mbb_rand{seed}"], out[f"mbb_rand{seed}_c"] = s[-1][1], np.array(c)
    X, Y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    x0 = np.ones((nx, ny))
    for cx in [15, 45, 75, 105]:
        for cy in [10, 30]:
            x0[(X - cx) ** 2 + (Y - cy) ** 2 < 64] = 0.05
    x0 = np.clip(x0.ravel() * 0.5 / x0.mean(), 0, 1)
    s, c = simp(nx, ny, penal=3.0, maxit=300, x0=x0, **common)
    out["mbb_holes"], out["mbb_holes_c"] = s[-1][1], np.array(c)
    x = None
    allc = []
    for p in (1.0, 1.5, 2.0, 2.5, 3.0):
        s, c, x = simp(nx, ny, penal=p, maxit=100, x0=x, return_x=True, **common)
        allc += list(c)
    out["mbb_cont"], out["mbb_cont_c"], out["mbb_cont_all"] = s[-1][1], np.array(c), np.array(allc)
    s, c = simp(nx, ny, penal=3.0, maxit=300, move=0.05, **common)
    out["mbb_move"], out["mbb_move_c"] = s[-1][1], np.array(c)
    for tag, mv, eta in [("oc_ok", 0.2, 0.5), ("oc_osc", 1.0, 2.0)]:
        c, ch = oc_run(60, 20, mv, eta)
        out[tag + "_c"], out[tag + "_chg"] = c, ch
    return out


def load():
    if CACHE.exists():
        return dict(np.load(CACHE))
    out = _compute()
    np.savez(CACHE, **out)
    return out


def phys_compliance(xP, penal=3.0, emin=1e-9):
    """Compliance of a given physical density field (nely, nelx) on the cantilever, no filter."""
    nely, nelx = xP.shape
    xv = xP.T.ravel()
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(F.size), fixed)
    E = emin + xv ** penal * (1 - emin)
    K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK))).tocsc()
    K = (K + K.T) / 2
    U = np.zeros(F.size)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    return float(F @ U)


MESH_CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-mesh.npz"


def mesh_check():
    """Reference settings (r = 3h on 120 x 40) on 60 x 20 (r = 1.5h) and 240 x 80 (r = 6h)."""
    if MESH_CACHE.exists():
        return dict(np.load(MESH_CACHE))
    out = {}
    for nx, ny, r in [(60, 20, 1.5), (240, 80, 6.0)]:
        s, c = simp(nx, ny, 0.5, 3.0, r, bc=cantilever_bc, maxit=300, record_every=1000, tol=0.005)
        out[f"m{nx}"], out[f"m{nx}_c"] = s[-1][1], np.array(c)
    np.savez(MESH_CACHE, **out)
    return out


GRAD_CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-grad.npz"


def gradcheck(x, nelx=120, nely=40, rmin=3.0, penal=3.0, emin=1e-9, seed=0):
    """Adjoint gradient vs finite differences of compliance c(H x / Hs) along a random unit direction."""
    if GRAD_CACHE.exists():
        return dict(np.load(GRAD_CACHE))
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(F.size), fixed)
    H, Hs = _filter_matrix(nelx, nely, rmin)

    def comp(xd, grad=False):
        xP = H @ xd / Hs
        E = emin + xP ** penal * (1 - emin)
        K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK))).tocsc()
        K = (K + K.T) / 2
        U = np.zeros(F.size)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof])
        c = float((E * ce).sum())
        if not grad:
            return c
        dc = -penal * (1 - emin) * xP ** (penal - 1) * ce
        return c, H @ (dc / Hs)

    c0, g = comp(x, True)
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(x.size)
    d /= np.linalg.norm(d)
    gd = float(g @ d)
    hs = 10.0 ** -np.arange(1, 10.01, 0.5)
    cen, fwd = [], []
    for h in hs:
        cp, cm = comp(x + h * d), comp(x - h * d)
        cen.append(abs((cp - cm) / (2 * h) - gd) / abs(gd))
        fwd.append(abs((cp - c0) / h - gd) / abs(gd))
    out = dict(h=hs, central=np.array(cen), forward=np.array(fwd), c0=c0, gd=gd)
    np.savez(GRAD_CACHE, **out)
    return out


if __name__ == "__main__":
    d = load()
    for k, v in d.items():
        if k.endswith("_c"):
            print(k, len(v), round(float(v[-1]), 2))
