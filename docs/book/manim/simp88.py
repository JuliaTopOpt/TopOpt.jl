"""Minimal 88-line-style SIMP solver (plane stress, Q4, OC, density filter).

Used only to generate *computed* (not schematic) book figures. It follows
Andreassen et al. (2011), "Efficient topology optimization in MATLAB using 88
lines of code", translated to NumPy/SciPy. Elements are numbered column-wise
with node 0 at the top-left; densities are returned as arrays of shape
(nely, nelx) with row 0 at the top.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def element_stiffness(nu=0.3):
    k = np.array([
        1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8,
    ])
    idx = [
        [0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2],
        [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4],
        [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6],
        [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0],
    ]
    return k[np.array(idx)] / (1 - nu ** 2)


def _edof(nelx, nely):
    edof = np.zeros((nelx * nely, 8), dtype=int)
    for elx in range(nelx):
        for ely in range(nely):
            el = ely + elx * nely
            n1 = (nely + 1) * elx + ely
            n2 = (nely + 1) * (elx + 1) + ely
            edof[el] = [2 * n1 + 2, 2 * n1 + 3, 2 * n2 + 2, 2 * n2 + 3,
                        2 * n2, 2 * n2 + 1, 2 * n1, 2 * n1 + 1]
    return edof


def _filter_matrix(nelx, nely, rmin):
    if rmin <= 0:
        n = nelx * nely
        return sp.identity(n, format="csr"), np.ones(n)
    rows, cols, vals = [], [], []
    r = int(np.ceil(rmin)) - 1
    for i in range(nelx):
        for j in range(nely):
            e1 = i * nely + j
            for k in range(max(i - r, 0), min(i + r + 1, nelx)):
                for l in range(max(j - r, 0), min(j + r + 1, nely)):
                    e2 = k * nely + l
                    w = max(0.0, rmin - np.hypot(i - k, j - l))
                    if w > 0:
                        rows.append(e1); cols.append(e2); vals.append(w)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(nelx * nely,) * 2)
    return H, np.asarray(H.sum(axis=1)).ravel()


def cantilever_bc(nelx, nely):
    """Left edge clamped, unit downward load at the middle of the right edge."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.arange(2 * (nely + 1))
    F = np.zeros(ndof)
    node = (nely + 1) * nelx + nely // 2
    F[2 * node + 1] = -1.0
    return fixed, F


def halfmbb_bc(nelx, nely):
    """Symmetry on the left edge, roller at bottom-right, load at top-left."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2), [ndof - 1])
    F = np.zeros(ndof)
    F[1] = -1.0
    return fixed, F


def simp(nelx, nely, volfrac=0.5, penal=3.0, rmin=1.5, bc=cantilever_bc,
         maxit=100, record_every=1, emin=1e-9, filt="density", tol=0.01,
         move=0.2, x0=None, return_x=False, return_info=False):
    """Run SIMP and return (snapshots, compliances[, x]).

    snapshots: list of (iteration, xPhys as (nely, nelx) array).
    x0: optional starting design (flat, element order); default uniform volfrac.
    return_x: also return the final design variables (for warm starts).
    return_info: return (snapshots, compliances, info) where info has keys
        x, xPhys, lam (final OC volume multiplier), ce (solid element energies
        u_e^T K_e^0 u_e at the last analysis), dc (filtered compliance gradient).
    """
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    H, Hs = _filter_matrix(nelx, nely, rmin)
    x = np.full(nelx * nely, volfrac) if x0 is None else np.asarray(x0, float).copy()
    xPhys = (H @ x) / Hs if filt == "density" else x.copy()
    snaps, comps = [], []
    U = np.zeros(ndof)
    for it in range(1, maxit + 1):
        sK = (KE.ravel()[None, :] * (emin + xPhys[:, None] ** penal * (1 - emin))).ravel()
        K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = (K + K.T) / 2
        U[:] = 0
        U[free] = spla.spsolve(K[free][:, free], F[free])
        Ue = U[edof]
        ce = np.einsum("ij,jk,ik->i", Ue, KE, Ue)
        c = float(((emin + xPhys ** penal * (1 - emin)) * ce).sum())
        dc = -penal * (1 - emin) * xPhys ** (penal - 1) * ce
        dv = np.ones_like(x)
        if filt == "density":
            dc = H @ (dc / Hs)
            dv = H @ (dv / Hs)
        elif filt == "sensitivity":
            dc = (H @ (x * dc)) / Hs / np.maximum(1e-3, x)
        l1, l2 = 0.0, 1e9
        while (l2 - l1) > 1e-3 * (l1 + l2) and l2 > 1e-300:   # no division: safe when the multiplier tends to 0
            lmid = 0.5 * (l1 + l2)
            xnew = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lmid),
                           np.maximum(0, x - move), np.minimum(1, x + move))
            xnew = np.clip(xnew, 0, 1)
            xP = (H @ xnew) / Hs if filt == "density" else xnew
            if xP.mean() > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        change = np.abs(xnew - x).max()
        x = xnew
        xPhys = (H @ x) / Hs if filt == "density" else x.copy()
        comps.append(c)
        if it % record_every == 0 or it == 1:
            snaps.append((it, xPhys.reshape(nelx, nely).T.copy()))
        if change < tol and it > 5:
            break
    if snaps[-1][0] != it:
        snaps.append((it, xPhys.reshape(nelx, nely).T.copy()))
    if return_info:
        return snaps, comps, dict(x=x, xPhys=xPhys, lam=lmid, ce=ce, dc=dc)
    if return_x:
        return snaps, comps, x
    return snaps, comps


def grayness(xphys, lo=0.1, hi=0.9):
    """Fraction of elements with lo < density < hi."""
    x = np.asarray(xphys)
    return float(((x > lo) & (x < hi)).mean())


if __name__ == "__main__":
    snaps, comps = simp(60, 20, maxit=60)
    print(len(comps), comps[0], comps[-1])
