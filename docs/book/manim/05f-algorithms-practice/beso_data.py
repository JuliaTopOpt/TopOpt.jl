"""A NumPy transcription of TopOpt.jl's BESO loop (src/Algorithms/beso.jl),
used for the computed BESO animation.

Per iteration: compliance sensitivities of the current 0/1 topology with
penalty p and stiffness floor xmin, a mesh-independence filter, averaging with
the previous iteration's sensitivities, the temporary volume
V <- max(V (1 - er), V_target), bisection on the threshold, and the stopping
test on the last k objective values (older half vs newer half).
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
from simp88 import _edof, _filter_matrix, cantilever_bc, element_stiffness  # noqa: E402


def beso(nelx=80, nely=40, V=0.5, er=0.02, rmin=3.0, p=3.0, xmin=1e-3, k=10, tol=1e-4, maxiter=200):
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(F.size), fixed)
    H, Hs = _filter_matrix(nelx, nely, rmin)
    x = np.ones(nelx * nely)
    vol = 1.0
    sens = np.zeros_like(x)
    trace = []
    frames, comps, vols, ths = [], [], [], []
    change, it = 1.0, 0
    while (change > tol or x.mean() > V + 1e-12) and it < maxiter:
        it += 1
        old = sens.copy()
        vol = max(vol * (1 - er), V)
        E = xmin + (1 - xmin) * x ** p
        K = sp.coo_matrix(((KE.ravel()[None] * E[:, None]).ravel(), (iK, jK)), shape=(F.size,) * 2).tocsc()
        U = np.zeros(F.size)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof])
        c = float((E * ce).sum())
        trace.append(c)
        sens = (H @ ((1 - xmin) * p * x ** (p - 1) * ce)) / Hs   # -dc/dx, filtered
        if it > 1:
            sens = (sens + old) / 2
        l1, l2 = sens.min(), sens.max()
        while (l2 - l1) / l2 > tol / 100:
            th = (l1 + l2) / 2
            xn = (sens > th).astype(float)
            if xn.sum() - vol * x.size > 0:
                l1 = th
            else:
                l2 = th
        x = xn
        frames.append(x.reshape(nelx, nely).T.copy())
        comps.append(c)
        vols.append(x.mean())
        ths.append(th)
        if it >= k:
            last = trace[-k:]
            lo, hi = sum(last[: k // 2]), sum(last[k // 2:])
            change = abs(lo - hi) / hi
    # final evaluation of the returned topology
    E = xmin + (1 - xmin) * x ** p
    K = sp.coo_matrix(((KE.ravel()[None] * E[:, None]).ravel(), (iK, jK)), shape=(F.size,) * 2).tocsc()
    U = np.zeros(F.size)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    cfinal = float(F @ U)
    return dict(frames=np.array(frames), comps=np.array(comps), vols=np.array(vols), cfinal=cfinal,
                iters=it, change=change)


def cached():
    path = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-05f-beso.npz"
    if path.exists():
        return dict(np.load(path))
    r = beso()
    np.savez(path, **r)
    return r


if __name__ == "__main__":
    r = beso()
    print("iters", r["iters"], "final c", r["cfinal"], "vol", r["vols"][-1], "change", r["change"])
    print("c at volume reached:", r["comps"][np.argmax(r["vols"] <= 0.5 + 1e-9)], "iter", np.argmax(r["vols"] <= 0.5 + 1e-9) + 1)
