"""Computed data for the Chapter "The Standard Problem" figures.

SIMP runs use TopOpt.jl with the 88-line OC update (``manim/topopt_simp.py``);
the brute-force enumeration uses the NumPy reference ``manim/simp88.py``
(plane stress Q4, OC, penalty-first floor). Run this file to print the numbers quoted in the text.
Set TOPOPT_BOOK_CACHE=/some/dir to cache runs between renders.
"""

from __future__ import annotations

import itertools
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simp88  # noqa: E402
import topopt_simp  # noqa: E402


def _cached(name, fn):
    d = os.environ.get("TOPOPT_BOOK_CACHE")
    if not d:
        return fn()
    path = Path(d) / f"problem_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    val = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(val))
    return val


def compliance(xflat, nelx, nely, penal=3.0, emin=1e-3, bc=simp88.cantilever_bc):
    KE = simp88.element_stiffness()
    edof = simp88._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    E = emin + np.asarray(xflat, float) ** penal * (1 - emin)
    K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK)), shape=(ndof, ndof)).toarray()
    Kf = K[np.ix_(free, free)]
    u = np.linalg.solve(Kf, F[free])
    return float(F[free] @ u)


# ---------------------------------------------------------------------------
# All 2^12 binary designs of a 4 x 3 cantilever
# ---------------------------------------------------------------------------

ENX, ENY = 4, 3


def enumerate_designs():
    def run():
        n = ENX * ENY
        designs = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
        cs = np.array([compliance(d, ENX, ENY, 1.0, 1e-3) for d in designs])
        vols = designs.sum(axis=1).astype(int)
        best = {}
        for k in range(n + 1):
            m = vols == k
            i = np.flatnonzero(m)[np.argmin(cs[m])]
            best[k] = (cs[i], designs[i])
        relaxed = {}
        for k in (4, 6, 8):
            out = {}
            for p in (1.0, 3.0):
                # Kept on the NumPy port: the relaxed runs must use the same FE model as the
                # brute-force `compliance` above, and TopOpt.jl's PointLoadCantilever needs an
                # even number of elements in y (this toy grid is 4 x 3).
                _, comps, info = simp88.simp(ENX, ENY, volfrac=k / n, penal=p, rmin=0, filt="none",
                                             emin=1e-3, maxit=500, tol=1e-4, return_info=True)
                x = info["x"]
                c_cont = compliance(x, ENX, ENY, p, 1e-3)
                top = np.zeros(n)
                top[np.argsort(-x)[:k]] = 1
                out[p] = dict(x=x, c=c_cont, rounded=compliance(top, ENX, ENY, 1.0, 1e-3), top=top)
            relaxed[k] = out
        return dict(cs=cs, vols=vols, best=best, relaxed=relaxed)
    return _cached("enumerate", run)


# ---------------------------------------------------------------------------
# Volume-compliance frontier of the half-MBB
# ---------------------------------------------------------------------------

PNX, PNY = 90, 30
PVOLS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]


def pareto():
    def run():
        out = []
        for v in PVOLS:
            s, c = topopt_simp.simp(PNX, PNY, volfrac=v, penal=3.0, rmin=1.5, bc=simp88.halfmbb_bc, maxit=300)
            out.append(dict(v=v, c=c[-1], it=len(c), x=s[-1][1]))
        return out
    return _cached("pareto", run)


# ---------------------------------------------------------------------------
# NAND versus SAND on a one-spring problem
# ---------------------------------------------------------------------------
# One spring of stiffness k(rho) = rho carries a unit load; the volume price
# mu turns the volume constraint into a cost: minimize u + mu * rho subject to
# rho * u = 1. The optimum is rho* = 1/sqrt(mu), u* = sqrt(mu).

MU = 4.0


def nand_path(rho0=0.15, alpha=0.005, n=50):
    path = [(rho0, 1 / rho0)]
    r = rho0
    for _ in range(n):
        g = -1 / r ** 2 + MU          # d/drho (1/rho + mu rho)
        r = r - alpha * g
        path.append((r, 1 / r))
    return path


def sand_path(z0=(0.15, 0.9), lam0=0.0, r_pen=10.0, inner=40, outer=10, step=0.02):
    """Augmented Lagrangian in (rho, u): gradient steps on
    L = u + mu rho + lam h + r/2 h^2, h = rho u - 1; then lam += r h."""
    rho, u = z0
    lam = lam0
    path = [(rho, u)]
    for _ in range(outer):
        for _ in range(inner):
            h = rho * u - 1
            g_r = MU + (lam + r_pen * h) * u
            g_u = 1 + (lam + r_pen * h) * rho
            rho, u = rho - step * g_r, u - step * g_u
            path.append((rho, u))
        lam += r_pen * (rho * u - 1)
    return path


if __name__ == "__main__":
    e = enumerate_designs()
    print("designs", len(e["cs"]), "finite c range", e["cs"].min(), e["cs"].max())
    for k in (4, 6, 8, 12):
        print("k", k, "binary optimum c", round(e["best"][k][0], 3))
    for k, d in e["relaxed"].items():
        for p, r in d.items():
            print(f"k={k} p={p}: relaxed c={r['c']:.3f}, rounded top-k c={r['rounded']:.3f}, binary opt "
                  f"{e['best'][k][0]:.3f}")
    for r in pareto():
        print("V", r["v"], "C", round(r["c"], 2), "it", r["it"])
    print("NAND end", nand_path()[-1], "SAND end", sand_path()[-1], "optimum", 1 / np.sqrt(MU), np.sqrt(MU))
