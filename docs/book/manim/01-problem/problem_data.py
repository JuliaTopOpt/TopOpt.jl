"""Computed data for the Chapter "The Standard Problem" figures.

SIMP runs and the compliances of the brute-force enumeration use TopOpt.jl
(``manim/topopt_simp.py``: plane stress Q4, the 88-line OC update,
penalty-first floor). Run this file to print the numbers quoted in the text.
Set TOPOPT_BOOK_CACHE=/some/dir to cache runs between renders.
"""

from __future__ import annotations

import itertools
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def compliance(fields, nelx, nely, penal=3.0, emin=1e-3, bc=topopt_simp.cantilever_grid_bc):
    """Compliance of each density field (88-line element order) by TopOpt.jl."""
    C, _ = topopt_simp.compliance([np.asarray(f, float) for f in fields], nelx, nely,
                                  [topopt_simp.penalty_spec("power", penal)], emin=emin, bc=bc)
    return C[0]


# ---------------------------------------------------------------------------
# All 2^12 binary designs of a 4 x 3 cantilever
# ---------------------------------------------------------------------------

ENX, ENY = 4, 3


def enumerate_designs():
    def run():
        n = ENX * ENY
        designs = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
        cs = compliance(designs, ENX, ENY, 1.0, 1e-3)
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
                _, comps, info = topopt_simp.simp(ENX, ENY, volfrac=k / n, penal=p, rmin=0, filt="none",
                                                  emin=1e-3, maxit=500, tol=1e-4, return_info=True,
                                                  bc=topopt_simp.cantilever_grid_bc)
                x = info["x"]
                top = np.zeros(n)
                top[np.argsort(-x)[:k]] = 1
                c_cont = compliance([x], ENX, ENY, p, 1e-3)[0]
                out[p] = dict(x=x, c=c_cont, rounded=compliance([top], ENX, ENY, 1.0, 1e-3)[0], top=top)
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
            s, c = topopt_simp.simp(PNX, PNY, volfrac=v, penal=3.0, rmin=1.5, bc=topopt_simp.halfmbb_bc, maxit=300)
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
