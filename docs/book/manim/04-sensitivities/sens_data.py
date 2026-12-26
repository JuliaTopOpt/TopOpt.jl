"""Data for the Sensitivities figures.

The finite-element results (adjoint field, self-weight split, low-rank loads,
Hutchinson probes) are computed with TopOpt.jl by ``sens_topopt.jl`` and read
from julia_out/; the energy history uses TopOpt.jl SIMP runs and element
energies through ``topopt_simp``. Only ``gradient_cost`` is a NumPy/SciPy
experiment: it times SciPy's sparse LU on the 88-line discretization of
``simp88.py`` (results in gradcost.json). Element arrays are (nely, nelx) with
row 0 at the top.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simp88  # noqa: E402
import topopt_simp  # noqa: E402

KE = simp88.element_stiffness()


class FE:
    """Assembly and solves for one mesh with given boundary conditions."""

    def __init__(self, nelx, nely, bc=simp88.cantilever_bc, emin=1e-9, penal=3.0):
        self.nelx, self.nely, self.emin, self.penal = nelx, nely, emin, penal
        self.edof = simp88._edof(nelx, nely)
        self.iK = np.kron(self.edof, np.ones((8, 1), dtype=int)).ravel()
        self.jK = np.kron(self.edof, np.ones((1, 8), dtype=int)).ravel()
        self.fixed, self.F = bc(nelx, nely)
        self.ndof = self.F.size
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)

    def g(self, x):
        return self.emin + (1 - self.emin) * x ** self.penal

    def dg(self, x):
        return self.penal * (1 - self.emin) * x ** (self.penal - 1)

    def K(self, x):
        sK = (KE.ravel()[None, :] * self.g(x)[:, None]).ravel()
        K = sp.coo_matrix((sK, (self.iK, self.jK)), shape=(self.ndof, self.ndof)).tocsc()
        return ((K + K.T) / 2)[self.free][:, self.free].tocsc()

    def solve(self, x, F=None):
        F = self.F if F is None else F
        Kf = self.K(x)
        lu = spla.splu(Kf)
        U = np.zeros((self.ndof,) + F.shape[1:])
        U[self.free] = lu.solve(np.ascontiguousarray(F[self.free]))
        return U, lu

    def elem_energy(self, U, V=None):
        """u_e^T K_e^0 v_e per element (V defaults to U)."""
        V = U if V is None else V
        return np.einsum("ij,jk,ik->i", U[self.edof], KE, V[self.edof])

    def as_grid(self, v):
        return np.asarray(v).reshape(self.nelx, self.nely).T


def node(nely, ix, iy_from_top):
    return (nely + 1) * ix + iy_from_top


# ------------------------------------------------- TopOpt.jl results (JSON)
JULIA_OUT = Path(__file__).resolve().parent / "julia_out"


def _load(name):
    import json
    return json.loads((JULIA_OUT / name).read_text())


def adjoint_meaning():
    """Energies of u and of the adjoint λ, and dJ/dρ (sens_topopt.jl)."""
    d = _load("adjoint.json")
    for k in ("eu", "el", "sens"):
        d[k] = np.array(d[k])
    return d


def selfweight_split():
    """Stiffness and load terms of the self-weight sensitivity (sens_topopt.jl)."""
    d = _load("selfweight.json")
    for k in ("stiff", "load", "net"):
        d[k] = np.array(d[k])
    return d


def lowrank_loads():
    d = _load("lowrank.json")
    for k in ("S", "c_exact", "c_svd"):
        d[k] = np.array(d[k])
    return d


def hutchinson():
    d = _load("hutchinson.json")
    for v in d["est"].values():
        for k in ("single", "running"):
            v[k] = np.array(v[k])
    d["sigma"] = {k: v["sigma"] for k, v in d["est"].items()}
    d["maps"] = {int(k): np.array(v) for k, v in d["maps"].items()}
    d["exact_map"] = np.array(d["exact_map"])
    d["c"] = np.array(d["c"])
    return d


# ---------------------------------------------------------------- energy history
def energy_history(nelx=60, nely=30, its=(10, 30), volfrac=0.5, maxit=200):
    """SIMP snapshots and their sensitivity fields g'(ρ) u_eᵀK_e⁰u_e, all from TopOpt.jl."""
    snaps, comps, info = topopt_simp.simp(nelx, nely, volfrac=volfrac, maxit=maxit, tol=0.005,
                                          record_every=1, return_info=True)
    want = list(its) + [snaps[-1][0]]
    pick = [(0, np.full((nely, nelx), volfrac))] + [(it, xg) for it, xg in snaps if it in want]
    fields = [xg.T.ravel() for _, xg in pick]                    # 88-line element order
    C, CE = topopt_simp.compliance(fields, nelx, nely, [topopt_simp.penalty_spec("power", 3.0)])
    dg = lambda x: 3.0 * (1 - 1e-9) * x ** 2
    out = [(it, xg, (dg(f) * CE[0][k]).reshape(nelx, nely).T, float(C[0][k]))
           for k, ((it, xg), f) in enumerate(zip(pick, fields))]
    return out, info


# ---------------------------------------------------------------- gradient cost
def gradient_cost(sizes=((10, 5), (20, 10), (40, 20), (80, 40), (160, 80), (320, 160)), fd_max=3200):
    rows = []
    rng = np.random.default_rng(0)
    for nelx, nely in sizes:
        fe = FE(nelx, nely)
        n = nelx * nely
        x = 0.3 + 0.4 * rng.random(n)
        t0 = time.perf_counter()
        U, lu = fe.solve(x)
        t_fwd = time.perf_counter() - t0
        # adjoint (compliance: lambda = u, plus a general extra solve to be fair)
        t0 = time.perf_counter()
        lam = np.zeros(fe.ndof); lam[fe.free] = lu.solve(fe.F[fe.free])
        g_adj = -fe.dg(x) * fe.elem_energy(U, lam)
        t_adj = time.perf_counter() - t0
        # direct: one solve per design variable with the same factorization
        m = min(n, 400)
        t0 = time.perf_counter()
        for e in range(m):
            rhs = np.zeros(fe.ndof)
            dofs = fe.edof[e]
            rhs[dofs] = -fe.dg(x)[e] * (KE @ U[dofs])
            du = np.zeros(fe.ndof); du[fe.free] = lu.solve(rhs[fe.free])
        t_dir = (time.perf_counter() - t0) / m * n
        # finite differences: one new factorization + solve per design variable
        m = min(n, 60)
        t0 = time.perf_counter()
        for e in range(m):
            xp = x.copy(); xp[e] += 1e-6
            fe.solve(xp)
        t_fd = (time.perf_counter() - t0) / m * n
        rows.append((n, t_fwd, t_adj, t_dir, t_fd))
    return rows


if __name__ == "__main__":
    for r in gradient_cost():
        print("cost", r)
