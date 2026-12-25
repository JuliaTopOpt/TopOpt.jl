"""Computed data for the Sensitivities figures (NumPy/SciPy, Q4 plane stress).

Everything here is a real finite-element computation on the 88-line-code
discretization of ``simp88.py``: element energies, adjoint fields, a
self-weight sensitivity split, measured gradient costs, Hutchinson probes and
an unrolled-CG experiment. Element arrays are returned as (nely, nelx) with row
0 at the top, like ``simp88``.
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


# ---------------------------------------------------------------- adjoint field
def adjoint_meaning(nelx=60, nely=20):
    """Real displacement field, adjoint field for J = midspan deflection, overlap."""
    fe = FE(nelx, nely)
    x = np.ones(nelx * nely)
    U, lu = fe.solve(x)
    w = np.zeros(fe.ndof)
    nd = node(nely, nelx // 2, 0)           # top node at midspan
    w[2 * nd + 1] = -1.0                    # J = downward deflection there
    lam = np.zeros(fe.ndof)
    lam[fe.free] = lu.solve(w[fe.free])
    eu = fe.elem_energy(U)
    el = fe.elem_energy(lam)
    ov = fe.elem_energy(lam, U)              # dJ/drho_e = -g' * ov
    sens = -fe.dg(x) * ov
    # finite-difference check on one element
    e = (nelx // 4) * nely + nely // 2
    h = 1e-6
    xp = x.copy(); xp[e] -= h
    Up, _ = fe.solve(xp)
    fd = (w @ U - w @ Up) / h
    return dict(fe=fe, U=U, lam=lam, eu=fe.as_grid(eu), el=fe.as_grid(el), sens=fe.as_grid(sens),
                load_node=node(nely, nelx, nely // 2), J_node=nd, fd=fd, adj=sens[e], J=w @ U)


# ---------------------------------------------------------------- energy history
def energy_history(nelx=60, nely=30, its=(10, 30), volfrac=0.5, maxit=200):
    snaps, comps, info = topopt_simp.simp(nelx, nely, volfrac=volfrac, maxit=maxit, tol=0.005,
                                     record_every=1, return_info=True)
    fe = FE(nelx, nely)
    out = []
    x0 = np.full(nelx * nely, volfrac)
    U, _ = fe.solve(x0)
    out.append((0, fe.as_grid(x0), fe.as_grid(fe.dg(x0) * fe.elem_energy(U)), float(fe.F @ U)))
    want = list(its) + [snaps[-1][0]]
    for it, xg in snaps:
        if it in want:
            xP = xg.T.ravel()
            U, _ = fe.solve(xP)
            out.append((it, xg, fe.as_grid(fe.dg(xP) * fe.elem_energy(U)), float(fe.F @ U)))
    return out, info


# ---------------------------------------------------------------- self-weight
def selfweight_split(nelx=60, nely=20):
    """Cantilever under self-weight only, solid design.

    Returns the stiffness term u_e^T K_e^0 u_e, the load term 2 f_e^T u_e and
    the net sensitivity g'(2 f^T u - u^T K u), plus an FD check."""
    fe = FE(nelx, nely)
    x = np.ones(nelx * nely)

    def body(x):
        F = np.zeros(fe.ndof)
        gx = fe.g(x)
        for e in range(nelx * nely):
            F[fe.edof[e, 1::2]] += -0.25 * gx[e]       # unit weight, 4 nodes
        return F

    def elem_f0(U):
        return np.array([-0.25 * U[fe.edof[e, 1::2]].sum() for e in range(nelx * nely)])

    F = body(x)
    U, _ = fe.solve(x, F)
    stiff = fe.elem_energy(U)
    load = 2 * elem_f0(U)
    net = fe.dg(x) * (load - stiff)
    e = (nelx - 3) * nely + nely // 2
    h = 1e-6
    xm = x.copy(); xm[e] -= h
    Fm = body(xm); Um, _ = fe.solve(xm, Fm)
    fd = (F @ U - Fm @ Um) / h
    return dict(stiff=fe.as_grid(stiff), load=fe.as_grid(load), net=fe.as_grid(net), fd=fd, adj=net[e],
                frac_pos=float((net > 0).mean()))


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


# ---------------------------------------------------------------- Hutchinson
def hutchinson(nelx=40, nely=20, L=24, nprobe=400, seed=3):
    rng = np.random.default_rng(seed)
    fe = FE(nelx, nely)
    x = np.ones(nelx * nely)                     # solid domain
    # L load cases: random vertical loads on the right-edge nodes and along the top
    F = np.zeros((fe.ndof, L))
    cand = [node(nely, nelx, j) for j in range(nely + 1)] + [node(nely, i, 0) for i in range(nelx // 2, nelx + 1)]
    for i in range(L):
        k = rng.choice(len(cand), size=3, replace=False)
        for kk in k:
            F[2 * cand[kk] + 1, i] = -rng.random()
    U, lu = fe.solve(x, F)
    c = np.einsum("ij,ij->j", F, U)
    trace = c.sum()
    sens_exact = -fe.dg(x) * sum(fe.elem_energy(U[:, i]) for i in range(L))
    est = {}
    for kind in ("rademacher", "gaussian"):
        V = rng.choice([-1.0, 1.0], size=(L, nprobe)) if kind == "rademacher" else rng.standard_normal((L, nprobe))
        Z = np.zeros((fe.ndof, nprobe))
        Z[fe.free] = lu.solve(np.ascontiguousarray((F @ V)[fe.free]))
        single = np.einsum("ij,ij->j", F @ V, Z)
        est[kind] = dict(single=single, running=np.cumsum(single) / np.arange(1, nprobe + 1), Z=Z)
    Zr = est["rademacher"]["Z"]
    maps = {}
    for nv in (1, 10, 100):
        s = -fe.dg(x) * sum(fe.elem_energy(Zr[:, k]) for k in range(nv)) / nv
        maps[nv] = fe.as_grid(s)
    return dict(x=fe.as_grid(x), c=c, trace=trace, est=est, maps=maps, exact_map=fe.as_grid(sens_exact),
                sigma={k: float(np.std(v["single"])) for k, v in est.items()})


def lowrank_loads(nelx=40, nely=20):
    fe = FE(nelx, nely)
    x = np.ones(nelx * nely)
    F = np.zeros((fe.ndof, 3))
    F[2 * node(nely, nelx, nely // 2) + 1, 0] = -1.0          # tip load
    F[2 * node(nely, nelx // 2, 0) + 1, 1] = -1.0             # midspan top load
    F[:, 2] = 2.0 * F[:, 0]                                   # a scaled copy of load 1
    Uf, S, Vt = np.linalg.svd(F, full_matrices=False)
    r = int((S > 1e-12 * S[0]).sum())
    U, lu = fe.solve(x, F)
    c_exact = np.einsum("ij,ij->j", F, U)
    US = Uf[:, :r] * S[:r]
    Q = np.zeros((fe.ndof, r)); Q[fe.free] = lu.solve(np.ascontiguousarray(US[fe.free]))
    M = US.T @ Q
    V = Vt[:r].T
    c_svd = np.einsum("ir,rs,is->i", V, M, V)
    return dict(S=S, r=r, c_exact=c_exact, c_svd=c_svd)


if __name__ == "__main__":
    a = adjoint_meaning(); print("adjoint fd", a["fd"], "adj", a["adj"], "J", a["J"])
    s = selfweight_split(); print("selfweight fd", s["fd"], "adj", s["adj"], "frac_pos", s["frac_pos"])
    l = lowrank_loads(); print("lowrank", l["S"], l["r"], l["c_exact"], l["c_svd"])
    h = hutchinson(); print("hutch trace", h["trace"], h["sigma"], h["est"]["rademacher"]["running"][[0, 9, 99, 399]])
    import sys as _s
    if "cost" in _s.argv:
        for r in gradient_cost(): print("cost", r)
