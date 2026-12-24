"""A NumPy re-implementation of the TOBS tutorial run (Chapter 16 figures).

Setup as in docs/tutorials/tobs.qmd: 80 x 50 cantilever, unit point load at
the middle of the right edge, density filter with rmin = 6, x_min = 1e-3, the
FEASolver default linear interpolation (penalty p = 1), volume bound 0.5,
eps1 = eps2 = 0.01, betaAdd = betaRemove = 0.1, start from the full design.
Each binary subproblem (Sivapuram & Picelli Eq. 2 with Eq. 4 and Eq. 10) is
solved as a MILP with HiGHS through scipy.optimize.milp (2 s time limit; if no integer
point is found, the LP relaxation is rounded, see tobs_step),
the same solver NonconvexTOBS.jl uses by default.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simp88 import _edof, _filter_matrix, cantilever_bc, element_stiffness  # noqa: E402

NELX, NELY = 80, 50


class Cantilever:
    def __init__(self, nelx=NELX, nely=NELY, rmin=6.0, xmin=1e-3, penal=1.0):
        self.nelx, self.nely, self.xmin, self.penal = nelx, nely, xmin, penal
        self.KE = element_stiffness()
        self.edof = _edof(nelx, nely)
        self.iK = np.kron(self.edof, np.ones((8, 1), int)).ravel()
        self.jK = np.kron(self.edof, np.ones((1, 8), int)).ravel()
        fixed, self.F = cantilever_bc(nelx, nely)
        self.free = np.setdiff1d(np.arange(self.F.size), fixed)
        H, Hs = _filter_matrix(nelx, nely, rmin)
        self.P = sp.diags(1 / Hs) @ H          # row-stochastic filter, rho = P x
        self.n = nelx * nely

    def analyze(self, x):
        rho = self.P @ x
        g = self.xmin + (1 - self.xmin) * rho ** self.penal
        sK = (self.KE.ravel()[None] * g[:, None]).ravel()
        K = sp.coo_matrix((sK, (self.iK, self.jK)), shape=(self.F.size,) * 2).tocsc()
        U = np.zeros(self.F.size)
        U[self.free] = spla.spsolve(K[self.free][:, self.free], self.F[self.free])
        ce = np.einsum("ij,jk,ik->i", U[self.edof], self.KE, U[self.edof])
        c = float(self.F @ U)
        dc_drho = -(1 - self.xmin) * self.penal * rho ** (self.penal - 1) * ce
        dc_dx = self.P.T @ dc_drho
        vol = float(rho.mean())
        dv_dx = self.P.T @ np.full(self.n, 1.0 / self.n)
        return c, dc_dx, vol, dv_dx, rho

    def img(self, v):
        return np.asarray(v).reshape(self.nelx, self.nely).T


def target(g, gbar, e1, e2):
    if gbar < (1 - e1) * g:
        return -e1 * g
    if gbar > (1 + e2) * g:
        return e2 * g
    return gbar - g


def tobs_step(x, dc, dv, dg, beta_a, beta_r, time_limit=2.0):
    """Binary LP of Eq. (2): min dc.z  s.t. dv.(z - x) <= dg, caps; z binary."""
    n = x.size
    solid, void = x > 0.5, x <= 0.5
    A = [dv, void.astype(float), solid.astype(float)]
    lb = [-np.inf, -np.inf, solid.sum() - beta_r * n]
    ub = [dg + dv @ x, beta_a * n, np.inf]
    res = milp(c=dc, constraints=LinearConstraint(np.array(A), lb, ub),
               integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        # HiGHS found no integer point within the time limit. The problem has
        # one coupling constraint, so its LP relaxation has at most three
        # fractional entries; rounding them toward "remove" keeps it feasible.
        res = linprog(dc, A_ub=np.array([A[0], A[1], -A[2]]),
                      b_ub=[ub[0], ub[1], -lb[2]], bounds=(0, 1), method="highs")
        z = np.where(res.x > 1 - 1e-9, 1.0, 0.0)
        res.lp_fallback = True
        return z, res
    res.lp_fallback = False
    return np.round(res.x), res


def run(maxiter=100, e1=0.01, e2=0.01, beta=0.1, gbar=0.5):
    m = Cantilever()
    x = np.ones(m.n)
    hist = dict(x=[], c=[], vol=[], add=[], rem=[], dg=[])
    for k in range(maxiter):
        c, dc, vol, dv, rho = m.analyze(x)
        dg = target(vol, gbar, e1, e2)
        z, res = tobs_step(x, dc, dv, dg, beta, beta)
        hist["x"].append(x.copy()); hist["c"].append(c); hist["vol"].append(vol); hist["dg"].append(dg)
        if z is None:
            break
        hist.setdefault("lp", []).append(bool(res.lp_fallback))
        hist["add"].append(int(((z == 1) & (x == 0)).sum()))
        hist["rem"].append(int(((z == 0) & (x == 1)).sum()))
        if np.array_equal(z, x):
            break
        x = z
    c, dc, vol, dv, rho = m.analyze(x)
    hist["x"].append(x.copy()); hist["c"].append(c); hist["vol"].append(vol)
    return m, {k: np.array(v) for k, v in hist.items()}


def linearization_check(m, x, k_list=(1, 10, 100)):
    """Predicted (dc.dx) vs actual change for flipping the k best elements
    of the knapsack order (removals of the least useful solid elements)."""
    c0, dc, *_ = m.analyze(x)
    solid = np.where(x > 0.5)[0]
    order = solid[np.argsort(-dc[solid])]  # dc <= 0; least negative = least useful
    out = []
    for k in k_list:
        x2 = x.copy()
        x2[order[:k]] = 0
        c2 = m.analyze(x2)[0]
        out.append((k, float(-dc[order[:k]].sum()), c2 - c0))
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    m, h = run()
    print("iters", len(h["c"]) - 1, "time", time.time() - t)
    print("c", h["c"][0], h["c"][-1], "vol", h["vol"][-1])
    print("adds", h["add"][:5], h["add"][-5:], "rem", h["rem"][:5], h["rem"][-5:])
