"""Computed data for the Chapter "From Density to Stiffness" figures.

The SIMP runs use TopOpt.jl with the 88-line OC update (``manim/topopt_simp.py``;
plane stress, Q4, penalty-first floor ``E = emin + rho^p (1 - emin)``). The
custom interpolation laws (RAMP and the like) use the NumPy reference
``manim/simp88.py``; the rest is closed-form. Run this file
directly to print the numbers quoted in the chapter text and captions.

Set TOPOPT_BOOK_CACHE=/some/dir to cache the expensive runs between renders.
"""

from __future__ import annotations

import os
import pickle
import sys
from functools import lru_cache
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
    path = Path(d) / f"material_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    val = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(val))
    return val


# ---------------------------------------------------------------------------
# Plain FE helpers (same element and numbering as simp88)
# ---------------------------------------------------------------------------


def fe_solve(xphys_flat, nelx, nely, penal, emin, bc, nu=0.3):
    """Solve K(x)u = f for a fixed design; returns (u, ce, c).

    ce are the *solid* element energies u_e^T K_e^0 u_e.
    """
    KE = simp88.element_stiffness(nu)
    edof = simp88._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    E = emin + np.asarray(xphys_flat) ** penal * (1 - emin)
    sK = (KE.ravel()[None, :] * E[:, None]).ravel()
    K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
    K = (K + K.T) / 2
    u = np.zeros(ndof)
    u[free] = spla.spsolve(K[free][:, free], F[free])
    ue = u[edof]
    ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
    return u, ce, float(F @ u)


def to_flat(x2d):
    """(nely, nelx) image -> simp88 element order (column-major)."""
    return np.asarray(x2d).T.ravel()


# ---------------------------------------------------------------------------
# Hashin-Shtrikman upper bounds (2D, solid + void)
# ---------------------------------------------------------------------------


def hs_bounds(rho, nu=1 / 3):
    """2D HS upper bounds on bulk and shear modulus, relative to the solid.

    For a porous isotropic material with solid fraction rho (Bendsoe & Sigmund
    1999): kappa <= rho k mu / ((1-rho) k + mu),
    mu <= rho k mu / (2 (k + mu) - rho (k + 2 mu)) * (1/mu) * mu.
    Plane stress, E = 1.
    """
    k = 1 / (2 * (1 - nu))
    m = 1 / (2 * (1 + nu))
    rho = np.asarray(rho, float)
    kap = rho * k * m / ((1 - rho) * k + m)
    mu = rho * k * m / (2 * (k + m) - rho * (k + 2 * m))
    return kap / k, mu / m


def p_star(nu):
    return max(2 / (1 - nu), 4 / (1 + nu))


# ---------------------------------------------------------------------------
# Shadow node, floating island, hinged island
# ---------------------------------------------------------------------------

WEAK_NELX, WEAK_NELY = 24, 12


def _clamped_left(nelx, nely, load_node, direction=(0.0, -1.0)):
    def bc(nx, ny):
        ndof = 2 * (nx + 1) * (ny + 1)
        fixed = np.arange(2 * (ny + 1))
        F = np.zeros(ndof)
        F[2 * load_node] = direction[0]
        F[2 * load_node + 1] = direction[1]
        return fixed, F
    return bc


def node_id(ix, iy, nely):
    """Node at column ix, row iy (row 0 = top), simp88 numbering."""
    return (nely + 1) * ix + iy


def weak_designs():
    """Three designs on a 24 x 12 clamped plate (rows top->bottom).

    shadow: solid plate with a 2 x 2 void hole; the load sits on the node in
            the middle of the hole (it touches only void elements).
    island: a 4 x 4 solid island surrounded by a void moat, loaded at a node
            on its edge; it is held only by void-level stiffness.
    hinge:  the same island, joined to the plate only through one shared corner
            node (a one-node hinge), loaded off the hinge.
    """
    nx, ny = WEAK_NELX, WEAK_NELY
    out = {}
    x = np.ones((ny, nx))
    x[5:7, 16:18] = 0.0
    out["shadow"] = (x, node_id(17, 6, ny), (0.0, -1.0))

    x = np.ones((ny, nx))
    x[2:10, 12:22] = 0.0          # moat
    x[4:8, 15:19] = 1.0           # island
    out["island"] = (x, node_id(19, 6, ny), (0.0, -1.0))

    x = out["island"][0].copy()
    x[2:4, 14] = 1.0              # a two-element stub from the plate; its corner touches the island
    out["hinge"] = (x, node_id(19, 4, ny), (0.0, -1.0))
    return out


def weak_sweep(xmins=None):
    """Compliance and displacement field of each weak design versus x_min."""
    if xmins is None:
        xmins = np.logspace(-1, -5, 41)
    res = {}
    for name, (x, node, d) in weak_designs().items():
        bc = _clamped_left(WEAK_NELX, WEAK_NELY, node, d)
        cs, us = [], []
        for xm in xmins:
            u, _, c = fe_solve(to_flat(x), WEAK_NELX, WEAK_NELY, 1.0, xm, bc)
            cs.append(c)
            us.append(u)
        res[name] = dict(x=x, node=node, c=np.array(cs), u=np.array(us))
    return np.asarray(xmins), res


# ---------------------------------------------------------------------------
# Continuation designs, the envelope C*(p) and the penalization sweep
# ---------------------------------------------------------------------------

ENV_NELX, ENV_NELY = 90, 30
ENV_PS = [1.0, 1.5, 2.0, 2.5, 3.0]


def _env_designs():
    designs = []
    x = None
    for p in ENV_PS:
        _, comps, info = topopt_simp.simp(ENV_NELX, ENV_NELY, volfrac=0.5, penal=p, rmin=1.5,
                                     maxit=500, x0=x, return_info=True, emin=1e-3)
        x = info["x"]
        designs.append(dict(p=p, xphys=info["xPhys"].copy(), c=comps[-1], it=len(comps)))
    return designs


def env_designs():
    return _cached("env_designs", _env_designs)


def _env_curves(pgrid):
    designs = env_designs()
    curves = []
    for d in designs:
        cs, dcs = [], []
        for p in pgrid:
            _, ce, c = fe_solve(d["xphys"], ENV_NELX, ENV_NELY, p, 1e-3, simp88.cantilever_bc)
            r = np.maximum(d["xphys"], 1e-300)
            dcdp = float(((1 - 1e-3) * r ** p * (-np.log(r)) * ce).sum())
            cs.append(c)
            dcs.append(dcdp)
        curves.append(dict(p=d["p"], c=np.array(cs), dcdp=np.array(dcs)))
    return curves


def env_curves(pgrid=None):
    if pgrid is None:
        pgrid = np.round(np.linspace(1.0, 4.0, 61), 4)
    key = f"env_curves_{len(pgrid)}_{pgrid[0]}_{pgrid[-1]}"
    return np.asarray(pgrid), _cached(key, lambda: _env_curves(pgrid))


# ---------------------------------------------------------------------------
# Grayness on a real run
# ---------------------------------------------------------------------------


def _gray_runs():
    snaps, comps, info = topopt_simp.simp(90, 30, volfrac=0.5, penal=3.0, rmin=1.5, maxit=200,
                                     return_info=True, emin=1e-3)
    g_fixed = [(it, simp88.grayness(xp)) for it, xp in snaps]
    # continuation p = 1 -> 3 for the comparison curve
    g_cont, x, it0 = [], None, 0
    for p in ENV_PS:
        s, cm, x = topopt_simp.simp(90, 30, volfrac=0.5, penal=p, rmin=1.5, maxit=40, x0=x,
                               return_x=True, emin=1e-3)
        g_cont += [(it0 + it, simp88.grayness(xp)) for it, xp in s]
        it0 += len(cm)
    final = snaps[-1][1]
    return dict(final=final, raw=info["x"].reshape(90, 30).T.copy(), g_fixed=g_fixed,
                g_cont=g_cont, c=comps[-1])


def gray_runs():
    return _cached("gray_runs", _gray_runs)


# ---------------------------------------------------------------------------
# ProjectedPenaltyFun trap: stiffness reads P(Pi(rho)), volume reads rho
# ---------------------------------------------------------------------------


def heaviside(x, beta):
    """TopOpt.jl HeavisideProjectionFun: 1 - exp(-beta x) + x exp(-beta)."""
    return 1 - np.exp(-beta * x) + x * np.exp(-beta)


def dheaviside(x, beta):
    return beta * np.exp(-beta * x) + np.exp(-beta)


def simp_interp(nelx, nely, g, dg, volfrac=0.5, rmin=1.5, bc=simp88.cantilever_bc,
                maxit=300, emin=1e-3, move=0.2, tol=0.01):
    """88-line OC with stiffness emin + (1-emin) g(rho_tilde) and volume mean(rho_tilde)."""
    KE = simp88.element_stiffness()
    edof = simp88._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    H, Hs = simp88._filter_matrix(nelx, nely, rmin)
    x = np.full(nelx * nely, volfrac)
    U = np.zeros(ndof)
    comps = []
    for it in range(1, maxit + 1):
        xt = (H @ x) / Hs
        E = emin + (1 - emin) * g(xt)
        K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK)),
                          shape=(ndof, ndof)).tocsc()
        K = (K + K.T) / 2
        U[:] = 0
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ue = U[edof]
        ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
        comps.append(float((E * ce).sum()))
        dc = H @ ((-(1 - emin) * dg(xt) * ce) / Hs)
        dv = H @ (np.ones_like(x) / Hs)
        l1, l2 = 0.0, 1e9
        while (l2 - l1) / (l1 + l2) > 1e-4:
            lmid = 0.5 * (l1 + l2)
            xnew = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lmid),
                           np.maximum(0, x - move), np.minimum(1, x + move))
            if ((H @ xnew) / Hs).mean() > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        change = np.abs(xnew - x).max()
        x = xnew
        if change < tol and it > 10:
            break
    xt = (H @ x) / Hs
    return dict(xt=xt.reshape(nelx, nely).T.copy(), c=comps[-1], it=it,
                stiff=g(xt).reshape(nelx, nely).T.copy())


def projected_penalty_trap():
    def run():
        p, beta = 3.0, 10.0
        trap = simp_interp(90, 30, lambda r: heaviside(r, beta) ** p,
                           lambda r: p * heaviside(r, beta) ** (p - 1) * dheaviside(r, beta))
        plain = simp_interp(90, 30, lambda r: r ** p, lambda r: p * r ** (p - 1))
        return dict(trap=trap, plain=plain)
    return _cached("projected_penalty_trap", run)


if __name__ == "__main__":
    for nu in (0.2, 0.3, 1 / 3, 0.4):
        print(f"p*({nu:.3f}) = {p_star(nu):.3f}")
    r = np.linspace(0.01, 1, 400)
    k, m = hs_bounds(r)
    for p in (1, 2, 3, 4):
        ok = np.all(r ** p <= k + 1e-12) and np.all(r ** p <= m + 1e-12)
        print("p", p, "below HS for all rho:", ok)
    xm, res = weak_sweep(np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5]))
    for name, d in res.items():
        print(name, "c:", ", ".join(f"{c:.4g}" for c in d["c"]),
              "slope", np.polyfit(np.log10(xm[2:]), np.log10(d["c"][2:]), 1)[0])
    for d in env_designs():
        print("design p", d["p"], "c", round(d["c"], 3), "it", d["it"], "gray",
              round(simp88.grayness(d["xphys"].reshape(90, 30).T), 3))
    pg, cur = env_curves()
    C = np.array([c["c"] for c in cur])
    for k_, d in enumerate(cur):
        i = int(np.argmin(np.abs(pg - d["p"])))
        print("p", d["p"], "own C", round(C[k_, i], 3), "min over family", round(C[:, i].min(), 3),
              "argmin", ENV_PS[int(np.argmin(C[:, i]))], "dC/dp", round(d["dcdp"][i], 3))
    tr = projected_penalty_trap()
    for k, d in tr.items():
        print(k, "c", round(d["c"], 2), "it", d["it"], "mean rho_tilde", round(d["xt"].mean(), 3),
              "gray(rho_tilde)", round(simp88.grayness(d["xt"]), 3),
              "gray(stiffness field)", round(simp88.grayness(d["stiff"]), 3))
    g = gray_runs()
    print("gray run: c", round(g["c"], 2), "final grayness", g["g_fixed"][-1], "cont final", g["g_cont"][-1])
