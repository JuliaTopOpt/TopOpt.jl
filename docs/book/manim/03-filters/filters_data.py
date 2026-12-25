"""Computed data for the Chapter "Filters and Projections" figures.

* ``two_stage_P`` reproduces TopOpt.jl's ``DensityFilterFun`` operator P = B A
  (src/CheqFilters/CheqFilters.jl) on a unit-square grid: stage A averages the
  cells incident to each node (volume weighted), stage B averages, for each
  cell, the nodes with distance < rmin from the cell centre with weights
  rmin - distance, normalized per row.
* ``classic_P`` is the 88-line centre-to-centre hat filter (row-normalized H).
* ``simp_proj`` is the 88-line OC loop with an arbitrary filter matrix and an
  optional tanh threshold projection with a beta-continuation schedule.

Element order and plane-stress Q4 element are those of ``manim/simp88.py``.
Run this file to print the numbers used in the chapter.
Set TOPOPT_BOOK_CACHE=/some/dir to cache runs between renders.
"""

from __future__ import annotations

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
    path = Path(d) / f"filters_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    val = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(val))
    return val


# ---------------------------------------------------------------------------
# Filter operators
# ---------------------------------------------------------------------------


def eid(ix, iy, nely):
    return iy + ix * nely


def two_stage_P(nelx, nely, rmin):
    """TopOpt.jl's P = B A on a nelx x nely grid of unit squares."""
    nn = (nelx + 1) * (nely + 1)
    nel = nelx * nely
    # stage A: node <- incident cells (equal volumes)
    rows, cols = [], []
    for ix in range(nelx):
        for iy in range(nely):
            e = eid(ix, iy, nely)
            for dx in (0, 1):
                for dy in (0, 1):
                    rows.append((nely + 1) * (ix + dx) + (iy + dy))
                    cols.append(e)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nn, nel))
    A = sp.diags(1 / np.asarray(A.sum(axis=1)).ravel()) @ A
    # stage B: cell <- nodes within rmin of the centre
    r = int(np.ceil(rmin)) + 1
    rows, cols, vals = [], [], []
    for ix in range(nelx):
        for iy in range(nely):
            cx, cy = ix + 0.5, iy + 0.5
            e = eid(ix, iy, nely)
            ws, ns = [], []
            for nx in range(max(0, ix - r), min(nelx, ix + r + 1) + 1):
                for ny in range(max(0, iy - r), min(nely, iy + r + 1) + 1):
                    d = np.hypot(nx - cx, ny - cy)
                    if d < rmin:
                        ws.append(rmin - d)
                        ns.append((nely + 1) * nx + ny)
            ws = np.array(ws) / np.sum(ws)
            rows += [e] * len(ns)
            cols += ns
            vals += list(ws)
    B = sp.csr_matrix((vals, (rows, cols)), shape=(nel, nn))
    return (B @ A).tocsr()


def classic_P(nelx, nely, rmin):
    H, Hs = simp88._filter_matrix(nelx, nely, rmin)
    return (sp.diags(1 / Hs) @ H).tocsr()


def img(v, nelx, nely):
    """simp88 element vector -> (nely, nelx) image, row 0 at top."""
    return np.asarray(v).reshape(nelx, nely).T


def flat(im):
    return np.asarray(im).T.ravel()


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------


def tanh_proj(x, beta, eta=0.5):
    a = np.tanh(beta * eta)
    return (a + np.tanh(beta * (x - eta))) / (a + np.tanh(beta * (1 - eta)))


def tanh_dproj(x, beta, eta=0.5):
    a = np.tanh(beta * eta)
    return beta * (1 - np.tanh(beta * (x - eta)) ** 2) / (a + np.tanh(beta * (1 - eta)))


def sigmoid(x, beta):
    """TopOpt.jl SigmoidProjectionFun."""
    return 1 / (1 + np.exp((beta + 1) * (0.5 - x)))


def dsigmoid(x, beta):
    s = sigmoid(x, beta)
    return (beta + 1) * s * (1 - s)


# ---------------------------------------------------------------------------
# OC loop with a general filter and optional projection
# ---------------------------------------------------------------------------


def simp_proj(nelx, nely, P, volfrac=0.5, penal=3.0, bc=simp88.halfmbb_bc,
              betas=None, eta=0.5, iters_per_beta=50, maxit=200, emin=1e-9,
              move=0.2, tol=0.01, record_every=1, x0=None):
    """88-line OC with rho_tilde = P x and rho_hat = tanh_proj(rho_tilde).

    betas: None (no projection) or a list of beta values; each is held for
    `iters_per_beta` iterations (the last one until convergence or maxit).
    Returns dict with history list of (it, beta, c, x, xt, xp) at record steps.
    """
    KE = simp88.element_stiffness()
    edof = simp88._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    PT = P.T.tocsr()
    n = nelx * nely
    x = np.full(n, volfrac) if x0 is None else np.asarray(x0, float).copy()
    proj = betas is not None

    def phys(x, beta):
        xt = P @ x
        if not proj:
            return xt, xt, np.ones_like(xt)
        return xt, tanh_proj(xt, beta, eta), tanh_dproj(xt, beta, eta)

    hist, comps = [], []
    bi = 0
    beta = betas[0] if proj else None
    it_in_stage = 0
    U = np.zeros(ndof)
    for it in range(1, maxit + 1):
        xt, xp, dxp = phys(x, beta)
        E = emin + xp ** penal * (1 - emin)
        sK = (KE.ravel()[None, :] * E[:, None]).ravel()
        K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = (K + K.T) / 2
        U[:] = 0
        U[free] = spla.spsolve(K[free][:, free], F[free])
        ue = U[edof]
        ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
        c = float((E * ce).sum())
        comps.append(c)
        if it % record_every == 0 or it == 1:
            hist.append((it, beta, c, x.copy(), xt.copy(), xp.copy()))
        dc = PT @ (-penal * (1 - emin) * xp ** (penal - 1) * ce * dxp)
        dv = PT @ dxp
        l1, l2 = 0.0, 1e9
        while (l2 - l1) / (l1 + l2) > 1e-4:
            lmid = 0.5 * (l1 + l2)
            xnew = np.clip(x * np.sqrt(np.maximum(-dc, 0) / np.maximum(dv, 1e-12) / lmid),
                           np.maximum(0, x - move), np.minimum(1, x + move))
            if phys(xnew, beta)[1].mean() > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        change = np.abs(xnew - x).max()
        x = xnew
        it_in_stage += 1
        last_stage = (not proj) or bi == len(betas) - 1
        if proj and not last_stage and (it_in_stage >= iters_per_beta or change < tol):
            bi += 1
            beta = betas[bi]
            it_in_stage = 0
        elif last_stage and change < tol and it > 10:
            break
    xt, xp, _ = phys(x, beta)
    hist.append((it, beta, comps[-1], x.copy(), xt.copy(), xp.copy()))
    return dict(hist=hist, comps=comps, x=x, xt=xt, xp=xp, beta=beta)


# ---------------------------------------------------------------------------
# Named runs used by the figures
# ---------------------------------------------------------------------------


def mesh_dependence():
    """Half-MBB at three meshes, without a filter and with r fixed physically."""
    def run():
        out = []
        for k, (nx, ny) in enumerate([(60, 20), (120, 40), (240, 80)]):
            s, c = topopt_simp.simp(nx, ny, volfrac=0.5, penal=3.0, rmin=0, bc=simp88.halfmbb_bc,
                               maxit=300, filt="none")
            s2, c2 = topopt_simp.simp(nx, ny, volfrac=0.5, penal=3.0, rmin=1.5 * 2 ** k,
                                 bc=simp88.halfmbb_bc, maxit=300)
            out.append(dict(mesh=(nx, ny), raw=s[-1][1], raw_c=c[-1], raw_it=len(c),
                            filt=s2[-1][1], filt_c=c2[-1], filt_it=len(c2), r=1.5 * 2 ** k))
        return out
    return _cached("mesh_dependence", run)


def projection_continuation():
    """Half-MBB 120 x 40, two-stage filter r = 2.5, tanh beta 1 -> 32."""
    def run():
        P = two_stage_P(120, 40, 2.5)
        return simp_proj(120, 40, P, betas=[1, 2, 4, 8, 16, 32], iters_per_beta=40,
                         maxit=400, record_every=2)
    return _cached("projection_continuation", run)


def density_vs_sensitivity():
    """Half-MBB 120 x 40 with the density filter and the 88-line sensitivity filter."""
    def run():
        sd, cd, infod = topopt_simp.simp(120, 40, volfrac=0.5, penal=3.0, rmin=2.5,
                                    bc=simp88.halfmbb_bc, maxit=300, return_info=True)
        ss, cs, infos = topopt_simp.simp(120, 40, volfrac=0.5, penal=3.0, rmin=2.5,
                                    bc=simp88.halfmbb_bc, maxit=300, filt="sensitivity",
                                    return_info=True)
        return dict(dens=sd[-1][1], dens_c=cd[-1], dens_it=len(cd),
                    sens=ss[-1][1], sens_c=cs[-1], sens_it=len(cs))
    return _cached("density_vs_sensitivity", run)


def compliance_of(xphys_flat, nelx, nely, penal=3.0, emin=1e-9, bc=simp88.halfmbb_bc):
    KE = simp88.element_stiffness()
    edof = simp88._edof(nelx, nely)
    iK = np.kron(edof, np.ones((8, 1), dtype=int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), dtype=int)).ravel()
    fixed, F = bc(nelx, nely)
    ndof = F.size
    free = np.setdiff1d(np.arange(ndof), fixed)
    E = emin + xphys_flat ** penal * (1 - emin)
    K = sp.coo_matrix(((KE.ravel()[None, :] * E[:, None]).ravel(), (iK, jK)),
                      shape=(ndof, ndof)).tocsc()
    u = np.zeros(ndof)
    u[free] = spla.spsolve(K[free][:, free], F[free])
    ue = u[edof]
    ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
    return float(F @ u), ce


def gradient_check(nelx=30, nely=10, rmin=1.5, seed=0, h=1e-6):
    """Directional derivatives of c(x) = c(P x) at a random design.

    Compares a central finite difference with (a) the density-filter chain rule
    P^T dc/drho_tilde and (b) the 88-line sensitivity-filtered vector applied to
    the *unfiltered* objective c(x) (which is what the sensitivity filter is
    paired with). Returns a dict of numbers.
    """
    rng = np.random.default_rng(seed)
    x = 0.3 + 0.4 * rng.random(nelx * nely)
    d = rng.standard_normal(nelx * nely)
    d /= np.linalg.norm(d)
    P = classic_P(nelx, nely, rmin)
    H, Hs = simp88._filter_matrix(nelx, nely, rmin)
    # density filter: objective c(P x)
    c0, ce = compliance_of(P @ x, nelx, nely)
    g_rt = -3 * (P @ x) ** 2 * ce
    g_dens = P.T @ g_rt
    fd_dens = (compliance_of(P @ (x + h * d), nelx, nely)[0]
               - compliance_of(P @ (x - h * d), nelx, nely)[0]) / (2 * h)
    # sensitivity filter: objective c(x), modified gradient
    c1, ce1 = compliance_of(x, nelx, nely)
    g_true = -3 * x ** 2 * ce1
    g_sens = (H @ (x * g_true)) / Hs / np.maximum(1e-3, x)
    fd_raw = (compliance_of(x + h * d, nelx, nely)[0] - compliance_of(x - h * d, nelx, nely)[0]) / (2 * h)
    cos = float(g_sens @ g_true / np.linalg.norm(g_sens) / np.linalg.norm(g_true))
    return dict(fd_dens=fd_dens, chain_dens=float(g_dens @ d), fd_raw=fd_raw,
                true_raw=float(g_true @ d), sens=float(g_sens @ d), cos=cos)


if __name__ == "__main__":
    for r in (1.5, 2.0, 3.0):
        Pt = two_stage_P(41, 41, r)
        Pc = classic_P(41, 41, r)
        e = eid(20, 20, 41)
        for name, P in (("two-stage", Pt), ("classic", Pc)):
            col = img(P[:, e].toarray().ravel(), 41, 41)
            xs = np.arange(41) - 20
            sd = np.sqrt((col.sum(axis=0) * xs ** 2).sum() / col.sum())
            print(f"r={r} {name}: std {sd:.3f}, support {(col > 0).sum()} cells")
    P = two_stage_P(12, 8, 1.5)
    e = eid(5, 3, 8)
    print("r=1.5 impulse 3x3:\n", np.round(img(P[:, e].toarray().ravel(), 12, 8)[2:5, 4:7], 4))
    print("col sums (interior, edge, corner):",
          [round(float(P[:, eid(*ij, 8)].sum()), 4) for ij in [(5, 3), (0, 3), (0, 0)]])
    print("gradient check:", gradient_check())
