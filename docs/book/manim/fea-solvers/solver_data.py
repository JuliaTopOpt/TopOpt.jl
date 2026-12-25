"""Computed data for the linear-solver chapter figures (NumPy/SciPy).

Run `python solver_data.py` to regenerate solver_data.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simp88 import _edof, cantilever_bc, element_stiffness  # noqa: E402
from topopt_simp import simp  # noqa: E402


def laplacian(n, dim):
    """Scalar FD/FE-like Laplacian on an n^dim grid (Dirichlet), SPD."""
    T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    I = sp.identity(n)
    if dim == 2:
        return (sp.kron(T, I) + sp.kron(I, T)).tocsc()
    return (sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T)).tocsc()


def scaling():
    """Measured storage and time: dense inverse, sparse LU (SuperLU, COLAMD), CG."""
    out = {}
    for dim, ns in ((2, [8, 16, 32, 64, 128, 256]), (3, [4, 6, 8, 12, 16, 24, 32])):
        rows = []
        for n in ns:
            A = laplacian(n, dim)
            N = A.shape[0]
            b = np.ones(N)
            def best(f, reps=3):
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    f()
                    ts.append(time.perf_counter() - t0)
                return min(ts)
            t_lu = best(lambda: spla.splu(A, permc_spec="MMD_AT_PLUS_A").solve(b))
            lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A")
            nnz_f = (lu.L.nnz + lu.U.nnz) / 2           # symmetric: one factor's worth
            t_cg = best(lambda: spla.cg(A, b, rtol=1e-8, maxiter=10 * N))
            t_dense = None
            if N <= 4096:
                D = A.toarray()
                t_dense = best(lambda: np.linalg.inv(D))
            rows.append(dict(n=N, nnzA=int(A.nnz), nnzL=float(nnz_f), dense=float(N) ** 2,
                             cg_mem=float(A.nnz + 4 * N), t_lu=t_lu, t_cg=t_cg, t_dense=t_dense))
        out[f"{dim}d"] = rows
    return out


def nd_order(n):
    """Nested-dissection ordering of an n x n grid (separators last)."""
    def rec(r0, r1, c0, c1):
        h, w = r1 - r0, c1 - c0
        if h <= 0 or w <= 0:
            return []
        if h * w <= 2:
            return [r * n + c for r in range(r0, r1) for c in range(c0, c1)]
        if w >= h:
            m = c0 + w // 2
            sep = [r * n + m for r in range(r0, r1)]
            return rec(r0, r1, c0, m) + rec(r0, r1, m + 1, c1) + sep
        m = r0 + h // 2
        sep = [m * n + c for c in range(c0, c1)]
        return rec(r0, m, c0, c1) + rec(m + 1, r1, c0, c1) + sep
    return rec(0, n, 0, n)


def symbolic_fill(A, order):
    """Column-by-column elimination; returns the step at which each L entry appears."""
    P = A[np.ix_(order, order)]
    N = P.shape[0]
    pattern = [set(np.nonzero(P[:, j])[0][np.nonzero(P[:, j])[0] > j]) for j in range(N)]
    created = {}  # (i, j) -> step (only fill entries)
    for k in range(N):
        nb = sorted(pattern[k])
        for a in nb:
            for b in nb:
                if a > b and a not in pattern[b]:
                    pattern[b].add(a)
                    created[(a, b)] = k
    orig = [(int(i), int(j)) for j in range(N) for i in np.nonzero(P[:, j])[0] if i > j]
    return orig, [(int(i), int(j), int(s)) for (i, j), s in created.items()]


def fill_data(n=7):
    A = laplacian(n, 2).toarray()
    nat = list(range(n * n))
    nd = nd_order(n)
    o1, f1 = symbolic_fill(A, nat)
    o2, f2 = symbolic_fill(A, nd)
    return dict(n=n, natural=dict(orig=o1, fill=f1), nd=dict(orig=o2, fill=f2, order=nd))


def cantilever_K(nelx, nely, x, xmin, p=3.0):
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    ndof = 2 * (nelx + 1) * (nely + 1)
    E = xmin + x.flatten(order="F") ** p * (1 - xmin)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    sK = (KE.ravel()[np.newaxis].T * E).ravel(order="F")
    K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
    K = (K + K.T) / 2
    fixed, F = cantilever_bc(nelx, nely)
    free = np.setdiff1d(np.arange(ndof), fixed)
    return K[free][:, free].tocsc(), F[free]


def design(nelx, nely, rmin, maxit=80):
    snaps, _ = simp(nelx, nely, volfrac=0.5, penal=3.0, rmin=rmin, maxit=maxit, record_every=maxit)
    return np.asarray(snaps[-1][1])


def ic0(A):
    """Zero-fill incomplete Cholesky (dense loop, small matrices only)."""
    A = A.toarray()
    n = A.shape[0]
    L = np.tril(A).copy()
    mask = L != 0
    for k in range(n):
        L[k, k] = np.sqrt(L[k, k])
        L[k + 1:, k] /= L[k, k]
        col = L[k + 1:, k]
        L[k + 1:, k + 1:] -= np.outer(col, col) * mask[k + 1:, k + 1:]
    L = np.tril(L) * mask
    return L


def spectrum_data():
    """Eigenvalues of K for a computed SIMP design, unpreconditioned, Jacobi and IC(0)."""
    nelx, nely = 30, 16    # even nely: TopOpt.jl puts the load on a mid-height node
    x = design(nelx, nely, 1.5)
    out = {"design": np.asarray(x).tolist()}
    for xmin in (1e-3, 1e-9):
        K, F = cantilever_K(nelx, nely, np.asarray(x), xmin)
        Kd = K.toarray()
        lam = np.linalg.eigvalsh(Kd)
        d = 1 / np.sqrt(np.diag(Kd))
        lj = np.linalg.eigvalsh(d[:, None] * Kd * d[None, :])
        L = ic0(K)
        Li = np.linalg.inv(L)
        lic = np.linalg.eigvalsh(Li @ Kd @ Li.T)
        out[f"{xmin:g}"] = dict(K=lam.tolist(), jacobi=lj.tolist(), ic0=lic.tolist())
    return out


def cg_trace(K, F, M=None, maxiter=4000):
    """CG history: relative residual, relative energy-norm error, compliance error."""
    u_star = spla.spsolve(K, F)
    c_star = F @ u_star
    e0 = np.sqrt(u_star @ (K @ u_star))
    hist = []

    def cb(xk):
        r = F - K @ xk
        e = u_star - xk
        hist.append((np.linalg.norm(r) / np.linalg.norm(F), np.sqrt(e @ (K @ e)) / e0, abs(F @ xk - c_star) / c_star))

    spla.cg(K, F, rtol=1e-14, atol=0, maxiter=maxiter, M=M, callback=cb)
    return hist


def residual_vs_energy():
    nelx, nely = 60, 30
    x = design(nelx, nely, 1.5)
    K, F = cantilever_K(nelx, nely, x, 1e-6)
    return dict(design=x.tolist(), hist=cg_trace(K, F, maxiter=6000))


def iterations_vs_mesh():
    """CG iterations to rtol 1e-8 on the solid cantilever and a SIMP design, by preconditioner."""
    rows = []
    for nely in (10, 20, 40, 80):
        nelx = 2 * nely
        row = dict(nelx=nelx, nely=nely)
        for name, x, xmin in (("solid", np.ones((nely, nelx)), 1e-3),
                              ("simp", None, 1e-3)):
            if x is None:
                x = design(nelx, nely, max(1.5, 1.5 * nely / 20))
            K, F = cantilever_K(nelx, nely, x, xmin)
            for pname in ("none", "jacobi", "ilu"):
                if pname == "none":
                    M = None
                elif pname == "jacobi":
                    M = sp.diags(1 / K.diagonal())
                else:
                    ilu = spla.spilu(K, drop_tol=1e-4, fill_factor=10)
                    M = spla.LinearOperator(K.shape, ilu.solve)
                it = [0]
                cap = 3000 if pname == "ilu" else 50000    # spilu is not symmetric: CG may break down
                _, info = spla.cg(K, F, rtol=1e-8, maxiter=cap, M=M, callback=lambda xk: it.__setitem__(0, it[0] + 1))
                row[f"{name}_{pname}"] = it[0] if info == 0 else -1    # -1: did not converge
        rows.append(row)
        print(row, flush=True)
    return rows


if __name__ == "__main__":
    out = HERE / "solver_data.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    stages = [("scaling", scaling), ("fill", fill_data), ("spectrum", spectrum_data),
              ("resid", residual_vs_energy), ("iters", iterations_vs_mesh)]
    for name, fn in stages:
        if name in data:
            continue
        t0 = time.perf_counter()
        data[name] = fn()
        out.write_text(json.dumps(data))          # cache after every stage
        print(name, "done in", round(time.perf_counter() - t0, 1), "s", flush=True)
