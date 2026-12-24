"""Computed data for the Chapter 26 (Truss Optimization) figures.

* ``ground_structure`` / ``plastic_layout``: minimum-volume layout of a
  ground structure for one load case, solved exactly as a linear program
  (member forces N = N+ - N-, minimize sum L |N| / sigma subject to nodal
  equilibrium). For a single load case this layout coincides with the
  minimum-compliance design with linear stiffness (p = 1) at the same volume,
  up to scaling of the areas (Bendsoe & Sigmund 2003, Sec. 4.1).
* ``two_bar_compliance``: compliance of a two-bar truss as a function of the
  two density variables for the convexity figure.
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.optimize import brentq, linprog


def ground_structure(nx, ny, level=1, h=1.0):
    """Grid of nx x ny nodes; bars between nodes whose offsets satisfy
    |dx|, |dy| <= level and gcd(|dx|, |dy|) = 1 (so no bar overlaps another)."""
    nodes = np.array([[i * h, j * h] for j in range(ny) for i in range(nx)], float)
    nid = lambda i, j: j * nx + i
    bars = []
    for j in range(ny):
        for i in range(nx):
            for dx in range(0, level + 1):
                for dy in range(-level, level + 1):
                    if (dx == 0 and dy <= 0) or gcd(dx, abs(dy)) != 1:
                        continue
                    i2, j2 = i + dx, j + dy
                    if 0 <= i2 < nx and 0 <= j2 < ny:
                        bars.append((nid(i, j), nid(i2, j2)))
    return nodes, np.array(bars)


def plastic_layout(nodes, bars, fixed_dofs, f, sigma=1.0):
    """Minimum-volume truss (LP). Returns member forces N, areas A, volume V."""
    nn = len(nodes)
    d = nodes[bars[:, 1]] - nodes[bars[:, 0]]
    L = np.hypot(d[:, 0], d[:, 1])
    r = d / L[:, None]
    nb = len(bars)
    B = np.zeros((2 * nn, nb))
    for e, (a, b) in enumerate(bars):
        # force on node a from a tensile bar points toward b
        B[2 * a:2 * a + 2, e] += r[e]
        B[2 * b:2 * b + 2, e] -= r[e]
    free = np.setdiff1d(np.arange(2 * nn), fixed_dofs)
    Aeq = np.hstack([B[free], -B[free]])
    beq = -f[free]
    c = np.concatenate([L, L]) / sigma
    res = linprog(c, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    N = res.x[:nb] - res.x[nb:]
    return N, np.abs(N) / sigma, float(res.fun), L


def cantilever_case(nx, ny, level, h=1.0):
    """Left column of nodes pinned, unit downward load at the middle node of
    the right column (ny odd)."""
    nodes, bars = ground_structure(nx, ny, level, h)
    left = [j * nx for j in range(ny)]
    fixed = np.array([2 * k + c for k in left for c in (0, 1)])
    f = np.zeros(2 * len(nodes))
    f[2 * ((ny // 2) * nx + nx - 1) + 1] = -1.0
    return nodes, bars, fixed, f


def ground_4x3():
    """The 4 x 3 ground structure of the chapter figure (29 bars): pinned
    supports at the top-left and bottom-left nodes, unit downward load at the
    middle node of the right column."""
    nodes, bars = ground_structure(4, 3, 1)
    fixed = np.array([0, 1, 2 * 8, 2 * 8 + 1])  # node 0 (bottom-left), node 8 (top-left)
    f = np.zeros(2 * len(nodes))
    f[2 * 7 + 1] = -1.0                         # node 7 = (3, 1)
    return nodes, bars, fixed, f


# ---------------------------------------------------------------------------
# Two-bar compliance surface
# ---------------------------------------------------------------------------

TWO_BAR_SUPPORTS = np.array([[-1.0, 1.0], [-1.0, -1.0]])   # bars from the free node at (0, 0)
TWO_BAR_LOAD = np.array([0.6, -1.0]) / np.hypot(0.6, 1.0)


def two_bar_compliance(r1, r2, p=1.0, xmin=1e-3):
    K = np.zeros((2, 2))
    for s, rho in zip(TWO_BAR_SUPPORTS, (r1, r2)):
        d = -s
        L = np.hypot(*d)
        e = d / L
        K += (xmin + (1 - xmin) * rho ** p) / L * np.outer(e, e)
    return float(TWO_BAR_LOAD @ np.linalg.solve(K, TWO_BAR_LOAD))


def compliance_contour(level, p=1.0, lo=0.05, hi=1.0, n=120):
    """Points (r1, r2) on the level set c = level (c decreases in r2)."""
    pts = []
    for r1 in np.linspace(lo, hi, n):
        g = lambda r2: two_bar_compliance(r1, r2, p) - level
        if g(lo) > 0 > g(hi):
            pts.append((r1, brentq(g, lo, hi)))
    return np.array(pts)


if __name__ == "__main__":
    nodes, bars, fixed, f = ground_4x3()
    N, A, V, L = plastic_layout(nodes, bars, fixed, f)
    print("4x3 bars", len(bars), "active", int((A > 1e-6 * A.max()).sum()), "V", V)
    for lev in (1, 2, 4):
        nodes, bars, fixed, f = cantilever_case(13, 9, lev, 1.0)
        N, A, V, L = plastic_layout(nodes, bars, fixed, f)
        print("level", lev, "bars", len(bars), "active", int((A > 1e-4 * A.max()).sum()), "V", V)


# ---------------------------------------------------------------------------
# Thresholding a continuous minimum-compliance truss
# ---------------------------------------------------------------------------


def truss_K(nodes, bars, A, E=1.0):
    d = nodes[bars[:, 1]] - nodes[bars[:, 0]]
    L = np.hypot(d[:, 0], d[:, 1])
    r = d / L[:, None]
    nn = len(nodes)
    K = np.zeros((2 * nn, 2 * nn))
    for e, (a, b) in enumerate(bars):
        k = E * A[e] / L[e] * np.outer(r[e], r[e])
        ia, ib = slice(2 * a, 2 * a + 2), slice(2 * b, 2 * b + 2)
        K[ia, ia] += k; K[ib, ib] += k; K[ia, ib] -= k; K[ib, ia] -= k
    return K, L, r


def compliance(nodes, bars, A, fixed, f):
    """Compliance f.u. Unloaded local mechanisms (e.g. a node held by a single
    bar) are allowed: u is the minimum-norm solution, and the compliance is
    finite whenever the load lies in the range of K; otherwise inf."""
    K, L, r = truss_K(nodes, bars, A)
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    Kf, ff = K[np.ix_(free, free)], f[free]
    uf, *_ = np.linalg.lstsq(Kf, ff, rcond=1e-12)
    if np.linalg.norm(Kf @ uf - ff) > 1e-8 * np.linalg.norm(ff):
        return np.inf, None
    u = np.zeros(K.shape[0])
    u[free] = uf
    return float(f @ u), u


def oc_truss(nodes, bars, fixed, f, V, iters=300, amin=1e-9):
    """Minimum compliance with linear stiffness (p = 1) and volume V, by the
    optimality-criteria update A <- A sqrt(-dc/dA / (lambda L))."""
    d = nodes[bars[:, 1]] - nodes[bars[:, 0]]
    L = np.hypot(d[:, 0], d[:, 1])
    A = np.full(len(bars), V / L.sum())
    for _ in range(iters):
        K, L, r = truss_K(nodes, bars, np.maximum(A, amin))
        free = np.setdiff1d(np.arange(K.shape[0]), fixed)
        u = np.zeros(K.shape[0])
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        ue = np.stack([u[2 * bars[:, 1]] - u[2 * bars[:, 0]], u[2 * bars[:, 1] + 1] - u[2 * bars[:, 0] + 1]], 1)
        strain = np.einsum("ij,ij->i", ue, r) / L
        dc = -(strain ** 2) * L                     # dc/dA_e = -E eps^2 L
        B = A * np.sqrt(np.maximum(-dc, 0) / L)
        A = np.maximum(B * V / (B @ L), amin)
    c, _ = compliance(nodes, bars, A, fixed, f)
    return A, c, L


def threshold_study(nx=13, ny=9, level=2, V=40.0, rel=(1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)):
    nodes, bars, fixed, f = cantilever_case(nx, ny, level)
    A, c, L = oc_truss(nodes, bars, fixed, f, V)
    out = dict(nodes=nodes, bars=bars, A=A, c=c, L=L, rel=np.array(rel))
    cs, nk = [], []
    for t in rel:
        keep = A >= t * A.max()
        ct, _ = compliance(nodes, bars, np.where(keep, A, 0.0), fixed, f)
        cs.append(ct); nk.append(int(keep.sum()))
    out["c_thr"], out["n_thr"] = np.array(cs), np.array(nk)
    return out


if __name__ == "__main__":
    d = threshold_study()
    print("c", d["c"], "bars", len(d["A"]), "A range", d["A"].min(), d["A"].max())
    for t, c, n in zip(d["rel"], d["c_thr"], d["n_thr"]):
        print(f"thr {t:g}: keep {n}, c {c}")
    print("hist log10(A/Amax):", np.histogram(np.log10(d["A"] / d["A"].max()), bins=np.arange(-10, 0.5, 1))[0])
