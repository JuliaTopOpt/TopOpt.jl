"""Computed data for the Chapter 26 (Truss Optimization) figures.

* ``ground_structure`` / ``plastic_layout``: minimum-volume layout of a
  ground structure for one load case, solved exactly as a linear program
  (member forces N = N+ - N-, minimize sum L |N| / sigma subject to nodal
  equilibrium). For a single load case this layout coincides with the
  minimum-compliance design with linear stiffness (p = 1) at the same volume,
  up to scaling of the areas (Bendsoe & Sigmund 2003, Sec. 4.1).

The finite-element data of the convexity and thresholding figures come from
TopOpt.jl (truss_topopt.jl, results in julia_out/).
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.optimize import linprog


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


if __name__ == "__main__":
    nodes, bars, fixed, f = ground_4x3()
    N, A, V, L = plastic_layout(nodes, bars, fixed, f)
    print("4x3 bars", len(bars), "active", int((A > 1e-6 * A.max()).sum()), "V", V)
    for lev in (1, 2, 4):
        nodes, bars, fixed, f = cantilever_case(13, 9, lev, 1.0)
        N, A, V, L = plastic_layout(nodes, bars, fixed, f)
        print("level", lev, "bars", len(bars), "active", int((A > 1e-4 * A.max()).sum()), "V", V)
