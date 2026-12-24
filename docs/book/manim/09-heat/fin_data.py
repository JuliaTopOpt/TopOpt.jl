"""A conduction-convection fin computed with bilinear elements (Chapter 25).

Solid elements conduct (k = 1); every edge between a solid element and the
fluid (an empty element or the outer boundary, except the bottom edge of the
base plate) convects with coefficient h to T_inf = 0; the bottom edge is held at
T = 1. Q is the heat removed, equal to the heat entering through the base.
``removal_map`` re-solves the problem with each boundary solid element removed
(and each fluid element next to the solid added), so the wetted surface moves
with the design: the change in Q is the discrete design-dependent sensitivity,
including the change of the convective boundary.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KE = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]], float) / 6.0
HE = np.array([[2, 1], [1, 2]], float) / 6.0          # edge mass matrix, unit length


def fin_design(nx=40, ny=30, base=4, fin=(17, 23), height=24):
    s = np.zeros((ny, nx), bool)                    # row 0 = bottom
    s[:base, :] = True
    s[base:height, fin[0]:fin[1]] = True
    return s


def solve(s, h=0.05):
    ny, nx = s.shape
    nid = lambda i, j: j * (nx + 1) + i
    rows, cols, vals = [], [], []

    def add(nodes, M):
        for a in range(len(nodes)):
            for b in range(len(nodes)):
                rows.append(nodes[a]); cols.append(nodes[b]); vals.append(M[a, b])

    for j in range(ny):
        for i in range(nx):
            if not s[j, i]:
                continue
            n = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            add(n, KE)
            # convective edges: neighbour empty or outside (but not the bottom edge)
            for (di, dj), e in (((0, -1), (n[0], n[1])), ((1, 0), (n[1], n[2])),
                                ((0, 1), (n[2], n[3])), ((-1, 0), (n[3], n[0]))):
                ii, jj = i + di, j + dj
                if jj < 0:
                    continue
                if ii < 0 or ii >= nx or jj >= ny or not s[jj, ii]:
                    add(list(e), h * HE)
    N = (nx + 1) * (ny + 1)
    K = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    used = np.unique(rows)
    fixed = np.array([nid(i, 0) for i in range(nx + 1) if nid(i, 0) in set(used)])
    free = np.setdiff1d(used, fixed)
    T = np.zeros(N)
    T[fixed] = 1.0
    T[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ T[fixed])
    Q = float((K @ T)[fixed].sum())
    return T, Q


def removal_map(s, h=0.05):
    T0, Q0 = solve(s, h)
    ny, nx = s.shape
    dQ = np.full(s.shape, np.nan)
    for j in range(1, ny):              # keep the bottom row (it carries the Dirichlet edge)
        for i in range(nx):
            nb = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            border = any(0 <= a < nx and 0 <= b < ny and s[b, a] != s[j, i] for a, b in nb)
            if not border:
                continue
            if not s[j, i] and not any(0 <= a < nx and 0 <= b < ny and s[b, a] for a, b in nb):
                continue
            s2 = s.copy(); s2[j, i] = not s[j, i]
            dQ[j, i] = solve(s2, h)[1] - Q0
    return dict(T=T0, Q=Q0, dQ=dQ, s=s)


if __name__ == "__main__":
    s = fin_design()
    d = removal_map(s)
    print("Q", d["Q"], "fin-free Q", solve(fin_design(height=4))[1])
    dq = d["dQ"]
    rem = np.where(s, dq, np.nan); add = np.where(~s, dq, np.nan)
    print("removal dQ range", np.nanmin(rem), np.nanmax(rem), "add dQ range", np.nanmin(add), np.nanmax(add))
    print("fin tip removal", dq[23, 17:23], "fin root side removal", dq[4, 17], dq[4, 22])
    print("removing positive count", np.nansum(rem > 0), "of", np.sum(~np.isnan(rem)))
