"""Computed data for the verification chapter figures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fea"))
from fea_data import GP1, GP2, q4_stiffness  # noqa: E402

PATCH_X = np.array([[0, 0], [.5, 0], [1, 0], [0, .5], [.55, .45], [1, .5], [0, 1], [.5, 1], [1, 1]], float)
PATCH_E = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]


def ufield(p):
    return np.array([0.01 * p[0] + 0.002 * p[1], -0.003 * p[1]])


def patch_test(rule=GP2, wrong_jacobian=False):
    """Solve the 2x2 distorted patch with linear boundary data; return interior-node u and exact value."""
    K = np.zeros((18, 18))
    for e in PATCH_E:
        xy = PATCH_X[list(e)]
        if wrong_jacobian:      # bug: element matrix of an undistorted square of the same size
            xy = np.array([[0, 0], [.5, 0], [.5, .5], [0, .5]])
        d = np.array([[2 * n, 2 * n + 1] for n in e]).ravel()
        K[np.ix_(d, d)] += q4_stiffness(rule, xy=xy)
    u = np.array([ufield(p) for p in PATCH_X]).ravel()
    fr = [8, 9]
    bc = [i for i in range(18) if i not in fr]
    ui = np.linalg.solve(K[np.ix_(fr, fr)], -K[np.ix_(fr, bc)] @ u[bc])
    return ui, ufield(PATCH_X[4])


def mms(n):
    """Q4 heat conduction, T* = sin(pi x) sin(pi y); returns (L2 error, H1 seminorm error)."""
    h = 1 / n
    g = np.array([-np.sqrt(3 / 5), 0, np.sqrt(3 / 5)])
    w = np.array([5 / 9, 8 / 9, 5 / 9])
    node = lambda i, j: (n + 1) * j + i
    Tex = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    I, J, V = [], [], []
    f = np.zeros((n + 1) ** 2)
    M = lambda a, b: 0.25 * np.array([(1 - a) * (1 - b), (1 + a) * (1 - b), (1 + a) * (1 + b), (1 - a) * (1 + b)])
    dM = lambda a, b: 0.25 * np.array([[-(1 - b), 1 - b, 1 + b, -(1 + b)], [-(1 - a), -(1 + a), 1 + a, 1 - a]]) * 2 / h
    for i in range(n):
        for j in range(n):
            nd = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            Ke, fe = np.zeros((4, 4)), np.zeros(4)
            for a, wa in zip(g, w):
                for b, wb in zip(g, w):
                    x, y = (i + (1 + a) / 2) * h, (j + (1 + b) / 2) * h
                    G = dM(a, b)
                    wJ = wa * wb * h * h / 4
                    Ke += G.T @ G * wJ
                    fe += M(a, b) * 2 * np.pi ** 2 * Tex(x, y) * wJ
            for p in range(4):
                for q in range(4):
                    I.append(nd[p]); J.append(nd[q]); V.append(Ke[p, q])
            f[nd] += fe
    K = sp.csc_matrix((V, (I, J)))
    bnd = {node(i, j) for i in range(n + 1) for j in range(n + 1) if i in (0, n) or j in (0, n)}
    free = np.array([k for k in range((n + 1) ** 2) if k not in bnd])
    T = np.zeros((n + 1) ** 2)
    T[free] = spla.spsolve(K[free][:, free], f[free])
    eL2 = eH1 = 0.0
    for i in range(n):
        for j in range(n):
            Te = T[[node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]]
            for a, wa in zip(g, w):
                for b, wb in zip(g, w):
                    x, y = (i + (1 + a) / 2) * h, (j + (1 + b) / 2) * h
                    wJ = wa * wb * h * h / 4
                    eL2 += (M(a, b) @ Te - Tex(x, y)) ** 2 * wJ
                    gex = np.pi * np.array([np.cos(np.pi * x) * np.sin(np.pi * y), np.sin(np.pi * x) * np.cos(np.pi * y)])
                    eH1 += np.sum((dM(a, b) @ Te - gex) ** 2) * wJ
    return np.sqrt(eL2), np.sqrt(eH1)


def euler_column(nel=20, L=1.0, EI=1.0):
    """Pinned-pinned Euler-Bernoulli column with Hermite beam elements.

    Returns K, Ks (geometric stiffness for a unit *compressive* load, negative
    semidefinite, so the tangent is K + c Ks), and the free-DOF index list.
    """
    le = L / nel
    k = EI / le ** 3 * np.array([[12, 6 * le, -12, 6 * le], [6 * le, 4 * le ** 2, -6 * le, 2 * le ** 2],
                                 [-12, -6 * le, 12, -6 * le], [6 * le, 2 * le ** 2, -6 * le, 4 * le ** 2]])
    g = 1 / (30 * le) * np.array([[36, 3 * le, -36, 3 * le], [3 * le, 4 * le ** 2, -3 * le, -le ** 2],
                                  [-36, -3 * le, 36, -3 * le], [3 * le, -le ** 2, -3 * le, 4 * le ** 2]])
    n = 2 * (nel + 1)
    K, Ks = np.zeros((n, n)), np.zeros((n, n))
    for e in range(nel):
        d = slice(2 * e, 2 * e + 4)
        K[d, d] += k
        Ks[d, d] -= g          # compression softens: negative geometric stiffness
    free = [i for i in range(n) if i not in (0, 2 * nel)]   # w = 0 at both ends
    return K[np.ix_(free, free)], Ks[np.ix_(free, free)], free, nel


def column_eigs(cs):
    K, Ks, free, nel = euler_column()
    out = []
    for c in cs:
        w, V = sla.eigh(K + c * Ks)
        out.append((w[0], V[:, 0]))
    lam = sla.eigh(K, -Ks, eigvals_only=True)[0]
    return out, lam, free, nel
