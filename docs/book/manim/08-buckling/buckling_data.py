"""Computed data for the Chapter 24 (Buckling Constraints) figures.

* ``toggle``: a two-bar (von Mises) truss with an asymmetric apex, its 2x2
  elastic and geometric stiffness, the eigenvalues of S(c) = K + c K_sigma and
  the critical load factor;

The continuum data (Q4 column, spurious void modes, LOBPCG matrices and the
spectrum with constrained DOFs) come from TopOpt.jl: buckling_topopt.jl,
results in julia_out/.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

# ---------------------------------------------------------------------------
# Two-bar toggle truss (2 free DOFs at the apex)
# ---------------------------------------------------------------------------


def bar_mats(xi, xj, EA, N):
    """Element 4x4 elastic and geometric stiffness of a 2D bar (N axial force)."""
    d = np.asarray(xj, float) - np.asarray(xi, float)
    L = np.hypot(*d)
    r = d / L
    t = np.array([-r[1], r[0]])
    a = np.concatenate([-r, r])
    b = np.concatenate([-t, t])
    return EA / L * np.outer(a, a), N / L * np.outer(b, b), a, L


def toggle(apex=(0.0, 0.8), sup=((-1.0, 0.0), (1.6, 0.0)), EA=(0.3, 1.0), P=1.0):
    """Asymmetric two-bar truss loaded by a downward force P at the apex.

    Returns dict with K, Ks (2x2 on the apex DOFs), bar forces, the critical
    factor and mode, and the eigen-decomposition of S(c)."""
    apex = np.asarray(apex, float)
    K = np.zeros((2, 2))
    rs, Ls = [], []
    for s, ea in zip(sup, EA):
        d = apex - np.asarray(s)
        L = np.hypot(*d)
        r = d / L
        K += ea / L * np.outer(r, r)
        rs.append(r)
        Ls.append(L)
    f = np.array([0.0, -P])
    u = np.linalg.solve(K, f)
    Ks = np.zeros((2, 2))
    Ns = []
    for r, L, ea in zip(rs, Ls, EA):
        N = ea / L * (r @ u)       # elongation of the bar times EA/L (support fixed)
        t = np.array([-r[1], r[0]])
        Ks += N / L * np.outer(t, t)
        Ns.append(N)
    w, V = sla.eigh(K, -Ks)        # K phi = -lambda Ks phi  (Ks need not be definite: use general)
    return dict(K=K, Ks=Ks, u=u, N=np.array(Ns), apex=apex, sup=np.array(sup))


def critical(K, Ks):
    """Smallest positive lambda with (K + lambda Ks) phi = 0, and phi."""
    w, V = sla.eig(K, -Ks)
    w = np.real(w)
    ok = np.where((w > 0) & np.isfinite(w))[0]
    i = ok[np.argmin(w[ok])]
    phi = np.real(V[:, i])
    return float(w[i]), phi / np.linalg.norm(phi)


if __name__ == "__main__":
    t = toggle()
    lam, phi = critical(t["K"], t["Ks"])
    print("toggle N", t["N"], "lambda_cr", lam, "phi", phi)
