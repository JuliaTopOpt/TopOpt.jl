"""Small computed examples for the Ipopt chapter (pure NumPy)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- SAND KKT matrix
def sand_kkt(n=8, rho=0.5, k0=1.0, p=3.0, mu=0.1, vfrac=0.5, ysign=-1.0):
    """KKT matrix of a SAND bar model at a point on the equilibrium manifold.

    Bar of n springs in series, left end fixed, unit load at the right end.
    Variables z = (rho_1..rho_n, u_1..u_n, s): densities, nodal displacements, volume slack.
    Objective: compliance F^T u.  Constraints: K(rho) u - F = 0 (n rows), sum(rho)/n - vfrac + s = 0 (1 row).
    Bounds 0 <= rho <= 1 and s >= 0 enter through the barrier diagonal Sigma.
    """
    r = np.full(n, rho, float)
    k = k0 * r ** p; dk = k0 * p * r ** (p - 1); d2k = k0 * p * (p - 1) * r ** (p - 2)
    # stiffness K (n x n) for free nodes 1..n
    def Kmat(kk):
        K = np.zeros((n, n))
        for e in range(n):
            i, j = e - 1, e
            if i >= 0:
                K[i, i] += kk[e]; K[i, j] -= kk[e]; K[j, i] -= kk[e]
            K[j, j] += kk[e]
        return K
    F = np.zeros(n); F[-1] = 1.0
    K = Kmat(k); u = np.linalg.solve(K, F)
    y = ysign * u                # ysign = -1: multipliers of K u - F = 0 from stationarity in u: F + K^T y = 0
    du = np.diff(np.r_[0.0, u])  # element elongations
    dy = np.diff(np.r_[0.0, y])
    # Hessian of the Lagrangian  F^T u + y^T (K(rho) u - F)
    W = np.zeros((2 * n + 1, 2 * n + 1))
    W[np.arange(n), np.arange(n)] = d2k * dy * du
    for e in range(n):
        # d/du of dk_e * (dy_e)(du_e): gradient of y^T K_e' u w.r.t. u is K_e'^T y
        g = np.zeros(n)
        if e >= 1:
            g[e - 1] -= dk[e] * dy[e]
        g[e] += dk[e] * dy[e]
        W[e, n:2 * n] = g; W[n:2 * n, e] = g
    # Jacobian of constraints
    J = np.zeros((n + 1, 2 * n + 1))
    for e in range(n):
        col = np.zeros(n)
        if e >= 1:
            col[e - 1] -= dk[e] * du[e]
        col[e] += dk[e] * du[e]
        J[:n, e] = col
    J[:n, n:2 * n] = K
    J[n, :n] = 1.0 / n; J[n, 2 * n] = 1.0
    s = vfrac - r.mean() + 0.1
    Sigma = np.r_[mu / r ** 2 + mu / (1 - r) ** 2, np.zeros(n), mu / s ** 2]
    nx, m = 2 * n + 1, n + 1
    Kkkt = np.block([[W + np.diag(Sigma), J.T], [J, np.zeros((m, m))]])
    return dict(K=Kkkt, W=W, J=J, Sigma=Sigma, nx=nx, m=m)


def inertia(A, tol=1e-10):
    ev = np.linalg.eigvalsh(A)
    return int((ev > tol).sum()), int((ev < -tol).sum()), int((np.abs(ev) <= tol).sum()), ev


def inertia_correction(d, delta0=1e-4, kappa=8.0):
    """Ipopt-style: increase delta_w until the inertia is (nx, m, 0)."""
    nx, m = d["nx"], d["m"]
    hist = []
    delta = 0.0
    while True:
        A = d["K"].copy(); A[:nx, :nx] += delta * np.eye(nx)
        p, q, z, ev = inertia(A)
        hist.append((delta, p, q, z, ev))
        if (p, q, z) == (nx, m, 0):
            return hist
        delta = delta0 if delta == 0 else delta * kappa


# ---------------------------------------------------------------- filter line search
def filter_run(x0=(0.2, 2.6), iters=40, gth=1e-5, gph=1e-5):
    """SQP (Newton-KKT) steps on min (x1-2)^2 + (x2-1)^2 s.t. x1^2 + x2^2 - 1 = 0 with a simplified filter line search.

    theta = |c|, phi = f.  A trial point is acceptable if for every filter entry (th_j, ph_j) and for the
    current point: theta <= (1 - gth) th_j  or  phi <= ph_j - gph th_j.  Every accepted iterate is added
    to the filter (no switching condition, no restoration phase).
    """
    f = lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2
    df = lambda x: np.array([2 * (x[0] - 2), 2 * (x[1] - 1)])
    c = lambda x: x[0] ** 2 + x[1] ** 2 - 1.0
    x = np.array(x0, float)
    a = 2 * x; lam = -(a @ df(x)) / (a @ a)
    filt = []; acc = []; rej = []
    for _ in range(iters):
        th, ph = abs(c(x)), f(x)
        acc.append((th, ph, x.copy()))
        a = 2 * x
        W = (2 + 2 * max(lam, -0.5)) * np.eye(2)
        KKT = np.block([[W, a[:, None]], [a[None, :], np.zeros((1, 1))]])
        sol = np.linalg.solve(KKT, -np.r_[df(x), c(x)])
        d, lnew = sol[:2], sol[2]
        t = 1.0
        entries = filt + [(th, ph)]
        while t > 1e-8:
            xt = x + t * d; tht, pht = abs(c(xt)), f(xt)
            if all(tht <= (1 - gth) * tj or pht <= pj - gph * tj for tj, pj in entries):
                break
            rej.append((tht, pht, len(acc) - 1, xt.copy())); t *= 0.5
        filt.append((th, ph))
        x = x + t * d; lam = lnew
        if np.linalg.norm(t * d) < 1e-12:
            break
    acc.append((abs(c(x)), f(x), x.copy()))
    return dict(accepted=acc, rejected=rej, filter=filt, lam=lam)


# ---------------------------------------------------------------- Maratos effect
def maratos(theta=0.3):
    """Nocedal & Wright's example: min 2(x1^2 + x2^2 - 1) - x1  s.t.  x1^2 + x2^2 - 1 = 0, x* = (1, 0), lam* = 3/2."""
    f = lambda x: 2 * (x @ x - 1) - x[0]
    c = lambda x: x @ x - 1
    x = np.array([np.cos(theta), np.sin(theta)])
    p = np.array([np.sin(theta) ** 2, -np.sin(theta) * np.cos(theta)])
    xp = x + p
    A = 2 * xp[None, :]
    ph = -A.T @ np.linalg.solve(A @ A.T, np.atleast_1d(c(xp)))   # second-order correction (A evaluated at x + p)
    Ak = 2 * x[None, :]
    ph_k = -Ak.T @ np.linalg.solve(Ak @ Ak.T, np.atleast_1d(c(xp)))  # Nocedal-Wright: Jacobian at x_k
    xs = xp + ph_k
    nu = 2.0
    merit = lambda z: f(z) + nu * abs(c(z))
    return dict(x=x, xp=xp, xs=xs, f=(f(x), f(xp), f(xs)), c=(c(x), c(xp), c(xs)), merit=(merit(x), merit(xp), merit(xs)),
                dist=(np.linalg.norm(x - [1, 0]), np.linalg.norm(xp - [1, 0]), np.linalg.norm(xs - [1, 0])))
