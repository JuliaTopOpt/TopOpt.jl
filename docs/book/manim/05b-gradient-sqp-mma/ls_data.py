"""Small computed examples for the gradient/SQP/MMA chapter (pure NumPy)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import opt_data as OD  # noqa: E402


def rosen(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


def rosen_g(x):
    return np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])


def rosen_h(x):
    return np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200.0]])


X0R = np.array([-1.2, 1.0])
C1, C2 = 1e-4, 0.9


def wolfe_profile(x=X0R, d=None, amax=None, n=600):
    """phi(a) = f(x + a d) along steepest descent; Armijo line and curvature test."""
    if d is None:
        d = -rosen_g(x)
    phi0, dphi0 = rosen(x), rosen_g(x) @ d
    amax = amax or 2.5e-3
    a = np.linspace(0, amax, n)
    phi = np.array([rosen(x + t * d) for t in a])
    dphi = np.array([rosen_g(x + t * d) @ d for t in a])
    armijo = phi0 + C1 * a * dphi0
    ok_armijo = phi <= armijo
    ok_curv = dphi >= C2 * dphi0
    # backtracking from a0 = amax
    bt = [amax]
    while rosen(x + bt[-1] * d) > phi0 + C1 * bt[-1] * dphi0:
        bt.append(bt[-1] / 2)
    return dict(a=a, phi=phi, dphi=dphi, armijo=armijo, ok_armijo=ok_armijo, ok_curv=ok_curv,
                phi0=phi0, dphi0=dphi0, bt=np.array(bt), d=d)


def backtrack(f, gfun, x, d, a0=1.0):
    a = a0; f0 = f(x); s = gfun(x) @ d; k = 0
    while f(x + a * d) > f0 + C1 * a * s and k < 60:
        a *= 0.5; k += 1
    return a


def run(method, x0=X0R, iters=4000, tol=1e-8):
    x = np.array(x0, float); path = [x.copy()]; fs = [rosen(x)]; Hinv = np.eye(2)
    g = rosen_g(x)
    for k in range(iters):
        if method == "gd":
            d = -g
        elif method == "newton":
            H = rosen_h(x)
            ev = np.linalg.eigvalsh(H)
            if ev.min() <= 1e-8:
                H = H + (1e-8 - ev.min() + 1e-3) * np.eye(2)
            d = -np.linalg.solve(H, g)
        else:
            d = -Hinv @ g
        a = backtrack(rosen, rosen_g, x, d, 1.0)
        xn = x + a * d; gn = rosen_g(xn)
        if method == "bfgs":
            s, y = xn - x, gn - g
            if s @ y > 1e-12:
                rho = 1 / (s @ y); I = np.eye(2)
                if k == 0:
                    Hinv = (s @ y) / (y @ y) * I
                Hinv = (I - rho * np.outer(s, y)) @ Hinv @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
        x, g = xn, gn
        path.append(x.copy()); fs.append(rosen(x))
        if np.linalg.norm(g) < tol:
            break
    return np.array(path), np.array(fs)


# ---------------- affine invariance: f(x) = 1/2 x^T A x with A = diag(1, 12)
A_AFF = np.diag([1.0, 12.0])
D_AFF = np.diag([1.0, 1 / np.sqrt(12.0)])   # x = D y makes the Hessian the identity


def gd_quad(A, x0, iters=60, step=None):
    step = step or 1.0 / np.linalg.eigvalsh(A).max()
    x = np.array(x0, float); path = [x.copy()]
    for _ in range(iters):
        x = x - step * A @ x; path.append(x.copy())
        if np.linalg.norm(x) < 1e-6:
            break
    return np.array(path)


# ---------------- SQP trace on the opt_data problem
def sqp_trace(x0=OD.X0, iters=12):
    x = np.array(x0, float); lam = 0.0; rows = []
    for _ in range(iters):
        W = np.diag(2 * OD.WT) + lam * 2 * np.eye(2)
        gr, c, a = OD.df(x), OD.g(x), OD.dg(x)
        d = np.linalg.solve(W, -gr); lnew = 0.0; active = False
        if c + a @ d > 0:
            KKT = np.block([[W, a[:, None]], [a[None, :], np.zeros((1, 1))]])
            sol = np.linalg.solve(KKT, np.r_[-gr, -c])
            d, lnew = sol[:2], max(sol[2], 0.0); active = True
        rho = 2 * max(lnew, 1.0)
        merit = lambda z: OD.f(z) + rho * max(OD.g(z), 0)
        t = 1.0
        while merit(x + t * d) > merit(x) - 1e-4 * t * (d @ d) and t > 1e-4:
            t *= 0.5
        rows.append(dict(x=x.copy(), lam=lam, W=W, d=d.copy(), t=t, active=active, rho=rho,
                         f=OD.f(x), g=OD.g(x), merit=merit(x)))
        x = x + t * d; lam = lnew
        if np.linalg.norm(t * d) < 1e-10:
            break
    rows.append(dict(x=x.copy(), lam=lam, f=OD.f(x), g=OD.g(x)))
    return rows
