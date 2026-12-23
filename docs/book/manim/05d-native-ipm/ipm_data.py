"""Computed barrier examples for the native IPM chapter (pure NumPy).

Problem (shared with the optimizer-zoo figures): f = (x1-1.8)^2 + 2 (x2-1.6)^2,  g = x1^2 + x2^2 - 2 <= 0.
The box bounds of that problem are inactive at the solution and are ignored here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "05-optimizers"))
import opt_data as OD  # noqa: E402

H_F = np.diag(2 * OD.WT)
XSTAR = OD.solution()[0] if isinstance(OD.solution(), tuple) else OD.solution()


def primal_barrier(x0, mu0=1.0, shrink=0.2, outer=8, inner=30):
    """Primal log barrier f - mu log(-g).  If x0 is infeasible, a phase-1 step first scales x0 radially
    to 0.9 of the boundary (the start a primal method needs).  Returns the list of iterates."""
    x = np.array(x0, float)
    path = [x.copy()]
    if OD.g(x) >= 0:
        x = x * 0.9 * np.sqrt(2.0) / np.linalg.norm(x)
        path.append(x.copy())
    mu = mu0
    for _ in range(outer):
        for _ in range(inner):
            s = -OD.g(x); a = OD.dg(x)
            gr = OD.df(x) + mu * a / s
            if np.linalg.norm(gr) < 1e-9:
                break
            H = H_F + mu * (2 * np.eye(2) / s + np.outer(a, a) / s ** 2)
            d = -np.linalg.solve(H, gr); t = 1.0
            phi = lambda z: OD.f(z) - mu * np.log(-OD.g(z)) if OD.g(z) < 0 else np.inf
            while phi(x + t * d) > phi(x) + 1e-4 * t * gr @ d:
                t *= 0.5
            x = x + t * d
            path.append(x.copy())
        mu *= shrink
    return np.array(path)


def slacked(x0, s0=0.1, lam0=1.0, mu0=1.0, shrink=0.2, outer=8, inner=30, tau=0.995):
    """Primal-dual Newton on grad f + lam grad g = 0, g + s = 0, lam s = mu, with fraction-to-the-boundary
    on (s, lam).  Returns iterates x and the residual g(x) + s."""
    x = np.array(x0, float); s, lam = s0, lam0
    path = [x.copy()]; res = [OD.g(x) + s]
    mu = mu0
    for _ in range(outer):
        for _ in range(inner):
            a = OD.dg(x)
            r1 = OD.df(x) + lam * a; r2 = OD.g(x) + s; r3 = lam * s - mu
            if max(np.linalg.norm(r1), abs(r2), abs(r3)) < 1e-9:
                break
            W = H_F + lam * 2 * np.eye(2)
            K = np.zeros((4, 4))
            K[:2, :2] = W; K[:2, 3] = a
            K[2, :2] = a; K[2, 2] = 1.0
            K[3, 2] = lam; K[3, 3] = s
            d = np.linalg.solve(K, -np.r_[r1, r2, r3])
            dx, ds, dl = d[:2], d[2], d[3]
            t = 1.0
            if ds < 0:
                t = min(t, -tau * s / ds)
            if dl < 0:
                t = min(t, -tau * lam / dl)
            x = x + t * dx; s += t * ds; lam += t * dl
            path.append(x.copy()); res.append(OD.g(x) + s)
        mu *= shrink
    return np.array(path), np.array(res), lam


PHI_D = {  # phi'(t) for barrier on t = -g > 0
    "log": lambda t: -1.0 / t,
    "inv": lambda t: -1.0 / t ** 2,
    "quad": lambda t: -1.0 / t ** 3,
}
PHI_DD = {
    "log": lambda t: 1.0 / t ** 2,
    "inv": lambda t: 2.0 / t ** 3,
    "quad": lambda t: 3.0 / t ** 4,
}


def family_path(kind, mus, x0=OD.X0):
    """Central path x(mu) of f + mu * phi(-g(x)) for one barrier type (Newton, warm-started)."""
    out = []
    x = np.array(x0, float)
    for mu in mus:
        for _ in range(100):
            t_ = -OD.g(x); a = OD.dg(x)
            gr = OD.df(x) - mu * PHI_D[kind](t_) * a
            if np.linalg.norm(gr) < 1e-12:
                break
            H = H_F + mu * (PHI_DD[kind](t_) * np.outer(a, a) - PHI_D[kind](t_) * 2 * np.eye(2))
            d = -np.linalg.solve(H, gr); st = 1.0
            while OD.g(x + st * d) >= 0:
                st *= 0.5
            x = x + st * d
        out.append(x.copy())
    return np.array(out)
