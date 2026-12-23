"""Small, exactly computed optimization examples for the optimizer chapters.

A 2-variable test problem solved by SQP, MMA (NonconvexMMA's update rules),
a log-barrier interior-point method, an augmented Lagrangian method and a
quadratic penalty; plus 1-D MMA iterations.  Pure NumPy.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ test problem
# min f(x) = (x1-1.8)^2 + 2 (x2-1.6)^2   s.t.  g(x) = x1^2 + x2^2 - 2 <= 0,  0 <= x <= 2
A2 = np.array([1.8, 1.6])
WT = np.array([1.0, 2.0])
X0 = np.array([0.25, 0.3])
LB, UB = np.zeros(2), np.full(2, 2.0)


def f(x):
    return float(np.sum(WT * (np.asarray(x) - A2) ** 2))


def df(x):
    return 2 * WT * (np.asarray(x) - A2)


def g(x):
    x = np.asarray(x)
    return float(x @ x - 2.0)


def dg(x):
    return 2 * np.asarray(x, float)


def solution():
    """Exact KKT point on the circle: minimise f on x = sqrt2 (cos t, sin t)."""
    ts = np.linspace(0, np.pi / 2, 200001)
    xs = np.sqrt(2) * np.stack([np.cos(ts), np.sin(ts)], 1)
    fv = np.sum(WT * (xs - A2) ** 2, 1)
    x = xs[np.argmin(fv)]
    lam = -df(x) @ dg(x) / (dg(x) @ dg(x))
    return x, lam


def sqp(x0=X0, iters=12):
    x = np.array(x0, float); lam = 0.0; path = [x.copy()]
    for _ in range(iters):
        W = np.diag(2 * WT) + lam * 2 * np.eye(2)
        gr, c, a = df(x), g(x), dg(x)
        d = np.linalg.solve(W, -gr); lnew = 0.0
        if c + a @ d > 0:  # linearised constraint active: equality QP
            KKT = np.block([[W, a[:, None]], [a[None, :], np.zeros((1, 1))]])
            sol = np.linalg.solve(KKT, np.r_[-gr, -c])
            d, lnew = sol[:2], max(sol[2], 0.0)
        rho = 2 * max(lnew, 1.0)
        merit = lambda z: f(z) + rho * max(g(z), 0)
        t = 1.0
        while merit(x + t * d) > merit(x) - 1e-4 * t * (d @ d) and t > 1e-4:
            t *= 0.5
        x = x + t * d; lam = lnew; path.append(x.copy())
        if np.linalg.norm(t * d) < 1e-10:
            break
    return np.array(path)


# ------------------------------------------------------------------ MMA
class MMA:
    """MMA87 in the symmetric-asymptote form used by NonconvexMMA."""

    def __init__(self, fs, dfs, lb, ub, s_init=0.5, s_incr=1.2, s_decr=0.7, lift=0.0):
        self.fs, self.dfs, self.lb, self.ub = fs, dfs, np.asarray(lb, float), np.asarray(ub, float)
        self.s_init, self.s_incr, self.s_decr, self.lift = s_init, s_incr, s_decr, lift

    def approx(self, xk, sig):
        """Coefficients (r, p, q) for each function at xk."""
        out = []
        for fi, dfi in zip(self.fs, self.dfs):
            gr = dfi(xk)
            p = sig ** 2 * np.maximum(gr, 0) + self.lift * sig / 4
            q = sig ** 2 * np.maximum(-gr, 0) + self.lift * sig / 4
            r = fi(xk) - np.sum((p + q) / sig)
            out.append((r, p, q))
        return out

    @staticmethod
    def model(co, xk, sig, x):
        r, p, q = co
        L, U = xk - sig, xk + sig
        return r + np.sum(p / (U - x) + q / (x - L), axis=-1)

    def xstar(self, co, xk, sig, lam):
        L, U = xk - sig, xk + sig
        al = np.maximum(self.lb, xk - 0.9 * sig); be = np.minimum(self.ub, xk + 0.9 * sig)
        P = co[0][1] + sum(l * c[1] for l, c in zip(lam, co[1:]))
        Q = co[0][2] + sum(l * c[2] for l, c in zip(lam, co[1:]))
        sp, sq = np.sqrt(P), np.sqrt(Q)
        with np.errstate(invalid="ignore", divide="ignore"):
            xi = np.where(sp + sq > 0, (sp * L + sq * U) / (sp + sq), xk)
        return np.clip(xi, al, be)

    def step(self, xk, sig):
        co = self.approx(xk, sig)
        m = len(co) - 1
        if m == 0:
            return self.xstar(co, xk, sig, []), co, []
        # one constraint: bisection on the dual gradient (= approximate constraint)
        gt = lambda l: self.model(co[1], xk, sig, self.xstar(co, xk, sig, [l]))
        if gt(0.0) <= 0:
            lam = 0.0
        else:
            lo, hi = 0.0, 1.0
            while gt(hi) > 0:
                hi *= 2
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if gt(mid) > 0 else (lo, mid)
            lam = hi
        return self.xstar(co, xk, sig, [lam]), co, [lam]

    def run(self, x0, iters=30):
        x = np.array(x0, float)
        sig = self.s_init * (self.ub - self.lb)
        hist = [dict(x=x.copy(), sig=sig.copy())]
        xs = [x.copy()]
        for k in range(1, iters + 1):
            if k > 2:
                x1, x2 = xs[-1], xs[-2]; x3 = xs[-3]
                d1, d2 = x1 - x2, x2 - x3
                fac = np.where((d1 == 0) | (d2 == 0), 1.0, np.where(d1 * d2 < 0, self.s_decr, self.s_incr))
                sig = np.clip(sig * fac, (self.ub - self.lb) / 100, 10 * (self.ub - self.lb))
            xn, co, lam = self.step(x, sig)
            hist[-1].update(co=co, lam=lam, sig=sig.copy(), xnew=xn.copy())
            x = xn; xs.append(x.copy()); hist.append(dict(x=x.copy(), sig=sig.copy()))
        return hist


def mma2d(iters=20):
    return MMA([f, g], [df, dg], LB, UB).run(X0, iters)


def barrier(x0=X0, mu0=1.0, shrink=0.3, outer=14):
    x = np.array(x0, float); path = [x.copy()]; mus = []
    mu = mu0
    for _ in range(outer):
        for _ in range(2):  # two damped Newton steps per barrier value
            s = -g(x)
            gr = df(x) + mu * dg(x) / s
            H = np.diag(2 * WT) + mu * (2 * np.eye(2) / s + np.outer(dg(x), dg(x)) / s ** 2)
            d = -np.linalg.solve(H, gr)
            t = 1.0
            while g(x + t * d) >= 0:
                t *= 0.5
            t *= 0.99 if t < 1 else 1.0
            x = x + t * d
        path.append(x.copy()); mus.append(mu)
        mu *= shrink
    return np.array(path), mus


def central_path(mus):
    out = []
    x = np.array(X0)
    for mu in mus:
        for _ in range(60):
            s = -g(x)
            gr = df(x) + mu * dg(x) / s
            H = np.diag(2 * WT) + mu * (2 * np.eye(2) / s + np.outer(dg(x), dg(x)) / s ** 2)
            d = -np.linalg.solve(H, gr); t = 1.0
            while g(x + t * d) >= 0:
                t *= 0.5
            x = x + t * d
        out.append(x.copy())
    return np.array(out)


def _newton_min(fun_g, fun_h, x, iters=50):
    for _ in range(iters):
        d = -np.linalg.solve(fun_h(x), fun_g(x))
        x = x + d
        if np.linalg.norm(d) < 1e-13:
            break
    return x


def auglag(r=2.0, outer=8):
    lam = 0.0; x = np.array(X0, float); path = [x.copy()]; lams = [lam]
    for _ in range(outer):
        def gr(z, lam=lam):
            a = max(lam + r * g(z), 0.0)
            return df(z) + a * dg(z)

        def he(z, lam=lam):
            a = lam + r * g(z)
            H = np.diag(2 * WT)
            if a > 0:
                H = H + a * 2 * np.eye(2) + r * np.outer(dg(z), dg(z))
            return H
        x = _newton_min(gr, he, x)
        lam = max(lam + r * g(x), 0.0)
        path.append(x.copy()); lams.append(lam)
    return np.array(path), lams


def penalty(rs=(1, 3, 10, 30, 100, 300, 1000)):
    x = np.array(X0, float); path = [x.copy()]
    for r in rs:
        gr = lambda z: df(z) + r * max(g(z), 0) * dg(z)
        he = lambda z: np.diag(2 * WT) + (r * (max(g(z), 0) * 2 * np.eye(2) + np.outer(dg(z), dg(z))) if g(z) > 0 else 0)
        x = _newton_min(gr, he, x)
        path.append(x.copy())
    return np.array(path)


# ------------------------------------------------------------------ 1-D MMA
def f1(x):
    return (x - 0.2) ** 2 + 0.6 * np.exp(-8 * (x - 0.7) ** 2) * 0 + 0.15 * x ** 4


def mma1d_problem():
    fun = lambda x: float(np.sum((x - 0.35) ** 2 * (1 + 2 * x ** 2)))
    dfun = lambda x: np.atleast_1d(2 * (x - 0.35) * (1 + 2 * x ** 2) + 4 * x * (x - 0.35) ** 2)
    return fun, dfun


def mma1d(x0=1.8, iters=10, s_init=0.5):
    fun, dfun = mma1d_problem()
    m = MMA([fun], [dfun], [-1.0], [2.0], s_init=s_init)
    return m.run(np.array([x0]), iters), fun


if __name__ == "__main__":
    xs, ls = solution(); print("solution", xs, ls, f(xs))
    print("sqp", sqp()[-1], len(sqp()))
    h = mma2d(); print("mma", h[-1]["x"], [round(np.linalg.norm(q["x"] - xs), 5) for q in h][:12])
    bp, mus = barrier(); print("barrier", bp[-1])
    ap, al = auglag(); print("auglag", ap[-1], al[-1])
    pp = penalty(); print("penalty", pp[-1], g(pp[-1]))
    h1, fun = mma1d(); print("mma1d", [round(float(q["x"][0]), 4) for q in h1], [round(float(q["sig"][0]), 3) for q in h1])
