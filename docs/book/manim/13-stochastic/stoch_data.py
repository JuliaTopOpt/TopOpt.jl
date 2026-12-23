"""Computed data for the Chapter 13 (Stochastic, Robust and Reliability-Based
Design) figures.

* ``load_rank``: singular values of two load matrices on a solid 40 x 20
  cantilever (simp88.py numbering): 100 scenarios that are random combinations
  of 3 base loads (rank 3) and 100 independent random point loads (rank 100);
* ``estimator_errors``: relative error of the Hutchinson (Rademacher) and
  Hadamard trace estimators of the mean compliance versus the number of
  linear solves, on the full-rank scenario set;
* ``form_example``: a load P = exp(mu + s u1) (lognormal) against a
  resistance R = mR + sR u2 (normal), G = R - P; HL-RF iterations, the FORM
  estimate Phi(-beta), the exact Pf by 1-D quadrature, and Monte Carlo runs;
* ``two_bar_risk``: a two-bar truss under a load of random direction; mean-
  and CVaR-optimal area splits and their compliance distributions.
"""

from __future__ import annotations

import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import hadamard
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simp88 import _edof, cantilever_bc, element_stiffness  # noqa: E402

NELX, NELY = 40, 20


def solid_cantilever():
    KE = element_stiffness()
    edof = _edof(NELX, NELY)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    fixed, _ = cantilever_bc(NELX, NELY)
    ndof = 2 * (NELX + 1) * (NELY + 1)
    K = sp.coo_matrix((np.tile(KE.ravel(), NELX * NELY), (iK, jK)), shape=(ndof, ndof)).tocsc()
    free = np.setdiff1d(np.arange(ndof), fixed)
    return K[free][:, free], free, ndof


def _right_edge_point_loads(L, rng, ndof, free):
    """L independent unit point loads in random directions at random nodes of the right half."""
    F = np.zeros((ndof, L))
    nodes = rng.choice(np.arange((NELX // 2) * (NELY + 1), (NELX + 1) * (NELY + 1)), size=L, replace=False)
    ang = rng.uniform(0, 2 * np.pi, L)
    for k, (n, a) in enumerate(zip(nodes, ang)):
        F[2 * n, k], F[2 * n + 1, k] = np.cos(a), np.sin(a)
    return F[free]


def load_rank(L=100, seed=1):
    rng = np.random.default_rng(seed)
    K, free, ndof = solid_cantilever()
    base = _right_edge_point_loads(3, rng, ndof, free)
    F_low = base @ rng.normal(size=(3, L))
    F_full = _right_edge_point_loads(L, rng, ndof, free)
    s_low = np.linalg.svd(F_low, compute_uv=False)
    s_full = np.linalg.svd(F_full, compute_uv=False)
    rtol = max(L, F_low.shape[0]) * np.finfo(float).eps   # TopOpt.jl default for a dense F
    return dict(s_low=s_low, s_full=s_full, rtol=rtol,
                r_low=int((s_low > rtol * s_low[0]).sum()), r_full=int((s_full > rtol * s_full[0]).sum()))


def estimator_errors(L=100, seed=2, nv_list=(1, 2, 4, 8, 16, 32, 64), trials=200):
    """Relative error of trace estimators of sum_i f_i^T K^-1 f_i."""
    rng = np.random.default_rng(seed)
    K, free, ndof = solid_cantilever()
    F = _right_edge_point_loads(L, rng, ndof, free)
    lu = spla.splu(K)
    X = lu.solve(F)
    C = F.T @ X                          # L x L, diagonal = scenario compliances
    exact = np.trace(C)
    hut, had = [], []
    Hm = hadamard(128)[:L, :]            # rows truncated to L entries
    for nv in nv_list:
        errs = []
        for _ in range(trials):
            V = rng.choice([-1.0, 1.0], size=(L, nv))
            errs.append(abs(np.mean(np.einsum("ik,ij,jk->k", V, C, V)) - exact) / exact)
        hut.append(np.sqrt(np.mean(np.square(errs))))
        V = Hm[:, :nv].astype(float)
        had.append(abs(np.mean(np.einsum("ik,ij,jk->k", V, C, V)) - exact) / exact)
    return dict(nv=np.array(nv_list), hut=np.array(hut), had=np.array(had), L=L)


# ---------------------------------------------------------------------------
# FORM example
# ---------------------------------------------------------------------------

MU_P, S_P = np.log(1.0), 0.25        # load P lognormal: median 1, log-std 0.25
M_R, S_R = 2.0, 0.2                  # resistance R normal


def G_u(u):
    u = np.asarray(u, float)
    return M_R + S_R * u[..., 1] - np.exp(MU_P + S_P * u[..., 0])


def grad_G_u(u):
    return np.array([-S_P * np.exp(MU_P + S_P * u[0]), S_R])


def hlrf(u0=(0.0, 0.0), iters=10):
    u = np.array(u0, float)
    path = [u.copy()]
    for _ in range(iters):
        g, dg = G_u(u), grad_G_u(u)
        u = (dg @ u - g) / (dg @ dg) * dg
        path.append(u.copy())
    return np.array(path)


def exact_pf():
    """P[R < P] = E_u1[ Phi((P(u1) - mR) / sR) ] by quadrature."""
    u1 = np.linspace(-10, 10, 200001)
    return float(np.trapezoid(norm.pdf(u1) * norm.cdf((np.exp(MU_P + S_P * u1) - M_R) / S_R), u1))


def monte_carlo(N=10 ** 6, seed=3):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(N, 2))
    fail = G_u(u) < 0
    n = np.arange(1, N + 1)
    p = np.cumsum(fail) / n
    return n, p


def form_example():
    path = hlrf()
    beta = float(np.linalg.norm(path[-1]))
    n, p = monte_carlo()
    idx = np.unique(np.logspace(1, 6, 300).astype(int)) - 1
    return dict(path=path, beta=beta, pf_form=float(norm.cdf(-beta)), pf_exact=exact_pf(),
                mc_n=n[idx], mc_p=p[idx])


# ---------------------------------------------------------------------------
# Two-bar truss with a random load direction
# ---------------------------------------------------------------------------

SUP = np.array([[-1.0, 1.0], [-1.0, -1.0]])


def two_bar_c(a, theta):
    """Compliance for areas (a, 1 - a) under a unit load at angle theta."""
    K = np.zeros((2, 2))
    for s, A in zip(SUP, (a, 1 - a)):
        d = -s
        L = np.hypot(*d)
        e = d / L
        K += A / L * np.outer(e, e)
    f = np.stack([np.cos(theta), np.sin(theta)], -1)
    Ki = np.linalg.inv(K)
    return np.einsum("...i,ij,...j->...", f, Ki, f)


def cvar(c, eta=0.9):
    q = np.quantile(c, eta)
    return float(q + np.mean(np.maximum(c - q, 0)) / (1 - eta))


def two_bar_risk(N=200000, seed=4, eta=0.9):
    rng = np.random.default_rng(seed)
    # mostly downward-right load with occasional large deviations (mixture)
    theta = np.where(rng.uniform(size=N) < 0.85, rng.normal(-0.35, 0.15, N), rng.normal(0.6, 0.3, N))
    A = np.linspace(0.05, 0.95, 181)
    means = np.array([two_bar_c(a, theta).mean() for a in A])
    cvars = np.array([cvar(two_bar_c(a, theta), eta) for a in A])
    im, ic = int(np.argmin(means)), int(np.argmin(cvars))
    return dict(A=A, means=means, cvars=cvars, a_mean=A[im], a_cvar=A[ic],
                c_mean=two_bar_c(A[im], theta), c_cvar=two_bar_c(A[ic], theta), eta=eta)


if __name__ == "__main__":
    r = load_rank()
    print("rank", r["r_low"], r["r_full"], r["s_low"][:5], r["s_full"][[0, -1]])
    e = estimator_errors()
    print("hut", e["hut"], "had", e["had"])
    f = form_example()
    print("beta", f["beta"], "pf_form", f["pf_form"], "pf_exact", f["pf_exact"], "mc final", f["mc_p"][-1])
    print("path", f["path"][:5])
    t = two_bar_risk()
    print("a_mean", t["a_mean"], "a_cvar", t["a_cvar"])
    for k in ("c_mean", "c_cvar"):
        print(k, t[k].mean(), cvar(t[k]))


def two_bar_pareto(N=200000, seed=4, kappas=np.linspace(0, 1, 41)):
    """Mean + kappa * std of the two-bar compliance over the same random load
    directions as two_bar_risk; the minimizer for each kappa traces the
    mean-std trade-off curve."""
    rng = np.random.default_rng(seed)
    theta = np.where(rng.uniform(size=N) < 0.85, rng.normal(-0.35, 0.15, N), rng.normal(0.6, 0.3, N))
    A = np.linspace(0.05, 0.95, 361)
    C = np.array([two_bar_c(a, theta) for a in A])
    mean, std = C.mean(1), C.std(1)
    best = np.array([int(np.argmin(mean + k * std)) for k in kappas])
    return dict(A=A, mean=mean, std=std, kappas=kappas, a_opt=A[best], m_opt=mean[best], s_opt=std[best])
