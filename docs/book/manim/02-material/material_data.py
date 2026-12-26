"""Computed data for the Chapter "From Density to Stiffness" figures.

The SIMP runs use TopOpt.jl with the 88-line OC update (``manim/topopt_simp.py``;
plane stress, Q4, penalty-first floor ``E = emin + P(rho) (1 - emin)``), also
for the projected penalty ``ProjectedPenaltyFun``; the compliance curves of
fixed designs use TopOpt.jl solves (``topopt_simp.compliance``), and the
weak-design sweep comes from ``weak_sweep.jl`` (julia_out/weak.json); the rest
is closed-form. Run this file
directly to print the numbers quoted in the chapter text and captions.

Set TOPOPT_BOOK_CACHE=/some/dir to cache the expensive runs between renders.
"""

from __future__ import annotations

import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import topopt_simp  # noqa: E402


def _cached(name, fn):
    d = os.environ.get("TOPOPT_BOOK_CACHE")
    if not d:
        return fn()
    path = Path(d) / f"material_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    val = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(val))
    return val


# ---------------------------------------------------------------------------
# Hashin-Shtrikman upper bounds (2D, solid + void)
# ---------------------------------------------------------------------------


def hs_bounds(rho, nu=1 / 3):
    """2D HS upper bounds on bulk and shear modulus, relative to the solid.

    For a porous isotropic material with solid fraction rho (Bendsoe & Sigmund
    1999): kappa <= rho k mu / ((1-rho) k + mu),
    mu <= rho k mu / (2 (k + mu) - rho (k + 2 mu)) * (1/mu) * mu.
    Plane stress, E = 1.
    """
    k = 1 / (2 * (1 - nu))
    m = 1 / (2 * (1 + nu))
    rho = np.asarray(rho, float)
    kap = rho * k * m / ((1 - rho) * k + m)
    mu = rho * k * m / (2 * (k + m) - rho * (k + 2 * m))
    return kap / k, mu / m


def p_star(nu):
    return max(2 / (1 - nu), 4 / (1 + nu))


# ---------------------------------------------------------------------------
# Shadow node, floating island, hinged island
# ---------------------------------------------------------------------------

WEAK_NELX, WEAK_NELY = 24, 12


def weak_sweep():
    """Compliance and displacement field of each weak design versus x_min,
    computed with TopOpt.jl by weak_sweep.jl (julia_out/weak.json): a solid
    plate with the load inside a 2 x 2 void hole ("shadow"), a 4 x 4 island in a
    void moat ("island"), and the island joined to the plate by a one-node hinge
    ("hinge"). Nodes use the 88-line numbering."""
    import json
    d = json.loads((Path(__file__).resolve().parent / "julia_out" / "weak.json").read_text())
    res = {name: dict(x=np.array(r["x"]), node=int(r["node"]), c=np.array(r["c"]), u=np.array(r["u"]))
           for name, r in d["res"].items()}
    return np.array(d["xmins"]), res


# ---------------------------------------------------------------------------
# Continuation designs, the envelope C*(p) and the penalization sweep
# ---------------------------------------------------------------------------

ENV_NELX, ENV_NELY = 90, 30
ENV_PS = [1.0, 1.5, 2.0, 2.5, 3.0]


def _env_designs():
    designs = []
    x = None
    for p in ENV_PS:
        _, comps, info = topopt_simp.simp(ENV_NELX, ENV_NELY, volfrac=0.5, penal=p, rmin=1.5,
                                     maxit=500, x0=x, return_info=True, emin=1e-3)
        x = info["x"]
        designs.append(dict(p=p, xphys=info["xPhys"].copy(), c=comps[-1], it=len(comps)))
    return designs


def env_designs():
    return _cached("env_designs", _env_designs)


def _env_curves(pgrid):
    designs = env_designs()
    C, CE = topopt_simp.compliance([d["xphys"] for d in designs], ENV_NELX, ENV_NELY,
                                   [topopt_simp.penalty_spec("power", p) for p in pgrid], emin=1e-3)
    curves = []
    for j, d in enumerate(designs):
        r = np.maximum(d["xphys"], 1e-300)
        dcdp = [float(((1 - 1e-3) * r ** p * (-np.log(r)) * CE[i, j]).sum()) for i, p in enumerate(pgrid)]
        curves.append(dict(p=d["p"], c=C[:, j].copy(), dcdp=np.array(dcdp)))
    return curves


def env_curves(pgrid=None):
    if pgrid is None:
        pgrid = np.round(np.linspace(1.0, 4.0, 61), 4)
    key = f"env_curves_{len(pgrid)}_{pgrid[0]}_{pgrid[-1]}"
    return np.asarray(pgrid), _cached(key, lambda: _env_curves(pgrid))


# ---------------------------------------------------------------------------
# Grayness on a real run
# ---------------------------------------------------------------------------


def _gray_runs():
    snaps, comps, info = topopt_simp.simp(90, 30, volfrac=0.5, penal=3.0, rmin=1.5, maxit=200,
                                     return_info=True, emin=1e-3)
    g_fixed = [(it, topopt_simp.grayness(xp)) for it, xp in snaps]
    # continuation p = 1 -> 3 for the comparison curve
    g_cont, x, it0 = [], None, 0
    for p in ENV_PS:
        s, cm, x = topopt_simp.simp(90, 30, volfrac=0.5, penal=p, rmin=1.5, maxit=40, x0=x,
                               return_x=True, emin=1e-3)
        g_cont += [(it0 + it, topopt_simp.grayness(xp)) for it, xp in s]
        it0 += len(cm)
    final = snaps[-1][1]
    return dict(final=final, raw=info["x"].reshape(90, 30).T.copy(), g_fixed=g_fixed,
                g_cont=g_cont, c=comps[-1])


def gray_runs():
    return _cached("gray_runs", _gray_runs)


# ---------------------------------------------------------------------------
# ProjectedPenaltyFun trap: stiffness reads P(Pi(rho)), volume reads rho
# ---------------------------------------------------------------------------


def heaviside(x, beta):
    """TopOpt.jl HeavisideProjectionFun: 1 - exp(-beta x) + x exp(-beta)."""
    return 1 - np.exp(-beta * x) + x * np.exp(-beta)


def simp_interp(nelx, nely, penalty, g, volfrac=0.5, rmin=1.5, maxit=300, emin=1e-3, tol=0.01):
    """88-line OC (TopOpt.jl) with stiffness emin + (1-emin) P(rho_tilde) and volume mean(rho_tilde).

    penalty: a topopt_simp.penalty_spec; g: the same law in NumPy, for the stiffness field.
    """
    snaps, comps = topopt_simp.simp(nelx, nely, volfrac=volfrac, rmin=rmin, maxit=maxit,
                                    record_every=maxit, emin=emin, tol=tol, penalty=penalty,
                                    min_it=10)
    xt = snaps[-1][1]
    return dict(xt=xt, c=comps[-1], it=len(comps), stiff=g(xt))


def projected_penalty_trap():
    def run():
        p, beta = 3.0, 10.0
        trap = simp_interp(90, 30, topopt_simp.penalty_spec("projected_heaviside", p, beta),
                           lambda r: heaviside(r, beta) ** p)
        plain = simp_interp(90, 30, topopt_simp.penalty_spec("power", p), lambda r: r ** p)
        return dict(trap=trap, plain=plain)
    return _cached("projected_penalty_trap", run)


if __name__ == "__main__":
    for nu in (0.2, 0.3, 1 / 3, 0.4):
        print(f"p*({nu:.3f}) = {p_star(nu):.3f}")
    r = np.linspace(0.01, 1, 400)
    k, m = hs_bounds(r)
    for p in (1, 2, 3, 4):
        ok = np.all(r ** p <= k + 1e-12) and np.all(r ** p <= m + 1e-12)
        print("p", p, "below HS for all rho:", ok)
    xm, res = weak_sweep(np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5]))
    for name, d in res.items():
        print(name, "c:", ", ".join(f"{c:.4g}" for c in d["c"]),
              "slope", np.polyfit(np.log10(xm[2:]), np.log10(d["c"][2:]), 1)[0])
    for d in env_designs():
        print("design p", d["p"], "c", round(d["c"], 3), "it", d["it"], "gray",
              round(topopt_simp.grayness(d["xphys"].reshape(90, 30).T), 3))
    pg, cur = env_curves()
    C = np.array([c["c"] for c in cur])
    for k_, d in enumerate(cur):
        i = int(np.argmin(np.abs(pg - d["p"])))
        print("p", d["p"], "own C", round(C[k_, i], 3), "min over family", round(C[:, i].min(), 3),
              "argmin", ENV_PS[int(np.argmin(C[:, i]))], "dC/dp", round(d["dcdp"][i], 3))
    tr = projected_penalty_trap()
    for k, d in tr.items():
        print(k, "c", round(d["c"], 2), "it", d["it"], "mean rho_tilde", round(d["xt"].mean(), 3),
              "gray(rho_tilde)", round(topopt_simp.grayness(d["xt"]), 3),
              "gray(stiffness field)", round(topopt_simp.grayness(d["stiff"]), 3))
    g = gray_runs()
    print("gray run: c", round(g["c"], 2), "final grayness", g["g_fixed"][-1], "cont final", g["g_cont"][-1])
