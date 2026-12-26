"""Data for the Sensitivities figures.

The finite-element results (adjoint field, self-weight split, low-rank loads,
Hutchinson probes) are computed with TopOpt.jl by ``sens_topopt.jl`` and read
from julia_out/; the energy history uses TopOpt.jl SIMP runs and element
energies through ``topopt_simp``. The gradient timings in gradcost.json come
from ``gradient_cost.jl``. Element arrays are (nely, nelx) with row 0 at the
top.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import topopt_simp  # noqa: E402

# ------------------------------------------------- TopOpt.jl results (JSON)
JULIA_OUT = Path(__file__).resolve().parent / "julia_out"


def _load(name):
    import json
    return json.loads((JULIA_OUT / name).read_text())


def adjoint_meaning():
    """Energies of u and of the adjoint λ, and dJ/dρ (sens_topopt.jl)."""
    d = _load("adjoint.json")
    for k in ("eu", "el", "sens"):
        d[k] = np.array(d[k])
    return d


def selfweight_split():
    """Stiffness and load terms of the self-weight sensitivity (sens_topopt.jl)."""
    d = _load("selfweight.json")
    for k in ("stiff", "load", "net"):
        d[k] = np.array(d[k])
    return d


def lowrank_loads():
    d = _load("lowrank.json")
    for k in ("S", "c_exact", "c_svd"):
        d[k] = np.array(d[k])
    return d


def hutchinson():
    d = _load("hutchinson.json")
    for v in d["est"].values():
        for k in ("single", "running"):
            v[k] = np.array(v[k])
    d["sigma"] = {k: v["sigma"] for k, v in d["est"].items()}
    d["maps"] = {int(k): np.array(v) for k, v in d["maps"].items()}
    d["exact_map"] = np.array(d["exact_map"])
    d["c"] = np.array(d["c"])
    return d


# ---------------------------------------------------------------- energy history
def energy_history(nelx=60, nely=30, its=(10, 30), volfrac=0.5, maxit=200):
    """SIMP snapshots and their sensitivity fields g'(ρ) u_eᵀK_e⁰u_e, all from TopOpt.jl."""
    snaps, comps, info = topopt_simp.simp(nelx, nely, volfrac=volfrac, maxit=maxit, tol=0.005,
                                          record_every=1, return_info=True)
    want = list(its) + [snaps[-1][0]]
    pick = [(0, np.full((nely, nelx), volfrac))] + [(it, xg) for it, xg in snaps if it in want]
    fields = [xg.T.ravel() for _, xg in pick]                    # 88-line element order
    C, CE = topopt_simp.compliance(fields, nelx, nely, [topopt_simp.penalty_spec("power", 3.0)])
    dg = lambda x: 3.0 * (1 - 1e-9) * x ** 2
    out = [(it, xg, (dg(f) * CE[0][k]).reshape(nelx, nely).T, float(C[0][k]))
           for k, ((it, xg), f) in enumerate(zip(pick, fields))]
    return out, info
