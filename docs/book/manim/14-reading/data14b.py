"""Extra computed runs for the Chapter 32 figures (TopOpt.jl with the 88-line OC update, topopt_simp.py).

* local-minima gallery: half-MBB from six starts/schedules;
* OC update with a healthy and an over-aggressive step (oscillating history),
  with the damping exponent of the update changed (`oc_run`);
* compliance of given designs and the adjoint-vs-finite-difference gradient
  check, both with TopOpt.jl (`topopt_simp.compliance`, `topopt_simp.gradcheck`).

Results are cached in $TOPO_OPT_CACHE (default: the system temp directory).
The TopOpt.jl runs used by the same figures are read from text files written
by ``ladder.jl``/``extra.jl`` (see ``TOPOPT_RUNS`` below).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import topopt_simp  # noqa: E402
from topopt_simp import cantilever_bc, halfmbb_bc, simp  # noqa: E402

CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-b.npz"
TOPOPT_RUNS = Path(os.environ.get("TOPOPT_RUNS", Path(__file__).resolve().parents[1] / "15-examples" / "runs"))


def oc_run(nelx, nely, move, eta, maxit=60, rmin=2.0, penal=3.0, vf=0.5):
    """OC with a configurable move limit and damping exponent eta (the 88-line code uses 0.2 and 0.5).

    Runs all maxit iterations; returns the compliance and max design change per iteration.
    """
    _, comps, info = simp(nelx, nely, volfrac=vf, penal=penal, rmin=rmin, bc=cantilever_bc,
                          maxit=maxit, record_every=maxit, tol=-1.0, move=move, oc_exponent=eta,
                          return_info=True)
    return np.array(comps), info["changes"]


def _compute():
    out = {}
    nx, ny = 120, 40
    common = dict(volfrac=0.5, rmin=3.0, bc=halfmbb_bc, record_every=1000, tol=0.005)
    s, c = simp(nx, ny, penal=3.0, maxit=300, **common)
    out["mbb_uniform"], out["mbb_uniform_c"] = s[-1][1], np.array(c)
    for seed in (1, 2):
        rng = np.random.default_rng(seed)
        x0 = np.clip(0.5 + 0.3 * rng.standard_normal(nx * ny), 0.05, 1)
        x0 = np.clip(x0 * 0.5 / x0.mean(), 0, 1)
        s, c = simp(nx, ny, penal=3.0, maxit=300, x0=x0, **common)
        out[f"mbb_rand{seed}"], out[f"mbb_rand{seed}_c"] = s[-1][1], np.array(c)
    X, Y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    x0 = np.ones((nx, ny))
    for cx in [15, 45, 75, 105]:
        for cy in [10, 30]:
            x0[(X - cx) ** 2 + (Y - cy) ** 2 < 64] = 0.05
    x0 = np.clip(x0.ravel() * 0.5 / x0.mean(), 0, 1)
    s, c = simp(nx, ny, penal=3.0, maxit=300, x0=x0, **common)
    out["mbb_holes"], out["mbb_holes_c"] = s[-1][1], np.array(c)
    x = None
    allc = []
    for p in (1.0, 1.5, 2.0, 2.5, 3.0):
        s, c, x = simp(nx, ny, penal=p, maxit=100, x0=x, return_x=True, **common)
        allc += list(c)
    out["mbb_cont"], out["mbb_cont_c"], out["mbb_cont_all"] = s[-1][1], np.array(c), np.array(allc)
    s, c = simp(nx, ny, penal=3.0, maxit=300, move=0.05, **common)
    out["mbb_move"], out["mbb_move_c"] = s[-1][1], np.array(c)
    for tag, mv, eta in [("oc_ok", 0.2, 0.5), ("oc_osc", 1.0, 2.0)]:
        c, ch = oc_run(60, 20, mv, eta)
        out[tag + "_c"], out[tag + "_chg"] = c, ch
    return out


def load():
    if CACHE.exists():
        return dict(np.load(CACHE))
    out = _compute()
    np.savez(CACHE, **out)
    return out


def phys_compliance(xP, penal=3.0, emin=1e-9):
    """Compliance of a given physical density field (nely, nelx) on the cantilever, no filter."""
    nely, nelx = xP.shape
    C, _ = topopt_simp.compliance([np.asarray(xP).T.ravel()], nelx, nely,
                                  [topopt_simp.penalty_spec("power", penal)], emin=emin)
    return float(C[0, 0])


MESH_CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-mesh.npz"


def mesh_check():
    """Reference settings (r = 3h on 120 x 40) on 60 x 20 (r = 1.5h) and 240 x 80 (r = 6h)."""
    if MESH_CACHE.exists():
        return dict(np.load(MESH_CACHE))
    out = {}
    for nx, ny, r in [(60, 20, 1.5), (240, 80, 6.0)]:
        s, c = simp(nx, ny, 0.5, 3.0, r, bc=cantilever_bc, maxit=300, record_every=1000, tol=0.005)
        out[f"m{nx}"], out[f"m{nx}_c"] = s[-1][1], np.array(c)
    np.savez(MESH_CACHE, **out)
    return out


GRAD_CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading-grad.npz"


def gradcheck(x, nelx=120, nely=40, rmin=3.0, penal=3.0, emin=1e-9, seed=0):
    """Adjoint gradient (TopOpt.jl + Zygote) vs finite differences of c(P x) along a random unit direction."""
    if GRAD_CACHE.exists():
        return dict(np.load(GRAD_CACHE))
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(x.size)
    d /= np.linalg.norm(d)
    hs = 10.0 ** -np.arange(1, 10.01, 0.5)
    r = topopt_simp.gradcheck(x, d, hs, nelx, nely, rmin, penal=penal, emin=emin)
    c0, gd = r["c0"], r["gd"]
    cen = np.abs((r["cplus"] - r["cminus"]) / (2 * hs) - gd) / abs(gd)
    fwd = np.abs((r["cplus"] - c0) / hs - gd) / abs(gd)
    out = dict(h=hs, central=cen, forward=fwd, c0=c0, gd=gd)
    np.savez(GRAD_CACHE, **out)
    return out


if __name__ == "__main__":
    d = load()
    for k, v in d.items():
        if k.endswith("_c"):
            print(k, len(v), round(float(v[-1]), 2))
