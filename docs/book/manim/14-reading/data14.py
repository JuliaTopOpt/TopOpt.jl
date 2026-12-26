"""SIMP runs (TopOpt.jl with the 88-line OC update, topopt_simp.py) used by the Chapter 32 figures.

The runs take a few minutes, so results are cached in
$TOPO_OPT_CACHE (default: the system temp directory).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topopt_simp import cantilever_bc  # noqa: E402
from topopt_simp import grayness, simp  # noqa: E402

CACHE = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-14-reading.npz"


def mnd(x):
    """Sigmund's measure of non-discreteness, 4 mean(x(1 - x))."""
    return float(4 * np.mean(x * (1 - x)))


def _compute():
    out = {}
    for nx, ny in [(60, 20), (120, 40), (240, 80)]:
        f = nx / 60
        for tag, r in [("elem", 2.0), ("phys", 2.0 * f)]:
            if nx == 60 and tag == "phys":
                continue
            s, c = simp(nx, ny, 0.5, 3.0, r, bc=cantilever_bc, maxit=200, record_every=1000, tol=0.005)
            out[f"{nx}_{tag}"] = s[-1][1]
            out[f"{nx}_{tag}_c"] = np.array(c)
    nx, ny = 120, 40
    s, c, info = simp(nx, ny, 0.5, 3.0, 3.0, bc=cantilever_bc, maxit=300, record_every=1, tol=0.005, return_info=True)
    out["good"] = s[-1][1]
    out["good_c"] = np.array(c)
    out["good_g"] = np.array([grayness(x) for _, x in s])
    out["good_m"] = np.array([mnd(x) for _, x in s])
    out["good_raw"] = info["x"].reshape(nx, ny).T
    for tag, kw in [
        ("nofilt", dict(penal=3.0, rmin=1.0, filt="none")),
        ("p1", dict(penal=1.0, rmin=3.0)),
        ("blur", dict(penal=3.0, rmin=12.0)),
    ]:
        s, c = simp(nx, ny, 0.5, bc=cantilever_bc, maxit=300, record_every=1000, tol=0.005, **kw)
        out[tag] = s[-1][1]
        out[tag + "_c"] = np.array(c)
    X, Y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    for tag in ["rand", "holes"]:
        if tag == "rand":
            rng = np.random.default_rng(1)
            x0 = np.clip(0.5 + 0.3 * rng.standard_normal(nx * ny), 0.05, 1)
        else:
            x0 = np.ones((nx, ny))
            for cx in [20, 50, 80, 110]:
                for cy in [10, 30]:
                    x0[(X - cx) ** 2 + (Y - cy) ** 2 < 81] = 0.05
            x0 = x0.ravel()
        x0 = np.clip(x0 * 0.5 / x0.mean(), 0, 1)
        s, c = simp(nx, ny, 0.5, 3.0, 3.0, bc=cantilever_bc, maxit=300, record_every=1000, tol=0.005, x0=x0)
        out[tag] = s[-1][1]
        out[tag + "_c"] = np.array(c)
    return out


def load():
    if CACHE.exists():
        return dict(np.load(CACHE))
    out = _compute()
    np.savez(CACHE, **out)
    return out
