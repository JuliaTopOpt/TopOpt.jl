"""BESO runs for the Chapter 05f figures, computed with TopOpt.jl.

The run is done by ``manim/topopt_beso.jl``: the loop of TopOpt.BESO
(src/Algorithms/beso.jl) with TopOpt.jl's problem, solver, SensFilterFun and
filtered compliance sensitivity, written out so that every iteration is
recorded and sensitivity averaging can be switched off. With averaging on, the
driver checks its result against TopOpt.BESO itself.

Per iteration: compliance sensitivities of the current 0/1 topology with
penalty p and stiffness floor xmin, the BESO mesh-independence filter,
averaging with the previous iteration's sensitivities, the temporary volume
V <- max(V (1 - er), V_target), bisection on the threshold, and the stopping
test on the last k objective values (older half vs newer half).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from topopt_simp import _run  # noqa: E402


def beso(nelx=80, nely=40, V=0.5, er=0.02, rmin=3.0, p=3.0, xmin=1e-3, k=10, tol=1e-4, maxiter=200, average=True):
    job = dict(nelx=int(nelx), nely=int(nely), V=float(V), er=float(er), rmin=float(rmin), p=float(p),
               xmin=float(xmin), k=int(k), tol=float(tol), maxiter=int(maxiter), average=bool(average))
    r = _run(job, script="topopt_beso.jl")
    frames = np.array([np.asarray(f).reshape(nelx, nely).T for f in r["frames"]])
    return dict(frames=frames, comps=np.asarray(r["comps"]), vols=np.asarray(r["vols"]),
                cfinal=float(r["cfinal"]), iters=int(r["iters"]), change=float(r["change"]),
                raws=np.asarray(r["raws"]), avgs=np.asarray(r["avgs"]), ths=np.asarray(r["ths"]))


def averaging_study(path=None):
    """Run the loop with and without sensitivity averaging; cache to an npz file."""
    path = Path(path or Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-05f-beso-avg.npz")
    if path.exists():
        return dict(np.load(path))
    out = {}
    for tag, avg in (("on", True), ("off", False)):
        r = beso(average=avg)
        for key in ("frames", "comps", "vols", "raws", "avgs", "ths"):
            out[f"{key}_{tag}"] = r[key]
        out[f"cfinal_{tag}"] = r["cfinal"]; out[f"iters_{tag}"] = r["iters"]
    np.savez_compressed(path, **out)
    return out


def cached():
    path = Path(os.environ.get("TOPO_OPT_CACHE", tempfile.gettempdir())) / "topopt-book-05f-beso.npz"
    if path.exists():
        return dict(np.load(path))
    r = beso()
    np.savez(path, **r)
    return r


if __name__ == "__main__":
    r = beso()
    print("iters", r["iters"], "final c", r["cfinal"], "vol", r["vols"][-1], "change", r["change"])
    print("c at volume reached:", r["comps"][np.argmax(r["vols"] <= 0.5 + 1e-9)], "iter", np.argmax(r["vols"] <= 0.5 + 1e-9) + 1)
