"""SIMP runs for the book figures, computed with TopOpt.jl (drop-in for simp88.simp).

`simp(...)` has the signature and return values of `simp88.simp`, but the run is
done by `topopt_simp.jl`: TopOpt.jl's plane-stress problem, direct solver,
filters and compliance gradient, with the 88-line optimality-criteria update.
Results are cached in `topopt_runs/` (keyed by the arguments), so each run
happens once; delete the directory to recompute.

Environment:
  TOPOPT_PROJECT  Julia project with TopOpt.jl (default: the repository root)
  JULIA_CMD       command used to start Julia (default: "julia"); may contain
                  a wrapper, e.g. "systemd-run --user --scope ... julia"
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE = HERE / "topopt_runs"


def cantilever_bc(nelx, nely):
    """Marker for PointLoadCantilever: left edge clamped, unit load at the middle of the right edge."""
    return "cantilever"


def halfmbb_bc(nelx, nely):
    """Marker for HalfMBB: symmetry on the left edge, roller at the bottom right, load at the top left."""
    return "halfmbb"


def _bc_name(bc):
    if isinstance(bc, str):
        return bc
    name = getattr(bc, "__name__", "")
    if name.startswith("cantilever"):
        return "cantilever"
    if name.startswith("halfmbb"):
        return "halfmbb"
    raise ValueError(f"unsupported boundary conditions {bc!r}")


def _run(job, script="topopt_simp.jl"):
    blob = json.dumps(job, sort_keys=True).encode()
    # SIMP keys stay as before (existing caches remain valid); other drivers
    # get the script name in the key.
    salt = b"" if script == "topopt_simp.jl" else script.encode()
    key = hashlib.sha1(salt + blob).hexdigest()[:16]
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{key}.json"
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            jf = Path(tmp) / "job.json"
            jf.write_text(blob.decode())
            cmd = shlex.split(os.environ.get("JULIA_CMD", "julia")) + [
                "--startup-file=no", f"--project={os.environ.get('TOPOPT_PROJECT', REPO)}",
                str(HERE / script), str(jf), str(Path(tmp) / "res.json")]
            subprocess.run(cmd, check=True)
            part = out.with_suffix(".part")  # write next to the target, then rename: never a half-written cache file
            part.write_text((Path(tmp) / "res.json").read_text())
            os.replace(part, out)
    return json.loads(out.read_text())


def simp(nelx, nely, volfrac=0.5, penal=3.0, rmin=1.5, bc=cantilever_bc,
         maxit=100, record_every=1, emin=1e-9, filt="density", tol=0.01,
         move=0.2, x0=None, return_x=False, return_info=False):
    """Run SIMP with TopOpt.jl and return (snapshots, compliances[, x or info]) like simp88.simp.

    snapshots: list of (iteration, xPhys as (nely, nelx) array, row 0 at the top).
    Element vectors (x0, info arrays) use the 88-line order e = ely + elx * nely.
    """
    job = dict(nelx=int(nelx), nely=int(nely), volfrac=float(volfrac), penal=float(penal),
               rmin=float(rmin), bc=_bc_name(bc), maxit=int(maxit), record_every=int(record_every),
               emin=float(emin), filt=str(filt), tol=float(tol), move=float(move),
               x0=None if x0 is None else [float(v) for v in np.asarray(x0, float).ravel()])
    r = _run(job)
    snaps = [(s["it"], np.asarray(s["xPhys"]).reshape(nelx, nely).T.copy()) for s in r["snaps"]]
    comps = list(r["comps"])
    if return_info:
        info = {k: np.asarray(r[k], float) for k in ("x", "xPhys", "ce", "dc")}
        info["lam"] = float(r["lam"])
        return snaps, comps, info
    if return_x:
        return snaps, comps, np.asarray(r["x"], float)
    return snaps, comps


def simp_projected(nelx, nely, volfrac=0.5, penal=3.0, rmin=2.5, bc=halfmbb_bc, betas=(1.0,),
                   eta=0.5, iters_per_beta=50, maxit=200, emin=1e-9, move=0.2, tol=0.01,
                   record_every=1):
    """SIMP with TopOpt.jl's density filter and ThresholdProjectionFun under a beta schedule.

    Returns the dict of filters_data.simp_proj: hist is a list of
    (iteration, beta, compliance, x, x_filtered, x_projected) with element
    vectors in the 88-line order.
    """
    job = dict(nelx=int(nelx), nely=int(nely), volfrac=float(volfrac), penal=float(penal),
               rmin=float(rmin), bc=_bc_name(bc), maxit=int(maxit), record_every=int(record_every),
               emin=float(emin), filt="density", tol=float(tol), move=float(move), x0=None,
               betas=[float(b) for b in betas], eta=float(eta), iters_per_beta=int(iters_per_beta))
    r = _run(job)
    arr = lambda v: np.asarray(v, float)
    hist = [(h["it"], h["beta"], h["c"], arr(h["x"]), arr(h["xt"]), arr(h["xp"])) for h in r["hist"]]
    return dict(hist=hist, comps=list(r["comps"]), x=arr(r["x"]), xt=arr(r["xt"]), xp=arr(r["xp"]),
                beta=r["beta"])


def grayness(xphys, lo=0.1, hi=0.9):
    """Fraction of elements with lo < density < hi."""
    x = np.asarray(xphys)
    return float(((x > lo) & (x < hi)).mean())
