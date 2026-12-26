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


def cantilever_grid_bc(nelx, nely):
    """Marker for a clamped-left cantilever with the unit load at the right-edge node
    nely // 2 below the top (simp88.cantilever_bc); any nely."""
    return "cantilever_grid"


def _bc_name(bc):
    if isinstance(bc, str):
        return bc
    name = getattr(bc, "__name__", "")
    if name.startswith("cantilever_grid"):
        return "cantilever_grid"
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
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:  # not /tmp: the results can be large
            jf = Path(tmp) / "job.json"
            jf.write_text(blob.decode())
            cmd = shlex.split(os.environ.get("JULIA_CMD", "julia")) + [
                "--startup-file=no", f"--project={os.environ.get('TOPOPT_PROJECT', REPO)}",
                str(HERE / script), str(jf), str(Path(tmp) / "res.json")]
            subprocess.run(cmd, check=True)
            res = (Path(tmp) / "res.json").read_text()
            json.loads(res)  # refuse to cache a truncated result (e.g. from a full disk)
            part = out.with_suffix(f".{os.getpid()}.part")  # write next to the target, then rename
            part.write_text(res)
            os.replace(part, out)
    return json.loads(out.read_text())


def simp(nelx, nely, volfrac=0.5, penal=3.0, rmin=1.5, bc=cantilever_bc,
         maxit=100, record_every=1, emin=1e-9, filt="density", tol=0.01,
         move=0.2, x0=None, return_x=False, return_info=False, penalty=None,
         oc_exponent=0.5, min_it=5, kernel="two_stage", scheme="plain"):
    """Run SIMP with TopOpt.jl and return (snapshots, compliances[, x or info]) like simp88.simp.

    snapshots: list of (iteration, xPhys as (nely, nelx) array, row 0 at the top).
    Element vectors (x0, info arrays) use the 88-line order e = ely + elx * nely.
    penalty: None (PowerPenaltyFun(penal)) or a dict, see `penalty_spec`.
    oc_exponent: damping exponent of the OC update (0.5 in the 88-line code).
    min_it: iterations before the change test may stop the run.
    kernel: filter kernel ("two_stage", "cone", "gaussian", "constant", "helmholtz").
    scheme: sensitivity-filter scheme ("plain", "sigmund", "sigmund_volume", "borrvall").
    info (return_info) also holds "changes", the max design change per iteration.
    """
    job = dict(nelx=int(nelx), nely=int(nely), volfrac=float(volfrac), penal=float(penal),
               rmin=float(rmin), bc=_bc_name(bc), maxit=int(maxit), record_every=int(record_every),
               emin=float(emin), filt=str(filt), tol=float(tol), move=float(move),
               x0=None if x0 is None else [float(v) for v in np.asarray(x0, float).ravel()])
    # optional keys only when set, so the cache keys of default runs do not change
    if penalty is not None:
        job["penalty"] = penalty
    if oc_exponent != 0.5:
        job["oc_exponent"] = float(oc_exponent)
    if min_it != 5:
        job["min_it"] = int(min_it)
    if kernel != "two_stage":
        job["kernel"] = str(kernel)
    if scheme != "plain":
        job["scheme"] = str(scheme)
    r = _run(job)
    snaps = [(s["it"], np.asarray(s["xPhys"]).reshape(nelx, nely).T.copy()) for s in r["snaps"]]
    comps = list(r["comps"])
    if return_info:
        info = {k: np.asarray(r[k], float) for k in ("x", "xPhys", "ce", "dc")}
        info["lam"] = float(r["lam"])
        info["changes"] = np.asarray(r.get("changes", []), float)
        return snaps, comps, info
    if return_x:
        return snaps, comps, np.asarray(r["x"], float)
    return snaps, comps


def penalty_spec(kind, p, beta=None):
    """Penalty for `simp`/`compliance`: "power" (PowerPenaltyFun(p)), "rational"
    (RationalPenaltyFun(p), i.e. RAMP with q = p) or "projected_heaviside"
    (ProjectedPenaltyFun(PowerPenaltyFun(p), HeavisideProjectionFun(beta)))."""
    spec = dict(kind=str(kind), p=float(p))
    if beta is not None:
        spec["beta"] = float(beta)
    return spec


def _vec(v):
    return [float(t) for t in np.asarray(v, float).ravel()]


def compliance(fields, nelx, nely, penalties, emin=1e-9, bc=cantilever_bc):
    """Compliance of each physical density field (88-line element order, no filter)
    under each penalty spec (see `penalty_spec`), in one Julia run.

    Returns (C, CE): C[i, j] is the compliance of field j under penalty i and
    CE[i, j] its solid element energies u_e^T K_e^0 u_e.
    """
    job = dict(mode="compliance", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=float(emin),
               penalties=list(penalties), fields=[_vec(f) for f in fields])
    r = _run(job, script="topopt_eval.jl")
    return np.asarray(r["comps"], float), np.asarray(r["ce"], float)


def filter_columns(nelx, nely, rmin, kernels, elements, bc=cantilever_bc):
    """Filtered field of a single solid element (a column of TopOpt.jl's P) for each kernel.

    elements are 0-based indices in the 88-line order; returns {kernel: [field, ...]}.
    """
    job = dict(mode="filter_columns", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=1e-9,
               rmin=float(rmin), kernels=[str(k) for k in kernels], elements=[int(e) for e in elements])
    r = _run(job, script="topopt_eval.jl")
    return {k: [np.asarray(c, float) for c in v] for k, v in r["columns"].items()}


def filter_matrix(nelx, nely, rmin, kernel="two_stage", bc=cantilever_bc):
    """TopOpt.jl's density-filter matrix P (scipy CSR, 88-line element order),
    the operator topopt_simp.simp uses for filt="density"."""
    import scipy.sparse as sp
    job = dict(mode="filter_matrix", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=1e-9,
               rmin=float(rmin), kernel=str(kernel))
    r = _run(job, script="topopt_eval.jl")
    n = int(r["n"])
    return sp.csr_matrix((np.asarray(r["vals"], float), (np.asarray(r["rows"], int), np.asarray(r["cols"], int))),
                         shape=(n, n))


def stiffness(x, nelx, nely, emin=1e-9, penal=3.0, bc=cantilever_bc):
    """TopOpt.jl's stiffness matrix K (scipy CSC) and load vector f of the
    density field x ((nely, nelx) array, row 0 at the top), restricted to the
    free DOFs, which keep the 88-line DOF order."""
    import scipy.sparse as sp
    job = dict(mode="stiffness", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=float(emin),
               penal=float(penal), x=_vec(np.asarray(x, float).ravel(order="F")))
    r = _run(job, script="topopt_eval.jl")
    n = int(r["n"])
    K = sp.csc_matrix((np.asarray(r["vals"], float), (np.asarray(r["rows"], int), np.asarray(r["cols"], int))),
                      shape=(n, n))
    return K, np.asarray(r["f"], float)


def stresses(x, nelx, nely, emin=1e-9, penal=3.0, bc=cantilever_bc):
    """Element-average stresses (TopOpt.jl StressTensorFun, solid constitutive
    law) of the density field x ((nely, nelx) array, row 0 at the top). Returns
    (sig, c): sig[..., k] = (σxx, σyy, σxy) as (nely, nelx) arrays, row 0 at the
    top, and the compliance c."""
    job = dict(mode="stresses", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=float(emin),
               penal=float(penal), x=_vec(np.asarray(x, float).ravel(order="F")))
    r = _run(job, script="topopt_eval.jl")
    sig = np.stack([np.asarray(r[k], float).reshape((nely, nelx), order="F") for k in ("sxx", "syy", "sxy")], -1)
    return sig, float(r["c"])


def gradcheck(x, d, hs, nelx, nely, rmin, penal=3.0, emin=1e-9, bc=cantilever_bc):
    """Adjoint gradient of c(P x) (TopOpt.jl + Zygote) and c(x ± h d) for each h.

    Returns dict(c0, gd = grad . d, grad, hs, cplus, cminus) as NumPy values.
    """
    job = dict(mode="gradcheck", nelx=int(nelx), nely=int(nely), bc=_bc_name(bc), emin=float(emin),
               penal=float(penal), rmin=float(rmin), x=_vec(x), d=_vec(d), hs=_vec(hs))
    r = _run(job, script="topopt_eval.jl")
    out = {k: np.asarray(r[k], float) for k in ("grad", "hs", "cplus", "cminus")}
    out.update(c0=float(r["c0"]), gd=float(r["gd"]))
    return out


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
