"""Shadow-price check and C*(V*) curve: TopOpt.jl runs with the 88-line OC update."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simp88
import topopt_simp  # noqa: E402

def run(nelx=90, nely=30, vols=(0.3, 0.35, 0.4, 0.41, 0.45, 0.5, 0.55, 0.6)):
    out = {}
    x0 = None
    for v in vols:
        snaps, comps, info = topopt_simp.simp(nelx, nely, volfrac=v, maxit=400, tol=0.001, return_info=True)
        x0 = info["x"]
        out[v] = dict(c=comps[-1], lam=info["lam"], N=nelx * nely, iters=len(comps))
        print(v, comps[-1], info["lam"] * nelx * nely, len(comps), flush=True)
    return out

if __name__ == "__main__":
    o = run()
    json.dump({str(k): v for k, v in o.items()}, open(Path(__file__).resolve().parent / "shadow.json", "w"))
