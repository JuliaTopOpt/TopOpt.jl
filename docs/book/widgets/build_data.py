"""Build the JSON data for the book's interactive widgets (widgets.html).

Every design is computed with the NumPy SIMP reference (manim/simp88.py) on a
60 x 30 cantilever with volume fraction 0.5. Densities are stored as 0-255
integers, row 0 at the top. Run from anywhere:

    python docs/book/widgets/build_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "manim"))
from simp88 import simp  # noqa: E402

NELX, NELY, VF = 60, 30, 0.5


def run(**kw):
    snaps, comps = simp(NELX, NELY, VF, maxit=kw.pop("maxit", 200), **kw)
    x = snaps[-1][1]
    return dict(
        rho=[int(round(255 * v)) for v in np.clip(x, 0, 1).ravel()],
        c=round(float(comps[-1]), 2),
        iters=len(comps),
        gray=round(float(((x > 0.1) & (x < 0.9)).mean()), 4),
    )


def main():
    meta = dict(nelx=NELX, nely=NELY, volfrac=VF, problem="cantilever, left edge clamped, unit load at mid-right")
    pen = {"meta": dict(meta, rmin=1.5, filter="density"), "cases": []}
    for p in (1.0, 1.5, 2.0, 3.0, 4.0):
        r = run(penal=p, rmin=1.5)
        pen["cases"].append(dict(p=p, **r))
        print("penalty", p, r["c"], r["gray"], r["iters"])
    (HERE / "penalty.json").write_text(json.dumps(pen, separators=(",", ":")))

    flt = {"meta": dict(meta, penal=3.0, filter="density"), "cases": []}
    for rmin in (1.0, 1.5, 2.0, 3.0, 4.5):
        r = run(penal=3.0, rmin=rmin)
        flt["cases"].append(dict(rmin=rmin, **r))
        print("rmin", rmin, r["c"], r["gray"], r["iters"])
    (HERE / "filter_radius.json").write_text(json.dumps(flt, separators=(",", ":")))

    r = run(penal=3.0, rmin=3.0)
    proj = {"meta": dict(meta, penal=3.0, rmin=3.0, filter="density",
                         note="filtered density of a converged SIMP run, before projection"), "base": r}
    (HERE / "projection.json").write_text(json.dumps(proj, separators=(",", ":")))
    print("projection base", r["c"], r["gray"])


if __name__ == "__main__":
    main()
