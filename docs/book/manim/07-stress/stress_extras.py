"""Extra data for Chapter 22 figures.

* ``gray_line``: relaxed and microscopic stress along a grid line that crosses
  the gray boundary of the TopOpt.jl stress design (julia_out/stress.txt).
"""
from __future__ import annotations

import numpy as np
from stress_data import load_julia, to_grid


def gray_line(q=0.5, half=9):
    d = load_julia("stress")
    rho, micro, slim = d["rho"], d["micro"], d["slim"]
    gray = (rho > 0.2) & (rho < 0.8)
    e = int(np.argmax(np.where(gray, micro, -1)))
    row = np.where(np.abs(d["cy"] - d["cy"][e]) < 1e-6)[0]
    row = row[np.argsort(d["cx"][row])]
    k = int(np.where(row == e)[0][0])
    sel = row[max(0, k - half):k + half + 1]
    rhof = np.maximum(rho, 1e-3)
    return dict(x=d["cx"][sel], y=float(d["cy"][e]), rho=rho[sel], micro=micro[sel] / slim,
                rel=rhof[sel] ** q * micro[sel] / slim, rel_jl=d["rel"][sel] / slim, xe=float(d["cx"][e]),
                img=to_grid(d, "rho"))


if __name__ == "__main__":
    g = gray_line()
    print("line y", g["y"], "xe", g["xe"])
    for a, b, c, d_, e in zip(g["x"], g["rho"], g["micro"], g["rel"], g["rel_jl"]):
        print(f"{a:5.1f} rho={b:.3f} micro={c:.3f} rel={d_:.3f} rel_jl={e:.3f}")
