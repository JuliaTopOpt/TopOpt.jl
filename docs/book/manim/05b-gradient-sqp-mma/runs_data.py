"""Load the TopOpt.jl optimizer runs stored in data/ (produced by data/runs1.jl).

Problem: 60 x 20 PointLoadCantilever, E = 1, nu = 0.3, density filter rmin = 2,
SIMP p = 3, xmin = 1e-3, volume fraction 0.4, start x = 0.4 everywhere.
"""
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent / "data"


def run(name):
    """Return dict with arrays k, c (true compliance of each iterate), vol, change."""
    a = np.loadtxt(D / f"run_{name}_x.csv", delimiter=",", skiprows=1)
    return dict(k=a[:, 0], c=a[:, 1], vol=a[:, 2], meansig=a[:, 3], change=a[:, 4])


def raw(name):
    a = np.loadtxt(D / f"run_{name}.csv", delimiter=",", skiprows=1)
    return dict(k=a[:, 0], f=a[:, 1], g=a[:, 2], kkt=a[:, 3], infeas=a[:, 4])


def snap(name, it, nelx=60, nely=20):
    v = np.loadtxt(D / f"snap_{name}_{it}.txt")
    return v.reshape(nely, nelx)[::-1]  # Ferrite cell order: x fastest, rows from the bottom
