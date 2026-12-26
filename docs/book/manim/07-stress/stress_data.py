"""Computed data for the Chapter 22 (Stress Constraints) figures.

* ``three_bar_*``: the three-bar truss whose minimum-volume design is a
  *singular optimum* (feasible set with a degenerate spike), with the
  epsilon- and qp-relaxed feasible sets (closed-form stresses, NumPy);
* ``load_julia``: reads the L-bracket designs computed with TopOpt.jl by
  ``lbracket_stress.jl`` (same folder).

The finite-element stress fields (re-entrant corner under refinement, porous
cell, p-norm gradient split) are computed with TopOpt.jl by
``stress_fields.jl`` (results in julia_out/).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Three-bar truss with a singular optimum
# ---------------------------------------------------------------------------
# Free node at the origin, load P downward. Middle bar: vertical, length L.
# Side bars: at 45 degrees, length sqrt(2) L, equal areas A_s (symmetric
# design). The side bars have allowable stress s_lim, the middle bar (a weaker
# material) s_lim / 4. Units: P = s_lim = L = E = 1, so areas are in P/s_lim
# and the volume is A_m + 2 sqrt(2) A_s.
#
# Vertical stiffness k = A_m + A_s/sqrt(2); with s = 1/k (= E u / L):
#   middle stress  sigma_m = s,   side stress  sigma_s = s/2.
# Constraints (only for bars that exist):
#   middle: sigma_m <= 1/4  <=>  A_m + A_s/sqrt(2) >= 4
#   side:   sigma_s <= 1    <=>  A_m + A_s/sqrt(2) >= 1/2
RATIO = 0.25       # middle-bar allowable / side-bar allowable
A_REF = 6.0        # reference (maximum) area for the relaxation density rho = A / A_REF
SQ2 = np.sqrt(2.0)


def three_bar_volume(As, Am):
    return Am + 2 * SQ2 * As


def three_bar_feasible(As, Am, eps=0.0, q=None):
    """Boolean feasibility of (As, Am) arrays.

    eps > 0: epsilon-relaxed middle-bar constraint rho_m (sigma_m/limit - 1) <= eps;
    q given: qp-relaxed middle-bar stress rho_m^q sigma_m <= limit.
    The side-bar constraint is kept unrelaxed (it never causes trouble here).
    """
    As = np.asarray(As, float)
    Am = np.asarray(Am, float)
    k = Am + As / SQ2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(k > 0, 1.0 / k, np.inf)
    ratio_m = s / RATIO  # sigma_m / middle limit
    rho_m = Am / A_REF
    if q is not None:
        mid_ok = (rho_m ** q) * ratio_m <= 1.0
    elif eps > 0:
        mid_ok = rho_m * (ratio_m - 1.0) <= eps
    else:
        mid_ok = ratio_m <= 1.0
    mid_ok = np.where(Am <= 0, True, mid_ok)
    side_ok = (s / 2 <= 1.0) | (As <= 0)
    return (k > 0) & mid_ok & side_ok


def three_bar_optimum(eps=0.0, q=None, n=1201, amax=6.0):
    """Minimum volume over a fine grid (plus the axis Am = 0 exactly)."""
    a = np.linspace(0, amax, n)
    As, Am = np.meshgrid(a, a)
    feas = three_bar_feasible(As, Am, eps, q)
    V = np.where(feas, three_bar_volume(As, Am), np.inf)
    i = np.unravel_index(np.argmin(V), V.shape)
    return float(As[i]), float(Am[i]), float(V[i])


# ---------------------------------------------------------------------------
# TopOpt.jl L-bracket designs (written by lbracket_stress.jl)
# ---------------------------------------------------------------------------

JULIA_OUT = HERE / "julia_out"


def load_julia(name):
    a = np.loadtxt(JULIA_OUT / f"{name}.txt")
    with open(JULIA_OUT / f"{name}.txt") as fh:
        slim = float(fh.readline().split("sigma_lim=")[1])
    return dict(cx=a[:, 0], cy=a[:, 1], rho=a[:, 2], micro=a[:, 3], rel=a[:, 4], slim=slim)


def to_grid(d, key, n=50):
    """Scatter centroid data (unit elements) onto an n x n image (row 0 = top);
    cells outside the L are NaN."""
    img = np.full((n, n), np.nan)
    ix = np.floor(d["cx"]).astype(int)
    iy = np.floor(d["cy"]).astype(int)
    img[n - 1 - iy, ix] = d[key]
    return img


if __name__ == "__main__":
    for eps in (0.0, 0.02, 0.05, 0.1, 0.2):
        print("eps", eps, three_bar_optimum(eps))
    print("qp 0.5", three_bar_optimum(q=0.5))
