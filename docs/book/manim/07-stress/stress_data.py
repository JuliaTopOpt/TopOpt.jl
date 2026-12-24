"""Computed data for the Chapter 22 (Stress Constraints) figures.

Everything here is plain NumPy/SciPy:

* ``three_bar_*``: the three-bar truss whose minimum-volume design is a
  *singular optimum* (feasible set with a degenerate spike), with the
  epsilon- and qp-relaxed feasible sets;
* ``lbracket_solid``: a plane-strain Q4 model of the solid L-bracket used to
  measure the re-entrant-corner stress peak under mesh refinement;
* ``load_julia``: reads the L-bracket designs computed with TopOpt.jl by
  ``lbracket_stress.jl`` (same folder) and the p-norm sensitivity split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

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
# Plane-strain Q4 utilities (own numbering, y up)
# ---------------------------------------------------------------------------

def D_matrix(E=1.0, nu=0.3, planestress=False):
    if planestress:
        return E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])


def _B(xi, eta, h=1.0):
    # nodes CCW: (0,0), (1,0), (1,1), (0,1) on a square of side h
    dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                          [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]]) * (2 / h)
    B = np.zeros((3, 8))
    B[0, 0::2] = dN[0]
    B[1, 1::2] = dN[1]
    B[2, 0::2] = dN[1]
    B[2, 1::2] = dN[0]
    return B


def q4_stiffness(D, h=1.0):
    g = 1 / np.sqrt(3)
    K = np.zeros((8, 8))
    for xi in (-g, g):
        for eta in (-g, g):
            B = _B(xi, eta, h)
            K += B.T @ D @ B * (h * h / 4)
    return K


def von_mises(sig, nu=0.3, planestress=False):
    sx, sy, txy = sig[..., 0], sig[..., 1], sig[..., 2]
    sz = 0.0 if planestress else nu * (sx + sy)
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * txy ** 2)


class LMesh:
    """L-shaped domain of side `size` with the upper-right quadrant removed,
    meshed by n x n square elements (n even). Top edge of the left arm fixed;
    a downward total load F spread uniformly over the middle `load_frac` of the
    right edge of the lower arm (as `load_width` does in TopOpt.jl)."""

    def __init__(self, n, size=1.0, load_frac=0.2, nu=0.3, planestress=False):
        self.n, self.h, self.nu, self.ps = n, size / n, nu, planestress
        h = self.h
        keep = []
        for ey in range(n):
            for ex in range(n):
                if ex >= n // 2 and ey >= n // 2:
                    continue
                keep.append((ex, ey))
        self.elems = np.array(keep)
        nid = lambda i, j: j * (n + 1) + i
        en = np.array([[nid(ex, ey), nid(ex + 1, ey), nid(ex + 1, ey + 1), nid(ex, ey + 1)] for ex, ey in keep])
        used = np.unique(en)
        remap = -np.ones((n + 1) ** 2, int)
        remap[used] = np.arange(used.size)
        self.en = remap[en]
        self.nodes = np.array([[(u % (n + 1)) * h, (u // (n + 1)) * h] for u in used])
        self.edof = np.stack([2 * self.en, 2 * self.en + 1], axis=2).reshape(-1, 8)
        self.ndof = 2 * used.size
        self.D = D_matrix(1.0, nu, planestress)
        self.Ke = q4_stiffness(self.D, h)
        self.B0 = _B(0.0, 0.0, h)
        x, y = self.nodes[:, 0], self.nodes[:, 1]
        top = np.where((np.abs(y - size) < 1e-9) & (x <= size / 2 + 1e-9))[0]
        self.fixed = np.concatenate([2 * top, 2 * top + 1])
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        right = np.where(np.abs(x - size) < 1e-9)[0]
        yc = size / 4
        lo, hi = yc - load_frac * size / 4, yc + load_frac * size / 4
        sel = right[(y[right] >= lo - 1e-9) & (y[right] <= hi + 1e-9)]
        self.f = np.zeros(self.ndof)
        self.f[2 * sel + 1] = -1.0 / sel.size
        self.cent = self.nodes[self.en].mean(axis=1)
        iK = np.kron(self.edof, np.ones((8, 1), int)).ravel()
        jK = np.kron(self.edof, np.ones((1, 8), int)).ravel()
        self._ij = (iK, jK)

    def solve(self, Ee):
        sK = (self.Ke.ravel()[None] * Ee[:, None]).ravel()
        K = sp.coo_matrix((sK, self._ij), shape=(self.ndof,) * 2).tocsc()
        u = np.zeros(self.ndof)
        fr = self.free
        u[fr] = spla.spsolve(K[fr][:, fr], self.f[fr])
        return u, K

    def stresses(self, u):
        ue = u[self.edof]
        sig = (self.D @ self.B0 @ ue.T).T
        return sig, von_mises(sig, self.nu, self.ps)


def lbracket_solid(ns=(20, 40, 80, 160, 320)):
    """Peak von Mises stress of the solid L-bracket (unit size and load) under
    mesh refinement: overall peak (at the re-entrant corner) and the peak
    outside disks of radius 0.1 around the re-entrant corner, the load patch
    and the two ends of the clamped edge (also singular points)."""
    out = []
    for n in ns:
        m = LMesh(n)
        u, _ = m.solve(np.ones(len(m.en)))
        _, vm = m.stresses(u)
        r_corner = np.hypot(m.cent[:, 0] - 0.5, m.cent[:, 1] - 0.5)
        r_load = np.hypot(m.cent[:, 0] - 1.0, m.cent[:, 1] - 0.25)
        r_s1 = np.hypot(m.cent[:, 0] - 0.5, m.cent[:, 1] - 1.0)
        r_s0 = np.hypot(m.cent[:, 0] - 0.0, m.cent[:, 1] - 1.0)
        away = (r_corner > 0.1) & (r_load > 0.1) & (r_s1 > 0.1) & (r_s0 > 0.1)
        out.append((n, 1.0 / n, float(vm.max()), float(vm[away].max())))
        if n == 80:
            field = (m.cent.copy(), vm.copy())
    return np.array(out), field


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


def pnorm_sensitivity_split(rho, P=8, q=0.5, xmin=1e-3, penal=3.0, n=50):
    """Explicit and adjoint parts of dJ/drho for the relaxed p-mean stress
    J = (mean_e (rho_e^q s_e)^P)^(1/P) on the 50 x 50 L-bracket, plane strain,
    with rho the *physical* (filtered) density given on the L-mesh element
    order of LMesh(n, size=n). Returns (explicit, adjoint, total, s_rel)."""
    m = LMesh(n, size=float(n), load_frac=5.0 / 25.0 * 1.0)
    rho = np.asarray(rho, float)
    rf = np.maximum(rho, xmin)
    Ee = xmin + (1 - xmin) * rho ** penal
    u, K = m.solve(Ee)
    sig, s = m.stresses(u)
    w = rf ** q
    sr = w * s
    Nn = len(sr)
    J = (np.sum(sr ** P) / Nn) ** (1 / P)
    dJ_dsr = J ** (1 - P) * sr ** (P - 1) / Nn
    explicit = dJ_dsr * s * q * rf ** (q - 1) * (rho > xmin)
    # dJ/du: ds_e/du_e = B^T D^T V sigma / s  (plane strain, sigma_zz = nu (sx+sy))
    nu = m.nu
    sx, sy, txy = sig[:, 0], sig[:, 1], sig[:, 2]
    sz = nu * (sx + sy)
    dvm2 = np.stack([(2 * sx - sy - sz) + nu * (2 * sz - sx - sy),
                     (2 * sy - sx - sz) + nu * (2 * sz - sx - sy),
                     6 * txy], axis=1) * 0.5  # d(vm^2)/d(sig) / 2
    ds_dsig = dvm2 / np.maximum(s, 1e-30)[:, None]
    gu_e = (dJ_dsr * w)[:, None] * ((ds_dsig @ m.D) @ m.B0)
    gu = np.zeros(m.ndof)
    np.add.at(gu, m.edof, gu_e)
    lam = np.zeros(m.ndof)
    fr = m.free
    lam[fr] = spla.spsolve(K[fr][:, fr], gu[fr])
    dE = (1 - xmin) * penal * rho ** (penal - 1)
    adjoint = -dE * np.einsum("ij,jk,ik->i", lam[m.edof], m.Ke, u[m.edof])
    return m, explicit, adjoint, explicit + adjoint, sr


if __name__ == "__main__":
    for eps in (0.0, 0.02, 0.05, 0.1, 0.2):
        print("eps", eps, three_bar_optimum(eps))
    print("qp 0.5", three_bar_optimum(q=0.5))
    tab, _ = lbracket_solid()
    print(tab)
