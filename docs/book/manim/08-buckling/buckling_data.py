"""Computed data for the Chapter 24 (Buckling Constraints) figures.

* ``toggle``: a two-bar (von Mises) truss with an asymmetric apex, its 2x2
  elastic and geometric stiffness, the eigenvalues of S(c) = K + c K_sigma and
  the critical load factor;
* ``q4_column`` / ``ContinuumBuckling``: plane-stress Q4 elements with the
  continuum geometric stiffness  int dN_A . sigma . dN_B (identity in the
  displacement components), used for the cantilever Euler check and for the
  spurious low-density modes of a density design;
* ``truss_spectrum``: boundary-condition treatment and the spectrum of S.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------------------
# Two-bar toggle truss (2 free DOFs at the apex)
# ---------------------------------------------------------------------------


def bar_mats(xi, xj, EA, N):
    """Element 4x4 elastic and geometric stiffness of a 2D bar (N axial force)."""
    d = np.asarray(xj, float) - np.asarray(xi, float)
    L = np.hypot(*d)
    r = d / L
    t = np.array([-r[1], r[0]])
    a = np.concatenate([-r, r])
    b = np.concatenate([-t, t])
    return EA / L * np.outer(a, a), N / L * np.outer(b, b), a, L


def toggle(apex=(0.0, 0.8), sup=((-1.0, 0.0), (1.6, 0.0)), EA=(0.3, 1.0), P=1.0):
    """Asymmetric two-bar truss loaded by a downward force P at the apex.

    Returns dict with K, Ks (2x2 on the apex DOFs), bar forces, the critical
    factor and mode, and the eigen-decomposition of S(c)."""
    apex = np.asarray(apex, float)
    K = np.zeros((2, 2))
    rs, Ls = [], []
    for s, ea in zip(sup, EA):
        d = apex - np.asarray(s)
        L = np.hypot(*d)
        r = d / L
        K += ea / L * np.outer(r, r)
        rs.append(r)
        Ls.append(L)
    f = np.array([0.0, -P])
    u = np.linalg.solve(K, f)
    Ks = np.zeros((2, 2))
    Ns = []
    for r, L, ea in zip(rs, Ls, EA):
        N = ea / L * (r @ u)       # elongation of the bar times EA/L (support fixed)
        t = np.array([-r[1], r[0]])
        Ks += N / L * np.outer(t, t)
        Ns.append(N)
    w, V = sla.eigh(K, -Ks)        # K phi = -lambda Ks phi  (Ks need not be definite: use general)
    return dict(K=K, Ks=Ks, u=u, N=np.array(Ns), apex=apex, sup=np.array(sup))


def critical(K, Ks):
    """Smallest positive lambda with (K + lambda Ks) phi = 0, and phi."""
    w, V = sla.eig(K, -Ks)
    w = np.real(w)
    ok = np.where((w > 0) & np.isfinite(w))[0]
    i = ok[np.argmin(w[ok])]
    phi = np.real(V[:, i])
    return float(w[i]), phi / np.linalg.norm(phi)


# ---------------------------------------------------------------------------
# Plane-stress Q4 with continuum geometric stiffness
# ---------------------------------------------------------------------------

GP = [(-1 / np.sqrt(3), -1 / np.sqrt(3)), (1 / np.sqrt(3), -1 / np.sqrt(3)),
      (1 / np.sqrt(3), 1 / np.sqrt(3)), (-1 / np.sqrt(3), 1 / np.sqrt(3))]


def dN(xi, eta, h):
    return 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                            [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]]) * (2 / h)


def Bmat(G):
    B = np.zeros((3, 8))
    B[0, 0::2] = G[0]
    B[1, 1::2] = G[1]
    B[2, 0::2] = G[1]
    B[2, 1::2] = G[0]
    return B


class Q4Grid:
    """nx x ny square elements of size h, nodes numbered j*(nx+1)+i (y up)."""

    def __init__(self, nx, ny, h=1.0, E=1.0, nu=0.3):
        self.nx, self.ny, self.h = nx, ny, h
        self.D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        nid = lambda i, j: j * (nx + 1) + i
        self.en = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                            for j in range(ny) for i in range(nx)])
        self.edof = np.stack([2 * self.en, 2 * self.en + 1], axis=2).reshape(-1, 8)
        self.ndof = 2 * (nx + 1) * (ny + 1)
        self.xy = np.array([[i * h, j * h] for j in range(ny + 1) for i in range(nx + 1)])
        self.Gs = [dN(xi, eta, h) for xi, eta in GP]
        self.Bs = [Bmat(G) for G in self.Gs]
        self.Ke = sum(B.T @ self.D @ B for B in self.Bs) * (h * h / 4)
        self.ij = (np.kron(self.edof, np.ones((8, 1), int)).ravel(), np.kron(self.edof, np.ones((1, 8), int)).ravel())

    def assemble(self, blocks):
        return sp.coo_matrix((np.asarray(blocks).reshape(len(blocks), -1).ravel(), self.ij),
                             shape=(self.ndof,) * 2).tocsc()

    def K(self, g):
        return self.assemble(self.Ke[None] * g[:, None, None])

    def Ksigma(self, u, gs):
        """Element factor gs times the geometric stiffness of the solid-law stress
        sigma = D B u_e at each Gauss point (TopOpt.jl's convention)."""
        ue = u[self.edof]
        blocks = np.zeros((len(ue), 8, 8))
        I2 = np.eye(2)
        for G, B in zip(self.Gs, self.Bs):
            sig = ue @ (self.D @ B).T                     # (ne, 3)
            S = np.zeros((len(ue), 2, 2))
            S[:, 0, 0], S[:, 1, 1], S[:, 0, 1], S[:, 1, 0] = sig[:, 0], sig[:, 1], sig[:, 2], sig[:, 2]
            H = np.einsum("ai,eij,jb->eab", G.T, S, G) * (self.h * self.h / 4)   # (ne, 4, 4)
            blocks += np.einsum("eab,cd->eacbd", H, I2).reshape(len(ue), 8, 8)
        return self.assemble(blocks * gs[:, None, None])


def buckle(grid, g, gs, f, fixed, k=6):
    """Linear prebuckling solve, then the k smallest positive critical factors
    lambda of (K + lambda Ks) phi = 0 on the free DOFs."""
    free = np.setdiff1d(np.arange(grid.ndof), fixed)
    K = grid.K(g)
    u = np.zeros(grid.ndof)
    u[free] = spla.spsolve(K[free][:, free], f[free])
    Ks = grid.Ksigma(u, gs)
    Kf, Ksf = K[free][:, free], Ks[free][:, free]
    # -Ks phi = mu K phi with mu = 1/lambda; the largest mu give the smallest positive lambda
    mu, V = spla.eigsh(-Ksf, k=k, M=Kf, which="LA")
    order = np.argsort(-mu)
    lam = 1.0 / mu[order]
    modes = np.zeros((grid.ndof, k))
    modes[free] = V[:, order]
    return lam, modes, u


def cantilever_column(nx_per_h, L=10.0, H=1.0, E=1.0, nu=0.3):
    """Q4 cantilever column of length L (vertical) and width H, clamped at the
    base, unit compressive load spread over the top nodes. Returns lambda_cr
    and the Euler value pi^2 E I / (4 L^2) with I = H^3/12 (unit thickness)."""
    n = nx_per_h
    h = H / n
    grid = Q4Grid(n, int(round(L / h)), h, E, nu)
    xy = grid.xy
    bot = np.where(xy[:, 1] < 1e-9)[0]
    top = np.where(np.abs(xy[:, 1] - L) < 1e-9)[0]
    fixed = np.concatenate([2 * bot, 2 * bot + 1])
    f = np.zeros(grid.ndof)
    f[2 * top + 1] = -1.0 / top.size
    ne = len(grid.en)
    lam, modes, u = buckle(grid, np.ones(ne), np.ones(ne), f, fixed, k=2)
    Eeff = E   # plane stress
    euler = np.pi ** 2 * Eeff * H ** 3 / 12 / (4 * L ** 2)
    return lam[0], euler, grid, modes[:, 0]


def portal_design(nx=40, ny=30, colw=4, plate=5, gap=2):
    """A density design an optimizer can produce: two solid side columns carry a
    solid top plate; a solid pedestal stands on the base under the plate,
    separated from it by a thin void gap. Returns rho with row 0 at the bottom."""
    rho = np.zeros((ny, nx))
    rho[:, :colw] = 1.0
    rho[:, nx - colw:] = 1.0
    rho[ny - plate:, :] = 1.0
    rho[: ny - plate - gap, colw + 2: nx - colw - 2] = 1.0
    return rho


def void_buckling(xmin=1e-3, p=3.0, ks_threshold=None, k=4, **kw):
    """First critical factors and modes of portal_design under a uniform
    downward load on the top edge, base clamped. K_sigma is scaled like K
    (TopOpt.jl default), or dropped where rho < ks_threshold."""
    rho = portal_design(**kw)
    ny, nx = rho.shape
    grid = Q4Grid(nx, ny, 1.0)
    r = rho.ravel()                       # element order j*nx + i, matches Q4Grid
    g = xmin + (1 - xmin) * r ** p
    gs = g.copy() if ks_threshold is None else np.where(r < ks_threshold, 0.0, g)
    xy = grid.xy
    bot = np.where(xy[:, 1] < 1e-9)[0]
    fixed = np.concatenate([2 * bot, 2 * bot + 1])
    top = np.where(np.abs(xy[:, 1] - ny) < 1e-9)[0]
    f = np.zeros(grid.ndof)
    f[2 * top + 1] = -1.0 / top.size
    lam, modes, u = buckle(grid, g, gs, f, fixed, k=k)
    efrac = [mode_energy_fraction(grid, modes[:, i], rho, g) for i in range(k)]
    return dict(grid=grid, rho=rho, lam=lam, modes=modes, u=u, efrac=np.array(efrac), g=g)


def mode_energy_fraction(grid, mode, rho, g):
    """Share of the elastic modal strain energy phi^T K phi in elements with rho < 0.5."""
    ue = mode[grid.edof]
    e = np.einsum("ij,jk,ik->i", ue, grid.Ke, ue) * g
    return float(e[rho.ravel() < 0.5].sum() / e.sum())


if __name__ == "__main__":
    t = toggle()
    lam, phi = critical(t["K"], t["Ks"])
    print("toggle N", t["N"], "lambda_cr", lam, "phi", phi)
    for n in (1, 2, 4):
        l, eu, _, _ = cantilever_column(n)
        print("column n", n, l, eu, l / eu)
    for xm in (1e-2, 1e-3, 1e-4):
        d = void_buckling(xmin=xm)
        print("void xmin", xm, d["lam"], d["efrac"])
    d = void_buckling(ks_threshold=0.1)
    print("void thresh", d["lam"], d["efrac"])


def bc_spectrum(nx=4, ny=12, cfrac=0.5):
    """Spectrum of S = K + c Ks for a clamped Q4 column (plane stress, unit
    compressive top load) with TopOpt.jl's conventions: K gets the mean
    absolute diagonal on constrained DOFs (apply_boundary_with_meandiag!),
    Ks gets zero rows/columns (apply_boundary_with_zerodiag!). Compares the
    full-matrix eigenvalues with those of the reduced free-DOF matrix."""
    grid = Q4Grid(nx, ny, 1.0)
    xy = grid.xy
    bot = np.where(xy[:, 1] < 1e-9)[0]
    top = np.where(np.abs(xy[:, 1] - ny) < 1e-9)[0]
    fixed = np.concatenate([2 * bot, 2 * bot + 1])
    f = np.zeros(grid.ndof)
    f[2 * top + 1] = -1.0 / top.size
    ne = len(grid.en)
    lam, _, u = buckle(grid, np.ones(ne), np.ones(ne), f, fixed, k=1)
    K = grid.K(np.ones(ne)).toarray()
    Ks = grid.Ksigma(u, np.ones(ne)).toarray()
    mK = np.mean(np.abs(np.diag(K)))
    Kb, Ksb = K.copy(), Ks.copy()
    Kb[fixed, :] = 0; Kb[:, fixed] = 0; Kb[fixed, fixed] = mK
    Ksb[fixed, :] = 0; Ksb[:, fixed] = 0
    c = cfrac * lam[0]
    full = np.linalg.eigvalsh(Kb + c * Ksb)
    free = np.setdiff1d(np.arange(grid.ndof), fixed)
    red = np.linalg.eigvalsh((K + c * Ks)[np.ix_(free, free)])
    return dict(full=full, red=red, mK=mK, nfixed=len(fixed), lam=lam[0], c=c,
                logdet_full=float(np.sum(np.log(full))), logdet_red=float(np.sum(np.log(red))))


if __name__ == "__main__":
    d = bc_spectrum()
    print({k: (v if np.isscalar(v) else (v.min(), v.max(), len(v))) for k, v in d.items()})
    print("logdet diff", d["logdet_full"] - d["logdet_red"], d["nfixed"] * np.log(d["mK"]))
