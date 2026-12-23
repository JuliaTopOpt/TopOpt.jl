"""Small computed quantities for the FEA chapter figures (plane stress Q4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simp88 import _edof, element_stiffness  # noqa: E402

GP2 = [(-1 / np.sqrt(3), 1.0), (1 / np.sqrt(3), 1.0)]
GP1 = [(0.0, 2.0)]


def q4_stiffness(rule, nu=0.3, E=1.0, xy=None):
    """Plane-stress Q4 stiffness of the unit square (or nodes xy, CCW from bottom-left)."""
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) if xy is None else np.asarray(xy, float)
    D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    K = np.zeros((8, 8))
    for xi, wx in rule:
        for eta, wy in rule:
            dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                                  [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
            J = dN @ xy
            dNx = np.linalg.solve(J, dN)
            B = np.zeros((3, 8))
            B[0, 0::2] = dNx[0]
            B[1, 1::2] = dNx[1]
            B[2, 0::2] = dNx[1]
            B[2, 1::2] = dNx[0]
            K += B.T @ D @ B * np.linalg.det(J) * wx * wy
    return K


def hourglass():
    """Hourglass displacement u_x = c * xi * eta (nodes CCW from bottom-left)."""
    xi = np.array([-1, 1, 1, -1.0])
    eta = np.array([-1, -1, 1, 1.0])
    u = np.zeros(8)
    u[0::2] = xi * eta
    K2, K1 = q4_stiffness(GP2), q4_stiffness(GP1)
    return u, float(u @ K2 @ u), float(u @ K1 @ u)


def assemble(nelx, nely):
    KE = element_stiffness()
    edof = _edof(nelx, nely)
    n = 2 * (nelx + 1) * (nely + 1)
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    K = sp.coo_matrix((np.tile(KE.ravel(), nelx * nely), (iK, jK)), shape=(n, n)).tocsr()
    return (K + K.T) / 2


def rigid_modes(nelx=4, nely=2):
    K = assemble(nelx, nely).toarray()
    w, V = np.linalg.eigh(K)
    return w, V


def bc_spectrum(nelx=12, nely=6):
    K = assemble(nelx, nely).toarray()
    fixed = np.arange(2 * (nely + 1))  # left edge clamped
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    out = {}
    for name, d in (("one", 1.0), ("mean", float(np.mean(np.diag(K))))):
        A = K.copy()
        A[fixed, :] = 0
        A[:, fixed] = 0
        A[fixed, fixed] = d
        out[name] = np.linalg.eigvalsh(A)
    out["free"] = np.linalg.eigvalsh(K[np.ix_(free, free)])
    out["mean_diag"] = float(np.mean(np.diag(K)))
    out["nfixed"] = len(fixed)
    return out


def bandwidth(A):
    r, c = A.nonzero()
    return int(np.max(np.abs(r - c)))


def spy_data(nelx=10, nely=3, seed=0):
    K = assemble(nelx, nely)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(K.shape[0])            # a poor ("random") numbering
    Kp = K[perm][:, perm]
    rcm = reverse_cuthill_mckee(sp.csr_matrix(Kp), symmetric_mode=True)
    Kr = Kp[rcm][:, rcm]
    return Kp, Kr, bandwidth(Kp), bandwidth(Kr)


if __name__ == "__main__":
    K2 = q4_stiffness(GP2)
    print("Q4 first row:", np.round(K2[0], 4))
    print("matches simp88 KE:", np.allclose(K2, element_stiffness()))
    u, e2, e1 = hourglass()
    print("hourglass energy 2x2:", e2, " 1x1:", e1)
    w, V = rigid_modes()
    print("smallest eigenvalues of unsupported 4x2 plate:", np.round(w[:5], 6))
    s = bc_spectrum()
    print("mean diag", s["mean_diag"], "nfixed", s["nfixed"])
    for k in ("one", "mean", "free"):
        v = s[k]
        print(k, "min %.3e max %.3f cond %.1f" % (v.min(), v.max(), v.max() / v.min()))
    Kp, Kr, b1, b2 = spy_data()
    print("bandwidth random", b1, "rcm", b2, "n", Kp.shape[0], "nnz", Kp.nnz)
    K22 = assemble(2, 2)
    print("2x2 mesh: n", K22.shape[0], "nnz", K22.nnz)


# ---------------------------------------------------------------------------
# Solutions on structured meshes (node numbering as in the chapter's plain-Julia
# listing: node(i, j) = (nely + 1) * i + j, column i, row j from the bottom).
# ---------------------------------------------------------------------------
def _structured(nelx, nely, ex=1.0, ey=1.0, nu=0.3):
    node = lambda i, j: (nely + 1) * i + j
    Ke = q4_stiffness(GP2, nu=nu, xy=[[0, 0], [ex, 0], [ex, ey], [0, ey]])
    conn = []
    for i in range(nelx):
        for j in range(nely):
            n = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            conn.append(np.array([[2 * a, 2 * a + 1] for a in n]).ravel())
    conn = np.array(conn)
    ndof = 2 * (nelx + 1) * (nely + 1)
    I = np.repeat(conn, 8, axis=1).ravel()
    J = np.tile(conn, (1, 8)).ravel()
    K = sp.coo_matrix((np.tile(Ke.ravel(), len(conn)), (I, J)), shape=(ndof, ndof)).tocsr()
    return K, conn, node, ndof


def _solve_clamped(K, f, node, nely, ndof):
    fixed = np.array([d for j in range(nely + 1) for d in (2 * node(0, j), 2 * node(0, j) + 1)])
    free = np.setdiff1d(np.arange(ndof), fixed)
    u = np.zeros(ndof)
    from scipy.sparse.linalg import spsolve
    u[free] = spsolve(K[free][:, free].tocsc(), f[free])
    return u


def cantilever_solution(nelx=60, nely=30, nu=0.3):
    """The chapter's listing problem: unit-square Q4, clamped left edge, unit point load at mid-right."""
    K, conn, node, ndof = _structured(nelx, nely, nu=nu)
    f = np.zeros(ndof)
    f[2 * node(nelx, nely // 2) + 1] = -1.0
    u = _solve_clamped(K, f, node, nely, ndof)
    D = 1 / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    dN = 0.25 * np.array([[-1, 1, 1, -1], [-1, -1, 1, 1.0]]) * 2   # centroid, unit square (J = I/2)
    B = np.zeros((3, 8))
    B[0, 0::2] = dN[0]; B[1, 1::2] = dN[1]; B[2, 0::2] = dN[1]; B[2, 1::2] = dN[0]
    s = (D @ B @ u[conn].T).T
    vm = np.sqrt(s[:, 0] ** 2 - s[:, 0] * s[:, 1] + s[:, 1] ** 2 + 3 * s[:, 2] ** 2)
    xy = np.array([[i, j] for i in range(nelx + 1) for j in range(nely + 1)], float)
    return dict(u=u, xy=xy, conn=conn, vm=vm.reshape(nelx, nely), c=float(f @ u))


def refinement(levels=(1, 2, 4, 8, 16, 32), L=4.0, H=1.0, nu=0.3, P=1.0):
    """Tip deflection of a clamped L x H plane-stress beam under a uniform end shear (total P)."""
    out = []
    for nely in levels:
        nelx = int(round(L / H)) * nely
        h = H / nely
        K, conn, node, ndof = _structured(nelx, nely, ex=h, ey=h, nu=nu)
        f = np.zeros(ndof)
        for j in range(nely):                     # consistent nodal loads of a uniform traction
            f[2 * node(nelx, j) + 1] -= P / nely / 2
            f[2 * node(nelx, j + 1) + 1] -= P / nely / 2
        u = _solve_clamped(K, f, node, nely, ndof)
        tip = -np.mean([u[2 * node(nelx, j) + 1] for j in range(nely + 1)])
        out.append(dict(nely=nely, nelx=nelx, ndof=ndof, tip=float(tip), u=u))
    E, G, I, A = 1.0, 1.0 / (2 * (1 + nu)), H ** 3 / 12, H
    beam = dict(euler=P * L ** 3 / (3 * E * I), timoshenko=P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A))
    return out, beam


def heat_field(nelx=6, nely=4, sink_nodes=None):
    """Scalar Q4 conduction on unit squares: unit source, T = 0 on left-edge nodes j < sink_nodes (1 DOF per node)."""
    node = lambda i, j: (nely + 1) * i + j
    Ke = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]) / 6.0
    n = (nelx + 1) * (nely + 1)
    K = np.zeros((n, n)); f = np.zeros(n)
    for i in range(nelx):
        for j in range(nely):
            d = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            K[np.ix_(d, d)] += Ke
            f[d] += 0.25
    fixed = [node(0, j) for j in range(nely + 1 if sink_nodes is None else sink_nodes)]
    free = np.setdiff1d(np.arange(n), fixed)
    T = np.zeros(n)
    T[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return T.reshape(nelx + 1, nely + 1)
