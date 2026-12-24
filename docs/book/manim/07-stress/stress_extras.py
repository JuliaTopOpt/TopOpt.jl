"""Extra computed data for Chapter 22 figures.

* ``porous_cell``: a square unit cell with a central square hole (side a,
  relative density 1 - a^2), plane stress, stretched by a prescribed macroscopic
  strain eps_x = 1 (left edge u_x = 0, right edge u_x = 1, one node fixed in y).
  Returns the homogenized stress Sigma_x (reaction / height) and the mean and
  peak von Mises stress in the solid, all divided by E0 * eps.
* ``gray_line``: relaxed and microscopic stress along a grid line that crosses
  the gray boundary of the TopOpt.jl stress design (julia_out/stress.txt).
* ``corner_fields``: von Mises fields of the solid L-bracket for several meshes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from stress_data import D_matrix, LMesh, _B, load_julia, q4_stiffness, to_grid, von_mises


def porous_cell(a, n=60, nu=0.3, Evoid=1e-9):
    h = 1.0 / n
    D = D_matrix(1.0, nu, planestress=True)
    Ke = q4_stiffness(D, h)
    B0 = _B(0.0, 0.0, h)
    ex, ey = np.meshgrid(np.arange(n), np.arange(n))
    ex, ey = ex.ravel(), ey.ravel()
    cx, cy = (ex + 0.5) * h, (ey + 0.5) * h
    hole = (np.abs(cx - 0.5) < a / 2) & (np.abs(cy - 0.5) < a / 2)
    Ee = np.where(hole, Evoid, 1.0)
    nid = lambda i, j: j * (n + 1) + i
    en = np.stack([nid(ex, ey), nid(ex + 1, ey), nid(ex + 1, ey + 1), nid(ex, ey + 1)], 1)
    edof = np.stack([2 * en, 2 * en + 1], 2).reshape(-1, 8)
    ndof = 2 * (n + 1) ** 2
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()
    K = sp.coo_matrix(((Ke.ravel()[None] * Ee[:, None]).ravel(), (iK, jK)), shape=(ndof, ndof)).tocsc()
    nx = np.arange((n + 1) ** 2) % (n + 1)
    left, right = np.where(nx == 0)[0], np.where(nx == n)[0]
    u = np.zeros(ndof)
    fixed = np.concatenate([2 * left, 2 * right, [1]])
    u[2 * right] = 1.0
    free = np.setdiff1d(np.arange(ndof), fixed)
    u[free] = spla.spsolve(K[free][:, free], -K[free][:, fixed] @ u[fixed])
    r = K @ u
    Sigma = r[2 * right].sum() / 1.0          # reaction per unit height
    sig = (D @ B0 @ u[edof].T).T
    vm = von_mises(sig, nu, planestress=True)
    solid = ~hole
    return dict(rho=float(solid.mean()), Sigma=float(Sigma), mean_vm=float(vm[solid].mean()),
                max_vm=float(vm[solid].max()), vm=np.where(solid, vm, np.nan).reshape(n, n)[::-1])


def porous_sweep(As=(0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)):
    out = [porous_cell(a) for a in As]
    return dict(a=np.array(As), rho=np.array([o["rho"] for o in out]), Sigma=np.array([o["Sigma"] for o in out]),
                mean_vm=np.array([o["mean_vm"] for o in out]), max_vm=np.array([o["max_vm"] for o in out]),
                field=porous_cell(0.8)["vm"])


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


def corner_fields(ns=(20, 40, 80, 160)):
    out = []
    for n in ns:
        m = LMesh(n)
        u, _ = m.solve(np.ones(len(m.en)))
        _, vm = m.stresses(u)
        img = np.full((n, n), np.nan)
        ix = np.floor(m.cent[:, 0] * n).astype(int)
        iy = np.floor(m.cent[:, 1] * n).astype(int)
        img[n - 1 - iy, ix] = vm
        out.append((n, img, float(vm.max())))
    return out


if __name__ == "__main__":
    s = porous_sweep()
    for k in range(len(s["a"])):
        print(f"a={s['a'][k]:.2f} rho={s['rho'][k]:.3f} Sigma={s['Sigma'][k]:.3f} mean={s['mean_vm'][k]:.3f} max={s['max_vm'][k]:.3f}")
    g = gray_line()
    print("line y", g["y"], "xe", g["xe"])
    for a, b, c, d_, e in zip(g["x"], g["rho"], g["micro"], g["rel"], g["rel_jl"]):
        print(f"{a:5.1f} rho={b:.3f} micro={c:.3f} rel={d_:.3f} rel_jl={e:.3f}")
    for n, _, p in corner_fields():
        print(n, p)
