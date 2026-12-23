"""Small NumPy level-set toolkit used by the level-set chapter figures.

Everything here is computed, not drawn by hand: marching squares with the
OpenLSTO centre-sum saddle rule, cut-cell areas, signed distance to a polyline,
first-order Godunov transport, a first-order fast-marching method, and a
Q4 plane-stress finite-element solve on area fractions.
"""

from __future__ import annotations

import heapq

import numpy as np

# ---------------------------------------------------------------------------
# marching squares
# ---------------------------------------------------------------------------


def _cut(p, q, fp, fq):
    s = fp / (fp - fq)
    return (1 - s) * np.asarray(p, float) + s * np.asarray(q, float)


def cell_segments(f, x0=0.0, y0=0.0, h=1.0):
    """Zero-contour segments of one cell. f = (f00, f10, f11, f01) counter-clockwise
    from the bottom-left. Saddles use the centre-sum rule of OpenLSTO."""
    P = [(x0, y0), (x0 + h, y0), (x0 + h, y0 + h), (x0, y0 + h)]
    cuts = {}
    for k in range(4):
        a, b = k, (k + 1) % 4
        if (f[a] > 0) != (f[b] > 0):
            cuts[k] = _cut(P[a], P[b], f[a], f[b])
    if len(cuts) == 2:
        k1, k2 = cuts
        return [(cuts[k1], cuts[k2])]
    if len(cuts) == 4:
        centre_solid = sum(f) > 0
        first_inside = f[0] > 0
        # pair edges so that the centre gets the sign given by the centre sum
        if first_inside == centre_solid:
            # centre connected with corner 0 -> cut off corners 1 and 3
            return [(cuts[0], cuts[1]), (cuts[2], cuts[3])]
        return [(cuts[3], cuts[0]), (cuts[1], cuts[2])]
    return []


def contour_segments(phi, xs, ys):
    """phi has shape (len(ys), len(xs)); returns list of ((x,y),(x,y))."""
    segs = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            f = (phi[j, i], phi[j, i + 1], phi[j + 1, i + 1], phi[j + 1, i])
            if min(f) > 0 or max(f) <= 0:
                continue
            h = xs[i + 1] - xs[i]
            for s in cell_segments(f, xs[i], ys[j], h):
                segs.append(s)
    return segs


def _poly_area(pts):
    pts = np.asarray(pts)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def cell_area_ms(f):
    """Solid (f>0) fraction of a unit cell from the marching-squares polygon(s)."""
    P = [(0, 0), (1, 0), (1, 1), (0, 1)]
    if min(f) > 0:
        return 1.0
    if max(f) <= 0:
        return 0.0
    cuts = {}
    for k in range(4):
        a, b = k, (k + 1) % 4
        if (f[a] > 0) != (f[b] > 0):
            cuts[k] = _cut(P[a], P[b], f[a], f[b])
    if len(cuts) == 4:
        centre_solid = sum(f) > 0
        # each corner triangle cut off by a chord; corners on the minority side
        area_tri = 0.0
        for k in range(4):
            if (f[k] > 0) != centre_solid:
                p_in = cuts[(k - 1) % 4]
                p_out = cuts[k]
                area_tri += _poly_area([P[k], p_out, p_in])
        return 1 - area_tri if centre_solid else area_tri
    poly = []
    for k in range(4):
        if f[k] > 0:
            poly.append(P[k])
        if k in cuts:
            poly.append(tuple(cuts[k]))
    return _poly_area(poly)


def cell_area_triangles(f):
    """Solid fraction by the four-triangle clipping used in OpenLSTO's
    hole_area_fractions: split at the centre (value = mean of the corners) and
    clip each triangle linearly."""
    P = [np.array(p, float) for p in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    c = np.array([0.5, 0.5])
    fc = sum(f) / 4
    total = 0.0
    for k in range(4):
        tri = [(P[k], f[k]), (P[(k + 1) % 4], f[(k + 1) % 4]), (c, fc)]
        poly = []
        for m in range(3):
            (p, fp), (q, fq) = tri[m], tri[(m + 1) % 3]
            if fp > 0:
                poly.append(p)
            if (fp > 0) != (fq > 0):
                poly.append(_cut(p, q, fp, fq))
        if len(poly) >= 3:
            total += _poly_area(poly)
    return total


def bilinear_area(f, n=600):
    """Reference solid fraction of the bilinear interpolant (fine sampling)."""
    s = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(s, s)
    v = f[0] * (1 - X) * (1 - Y) + f[1] * X * (1 - Y) + f[2] * X * Y + f[3] * (1 - X) * Y
    return float((v > 0).mean())


def area_fractions_ms(phi):
    """Per-cell marching-squares area fractions; phi nodal (ny+1, nx+1)."""
    ny, nx = phi.shape[0] - 1, phi.shape[1] - 1
    a = np.zeros((ny, nx))
    for j in range(ny):
        for i in range(nx):
            a[j, i] = cell_area_ms((phi[j, i], phi[j, i + 1], phi[j + 1, i + 1], phi[j + 1, i]))
    return a


# ---------------------------------------------------------------------------
# distances and transport
# ---------------------------------------------------------------------------


def dist_to_segments(X, Y, segs):
    """Unsigned distance from points (X, Y) to a set of segments (brute force)."""
    if not segs:
        return np.full(X.shape, np.inf)
    A = np.array([s[0] for s in segs])
    B = np.array([s[1] for s in segs])
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    d = np.full(P.shape[0], np.inf)
    for k in range(0, len(A), 256):
        a, b = A[k:k + 256], B[k:k + 256]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-30)
        ap = P[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
        proj = a[None] + t[..., None] * ab[None]
        dd = np.sqrt(((P[:, None, :] - proj) ** 2).sum(2)).min(1)
        d = np.minimum(d, dd)
    return d.reshape(X.shape)


def reinitialize(phi, xs, ys):
    """Exact signed distance to the marching-squares zero contour, keeping the sign."""
    X, Y = np.meshgrid(xs, ys)
    segs = contour_segments(phi, xs, ys)
    return np.sign(phi) * dist_to_segments(X, Y, segs)


def godunov_grad(phi, h, v):
    """First-order Godunov |grad phi| for phi_t + v |grad phi| = 0 (v>0 shrinks phi>0... sign as given)."""
    p = np.pad(phi, 1, mode="edge")
    dxm = (p[1:-1, 1:-1] - p[1:-1, :-2]) / h
    dxp = (p[1:-1, 2:] - p[1:-1, 1:-1]) / h
    dym = (p[1:-1, 1:-1] - p[:-2, 1:-1]) / h
    dyp = (p[2:, 1:-1] - p[1:-1, 1:-1]) / h
    gp = np.sqrt(np.maximum(dxm, 0) ** 2 + np.minimum(dxp, 0) ** 2 + np.maximum(dym, 0) ** 2 + np.minimum(dyp, 0) ** 2)
    gm = np.sqrt(np.minimum(dxm, 0) ** 2 + np.maximum(dxp, 0) ** 2 + np.minimum(dym, 0) ** 2 + np.maximum(dyp, 0) ** 2)
    return np.where(v > 0, gp, gm)


def central_grad_norm(phi, h):
    gy, gx = np.gradient(phi, h)
    return np.sqrt(gx ** 2 + gy ** 2)


# ---------------------------------------------------------------------------
# fast marching (first order, unit grid) with a record of the sets
# ---------------------------------------------------------------------------


def fast_marching(phi, record=False):
    """First-order FMM for |grad d| = 1 on a unit grid, sign taken from phi.
    Returns d and, if record, a list of (accepted_mask, trial_mask, d) snapshots
    taken each time a node is accepted."""
    ny, nx = phi.shape
    INF = np.inf
    d = np.full(phi.shape, INF)
    state = np.zeros(phi.shape, int)  # 0 far, 1 trial, 2 accepted
    # initial frozen nodes from edge crossings (initialise_frozen! formula)
    for j in range(ny):
        for i in range(nx):
            if phi[j, i] == 0:
                d[j, i] = 0
                state[j, i] = 2
                continue
            invx = 0.0
            for di in (1, -1):
                ii = i + di
                if 0 <= ii < nx and (phi[j, ii] > 0) != (phi[j, i] > 0):
                    dx = phi[j, i] / (phi[j, i] - phi[j, ii])
                    invx = max(invx, 1 / dx ** 2)
            invy = 0.0
            for dj in (1, -1):
                jj = j + dj
                if 0 <= jj < ny and (phi[jj, i] > 0) != (phi[j, i] > 0):
                    dy = phi[j, i] / (phi[j, i] - phi[jj, i])
                    invy = max(invy, 1 / dy ** 2)
            if invx + invy > 0:
                d[j, i] = 1 / np.sqrt(invx + invy)
                state[j, i] = 2
    snaps = []
    heap = []

    def update(j, i):
        a = min(d[j, i - 1] if i > 0 and state[j, i - 1] == 2 else INF,
                d[j, i + 1] if i < nx - 1 and state[j, i + 1] == 2 else INF)
        b = min(d[j - 1, i] if j > 0 and state[j - 1, i] == 2 else INF,
                d[j + 1, i] if j < ny - 1 and state[j + 1, i] == 2 else INF)
        if a > b:
            a, b = b, a
        if b == INF or b - a >= 1:
            return a + 1
        return 0.5 * (a + b + np.sqrt(2 - (a - b) ** 2))

    def push_neighbours(j, i):
        for dj, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and state[jj, ii] != 2:
                t = update(jj, ii)
                if t < d[jj, ii]:
                    d[jj, ii] = t
                    state[jj, ii] = 1
                    heapq.heappush(heap, (t, jj, ii))

    for j in range(ny):
        for i in range(nx):
            if state[j, i] == 2:
                push_neighbours(j, i)
    if record:
        snaps.append(((state == 2).copy(), (state == 1).copy(), d.copy()))
    while heap:
        t, j, i = heapq.heappop(heap)
        if state[j, i] == 2 or t > d[j, i]:
            continue
        state[j, i] = 2
        push_neighbours(j, i)
        if record:
            snaps.append(((state == 2).copy(), (state == 1).copy(), d.copy()))
    return np.sign(phi) * d, snaps


# ---------------------------------------------------------------------------
# Q4 plane stress FE on area fractions (unit cells), cantilever
# ---------------------------------------------------------------------------


def q4_ke(nu=0.3):
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
                  -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    KE = 1 / (1 - nu ** 2) * np.array([
        [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
        [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
        [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
        [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
        [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
        [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
        [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
        [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]]])
    return KE


def cantilever_fe(alpha, nu=0.3, amin=1e-3, load=(-0.5,)):
    """alpha: (ny, nx) area fractions, row 0 = bottom. Left edge clamped, unit
    downward-ish point load at the middle of the right edge. Node (i, j) at x=i, y=j.
    Returns (u, element strain energy density per unit alpha, stresses at centres)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    ny, nx = alpha.shape
    nn = (nx + 1) * (ny + 1)
    nid = lambda i, j: j * (nx + 1) + i
    KE = q4_ke(nu)
    rows, cols, vals = [], [], []
    edofs = np.zeros((ny, nx, 8), int)
    for j in range(ny):
        for i in range(nx):
            ns = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            ed = np.array([[2 * n, 2 * n + 1] for n in ns]).ravel()
            edofs[j, i] = ed
            a = max(alpha[j, i], amin)
            rows.append(np.repeat(ed, 8)); cols.append(np.tile(ed, 8)); vals.append((a * KE).ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nn, 2 * nn))
    F = np.zeros(2 * nn)
    F[2 * nid(nx, ny // 2) + 1] = load[0]
    fixed = np.array([[2 * nid(0, j), 2 * nid(0, j) + 1] for j in range(ny + 1)]).ravel()
    free = np.setdiff1d(np.arange(2 * nn), fixed)
    u = np.zeros(2 * nn)
    u[free] = spl.spsolve(K[free][:, free].tocsc(), F[free])
    ue = u[edofs]
    energy = np.einsum("jia,ab,jib->ji", ue, KE, ue)  # u^T K0 u per element
    # centre stresses (plane stress, E=1)
    B = 0.5 * np.array([[-1, 0, 1, 0, 1, 0, -1, 0],
                        [0, -1, 0, -1, 0, 1, 0, 1],
                        [-1, -1, -1, 1, 1, 1, 1, -1]])
    D = 1 / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    eps = np.einsum("ab,jib->jia", B, ue)
    sig = np.einsum("ab,jib->jia", D, eps)
    return u, energy, sig, float(F @ u)
