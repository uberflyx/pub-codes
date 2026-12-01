"""Second builder of the alcove Wilson fermion, written from the paper's equations independently of
alcove_paper.py and used by the cross-checks (check_fold.py, check_critical_kernel.py, check_single_site.py).

Deliberately different from alcove_paper.py:
  * alcoves are found GEOMETRICALLY: an alcove is identified by its incentre, its walls are the five
    mirrors H_{alpha,k} nearest to the incentre, its neighbours are the reflected incentres, its anchor is
    the nearest D4 site; no group multiplication tables are used;
  * wall weights are obtained per alcove as the null vector of the five outward normals
    (sum t_i n_i = 0), normalised to sum 2/r; they are NOT copied from Eq. (weights);
  * a chiral (Weyl) representation of the Euclidean Dirac matrices is used.
Units h = 1.
"""
import os
for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_n, "1")      # SuperLU with threaded BLAS is pathologically slow here
import itertools
import numpy as np

E4 = np.eye(4)
LONG = np.array([a * E4[i] + b * E4[j] for i, j in itertools.combinations(range(4), 2)
                 for a in (1, -1) for b in (1, -1)], float)
SHORT = np.array([s * E4[i] for i in range(4) for s in (1, -1)]
                 + [np.array(s, float) for s in itertools.product((0.5, -0.5), repeat=4)], float)
ROOTS = np.vstack([LONG, SHORT])
# one representative normal per mirror family (up to sign)
def _families(R):
    out = []
    for v in R:
        if not any(np.allclose(v, -u) or np.allclose(v, u) for u in out):
            out.append(v)
    return np.array(out)
FAM_LONG = _families(LONG)      # 12
FAM_SHORT = _families(SHORT)    # 12
FAM = np.vstack([FAM_LONG, FAM_SHORT])
FAM_NORM = np.linalg.norm(FAM, axis=1)

# ---- reference alcove from its five half-spaces ----
ALPHA = np.array([[0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1], [0.5, -0.5, -0.5, -0.5]], float)
THETA = np.array([1.0, 1, 0, 0])


def reference_vertices():
    eqs = np.vstack([THETA, ALPHA]); rhs = np.array([1.0, 0, 0, 0, 0])
    verts = []
    for drop in range(5):
        A = np.delete(eqs, drop, axis=0); b = np.delete(rhs, drop)
        verts.append(np.linalg.solve(A, b))
    return np.array(verts)   # verts[0] = origin (affine wall dropped) ... verts[i] opposite wall i


def simplex_volume(V):
    return abs(np.linalg.det((V[1:] - V[0]).T)) / 24.0


def facet_volume(V3):
    d = (V3[1:] - V3[0]).T
    return np.sqrt(np.linalg.det(d.T @ d)) / 6.0


VERTS = reference_vertices()
VOL = simplex_volume(VERTS)
# vertex i (in VERTS order) is opposite to the wall that was dropped: index 0 <-> affine wall theta.y = 1
AREAS = np.array([facet_volume(np.delete(VERTS, i, axis=0)) for i in range(5)])
# incentre = area-weighted mean of the vertices (weight of a vertex = area of the opposite facet)
CENTRE = (AREAS[:, None] * VERTS).sum(0) / AREAS.sum()
R_IN = 4 * VOL / AREAS.sum()


def nearest_d4(p):
    """Nearest point of D4 = {x in Z^4, sum even} to p (standard decoder)."""
    f = np.rint(p)
    if int(round(f.sum())) % 2 == 0:
        return f
    d = p - f
    j = np.argmax(np.abs(d))
    g = f.copy()
    g[j] += 1.0 if d[j] > 0 else -1.0
    return g


def walls_of(p, tol=1e-9):
    """The five mirrors nearest to the incentre p: list of (family index, level k, outward unit normal)."""
    s = FAM @ p
    out = []
    for f in range(len(FAM)):
        for k in (np.floor(s[f]), np.ceil(s[f])):
            dist = (k - s[f]) / FAM_NORM[f]
            if abs(abs(dist) - R_IN) < tol:
                out.append((f, int(k), np.sign(dist) * FAM[f] / FAM_NORM[f]))
            else:
                assert abs(dist) > R_IN - tol, "a mirror closer than the inradius"
    assert len(out) == 5, len(out)
    return out


def weights_from_normals(normals):
    """Null vector of the 4x5 matrix of outward normals, normalised to sum 2/r."""
    N = np.array(normals).T
    u, s, vt = np.linalg.svd(N)
    t = vt[-1]
    assert abs(s[-1]) > 1e-9 and np.linalg.norm(N @ t) < 1e-10
    t = t / t.sum() * (2.0 / R_IN)
    assert (t > 0).all()
    return t


def pkey(p):
    return tuple(np.rint(np.asarray(p) * 1e7).astype(np.int64))


class Cell:
    """The 1152 alcoves anchored at the origin, found by flood fill through finite walls."""

    def __init__(self):
        start = CENTRE.copy()
        assert np.allclose(nearest_d4(start), 0)
        idx = {pkey(start): 0}
        pts = [start]
        hops = []          # per alcove: list of (weight, outward normal, target index, bond vector rho or zeros)
        q = 0
        while q < len(pts):
            p = pts[q]
            ws = walls_of(p)
            t = weights_from_normals([w[2] for w in ws])
            row = []
            for (f, k, n), ti in zip(ws, t):
                pn = p + 2 * R_IN * n
                anchor = nearest_d4(pn)
                rho = anchor.copy()
                pin = pn - anchor
                kk = pkey(pin)
                if kk not in idx:
                    idx[kk] = len(pts); pts.append(pin)
                row.append((ti, n, idx[kk], rho, f, k))
            hops.append(row)
            q += 1
        self.pts = np.array(pts)
        self.N = len(pts)
        self.hops = hops
        self.idx = idx
        self.T = 2.0 / R_IN


# ---- Dirac matrices: chiral representation (different from the paper's scripts) ----
_s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
_Z = np.zeros((2, 2), complex); _I = np.eye(2, dtype=complex)
GAM = [np.block([[_Z, -1j * s], [1j * s, _Z]]) for s in _s] + [np.block([[_Z, _I], [_I, _Z]])]
G5 = GAM[0] @ GAM[1] @ GAM[2] @ GAM[3]
I4 = np.eye(4, dtype=complex)


def gdot(n):
    return sum(n[m] * GAM[m] for m in range(4))


def bloch(cell, k, mu=0.0, dense=True):
    """D(k) on the 4*1152 components of one cell; psi_{C(x,w)} = exp(i k.x) f_w."""
    N = cell.N
    D = np.zeros((4 * N, 4 * N), complex)
    k = np.asarray(k)
    for a in range(N):
        D[4 * a:4 * a + 4, 4 * a:4 * a + 4] += (mu + cell.T) * I4
        for (t, n, b, rho, f, kk) in cell.hops[a]:
            D[4 * a:4 * a + 4, 4 * b:4 * b + 4] += -t * (I4 - gdot(n)) * np.exp(1j * (k @ rho))
    return D


def scalar_laplacian(cell, k=None, finite_only=False):
    N = cell.N
    L = np.zeros((N, N), complex)
    for a in range(N):
        for (t, n, b, rho, f, kk) in cell.hops[a]:
            is_aff = np.any(rho != 0)
            if finite_only and is_aff:
                continue
            L[a, a] += t
            ph = 1.0 if k is None else np.exp(1j * (np.asarray(k) @ rho))
            L[a, b] -= t * ph
    return L


def P_const(N):
    return np.kron(np.ones((N, 1)) / np.sqrt(N), I4)


if __name__ == "__main__":
    print("vertices of the reference alcove:\n", VERTS)
    print("volume", VOL, " 1/576 =", 1 / 576)
    print("facet volumes (affine, a1, a2, a3, a4):", AREAS)
    print("inradius", R_IN, " 1/(6(1+sqrt2)) =", 1 / (6 * (1 + np.sqrt(2))))
    print("incentre", CENTRE, " paper:", R_IN * np.array([5 + 3 * np.sqrt(2), 1 + 2 * np.sqrt(2), 1 + np.sqrt(2), 1]))
    print("area/(2 vol):", AREAS / (2 * VOL), " paper weights:", [2 * np.sqrt(2), 4 * np.sqrt(2), 6 * np.sqrt(2), 8, 4])
    c = Cell()
    print("alcoves anchored at the origin:", c.N)


# ---------------------------------------------------------------------------------------------
# sparse assembly (for the larger checks)
# ---------------------------------------------------------------------------------------------
import scipy.sparse as _sp
import scipy.sparse.linalg as _sla


class SparseOp:
    """Sparse Bloch operator with complex momenta; hop blocks are stored once."""

    def __init__(self, cell):
        self.cell = cell
        N = cell.N
        self.N = N; self.d = 4 * N; self.T = cell.T
        rows = []; cols = []; blocks = []; rhos = []; isaff = []
        for a in range(N):
            for (t, n, b, rho, f, kk) in cell.hops[a]:
                rows.append(a); cols.append(b)
                blocks.append(-t * (I4 - gdot(n)))
                rhos.append(rho); isaff.append(bool(np.any(rho != 0)))
        self.rows = np.array(rows); self.cols = np.array(cols)
        self.blocks = np.array(blocks)            # (nh, 4, 4)
        self.rhos = np.array(rhos)                # (nh, 4)
        self.isaff = np.array(isaff)
        r4 = (4 * self.rows[:, None, None] + np.arange(4)[None, :, None]) + np.zeros((1, 1, 4), int)
        c4 = (4 * self.cols[:, None, None] + np.arange(4)[None, None, :]) + np.zeros((1, 4, 1), int)
        self.rr = r4.ravel(); self.cc = c4.ravel()
        self.P = P_const(N)

    def hop(self, k=None, weight=None):
        """sum over hops of block * exp(i k.rho) * weight(rho)  (weight: array over hops, optional)."""
        ph = np.ones(len(self.rows), complex) if k is None else np.exp(1j * (self.rhos @ np.asarray(k, complex)))
        if weight is not None:
            ph = ph * weight
        data = (self.blocks * ph[:, None, None]).ravel()
        return _sp.coo_matrix((data, (self.rr, self.cc)), shape=(self.d, self.d)).tocsc()

    def D(self, k=None, mu=0.0):
        return self.hop(k) + (mu + self.T) * _sp.identity(self.d, format="csc", dtype=complex)

    def bordered_lu(self, Dm):
        Pm = _sp.csc_matrix(self.P)
        M = _sp.bmat([[Dm, Pm], [Pm.conj().T, None]], format="csc")
        return _sla.splu(M)

    def light(self, k, mu=0.0, want_vectors=False):
        """S(k) = [P^dag D^-1 P]^-1 and (optionally) X = D^-1 P S, via the bordered system (regular on shell)."""
        Dm = self.D(k, mu)
        lu = self.bordered_lu(Dm)
        rhs = np.zeros((self.d + 4, 4), complex); rhs[self.d:, :] = np.eye(4)
        sol = lu.solve(rhs)
        X = sol[:self.d]; S = -sol[self.d:]
        if want_vectors:
            # left vectors: Y^dag = S P^dag D^-1, i.e. D^dag Y = P S^dag, P^dag Y = 1
            lu2 = self.bordered_lu(Dm.conj().T.tocsc())
            sol2 = lu2.solve(rhs)
            Y = sol2[:self.d]
            return S, X, Y
        return S
