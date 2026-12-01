#!/usr/bin/env python3
"""Certificates for the zero-free window at negative bare mass.

Rebuilds the alcove operator at the zone centre in exact integer arithmetic over Q(sqrt2), then
  * brackets the four omega_j by the signs of their characteristic polynomial at rational endpoints,
  * certifies the scalar gaps 0.48 (finite walls) and 2.2942 (all walls) by Cholesky residual bounds,
  * certifies ||D(0;-3) f|| > (5/4)||f|| off the 16-dimensional vector profiles.
Usage: python certify_window.py   (output in certify_window_output.txt)
"""
import itertools
import math
import os
from fractions import Fraction as F

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

I = np.eye(4, dtype=np.int64)
ROOTS = np.array([a*I[i]+b*I[j] for i, j in itertools.combinations(range(4), 2)
                  for a, b in itertools.product((-1, 1), repeat=2)])
A2 = np.array([[2, 2, 0, 0], [0, 2, -2, 0], [0, 0, 2, -2],
               [0, 0, 0, 2], [1, -1, -1, -1]])
WA = [2, 4, 6, 8, 4]
P1 = np.array([[0, 1], [1, 0]], dtype=complex)
P2 = np.array([[0, -1j], [1j, 0]])
P3 = np.diag([1, -1])
G = np.array([np.kron(P3, np.eye(2)), np.kron(P1, P1),
              np.kron(P1, P2), np.kron(P1, P3)])
E = np.eye(4, dtype=complex)

SQ_LO = F(math.isqrt(2 * 10**80), 10**40)
SQ_HI = SQ_LO + F(1, 10**40)
assert SQ_LO**2 < 2 < SQ_HI**2
SQ = float(SQ_LO)
assert max(abs(F(SQ)-s) for s in (SQ_LO, SQ_HI)) < F(1, 2**52)


def geometry():
    """Return the exact matrices 2w, neighbours, and twice each oriented bond."""
    generators = []
    for root in A2:
        numerator = 4*np.outer(root, root)
        denominator = root @ root
        assert np.all(numerator % denominator == 0)
        generators.append(2*I - numerator // denominator)
    group = [2*I]
    lookup = {group[0].tobytes(): 0}
    for w in group:
        for s in generators[1:]:
            assert not np.any((w @ s) % 2)
            y = (w @ s) // 2
            key = y.tobytes()
            if key not in lookup:
                lookup[key] = len(group)
                group.append(y)
    assert len(group) == 1152
    products = np.asarray(group)[:, None, :, :] @ np.asarray(generators)[None, :, :, :]
    assert not np.any(products % 2)
    dest = np.array([[lookup[(product // 2).tobytes()] for product in row] for row in products])
    for f in range(5):
        assert np.array_equal(dest[dest[:, f], f], np.arange(len(group)))
    assert np.all([len(set(row)) == 5 and i not in row for i, row in enumerate(dest)])
    group = np.asarray(group)
    directions = np.einsum("wij,fj->wfi", group, A2)
    exact_vectors = directions * np.array([2, -4, -6, -8, -4])[None, :, None]
    assert not np.any(exact_vectors % 4)
    assert not np.any((exact_vectors // 4).sum(axis=1))
    return group, dest, exact_vectors // 4


def sparse_wilson(group, dest, weighted_normals):
    """Return exact Gaussian integer coefficients of D(0;-3)=A+B sqrt(2)."""
    n = len(group)
    rows = (4*np.arange(n)[:, None, None, None] + np.arange(4)[None, None, :, None])
    cols = (4*dest[:, :, None, None] + np.arange(4)[None, None, None, :])
    shape = (n, 5, 4, 4)
    entries = (np.broadcast_to(rows, shape).ravel(), np.broadcast_to(cols, shape).ravel())
    blocks = np.einsum("wfi,ijk->wfjk", weighted_normals, G)
    blocks[:, 3:] -= np.asarray(WA[3:])[None, :, None, None]*E
    radicals = np.zeros_like(blocks)
    radicals[:, :3] -= np.asarray(WA[:3])[None, :, None, None]*E
    ident = sp.eye(4*n, format="csr")
    A = (sp.csr_matrix((blocks.ravel(), entries), shape=ident.shape)+9*ident).tocsr()
    B = (sp.csr_matrix((radicals.ravel(), entries), shape=ident.shape)+12*ident).tocsr()
    for mat in (A, B):
        mat.eliminate_zeros()
        assert np.all(mat.data.real == np.rint(mat.data.real))
        assert np.all(mat.data.imag == np.rint(mat.data.imag))
        assert np.max(abs(mat.data)) <= 16
        assert np.max(np.diff(mat.indptr)) <= 21
        assert np.max(np.diff(mat.tocsc().indptr)) <= 21
    # U is twice the matrix of unnormalised vector profiles, ordered by reference vector.
    U = np.einsum("wij,iab->wajb", group, G).reshape(4*n, 16)
    assert np.max(abs(U)) <= 4
    assert np.all(U.real == np.rint(U.real)) and np.all(U.imag == np.rint(U.imag))
    assert np.array_equal(U.conj().T @ U, (4*n)*np.eye(16))
    return A, B, U


def gamma(steps):
    u = F(1, 2**53)
    return steps*u/(1-steps*u)


def certify_positive(matrix, assembly, label):
    """Certify A>0 via A approximately R R*, and R S approximately I."""
    n = len(matrix)
    R = la.cholesky(matrix, lower=True, check_finite=False)
    S = la.solve_triangular(R, np.eye(n, dtype=matrix.dtype), lower=True,
                            check_finite=False)
    # Real and imaginary norms evaluated separately, using sums of squares of
    # nonnegative entries. Linear summation of all terms is the error allowance.
    def frob_upper(X):
        upper = sum(F(float(np.sqrt(np.sum(part*part))))
                    for part in (X.real, X.imag))
        return upper*(1+gamma(2*n*n+8)) + F(1, 10**100)

    # Complex product roundoff is bounded componentwise by gamma_(8n+8)
    # times |A|*|B|, with a factor four for real/imaginary arithmetic.
    prod = 4*gamma(8*n+8)
    rnorm, snorm = frob_upper(R), frob_upper(S)
    res_inv = frob_upper(R @ S - np.eye(n))
    res_fac = frob_upper(matrix - R @ R.conj().T)
    inv_error = (1+gamma(2))*res_inv + prod*rnorm*snorm + F(1, 10**90)
    fac_error = (1+gamma(2))*res_fac + prod*rnorm*rnorm + assembly + F(1, 10**90)
    assert inv_error < 1
    margin = ((1-inv_error)/snorm)**2 - fac_error
    print(f"{label}: ||R|| <= {float(rnorm):.9g}, ||S|| <= {float(snorm):.9g}")
    print(f"  assembly allowance {float(assembly):.9g}")
    print(f"  ||RS-I|| <= {float(inv_error):.9g}, ||A-RR*|| <= {float(fac_error):.9g}")
    print(f"  positive-definiteness certificate {float(margin):.9g}", flush=True)
    assert margin > 0
    return margin


def scalar_gap(dest, weights, threshold, label):
    n = len(dest)
    ir, sr = np.zeros((n, n), np.int64), np.zeros((n, n), np.int64)
    for i in weights:
        target = sr if i < 3 else ir
        target[np.arange(n), dest[:, i]] -= WA[i]
        target[np.diag_indices(n)] += WA[i]
    matrix = ir.astype(float) + SQ*sr
    matrix[np.diag_indices(n)] -= float(threshold)
    matrix += float((1+threshold)/n)
    # Entries before rounding bounded by 64; each expression has <= 6 operations.
    assembly = n * (64*gamma(8) + F(12, 2**52))
    certify_positive(matrix, assembly, label)


def zone_centre(group, dest, vectors):
    n = len(group)
    A, B, U = sparse_wilson(group, dest, vectors)
    a, b = A.conj().T, B.conj().T
    integer = (a @ A + 2*(b @ B)).toarray()
    radical = (a @ B + b @ A).toarray()
    assert np.max(abs(integer)) < 4096
    assert np.max(abs(radical)) < 4096
    # V-projector is UU*/(4n). Lift it by 4.
    lifted = U @ U.conj().T
    assert np.max(abs(lifted)) <= 256
    matrix = integer + SQ*radical
    matrix += lifted / n
    matrix[np.diag_indices(4*n)] -= 25/16
    assert np.array_equal(matrix, matrix.conj().T)
    # Exact Gram coefficients and lift numerator are Gaussian integers.
    # Use per-entry complex error bound (twice the component bound).
    assembly = 4*n * (2*16384*gamma(10) + F(8192, 2**52))
    certify_positive(matrix, assembly, "Gamma: singular gap > 5/4 on V-perp at M=3")


def endpoint():
    def polynomial(x, s):
        return (x**4-24*(1+s)*x**3+(384+480*s)*x**2
                -(4608+1920*s)*x+9216+4608*s)
    for idx, (lo, hi) in enumerate([("3.994411", "3.994412"), ("8.638649", "8.638650"),
                                    ("15.086435", "15.086436"), ("30.221629", "30.221630")]):
        for x, sign in ((F(lo), (-1)**idx), (F(hi), -(-1)**idx)):
            assert all(sign*polynomial(x, s) > 0 for s in (SQ_LO, SQ_HI))
        print(f"omega_{idx+1} in ({lo}, {hi})")


def main():
    group, dest, vectors = geometry()
    endpoint()
    scalar_gap(dest, range(1, 5), F("0.48"), "finite-wall scalar gap > 0.48")
    scalar_gap(dest, range(5), F("2.2942"), "all-wall Gamma scalar gap > 2.2942")
    zone_centre(group, dest, vectors)


if __name__ == "__main__":
    main()
