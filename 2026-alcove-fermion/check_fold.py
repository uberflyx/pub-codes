#!/usr/bin/env python3
"""Floating-point check of the folded slab identity behind the zero-free window inequality,
||[D(k;mu) - D(0;mu)] f||^2 <= 96 t0 ||f|| ||D(k;mu) f||, using the second builder my_alcove.py.
Also checks that D(0) and D(0)^dagger act on the 16-dimensional vector profiles as the omega_j.
Usage: python check_fold.py"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def check():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from my_alcove import Cell, E4, FAM_LONG, G5, I4, SparseOp, gdot, pkey

    cell = Cell()
    op = SparseOp(cell)
    N = cell.N
    I = sp.eye(8*N, format="csr")
    rows, cols = op.rows, op.cols
    affine = op.isaff
    rng = np.random.default_rng(7109)
    samples = [np.array([.19, -.71, .96, .57]), np.array([1.e-9, 0, 0, 0]),
               np.array([np.pi, 0, 0, 0]), np.array([0, np.pi, np.pi, 0])]
    residuals = np.zeros(7)
    counts = set()
    for rho in FAM_LONG:
        n = rho/np.sqrt(2)
        reflection = E4 - np.outer(rho, rho)
        partner = np.array([cell.idx[pkey(reflection @ p)] for p in cell.pts])
        step = next(v for v in FAM_LONG if abs(v @ rho) == 1)
        t = step * (step @ rho)
        anchors = np.broadcast_to(np.array([0*t, t])[:, None, :], (2, N, 4)).copy()
        points = anchors + cell.pts[None, :, :]
        anchors -= np.floor((points @ rho + 1)/2).astype(int)[..., None]*rho
        height = (anchors + cell.pts[None, :, :]) @ rho
        assert np.max(abs(height)) < 1 and np.min(abs(height)) > 1.e-6
        pos = height.ravel() > 0
        assert np.array_equal(pos.reshape(2, N), ~pos.reshape(2, N)[:, partner])
        is_cross_rho = np.array([abs(g @ n) > 1-1.e-12
            for hop_list in cell.hops for _, g, _, _, _, _ in hop_list])

        lifted_rows = np.concatenate([rows, N+rows])
        lifted_cols, translations = [], []
        for a in range(2):
            target = anchors[a, rows]+op.rhos
            b = np.rint(target @ rho).astype(int) % 2
            lifted_cols.extend(N*b+cols)
            translations.extend(target-anchors[b, cols])
        lifted_cols = np.asarray(lifted_cols)
        translations = np.asarray(translations)
        periods = np.rint((translations @ rho)/2).astype(int)
        crosses = np.tile(is_cross_rho, 2)
        assert np.array_equal(crosses, pos[lifted_rows] != pos[lifted_cols])
        assert np.all(periods[~crosses] == 0)
        assert np.all(periods[crosses & pos[lifted_rows]] >= 0)
        assert np.all(periods[crosses & ~pos[lifted_rows]] <= 0)

        parallel_affine = affine & (abs(op.rhos @ rho) == 2)
        assert parallel_affine.sum() == 96
        assert np.all(np.tile(parallel_affine, 2) <= crosses)
        counts.add((int(sum(crosses)), int(sum(crosses & (periods == 0)))))
        refl_translation = (anchors @ reflection.T) - anchors[:, partner]
        assert np.max(abs(refl_translation @ rho)) == 0
        j_row = np.arange(2*N)
        j_col = np.concatenate([partner, N+partner])
        z = sp.diags(np.repeat(np.where(pos, 1, -1), 4), dtype=float, format="csr")
        hop_weights = np.tile(op.blocks, (2, 1, 1))

        def sparse(rows, cols, blocks):
            rr = np.broadcast_to(4*rows[:, None, None]+np.arange(4)[None, :, None], blocks.shape)
            cc = np.broadcast_to(4*cols[:, None, None]+np.arange(4)[None, None, :], blocks.shape)
            return sp.coo_matrix((blocks.ravel(), (rr.ravel(), cc.ravel())), shape=I.shape).tocsr()

        for k in samples:
            m = 3.6
            tau = (k @ rho) % (2*np.pi)
            phase = np.exp(1j*(translations @ k))
            D = sparse(lifted_rows, lifted_cols, hop_weights*phase[:, None, None])+(cell.T-m)*I
            J = sparse(j_row, j_col,
                       -np.exp(1j*(refl_translation.reshape(-1, 4) @ k))[:, None, None]*gdot(n))
            alpha = np.pi/2-tau/2
            Vdiag = np.exp(1j*alpha*pos)
            V = sp.diags(np.repeat(Vdiag, 4), format="csr")
            X = V @ D @ V.conj().T @ J
            H = (z @ X + (z @ X).conj().T)/2
            # Fold the spin-projector energies onto the source of each directed crossing.
            rr = lifted_cols[crosses]
            E = sparse(rr, rr, -hop_weights[crosses])
            s = np.sin(tau/2)
            residuals[0] = max(residuals[0], abs(J @ J - I).max())
            residuals[1] = max(residuals[1], abs(J @ H @ J - s*E).max())

            f = rng.normal(size=(N, 4))+1j*rng.normal(size=(N, 4))
            f /= np.linalg.norm(f)
            df = (op.D(k, -m) @ f.ravel()).reshape(N, 4)
            f_lift = np.exp(1j*(anchors @ k))[:, :, None]*f
            df_lift = np.exp(1j*(anchors @ k))[:, :, None]*df
            residuals[2] = max(residuals[2], np.linalg.norm(D @ f_lift.ravel() - df_lift.ravel()))
            # Check the embedded affine norm identity independently of the fold.
            f_src = f[cols[parallel_affine]]
            A = -op.blocks[parallel_affine]
            energy = np.einsum('wi,wij,wj->', f_src.conj(), A, f_src).real
            phase_err = np.exp(1j*(op.rhos[parallel_affine] @ k))-1
            action = phase_err[:, None]*np.einsum('wij,wj->wi', A, f_src)
            t0 = 2*np.sqrt(2)
            residuals[3] = max(residuals[3], abs(np.linalg.norm(action)**2-8*t0*s*s*energy))
            assert s*energy <= np.linalg.norm(df)+1.e-12

    # Zone-centre vector representation and eigenvalue check.
    first = cell.pts[0]
    from certify_window import geometry
    group, _, _ = geometry()
    # Match orientations by their images of the reference incentre.
    from my_alcove import CENTRE, GAM
    assert np.linalg.norm(first-CENTRE) < 1.e-13
    permutation = np.array([cell.idx[pkey(w @ CENTRE / 2)] for w in group])
    U = np.empty((N, 4, 4, 4), complex)
    U[permutation] = np.einsum("wij,iab->wajb", group/2, GAM)
    U = U.reshape(4*N, 16)/np.sqrt(N)
    D0 = op.D()
    M2 = 2*sum(t*np.outer(n, n) for t, n, *_ in cell.hops[0])
    residuals[4] = np.linalg.norm(D0 @ U - U @ np.kron(M2, I4))
    residuals[5] = np.linalg.norm(D0.conj().T @ U - U @ np.kron(M2, I4))
    residuals[6] = np.linalg.norm(U.conj().T @ U - np.eye(16))
    assert max(residuals) < 1.e-10
    print("Directed crossing counts per two-cell slab (both, central):", sorted(counts))
    print("Maximum residuals for J^2, folded form, lift, affine norm identity,", flush=True)
    print("D0 on V, D0* on V, and V isometry:", residuals, flush=True)
    print("Geometric 2M eigenvalues:", np.linalg.eigvalsh(M2), flush=True)
    H = sp.kron(sp.eye(N), G5, format="csc") @ op.D(mu=-3)
    eig = sla.eigsh(H, k=16, sigma=0.0, tol=1.e-9, return_eigenvectors=False)
    print("Sorted singular values at Gamma and M=3 (diagnostic):", np.sort(abs(eig)))


if __name__ == "__main__":
    check()
