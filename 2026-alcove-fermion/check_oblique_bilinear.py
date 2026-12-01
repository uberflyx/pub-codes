"""Oblique-facet witness in the paper's conventions.
Cells: '-' at theta(x), '+' at y; m = unit vector from the '-' cell to the '+' cell; n = reflection normal.
S = a_- psibar_- psi_- + a_+ psibar_+ psi_+ - w [ psibar_- (1 - gamma_m) U psi_+ + psibar_+ (1 + gamma_m) U^* psi_- ].
Basis: gamma_n = diag(1,1,-1,-1), tangential gammas [[0, sigma_j],[sigma_j, 0]].
Reports the reflected norm of every neutral monomial of the + cell and the smallest eigenvalue of their Gram matrix.
"""
import itertools
import numpy as np
import check_crossing_gram as cg

s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)]
Z = np.zeros((2, 2)); I2 = np.eye(2)
g_n = np.block([[I2, Z], [Z, -I2]]).astype(complex)
g_t = [np.block([[Z, sj], [sj, Z]]) for sj in s]
bit = lambda i: 1 << i
PSI = {'+': 0, '-': 8}; PSIBAR = {'+': 4, '-': 12}

def weight(am, ap, w, phi, U):
    gm = np.cos(phi) * g_n + np.sin(phi) * g_t[0]
    blocks = {('-', '-'): am * np.eye(4), ('+', '+'): ap * np.eye(4),
              ('-', '+'): -w * (np.eye(4) - gm) * U, ('+', '-'): -w * (np.eye(4) + gm) * np.conj(U)}
    E = {0: 1.0 + 0j}
    for (ci, cj), M in blocks.items():
        for a in range(4):
            for b in range(4):
                if abs(M[a, b]) > 1e-15:
                    sg, mon = cg.mul(bit(PSIBAR[ci] + a), bit(PSI[cj] + b))
                    E = cg.pmul(E, {0: 1.0, mon: -M[a, b] * sg})
    return E

def gram_neutral(E):
    mons = [i for i in range(256) if bin(i & 0x0F).count('1') == bin(i >> 4).count('1')]
    th = {i: cg.theta_monomial(i, -1) for i in mons}
    G = np.zeros((len(mons), len(mons)), complex)
    for p, i in enumerate(mons):
        si, mi = th[i]
        for q, j in enumerate(mons):
            s1, mm = cg.mul(mi, j)
            if not s1:
                continue
            rest = cg.FULL ^ mm
            c = E.get(rest)
            if c is None:
                continue
            s2, _ = cg.mul(rest, mm)
            G[p, q] = si * s1 * s2 * c
    return mons, G

def name(mask):
    return ''.join(f"psi{a+1} " for a in range(4) if mask >> a & 1) + ''.join(f"psibar{a+1} " for a in range(4) if mask >> (4 + a) & 1)

for am, ap, w, phi, U in [(1.3, 0.8, 0.6, 0.0, 1.0), (1.3, 0.8, 0.6, 0.7, 1.0), (2.0, 2.0, 1.0, np.pi / 3, np.exp(0.9j)), (0.5, 1.7, 0.4, 1.2, np.exp(-2.1j))]:
    E = weight(am, ap, w, phi, U)
    mons, G = gram_neutral(E)
    Z0 = G[mons.index(0), mons.index(0)]
    ev = np.linalg.eigvalsh((G + G.conj().T) / 2)
    d = np.real(np.diag(G))
    k = int(np.argmin(d))
    print(f"a- = {am}, a+ = {ap}, w = {w}, angle = {phi:.3f}, phase = {np.angle(U):+.2f}:  Z = {Z0.real:.6f} (a-^4 a+^4 = {am**4*ap**4:.6f});"
          f"  min eig of neutral Gram = {ev.min():.6f}")
    print(f"    most negative unnormalised Gram diagonal {d[k]:.6f} (divide by Z) for F = {name(mons[k])}; -w^2 sin^2 = {-w**2*np.sin(phi)**2:.6f}; bilinear psibar1 psi2: {d[mons.index((1 << 1) | (1 << 4))]:.6f} against -w^2 sin^2 a-^2 a+^2 = {-w**2*np.sin(phi)**2*am**2*ap**2:.6f};"
          f" entries equal to it: {[name(mons[i]).strip() for i in range(len(mons)) if abs(d[i]-d[k]) < 1e-9]}")
