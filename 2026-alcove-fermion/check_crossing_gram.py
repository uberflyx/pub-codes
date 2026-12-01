"""Exact all-grades reflected Gram matrix for one crossing pair of the alcove Wilson fermion.

Two alcoves C_- and C_+ = theta C_- share a wall in the reflection layer, with unit normal n from - to +.
In the eigenbasis of gamma_n = diag(+1, +1, -1, -1) the action is

    S = m (psibar_+ psi_+ + psibar_- psi_-) - t [ psibar_- (1 - gamma_n) psi_+ + psibar_+ (1 + gamma_n) psi_- ].

Generators (bit positions): psi_+a 0..3, psibar_+a 4..7, psi_-a 8..11, psibar_-a 12..15.
Reflection (antilinear, order reversing):  Theta psi_+a = eps * s_a * psibar_-a,  Theta psibar_+a = eps * s_a * psi_-a,
with s_a the eigenvalue of gamma_n and eps = -1 (the paper's convention) or +1 (the other sign).
The script integrates exp(-S) Theta(F_i) F_j over all 16 generators for the 256 monomials F of the + half
and prints the smallest eigenvalue of the Gram matrix for both conventions and several (m, t).
"""
import itertools
import numpy as np

NB = 16
S_EIG = [1, 1, -1, -1]


def mul(a, b):
    """Product of two monomials given as (bitmask) -> (sign, bitmask) or (0, 0)."""
    if a & b:
        return 0, 0
    sign = 1
    # count pairs (i in a, j in b) with i > j
    bb = b
    while bb:
        j = bb & -bb
        if bin(a & ~((j << 1) - 1)).count("1") & 1:
            sign = -sign
        bb ^= j
    return sign, a | b


def pmul(p, q):
    out = {}
    for a, ca in p.items():
        for b, cb in q.items():
            s, m = mul(a, b)
            if s:
                out[m] = out.get(m, 0.0) + s * ca * cb
    return out


def weight(m, t):
    """exp(-S) as a polynomial: a product of (1 + c * even monomial) factors."""
    E = {0: 1.0}
    bit = lambda i: 1 << i
    terms = []
    for a in range(4):
        # -m psibar_+a psi_+a  and  -m psibar_-a psi_-a
        s, mon = mul(bit(4 + a), bit(a)); terms.append((-m * s, mon))
        s, mon = mul(bit(12 + a), bit(8 + a)); terms.append((-m * s, mon))
        if S_EIG[a] == -1:      # + t psibar_-a (1 - gamma_n)_aa psi_+a
            s, mon = mul(bit(12 + a), bit(a)); terms.append((2 * t * s, mon))
        else:                   # + t psibar_+a (1 + gamma_n)_aa psi_-a
            s, mon = mul(bit(4 + a), bit(8 + a)); terms.append((2 * t * s, mon))
    for c, mon in terms:
        E = pmul(E, {0: 1.0, mon: c})
    return E


def theta_monomial(mask, eps):
    """Theta of a + half monomial (ascending bit order) -> (sign, mask) in the - half."""
    gens = [i for i in range(8) if mask >> i & 1]
    sign, out = 1, 0
    for g in reversed(gens):                    # order reversal
        a = g % 4
        img = (12 + a) if g < 4 else (8 + a)    # psi_+a -> psibar_-a,  psibar_+a -> psi_-a
        s, out = mul(out, 1 << img)
        sign *= s * eps * S_EIG[a]
    return sign, out


FULL = (1 << NB) - 1


def gram(m, t, eps):
    E = weight(m, t)
    G = np.zeros((256, 256))
    th = [theta_monomial(i, eps) for i in range(256)]
    for i in range(256):
        si, mi = th[i]
        for j in range(256):
            s1, mm = mul(mi, j)                 # Theta(F_i) F_j
            if not s1:
                continue
            rest = FULL ^ mm
            c = E.get(rest)
            if c is None:
                continue
            s2, top = mul(rest, mm)             # E-term times the monomial, brought to canonical order
            G[i, j] = si * s1 * s2 * c          # integral of the canonical top monomial is +1
    return G


if __name__ == "__main__":
    for m, t in [(1.0, 0.3), (0.2, 1.0), (-0.7, 1.0), (29.0, 8.0), (-3.0, 0.5)]:
        for eps in (-1, +1):
            G = gram(m, t, eps)
            asym = np.abs(G - G.T).max()
            ev = np.linalg.eigvalsh((G + G.T) / 2)
            print(f"m = {m:6.2f}, t = {t:5.2f}, eps = {eps:+d}: Z = {G[0, 0]:12.5f}, asymmetry {asym:.1e}, "
                  f"min eig {ev.min():.3e}, max eig {ev.max():.3e}, rank {int(np.sum(abs(ev) > 1e-9))}")
