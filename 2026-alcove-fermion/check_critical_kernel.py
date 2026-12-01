"""Check: the numerical statement after Proposition (critical masses): at each of the 16 masses
mu_S = -sum_{j in S} omega_j the Hermitian matrix gamma_5 D(0; mu_S) has four near-zero eigenvalues and a fifth
of absolute value at least 2.453.  

Also: exact sign determination of the characteristic polynomial of 2 sum t n n^T at the paper's rational brackets,
in Q(sqrt2), without floating point.
"""
import itertools
from fractions import Fraction as Fr
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from my_alcove import Cell, SparseOp, G5

c = Cell(); op = SparseOp(c)
D0 = op.D(None, 0.0)
G5big = sp.kron(sp.identity(c.N, format="csc"), sp.csc_matrix(G5), format="csc")
M = sum(h[0] * np.outer(h[1], h[1]) for h in c.hops[0])
omega = 2 * np.linalg.eigvalsh(M)
print("omega =", omega, " sum =", omega.sum(), " 2T =", 2 * c.T)
sums = sorted(sum(omega[j] for j in S) for r in range(5) for S in itertools.combinations(range(4), r))
worst = 1e9
for mu_abs in sums[:8]:        # the other eight follow from the symmetry about -T
    H = (G5big @ (D0 - mu_abs * sp.identity(op.d, format="csc"))).tocsc()
    herm = abs(H - H.conj().T).max()
    sig = 0.37                                           # shift away from the exact zeros
    vals = sla.eigsh(H, k=12, sigma=sig, which="LM", return_eigenvectors=False, tol=1e-8, ncv=96)
    a = np.sort(np.abs(vals))
    nz = int((a < 1e-7).sum())
    fifth = a[nz] if nz < len(a) else np.nan
    worst = min(worst, fifth)
    nearest = min(abs(mu_abs - s) for s in sums if abs(s - mu_abs) > 1e-9)
    print("mu = -%10.6f: near-zero eigenvalues %d (max |.| %.1e), next |eigenvalue| %.6f ; nearest other subset sum at distance %.6f ; Hermiticity %.1e"
          % (mu_abs, nz, a[:nz].max() if nz else 0, fifth, nearest, herm))
print("smallest 'fifth' eigenvalue over the 16 masses: %.6f (paper: at least 2.453)" % worst)

# exact signs of p(x) = x^4 - 24(1+s)x^3 + (384+480 s)x^2 - (4608+1920 s)x + 9216 + 4608 s, s = sqrt2, at rational x
def sign_a_b_sqrt2(a, b):
    """exact sign of a + b sqrt2 for rationals a, b."""
    if a >= 0 and b >= 0:
        return 0 if (a == 0 and b == 0) else 1
    if a <= 0 and b <= 0:
        return -1
    # opposite signs: compare a^2 with 2 b^2
    lhs, rhs = a * a, 2 * b * b
    if lhs == rhs:
        return 0
    return (1 if a > 0 else -1) if lhs > rhs else (1 if b > 0 else -1)

def p_exact(x):
    a = x ** 4 - 24 * x ** 3 + 384 * x ** 2 - 4608 * x + 9216
    b = -24 * x ** 3 + 480 * x ** 2 - 1920 * x + 4608
    return sign_a_b_sqrt2(a, b)

for lo, hi in [("3.994411", "3.994412"), ("8.638649", "8.638650"), ("15.086435", "15.086436"), ("30.221629", "30.221630")]:
    print("  p(%s), p(%s): exact signs %+d, %+d" % (lo, hi, p_exact(Fr(lo)), p_exact(Fr(hi))))
# the polynomial itself against the numerical eigenvalues
s = np.sqrt(2)
coef = [1, -24 * (1 + s), 384 + 480 * s, -(4608 + 1920 * s), 9216 + 4608 * s]
print("roots of the quoted polynomial:", np.sort(np.roots(coef).real))
