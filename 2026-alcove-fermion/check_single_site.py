"""Check: the single-site Wilson fermion on D4 at a general Wilson parameter, short-root layer x4 = 0.

    D_s(k) = mu + r_w W(k) + i gamma.V(k),   W = (1/12) sum_rho [1 - cos(k.rho)],   V_i = (1/3) sin k_i sum_{j != i} cos k_j

(the bond-projector action of the paper's Table I is r_w = sqrt2; the value written r = 1/sqrt2 in the literature that
normalises the hop as w (r - gamma.n) with unit n is r_w = 1).

(a) the operator above against the hop form  mu + sum_rho t [ r' - (r' - gamma.rho_hat) e^{i k.rho} ]  with
    t = sqrt2/12 and r' = r_w / sqrt2;
(b) zero spatial momentum: eigenvalues of -gamma_4 G(0; -tau) by quadrature, against the two-root closed form
        (r_w - 1) z^2 - 2 (mu + r_w) z + (r_w + 1) = 0,
        -gamma_4 G(-tau) = A_- z1^tau P_-  -  A_+ z2^(-tau) P_+ ,
        A_+ = 2/[(r_w - 1)(z2 - z1)],   A_- = 2/[(r_w + 1)(1/z1 - 1/z2)],
    z1 the root inside the unit circle and z2 the root outside (z2 < -1 when 0 < r_w < 1);
(c) the zone-edge channel p = (pi/2, pi/2, pi/2): the covariance between the layers x4 = -1 and x4 = +1 against
        a = (2A/B^2) [ 1 - (2A^2 + B^2) / (2 |A| sqrt(A^2 + B^2)) ],   A = mu + 2 r_w,  B^2 = 1/3,
    and the same-layer covariance (which must be a multiple of 1 for the bilinear argument).
"""
import numpy as np
from my_alcove import GAM, I4, gdot, LONG

t = np.sqrt(2) / 12
P_plus = (I4 + GAM[3]) / 2
P_minus = (I4 - GAM[3]) / 2


def symbol(k, mu, rw):
    c = np.cos(k); s = np.sin(k)
    W = sum(1 - np.cos(k @ rho) for rho in LONG) / 12
    V = np.array([s[i] * (c.sum() - c[i]) / 3 for i in range(4)])
    return (mu + rw * W) * I4 + 1j * gdot(V)


def symbol_hops(k, mu, rw):
    rp = rw / np.sqrt(2)
    D = mu * I4.copy()
    for rho in LONG:
        D = D + t * (rp * I4 - (rp * I4 - gdot(rho / np.sqrt(2))) * np.exp(1j * (k @ rho)))
    return D


rng = np.random.default_rng(5)
worst = 0
for _ in range(50):
    k = rng.uniform(-np.pi, np.pi, 4); rw = rng.uniform(0.2, 3)
    worst = max(worst, np.abs(symbol(k, 0.37, rw) - symbol_hops(k, 0.37, rw)).max())
print("(a) |mu + r_w W + i gamma.V - hop form| over 50 random (k, r_w): %.1e" % worst)
k = np.array([0, 0, 0, 0.731])
print("    at p = 0: |D - (mu + r_w(1 - cos k4) + i gamma_4 sin k4)| = %.1e"
      % np.abs(symbol(k, 0.2, 0.8) - ((0.2 + 0.8 * (1 - np.cos(k[3]))) * I4 + 1j * np.sin(k[3]) * GAM[3])).max())

nk = 8192
ks = (np.arange(nk) + 0.5) * 2 * np.pi / nk - np.pi
print("\n(b) zero spatial momentum, eigenvalues of -gamma_4 G(0; -tau)")
for rw in (0.5, 1.0, np.sqrt(2), 2.5):
    for mu in (0.05, 0.3):
        Dinv = np.array([np.linalg.inv(symbol(np.array([0, 0, 0, kk]), mu, rw)) for kk in ks])
        line = "  r_w = %.4f, mu = %.2f:" % (rw, mu)
        if abs(rw - 1) > 1e-12:
            rts = np.roots([rw - 1, -2 * (mu + rw), rw + 1]).real
            z1 = rts[np.abs(rts) < 1][0]; z2 = rts[np.abs(rts) > 1][0]
            Ap = 2 / ((rw - 1) * (z2 - z1)); Am = 2 / ((rw + 1) * (1 / z1 - 1 / z2))
            line += " z1 = %+.6f, z2 = %+.6f, A+ = %.6f, A- = %.6f" % (z1, z2, Ap, Am)
        else:
            z1 = 1 / (mu + 1); z2 = np.inf; Ap = 0.0; Am = 2 / ((rw + 1) * (1 / z1))
            line += " single root z1 = 1/(mu+1) = %.6f" % z1
        print(line)
        for tau in (2, 3, 4):
            G = (np.exp(-1j * ks * tau)[:, None, None] * Dinv).sum(0) / nk
            M = -GAM[3] @ G
            closed = Am * z1 ** tau * P_minus - (Ap * z2 ** (-tau) if np.isfinite(z2) else 0.0) * P_plus
            ev = np.linalg.eigvalsh((M + M.conj().T) / 2)
            print("      tau = %d: eigenvalues %s ; |quadrature - closed form| = %.1e"
                  % (tau, np.array2string(ev, precision=7, suppress_small=False), np.abs(M - closed).max()))

print("\n(c) zone-edge channel p = (pi/2, pi/2, pi/2)")
p = np.array([np.pi / 2] * 3)
kk = 0.613
print("    |D(p, k4) - (A + i B gamma_u cos k4)| = %.1e  (A = mu + 2 r_w, B = 1/sqrt3, gamma_u = (g1+g2+g3)/sqrt3)"
      % np.abs(symbol(np.array([*p, kk]), 0.3, 1.3) - ((0.3 + 2.6) * I4 + 1j * np.cos(kk) * (GAM[0] + GAM[1] + GAM[2]) / 3)).max())
for rw in (0.5, 1.0, np.sqrt(2), 2.5):
    for mu in (0.0, 0.3, -2 * rw - 0.7):
        Dinv = np.array([np.linalg.inv(symbol(np.array([*p, q]), mu, rw)) for q in ks])
        Gm = (np.exp(-2j * ks)[:, None, None] * Dinv).sum(0) / nk
        Gp = (np.exp(+2j * ks)[:, None, None] * Dinv).sum(0) / nk
        G0 = Dinv.sum(0) / nk
        A = mu + 2 * rw; B2 = 1 / 3
        a = (2 * A / B2) * (1 - (2 * A * A + B2) / (2 * abs(A) * np.sqrt(A * A + B2)))
        g0 = A / (abs(A) * np.sqrt(A * A + B2))
        ev = np.linalg.eigvalsh(-a * GAM[3])
        print("  r_w = %.4f, mu = %+.4f (A = %+.4f): a = %+.6e ; |G(-2) - a 1| = %.1e, |G(+2) - a 1| = %.1e ; "
              "same layer |G(0) - g0 1| = %.1e (g0 = %+.5f) ; one-particle form -a gamma_4 has eigenvalues %s ; bilinear -a^2 = %.4e"
              % (rw, mu, A, a, np.abs(Gm - a * I4).max(), np.abs(Gp - a * I4).max(), np.abs(G0 - g0 * I4).max(), g0,
                 np.array2string(ev, precision=3), -a * a))
