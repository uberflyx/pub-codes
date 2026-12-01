"""One-loop matching constant C_h of the gauge coupling for the alcove fermion (and controls).

C_h is the coefficient of F_12^2 in the one-loop fermion determinant in a constant background, less the
continuum integrand cut off by (1 - k^2/R^2)^3 inside |k| < R = pi/2, plus that integral in closed form with the
MS-bar logarithm. The zone integral uses scrambled Sobol points; the light 4x4 block is traced exactly and the
rest with random-phase probes. Each replica is independent; the error is the standard error over replicas.

The two alcove runs behind C_h = 0.162(3) (combined with inverse-variance weights; results in dbeta_runs/):
  python dbeta_integrate.py . --radial --metis --power 6 --replicas 8 --probes 16 --seed 180
  python dbeta_integrate.py . --radial --metis --power 7 --replicas 8 --probes 16 --seed 8180 --color 2
The first argument is the directory containing alcove_paper.py. --metis needs pymetis.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

args = argparse.ArgumentParser()
args.add_argument("source")
args.add_argument("--carrier", choices=("alcove", "merged", "cube", "site"), default="alcove")
args.add_argument("--mass", type=float, default=0)
args.add_argument("--power", type=int, default=7)
args.add_argument("--replicas", type=int, default=8)
args.add_argument("--probes", type=int, default=4)
args.add_argument("--seed", type=int, default=180)
args.add_argument("--workers", type=int, default=4)
args.add_argument("--exact", action="store_true")
args.add_argument("--metis", action="store_true")
args.add_argument("--radial", action="store_true")
args.add_argument("--color", type=int, default=0, help="distance for graph-coloured trace probes")
args.add_argument("--out", type=Path)
opt = args.parse_args()
sys.path.insert(0, opt.source)

import alcove_paper as ap
import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.linalg import inv
from scipy.sparse.linalg import splu
from scipy.stats import qmc

if opt.carrier == "alcove":
    graph = ap.graph
elif opt.carrier == "merged":
    graph = ap.merged192()
else:
    roots = np.vstack([np.eye(4), -np.eye(4)]) if opt.carrier == "cube" else ap.roots
    length = np.linalg.norm(roots[0])
    weight = 0.5 if opt.carrier == "cube" else np.sqrt(2) / 12
    graph = ap.Graph(np.zeros((1, len(roots)), dtype=int), roots[None] / length,
                     roots[None], np.full(len(roots), weight), np.zeros((1, 4)), opt.carrier)

volume = 1 if opt.carrier == "cube" else 2
radius = np.pi / 2
kinetic_log = 1 / (12 * np.pi**2)
P = graph.P
G5 = sparse.kron(sparse.eye(graph.N), ap.g5, format="csr")
dx = graph.ds[:, :, 0]
dy = graph.ds[:, :, 1]
if opt.color:
    from scipy.linalg import hadamard
    neighbourhood = [set(row) for row in graph.dest.tolist()]
    colours = np.full(graph.N, -1)
    for i in range(graph.N):
        nearby = {i}
        for _ in range(opt.color):
            nearby |= set().union(*(neighbourhood[j] for j in nearby))
        used = set(colours[list(nearby)])
        colours[i] = next(j for j in range(graph.N + 1) if j not in used)
    dilution = 1 << int(colours.max()).bit_length()
    assert opt.probes % dilution == 0, (dilution, opt.probes)
    codes = hadamard(dilution)[np.repeat(colours, 4), :]
if opt.metis:
    import pymetis
    adjacency = [sorted(set(row) - {i}) for i, row in enumerate(graph.dest.tolist())]
    ordering = np.asarray(pymetis.nested_dissection(adjacency=adjacency)[0])
    permutation = (4 * ordering[:, None] + np.arange(4)).ravel()
    inverse_permutation = np.argsort(permutation)


def continuum(k, mass):
    square = np.dot(k, k)
    if square >= radius**2:
        return 0.0
    den = square + mass**2
    cutoff = (1 - square / radius**2)**3
    return cutoff * (2 / den**2 - 16 * k[0]**2 * k[1]**2 / den**4)


def continuum_radial(mass):
    if mass == 0:
        return kinetic_log * (np.log(radius**2) - 11 / 6) - 7 / (144 * np.pi**2)

    def radial(t):
        den = t + mass**2
        return (1 - t / radius**2)**3 * (2 * t / den**2 - (2 / 3) * t**3 / den**4)

    return quad(radial, 0, radius**2, epsabs=1e-10)[0] / (16 * np.pi**2)


def point(k, rng):
    phase = np.exp(1j * np.einsum("wfi,i->wf", graph.ds, k))

    def matrix(factor):
        blocks = graph.blocks * (phase * factor)[:, :, None, None]
        return sparse.coo_matrix((blocks.ravel(), (graph.rr, graph.cc)),
                                 shape=(graph.d, graph.d)).tocsc()

    D = matrix(1) + sparse.eye(graph.d, format="csc") * (opt.mass + graph.T)
    B, A, E = matrix(1j * dx), matrix(1j * dy), matrix(-dx * dy)
    words = ((-0.5, (B, A, B, A)), (0.25, (B, E, A)), (0.25, (B, A, E)))
    if graph.N == 1:
        S = inv(D.toarray())
        B, A, E = (V.toarray() for V in (B, A, E))
        SB, SA, SE = S @ B, S @ A, S @ E
        pair = SB @ SA
        full = (-0.5*np.trace(pair @ pair)
                + 0.25*np.trace(SB @ SE @ SA + pair @ SE)).real
        return np.array([full - continuum(k, opt.mass), 0.0])

    if opt.exact:
        S = inv(D.toarray())
        X = S @ P
        Y = P.conj().T @ S
        R = S - X @ np.linalg.solve(P.conj().T @ X, Y)

        def f(G):
            total = 0.0
            for coef, sequence in words:
                product = G @ sequence[0].toarray()
                for vertex in sequence[1:]:
                    product = product @ (G @ vertex.toarray())
                total += coef * np.trace(product).real
            return total

        return np.array([f(S) - continuum(k, opt.mass), f(R)])

    if opt.metis:
        lu = splu(D[permutation, :][:, permutation], permc_spec="NATURAL",
                  diag_pivot_thresh=0)

        def solve(rhs):
            return lu.solve(rhs[permutation])[inverse_permutation]
    else:
        solve = splu(D, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0).solve
    X = solve(np.array(P, order="F"))
    Y = ap.g5 @ (G5 @ X).conj().T
    Z = X @ inv(P.conj().T @ X)

    def heavy(rhs):
        return solve(rhs) - Z @ (Y @ rhs)

    if opt.color:
        probes = rng.choice((1, 1j, -1, -1j), size=(graph.d, opt.probes // dilution))
        probes = (probes[:, :, None] * codes[:, None, :]).reshape(graph.d, opt.probes)
    else:
        probes = rng.choice((1, 1j, -1, -1j), size=(graph.d, opt.probes))
    hard = 0.0
    difference = 0.0
    for coefficient, sequence in words:
        value = probes
        for vertex in reversed(sequence):
            value = heavy(vertex @ value)
        hard += coefficient * np.vdot(probes, value).real / opt.probes

        # Cyclic form of the telescoping trace, with one exact rank-four factor.
        for j in range(len(sequence)):
            # R precedes the replaced factor in the original word.
            value = Z
            for vertex in reversed(sequence[:j]):
                value = heavy(vertex @ value)
            for vertex in reversed(sequence[j + 1:]):
                value = solve(vertex @ value)
            difference += coefficient * np.trace(Y @ (sequence[j] @ value)).real
    return np.array([hard + difference - continuum(k, opt.mass), hard])


def integrate(replica):
    rng = np.random.default_rng(opt.seed + replica + 100000)
    sobol = qmc.Sobol(4, scramble=True, seed=opt.seed + replica)
    widths = np.array([np.pi, np.pi, np.pi, np.pi / volume])
    if opt.radial:
        faces = []
        for j in range(4):
            u = qmc.Sobol(4, scramble=True, seed=opt.seed + replica * 4 + j).random_base2(opt.power - 2)
            t = np.sqrt(u[:, 3])
            coords = np.insert(u[:, :3], j, 1.0, axis=1)
            sample = coords * t[:, None] * widths
            faces.extend(point(k, rng) * (2 * r**2) for k, r in zip(sample, t))
        results = np.array(faces) / volume
    else:
        points = sobol.random_base2(opt.power) * widths
        results = np.array([point(k, rng) for k in points]) / volume
    integral = results.mean(axis=0)
    integral[0] += continuum_radial(opt.mass)
    return replica, integral.tolist()


if __name__ == "__main__":
    estimates = []
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for replica, result in pool.map(integrate, range(opt.replicas)):
            estimates.append(result)
            print(replica, *result, flush=True)
    mean = np.mean(estimates, axis=0)
    stderr = np.std(estimates, axis=0, ddof=1) / np.sqrt(opt.replicas) if opt.replicas > 1 else [None, None]
    print("mean", mean, "replica standard error", stderr, flush=True)
    if opt.out:
        opt.out.write_text(json.dumps(dict(options=vars(opt), estimates=estimates,
                                           mean=list(mean), stderr=list(stderr)), default=str, indent=2) + "\n")
