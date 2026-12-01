# Code for "A Wilson fermion on the alcoves of the F4 lattice"

M. A. Cox, *A Wilson fermion on the alcoves of the F4 lattice*, manuscript in preparation for *Physical Review D* (2026).

These scripts reproduce the numbers in the paper.
Each one is self-contained Python (3.9 or later) using numpy and scipy, plus matplotlib for the figures.
Every script states at its top what it computes, and a saved `*_output.txt` next to it shows a full run, so a reader can compare without running anything.
Units are the lattice unit, h = 1.

## The two builders

The free alcove operator D(k; mu) is built twice, by different routes, so that no result rests on one implementation.

| File | What it is |
|---|---|
| `alcove_paper.py` | Main builder. Generates the 1152 alcoves of one D4 site from the affine Weyl group of F4, with their wall normals and weights, and runs most of the paper's calculations. |
| `my_alcove.py` | Second builder, written from the paper's equations alone. It finds the alcoves geometrically from their incentres and derives the wall weights from the closure of the normals instead of copying them. The cross-checks below use it. |

## Which script gives which result

| Result in the paper | Script | Expected output |
|---|---|---|
| Geometry, wall weights, closure, T = 12(1+sqrt2) | `alcove_paper.py --part core` | `alcove_paper_output.txt` |
| One massless Dirac field; Wilson and Pauli coefficients a = 0.092679, b = 0.007881, g = 2 - 0.4022 mh | `alcove_paper.py --part core` | same |
| Rotation breaking first at dimension eight, and the coefficient of the dispersion term | `alcove_paper.py --part core` | same |
| Pole bands of Fig. 3 (writes `alcove1152_all_bands.csv`) | `alcove_paper.py --part bands` | same |
| Positivity sign checks, cost table | `alcove_paper.py --part audit` | same |
| Certified scalar gap 2.2942 | `certify_gaps.py` | `certify_gaps_output.txt` |
| Critical masses: omega_j brackets, kernels at the 16 masses | `check_critical_kernel.py` | `check_critical_kernel_output.txt` |
| Zero-free window -omega_1 < mu < 0: certificates | `certify_window.py` | `certify_window_output.txt` |
| Zero-free window: the folded slab identity | `check_fold.py` | `check_fold_output.txt` |
| Oblique-facet counterexample | `check_oblique_bilinear.py` (uses `check_crossing_gram.py`) | `check_oblique_bilinear_output.txt` |
| Single-site fermion is not reflection positive | `check_single_site.py` | `check_single_site_output.txt` |
| One-loop matching constant C_h = 0.162(3) | `dbeta_integrate.py` (run commands in its header) | `dbeta_runs/*.json` |
| Control: the same formula gives 0.0133920 on the hypercubic lattice | `check_hypercubic_matching.py 16,24,32` | `check_hypercubic_matching_output.txt` |
| Figures 1 to 3 | `alcove_figures.py` | writes PDFs to `figures/` |

## Running

```
pip install numpy scipy matplotlib
python certify_gaps.py
python alcove_paper.py --part core
python alcove_figures.py
```

The certificates (`certify_gaps.py`, `certify_window.py`) use exact rational arithmetic for the geometry and bound every floating-point rounding, so their conclusions are proofs and not estimates.
The full `alcove_paper.py` run and the two `dbeta_integrate.py` runs are the slow ones.
`dbeta_integrate.py --metis` needs the optional package `pymetis`.

Last run with Python 3.13, numpy 2.5, scipy 1.18 and matplotlib 3.11.
