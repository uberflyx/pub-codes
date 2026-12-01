# pub-codes

Code that reproduces the numerical results of my papers, one folder per paper.
Each folder has its own README saying which script gives which result, and saved outputs so the numbers can be checked without running anything.

Mitchell A. Cox, School of Electrical and Information Engineering, University of the Witwatersrand, Johannesburg.

## Papers

### A Wilson fermion on the alcoves of the F4 lattice

M. A. Cox, *A Wilson fermion on the alcoves of the F4 lattice*, manuscript in preparation for *Physical Review D* (2026).

Folder: [`2026-alcove-fermion/`](2026-alcove-fermion/)

A reflection-positive Wilson fermion on the body-centred hypercubic (F4) lattice, built by placing one spinor on each alcove of the affine Weyl group of F4.
The scripts rebuild the operator, certify its spectral gaps and its zero-free negative-mass window, compute the dispersion, magnetic-moment and one-loop coupling coefficients, check the positivity counterexamples, and draw the figures.

### The Peierls–Nabarro amplitude as an emergent coupling constant

M. A. Cox, *The Peierls–Nabarro amplitude as an emergent coupling constant: an explicit evaluation for the FCC Cosserat lattice*, Annals of Physics **493**, 170613 (2026), [doi:10.1016/j.aop.2026.170613](https://doi.org/10.1016/j.aop.2026.170613).

Folder: [`2026-pn-amplitude/`](2026-pn-amplitude/)

The variational Peierls–Nabarro calculation and its perturbation series, and the symbolic derivation of the transverse energy partition.
The folder also holds the author's corrected copy of the article, with the corrections marked.

## Citing

Please cite the paper.
If you use the code itself, cite this repository and the folder name, or the archived release DOI once one is listed here.

## Requirements

Python 3.9 or later with numpy and scipy; some scripts also use sympy or matplotlib, as stated in each folder's README.
