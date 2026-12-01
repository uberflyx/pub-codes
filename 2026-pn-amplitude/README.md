# Code for "The Peierls–Nabarro amplitude as an emergent coupling constant"

M. A. Cox, *The Peierls–Nabarro amplitude as an emergent coupling constant: an explicit evaluation for the FCC Cosserat lattice*, Annals of Physics **493**, 170613 (2026), https://doi.org/10.1016/j.aop.2026.170613.

`Cox_2026_AnnPhys_corrected.pdf` is the author's corrected copy of the article: the corrections listed in the corrigendum are written in and marked in blue, neither numerical result changes, and the version of record remains the published article at the DOI above.

Each script is self-contained Python, and a saved `*_output.txt` beside it shows a full run.

| Script | What it reproduces | Needs | Output |
|---|---|---|---|
| `pn_variational.py` | Every numerical result in the paper: the Cosserat moduli from FCC contact mechanics, the variational Peierls–Nabarro core width, the perturbation series and its convergence table, the skyrmion numbers, the coupling-number scan, the compression channel and the uncertainty budget. The header maps each part of the script to the paper's sections. | numpy, scipy | `pn_variational_output.txt` |
| `energy_partition.py` | The transverse energy partition of the anti-plane Cosserat medium, derived symbolically and checked numerically: the rotational fraction at long wavelength is the coupling number N² = κ_c / [2(μ + κ_c)], and not the neighbouring ratio N²/(1 − N²). | numpy, sympy | `energy_partition_output.txt` |

```
python pn_variational.py
python energy_partition.py
```

Both run in a few seconds.

The data statement of the published article points to an earlier repository that is no longer public; this folder is now the public home of the same scripts, unchanged.
