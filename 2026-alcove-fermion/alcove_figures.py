"""Figures of the alcove fermion paper.

Figure 1: the two-dimensional analogue of the construction.

The affine Weyl group of B2 plays the part of the affine Weyl group of F4.  Its coroot lattice is the
checkerboard lattice D2 = {x in Z^2 : x1 + x2 even}, with bonds along the long roots (+-1, +-1).  The mirrors
are the lines x_i = k (short roots: the layers, which contain sites and are crossed by no bond) and
x1 +- x2 = k (long roots: for odd k they bisect bonds).  The alcoves are right-angled triangles, eight to a
site; each has one lattice site among its vertices (its anchor), two walls through the anchor and one wall
opposite it that bisects a bond.  A spinor sits at each incentre and hops across the three walls,
perpendicular to them; only the hop across the wall opposite the anchor carries the bond's link variable.

Introductory figure: how mirrors make alcoves, for the square lattice (top row) and the cubic lattice (bottom
row); see intro() below.  Its bottom row needs pyvista (VTK) for off-screen rendering.

Figure 2: the lowest pole bands, from the table written by alcove_paper.py (run that script first).

Run from the paper directory:  python Scripts/alcove_figures.py
"""
from pathlib import Path
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Figures" if (HERE.parent / "Figures").is_dir() else HERE / "figures"
OUT.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# reference alcove: vertices 0 (anchor), (1/2, 1/2), (1, 0)
REF = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
# the eight elements of W(B2): signed permutations of the two coordinates
W = [np.array(m, float) for m in ([[a, 0], [0, b]] for a in (1, -1) for b in (1, -1))]
W += [np.array(m, float) for m in ([[0, a], [b, 0]] for a in (1, -1) for b in (1, -1))]


def incentre(tri):
    a = np.linalg.norm(tri[1] - tri[2]); b = np.linalg.norm(tri[0] - tri[2]); c = np.linalg.norm(tri[0] - tri[1])
    return (a * tri[0] + b * tri[1] + c * tri[2]) / (a + b + c)


def reflect(p, q0, q1):
    """Mirror image of p in the line through q0 and q1."""
    d = (q1 - q0) / np.linalg.norm(q1 - q0)
    v = p - q0
    return q0 + 2 * d * v.dot(d) - v


def main():
    lo, hi = -0.25, 3.25
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    grid = range(-1, 5)
    sites = [np.array([i, j], float) for i in grid for j in grid if (i + j) % 2 == 0]

    # one alcove shaded, to show the unit of the construction
    shade = np.array([1.0, 1.0]) + REF
    ax.fill(shade[:, 0], shade[:, 1], color="#f2d9a6", zorder=0)

    # mirrors: layers (short roots) solid, long-root mirrors dashed
    for k in grid:
        ax.plot([k, k], [lo, hi], color="0.25", lw=0.9, zorder=1)
        ax.plot([lo, hi], [k, k], color="0.25", lw=0.9, zorder=1)
    for k in range(-6, 10):
        ax.plot([lo, hi], [k - lo, k - hi], color="0.6", lw=0.6, ls=(0, (4, 3)), zorder=1)
        ax.plot([lo, hi], [lo - k, hi - k], color="0.6", lw=0.6, ls=(0, (4, 3)), zorder=1)

    # bonds of the lattice (long roots), drawn under everything else
    for x in sites:
        for d in ((1, 1), (1, -1)):
            ax.plot([x[0], x[0] + d[0]], [x[1], x[1] + d[1]], color="0.82", lw=2.6, zorder=0.5, solid_capstyle="round")

    # hops between incentres across each wall
    for x in sites:
        for w in W:
            tri = x + REF @ w.T
            c = incentre(tri)
            if not (lo < c[0] < hi and lo < c[1] < hi):
                continue
            # walls through the anchor (vertices 0-1 and 0-2): no link variable
            for i, j in ((0, 1), (0, 2)):
                c2 = reflect(c, tri[i], tri[j])
                ax.plot([c[0], c2[0]], [c[1], c2[1]], color="#2b6cb0", lw=0.9, zorder=2)
            # wall opposite the anchor (vertices 1-2): carries the bond's link
            c2 = reflect(c, tri[1], tri[2])
            ax.plot([c[0], c2[0]], [c[1], c2[1]], color="#c0392b", lw=1.3, zorder=2)
            ax.plot(c[0], c[1], "o", ms=2.6, mfc="white", mec="k", mew=0.6, zorder=4)

    # one reflection layer, emphasised
    ax.plot([lo, hi], [2, 2], color="k", lw=2.0, zorder=3)
    ax.text(hi + 0.05, 2, r"$\Pi$", va="center", ha="left", fontsize=9)

    for x in sites:
        if lo < x[0] < hi and lo < x[1] < hi:
            ax.plot(x[0], x[1], "o", ms=5.0, color="k", zorder=5)

    ax.set_xlim(lo, hi + 0.25); ax.set_ylim(lo, hi)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(OUT / "alcoves_2d.pdf")
    fig.savefig(OUT / "alcoves_2d.png", dpi=200)
    print("wrote", OUT / "alcoves_2d.pdf")


def bands():
    """Bands figure: the lowest pole bands of the free alcove fermion along three spatial headings.

    Reads Scripts/alcove1152_all_bands.csv, written by alcove_paper.py: for each heading and each of ten
    momenta it lists every forward pole energy E (in units of 1/h) at zero bare mass, with the short-root
    direction e_4 as Euclidean time, and the phase of the one-layer multiplier after removing the spatial
    glide, whose cosine gives the branch: z > 0 (k_4 = i h E) or z < 0 (k_4 = pi + i h E).
    Each level is spin degenerate within its branch, so every second root of each branch is drawn, and the
    fourteen lowest levels over both branches are shown; the light band (the lowest level) is joined by a line.
    """
    import csv
    import collections
    from matplotlib.lines import Line2D
    src = Path(__file__).resolve().parent / "alcove1152_all_bands.csv"
    data = collections.OrderedDict()
    with open(src, newline="") as fh:
        for r in csv.DictReader(fh):
            sign = "+" if np.cos(float(r["phase_after_removing_spatial_glide"])) > 0 else "-"
            data.setdefault(r["direction"], collections.OrderedDict()).setdefault(float(r["BZ_fraction"]), []).append(
                (float(r["p"]), float(r["E_h"]), sign))
    titles = {"axis": r"$(1,0,0)$", "face": r"$(1,1,0)/\sqrt{2}$", "body": r"$(1,1,1)/\sqrt{3}$"}
    marks = {"+": dict(marker="o", markeredgecolor="#2b6cb0", markerfacecolor="#2b6cb0", markersize=3.0),
             "-": dict(marker="^", markeredgecolor="#c05621", markerfacecolor="none", markersize=4.4, markeredgewidth=0.8)}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), sharey=True)
    n_show = 14
    e_top = 7.6
    for ax, (name, by_frac) in zip(axes, data.items()):
        fracs = list(by_frac)
        ps = [by_frac[f][0][0] for f in fracs]
        light = []
        for f in fracs:
            levels = []
            for sign in "+-":
                es = np.sort([e for _, e, s in by_frac[f] if s == sign])[0::2]
                levels += [(float(e), sign) for e in es]
            levels = sorted(levels)[:n_show]
            assert max(e for e, _ in levels) < e_top, f"{name}: level reaches E h above the window {e_top}"
            light.append(levels[0][0])
            for sign in "+-":
                ax.plot([f] * sum(1 for e, s in levels[1:] if s == sign), [e for e, s in levels[1:] if s == sign],
                        linestyle="none", zorder=4 if sign == "-" else 3, **marks[sign])
        ax.plot(fracs, light, "-o", ms=2.6, lw=1.0, color="#c0392b", zorder=5)
        ax.plot(fracs, ps, "--", color="0.4", lw=0.8, zorder=2)
        ax.set_title(titles[name], fontsize=9)
        ax.set_xlabel(r"$p/p_*$", fontsize=9)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, e_top)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"$E\,h$", fontsize=9)
    legend = [Line2D([0], [0], color="#c0392b", lw=1.0, marker="o", ms=2.6, label="light band"),
              Line2D([0], [0], linestyle="none", label=r"$z>0$", **marks["+"]),
              Line2D([0], [0], linestyle="none", label=r"$z<0$", **marks["-"]),
              Line2D([0], [0], linestyle="--", color="0.4", lw=0.8, label=r"$E=p$")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=0.4)
    fig.savefig(OUT / "bands.pdf")
    fig.savefig(OUT / "bands.png", dpi=200)
    print("wrote", OUT / "bands.pdf")


def _render3d(kind, size=900):
    """One three-dimensional panel of the introductory figure, rendered off screen with VTK (pyvista)."""
    import pyvista as pv
    ORANGE, PALE, PALE2, MIR = "#e8a33d", "#f2d9a6", "#faeed6", "#2b6cb0"
    base = np.array([(0, 0, 0), (.5, 0, 0), (.5, .5, 0), (.5, .5, .5)], float)
    c = np.array([.5, .5, .5])
    alcs = []                                   # the 48 alcoves of the unit cube: cube symmetries about its centre
    for P in itertools.permutations(range(3)):
        for S in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, q in enumerate(P):
                M[i, q] = S[i]
            alcs.append(((base - c) @ M.T + c, np.linalg.det(M) > 0))
    def tet(v):
        return pv.PolyData(v, np.hstack([[3, 0, 1, 2], [3, 0, 1, 3], [3, 0, 2, 3], [3, 1, 2, 3]]))
    def is_base(a):
        return np.allclose(np.sort(a, axis=0), np.sort(base, axis=0))
    p = pv.Plotter(off_screen=True, window_size=(size, size), border=False)
    p.set_background("white")
    def add(v, col, lw=2.5):
        p.add_mesh(tet(v), color=col, show_edges=True, edge_color="black", line_width=lw,
                   ambient=0.4, diffuse=0.7, specular=0.05)
    if kind == 0:     # one alcove inside the unit cube, with its four mirror planes
        p.add_mesh(pv.Box((0, 1, 0, 1, 0, 1)).extract_all_edges(), color="#888888", line_width=2.5)
        add(base, ORANGE, 3.5)
        for q in [[(.5, 0, 0), (.5, 1, 0), (.5, 1, 1), (.5, 0, 1)], [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                  [(0, 0, 0), (1, 1, 0), (1, 1, 1), (0, 0, 1)], [(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 1)]]:
            p.add_mesh(pv.PolyData(np.array(q, float), [4, 0, 1, 2, 3]), color=MIR, opacity=0.10)
        p.camera_position = [(2.9, -2.0, 1.8), (0.5, 0.5, 0.45), (0, 0, 1)]
    elif kind == 1:   # the six alcoves of a half-size cube, pulled apart from their common diagonal
        d = np.ones(3) / np.sqrt(3)
        for a, pos in alcs:
            if np.all(a.mean(0) < .5):
                m = a.mean(0); perp = m - np.dot(m, d) * d
                add(a + perp * 0.6, ORANGE if is_base(a) else (PALE if pos else PALE2))
        p.add_mesh(pv.Line((0, 0, 0), (.5, .5, .5)), color=MIR, line_width=6)
        p.camera_position = [(1.9, -1.35, 1.25), (0.25, 0.25, 0.22), (0, 0, 1)]
    else:             # eight half-size cubes, 48 alcoves
        for a, pos in alcs:
            m = a.mean(0); oc = np.floor(m * 2) / 2 + 0.25
            dd = np.sign(oc - c) / np.sqrt(3); perp = (m - oc) - np.dot(m - oc, dd) * dd
            add(a + (oc - c) * 0.6 + perp * 0.15, ORANGE if is_base(a) else (PALE if pos else PALE2), 1.6)
        p.camera_position = [(3.6, -2.6, 2.4), (0.5, 0.5, 0.5), (0, 0, 1)]
    img = p.screenshot(return_img=True)
    p.close()
    mask = (img[..., :3] < 250).any(-1)        # crop the white margin
    rows, cols = np.where(mask)
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def intro():
    """Introductory figure: alcoves of the square lattice (top row) and of the cubic lattice (bottom row).

    (a) one mirror, x = 0, sending (x, y) to (-x, y); (b) two mirrors crossing at 45 degrees and the eight wedges
    their reflections generate; (c) three mirrors, y = 0, y = x and x = 1/2, enclosing the alcove with vertices
    (0, 0), (1/2, 0), (1/2, 1/2); (d) the copies of that alcove tiling the plane, eight to a unit square;
    (e) the alcove of the cubic lattice, the tetrahedron (0,0,0), (1/2,0,0), (1/2,1/2,0), (1/2,1/2,1/2), in the
    unit cube with its four mirror planes; (f) six alcoves round the diagonal of a half-size cube; (g) 48 alcoves
    in the unit cube.  The bottom row needs pyvista (VTK) for off-screen rendering.
    """
    import math
    from matplotlib.patches import Polygon
    SH, P1, P2, MC = "#e8a33d", "#f2d9a6", "#faeed6", "0.3"
    fig = plt.figure(figsize=(3.4, 2.15))
    top = [fig.add_axes([0.005 + 0.25 * k, 0.53, 0.235, 0.40]) for k in range(4)]
    bot = [fig.add_axes([0.005 + 0.333 * k, 0.0, 0.323, 0.46]) for k in range(3)]
    for k, ax in enumerate(top + bot):
        ax.set_aspect("equal"); ax.axis("off")
        ax.text(0.0, 1.0, "(%s)" % "abcdefg"[k], transform=ax.transAxes, fontsize=7, va="bottom")
    def ln(ax, a, b, lw=1.0, ls="-"):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=MC, lw=lw, ls=ls, zorder=2)
    # (a) one mirror
    ax = top[0]; ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ln(ax, (0, -1.2), (0, 1.2), 1.3)
    for q in [(0.75, 0.55), (0.4, -0.55)]:
        ax.plot(*q, "o", ms=2.6, color="k", zorder=4)
        ax.plot(-q[0], q[1], "o", ms=2.6, mfc="white", mec="k", mew=0.5, zorder=4)
        ax.annotate("", xy=(-q[0] + 0.13, q[1]), xytext=(q[0] - 0.13, q[1]),
                    arrowprops=dict(arrowstyle="->", color="0.5", lw=0.5))
    # (b) two mirrors at 45 degrees: eight wedges
    ax = top[1]; ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    for j in range(8):
        ts = np.linspace(j * np.pi / 4, (j + 1) * np.pi / 4, 12)
        pts = [(0, 0)] + [(1.75 * np.cos(t), 1.75 * np.sin(t)) for t in ts]
        ax.add_patch(Polygon(pts, closed=True, fc=SH if j == 1 else (P2 if j % 2 else "white"), ec="none", zorder=1))
    ln(ax, (0, -1.2), (0, 1.2), 1.3); ln(ax, (-1.2, -1.2), (1.2, 1.2), 1.3)
    ln(ax, (-1.2, 0), (1.2, 0), 0.7, (0, (3, 2))); ln(ax, (-1.2, 1.2), (1.2, -1.2), 0.7, (0, (3, 2)))
    # (c) three mirrors enclose the alcove
    ax = top[2]; ax.set_xlim(-0.3, 0.9); ax.set_ylim(-0.3, 0.9)
    ax.add_patch(Polygon([(0, 0), (.5, 0), (.5, .5)], closed=True, fc=SH, ec="none", zorder=1))
    ln(ax, (-0.3, 0), (0.9, 0), 1.3); ln(ax, (-0.3, -0.3), (0.9, 0.9), 1.3); ln(ax, (0.5, -0.3), (0.5, 0.9), 1.3)
    # (d) copies fill the plane, eight to a unit square
    ax = top[3]; ax.set_xlim(-0.2, 2.2); ax.set_ylim(-0.2, 2.2)
    def par(t):
        cx, cy = np.mean(t, 0)
        return (math.floor(2 * cx) + math.floor(2 * cy) + math.floor(cy - cx) + math.floor(cx + cy)) % 2
    ref = [(1, 1), (1.5, 1), (1.5, 1.5)]
    for i in range(-1, 5):
        for j in range(-1, 5):
            a, b = i * 0.5, j * 0.5
            q = [(a, b), (a + .5, b), (a + .5, b + .5), (a, b + .5)]
            tris = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] if abs((b - a) - round(b - a)) < 1e-9 else [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
            for t in tris:
                ax.add_patch(Polygon(t, closed=True, fc=P1 if par(t) != par(ref) else P2, ec="none", zorder=0))
    ax.add_patch(Polygon(ref, closed=True, fc=SH, ec="none", zorder=1))
    for n in range(-1, 6):
        ln(ax, (n / 2, -0.2), (n / 2, 2.2), 0.5); ln(ax, (-0.2, n / 2), (2.2, n / 2), 0.5)
    for n in range(-3, 4):
        ln(ax, (-0.2, -0.2 + n), (2.2, 2.2 + n), 0.5); ln(ax, (-0.2, 2.2 - n), (2.2, -0.2 - n), 0.5)
    ax.add_patch(Polygon([(1, 1), (2, 1), (2, 2), (1, 2)], closed=True, fc="none", ec="k", lw=1.0, zorder=3))
    for m in range(3):
        for n in range(3):
            ax.plot(m, n, "o", ms=2.6, color="k", zorder=4)
    # (e)-(g) three dimensions, rendered with VTK
    for k, ax in enumerate(bot):
        ax.imshow(_render3d(k), interpolation="lanczos")
    fig.savefig(OUT / "alcoves_intro.pdf", dpi=600)
    fig.savefig(OUT / "alcoves_intro.png", dpi=300)
    print("wrote", OUT / "alcoves_intro.pdf")



if __name__ == "__main__":
    intro()
    main()
    bands()
