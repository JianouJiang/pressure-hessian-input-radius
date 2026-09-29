#!/usr/bin/env python3
"""Conceptual figure (Fig. 1): geometry of the exact shell/ball decomposition of the pressure term B_p = -S:H.
Schematic only: no data and no numerical values.  Writes manuscript/figures/fig_concept.{pdf,png}."""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, FancyBboxPatch
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "mathtext.fontset": "cm", "font.family": "serif", "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42})
RED, PINK, BLUE, LBLUE, GREEN, GREY = "#b2182b", "#f4a582", "#2166ac", "#d1e5f0", "#5aae61", "0.35"

fig = plt.figure(figsize=(7.2, 4.1))
axA = fig.add_axes([0.005, 0.02, 0.50, 0.94]); axB = fig.add_axes([0.52, 0.47, 0.475, 0.49])
axC = fig.add_axes([0.575, 0.10, 0.19, 0.28]); axD = fig.add_axes([0.80, 0.10, 0.19, 0.28])

# ---------------- (a) geometry
a = axA; a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_aspect("equal"); a.axis("off")
for g in np.arange(0.5, 10, 0.5):                                   # faint grid: the DNS field is stored on a grid
    a.plot([g, g], [0.3, 9.7], color="0.93", lw=0.4, zorder=0); a.plot([0.3, 9.7], [g, g], color="0.93", lw=0.4, zorder=0)
def tube(xs, ys, w=13):
    a.plot(xs, ys, color=RED, lw=w, alpha=0.35, solid_capstyle="round", zorder=2); a.plot(xs, ys, color=RED, lw=w * 0.35, alpha=0.55, solid_capstyle="round", zorder=2)
t = np.linspace(0, 1, 60)
tube(0.8 + 3.2 * t, 8.9 - 1.2 * t - 0.8 * np.sin(np.pi * t))            # oblique vortex tube, upper left
tube(7.2 + 2.2 * t, 1.0 + 3.6 * t + 0.4 * np.sin(np.pi * t), w=11)       # oblique vortex tube, lower right
# vorticity arrow along the tube axis: drawn on the centreline, following the tube's own curve
tc = np.linspace(0.14, 0.42, 30); xc = 0.8 + 3.2 * tc; yc = 8.9 - 1.2 * tc - 0.8 * np.sin(np.pi * tc)
a.plot(xc[:-1], yc[:-1], color="white", lw=1.1, solid_capstyle="round", zorder=6)
a.add_patch(FancyArrowPatch((xc[-4], yc[-4]), (xc[-1], yc[-1]), arrowstyle="-|>", mutation_scale=8, color="white", lw=1.1, zorder=6))
tx, ty = xc[-1] - xc[0], yc[-1] - yc[0]; nrm = np.array([-ty, tx]) / np.hypot(tx, ty)          # normal pointing away from the tube, up-right
if nrm[1] < 0: nrm = -nrm
pm = np.array([xc[15], yc[15]]) + 0.55 * nrm
a.text(*pm, r"$\boldsymbol{\omega}$", color=RED, fontsize=9, ha="center", va="center", zorder=7)
a.text(1.0, 9.35, r"vortex tube, $Q>0$", color=RED, fontsize=7.5)
# shear layer (sheet): a curved ribbon
xs = np.linspace(6.3, 9.6, 80); yc = 8.9 - 0.9 * (xs - 6.3) + 0.35 * np.sin(2.2 * (xs - 6.3))
a.fill_between(xs, yc - 0.18, yc + 0.18, color=GREEN, alpha=0.35, lw=0, zorder=2); a.plot(xs, yc, color=GREEN, lw=0.8, zorder=2)
a.text(7.25, 9.35, "shear layer", color="#1b7837", fontsize=7.5)
# vortex core seen along its axis, with its strain annulus
C = np.array([3.9, 5.0]); rc, ra = 0.75, 1.75
a.add_patch(Circle(C, ra, color=LBLUE, alpha=0.9, lw=0, zorder=1)); a.add_patch(Circle(C, rc, color=PINK, lw=0, zorder=2))
a.add_patch(Circle(C, rc, fill=False, ec=RED, lw=0.8, zorder=3))
a.add_patch(Circle(C, 0.16, fill=False, ec="k", lw=0.8, zorder=4)); a.plot(*C, "k.", ms=2.5, zorder=4)
a.text(0.45, 6.95, r"core, $Q>0$", fontsize=7.5, color=RED, zorder=5); a.plot([1.6, C[0] - 0.55], [6.85, C[1] + 0.5], color=RED, lw=0.5, zorder=5)
a.text(0.35, 5.35, "strain\nannulus,\n" + r"$Q<0$", fontsize=7.5, color=BLUE, zorder=5, linespacing=1.1); a.plot([1.3, C[0] - 1.55], [5.1, C[1] - 0.2], color=BLUE, lw=0.5, zorder=5)
# the evaluation point x in the annulus, with principal strain axes at 45 deg to the radial direction
phi = np.deg2rad(-35); X = C + 1.3 * np.array([np.cos(phi), np.sin(phi)])
e1 = phi - np.pi / 4; e3 = phi + np.pi / 4                             # counter-clockwise rotation, angular velocity falling outwards
# ball of radius R and one shell of radius r < R
R, r = 2.65, 1.45
a.add_patch(Circle(X, R, fc="#fff7bc", ec="none", alpha=0.45, zorder=1.5)); a.add_patch(Circle(X, R, fill=False, ec="k", lw=1.0, ls=(0, (4, 2)), zorder=4))
a.add_patch(Circle(X, r, fill=False, ec=GREY, lw=0.7, ls=":", zorder=4))
# l = 2 weight on the shell: n.S.n > 0 along e1 (+), < 0 along e3 (-)
for ang, sgn in ((e1, "+"), (e1 + np.pi, "+"), (e3, "$-$"), (e3 + np.pi, "$-$")):
    p = X + (r + 0.0) * np.array([np.cos(ang), np.sin(ang)])
    a.add_patch(Circle(p, 0.2, fc="white", ec=(RED if sgn == "+" else BLUE), lw=0.8, zorder=6)); a.text(*p, sgn, ha="center", va="center", fontsize=7.5, color=(RED if sgn == "+" else BLUE), zorder=7)
for ang, col in ((e1, "#d6604d"), (e3, BLUE)):
    for s_ in (1, -1):
        u = s_ * np.array([np.cos(ang), np.sin(ang)])
        if col == BLUE: a.add_patch(FancyArrowPatch(X + 0.95 * u, X + 0.18 * u, arrowstyle="-|>", mutation_scale=7, color=col, lw=1.1, zorder=6))
        else: a.add_patch(FancyArrowPatch(X + 0.18 * u, X + 0.95 * u, arrowstyle="-|>", mutation_scale=7, color=col, lw=1.1, zorder=6))
a.plot(*X, "ko", ms=3.2, zorder=7)
a.text(X[0] - 0.05, X[1] + 0.22, r"$\boldsymbol{x}$", fontsize=9, zorder=8, ha="right")
u1 = np.array([np.cos(e1), np.sin(e1)]); u3 = np.array([np.cos(e3), np.sin(e3)])
a.text(*(X + 0.8 * u1 + np.array([-0.5, -0.1])), r"$\boldsymbol{e}_1$", fontsize=8, color="#d6604d", zorder=8)
a.text(*(X + 0.62 * u3 + np.array([0.0, -0.45])), r"$\boldsymbol{e}_3$", fontsize=8, color=BLUE, zorder=8)
a.text(X[0] + 0.28, X[1] + 0.3, r"$\boldsymbol{e}_2\,\odot$", fontsize=7.5, zorder=8)
# radius labels
ang = np.deg2rad(232); pR = X + R * np.array([np.cos(ang), np.sin(ang)])
a.add_patch(FancyArrowPatch(X, pR, arrowstyle="-|>", mutation_scale=7, color="k", lw=0.8, zorder=6))
a.text(*(X + 0.72 * R * np.array([np.cos(ang), np.sin(ang)]) + np.array([-0.38, 0.0])), r"$R$", fontsize=9, zorder=8)
a.text(X[0] - 1.05, X[1] - R + 0.45, r"ball of radius $R$", fontsize=7.5, zorder=8)
a.text(*(X + np.array([r * 0.25, r * 0.95 + 0.12])), r"shell $r$", fontsize=7, color=GREY, zorder=8)
# what is inside and outside
a.text(0.35, 0.75, r"inside the ball: $B_p(\leq R)$" + "\n" + r"outside: $B_{\rm ext}(R)=B_p-B_p(\leq R)$", fontsize=7.5, zorder=8,
       bbox=dict(fc="white", ec="0.7", lw=0.5, boxstyle="round,pad=0.3"))
a.text(6.25, 6.9, r"$\nabla^2 p=2Q$", fontsize=8.5, zorder=8)
a.text(0.1, 9.75, "(a)", fontsize=9, fontweight="bold")

# ---------------- (b) the identity and its evaluation on the grid
b = axB; b.set_xlim(0, 10); b.set_ylim(0, 10); b.axis("off"); b.text(0.0, 9.6, "(b)", fontsize=9, fontweight="bold")
def box(x, y, w, h, txt, fc="white", ec="0.5", fs=8):
    b.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", fc=fc, ec=ec, lw=0.7)); b.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)
box(0.6, 7.3, 9.0, 1.6, r"$B_p(\boldsymbol{x})=-S(\boldsymbol{x}){:}H(\boldsymbol{x})$, $\;H=\nabla\nabla p$" + "\n" + r"shells $r$: only the $\ell=2$ moment of $Q$ enters")
b.add_patch(FancyArrowPatch((5.1, 7.25), (5.1, 6.35), arrowstyle="-|>", mutation_scale=8, color="k", lw=0.8))
box(0.6, 4.6, 9.0, 1.6, r"$B_{\rm ext}(R)=-S(\boldsymbol{x}){:}\,\mathcal{T}_R H(\boldsymbol{x})$" + "\n" + "exterior part = local strain $\\times$ ball-averaged Hessian", fc="#fff7bc", ec="0.3")
b.add_patch(FancyArrowPatch((5.1, 4.55), (5.1, 3.65), arrowstyle="-|>", mutation_scale=8, color="k", lw=0.8))
box(0.6, 0.6, 9.0, 2.9, r"on the stored grid: $\widehat{\mathcal{T}_R H}(\boldsymbol{k})=[3j_1(kR)/(kR)]\,\hat H(\boldsymbol{k})$" + "\n" + "one FFT convolution per radius gives $B_{\\rm ext}(R)$\nat every grid point, without quadrature or fitted gain", fc="#f7f7f7")

# ---------------- (c), (d) what is measured: the median remainder against R/eta and against R/eta_loc (schematic)
Ks = [0.3, 1.4, 2.8, 5.5, 11]; cols = plt.cm.viridis(np.linspace(0, .9, len(Ks)))
s = np.linspace(0, 3.2, 200)
for i, (K, c) in enumerate(zip(Ks, cols)):
    shape = 1.7 + 0.06 * i
    axC.plot(s, 1 / (1 + (s / (0.95 * K ** -0.25)) ** shape), color=c, lw=1.2)
    axD.plot(s, 1 / (1 + (s / 0.95) ** shape), color=c, lw=1.2)
for ax_, xl, t in ((axC, r"$R/\eta$", "(c)"), (axD, r"$R/\eta_{\rm loc}$", "(d)")):
    ax_.axhline(0.5, color="k", ls="--", lw=0.7); ax_.set_xlim(0, 3.2); ax_.set_ylim(0, 1.05); ax_.set_xticks([]); ax_.set_yticks([])
    ax_.set_xlabel(xl, labelpad=2); ax_.text(-0.02, 1.08, t, transform=ax_.transAxes, fontsize=9, fontweight="bold", ha="right")
    ax_.text(3.1, 0.54, r"$\lambda$", fontsize=8, ha="right")
axC.set_ylabel(r"median $|B_{\rm ext}|/|B_p|$", labelpad=2)
axC.annotate("", xy=(1.1, 0.78), xytext=(2.3, 0.78), arrowprops=dict(arrowstyle="-|>", color="0.2", lw=0.8)); axC.text(2.35, 0.84, "stronger strain $K$", fontsize=6.5, ha="right")
axD.text(1.75, 0.72, r"$\eta_{\rm loc}=\eta K^{-1/4}$", fontsize=7.5); axD.axvline(0.95, color="0.4", ls=":", lw=0.8); axD.text(1.0, 0.04, r"$s^\ast$", fontsize=8)
fig.savefig(FIG / "fig1_schematic.pdf"); fig.savefig(FIG / "fig1_schematic.png", dpi=220); plt.close(fig); print("wrote", FIG / "fig1_schematic.pdf")
