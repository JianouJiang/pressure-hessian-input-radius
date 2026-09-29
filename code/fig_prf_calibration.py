#!/usr/bin/env python3
"""Figs. 6 and 7 of the paper.
  fig_prf_lengths    (a) equal-mean-square radii of the strain S and the pressure Hessian H against the enstrophy Z, (b) their ratio at the
                     same points, (c) intervals of (R_Q - R_T)/R_T by strain bin and by enstrophy band
  fig_prf_synthetic  (a) exponents of four radii for turbulence and the minimal-Lagrangian-map field, with the Gaussian control and, when
                     present, the surrogates whose spectra match the parent gradient variance; (b, c) weak-strain cells of the 10 x 10
                     grid, turbulence and Lagrangian map
Inputs: data/comparisons/same_point_C613.json (code/same_point_pool.py), data/comparisons/matched_cells_C613.json
(code/matched_cells_pool.py), data/comparisons/matched_C613.json (code/matched_comparison.py), data/pooled/ensemble_C613.json and,
when present, data/pooled_dense/surrogates_model.json.  Outputs: results/figures/fig_prf_lengths.{pdf,png}, fig_prf_synthetic.{pdf,png}."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
L = json.loads(Path("data/comparisons/same_point_C613.json").read_text())
B = json.loads(Path("data/comparisons/matched_cells_C613.json").read_text())
V = json.loads(Path("data/comparisons/matched_C613.json").read_text())
E = json.loads(Path("data/pooled/ensemble_C613.json").read_text())
SP = Path("data/pooled_dense/surrogates_model.json"); SUR = json.loads(SP.read_text()) if SP.exists() else None
INF = float("inf")
def num(x): return INF if x == "inf" else (-INF if x == "-inf" else float(x))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.6,
                     "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42})
C = L["conditions"]; ZB = C["Z_bands"]; KB = C["strain_bins"]; zmed = np.array([ZB[z]["Z_median"] for z in ZB])
def pt_ci(rec):
    p = rec["point"]; c = rec["ci95"]
    if isinstance(p, list) or p is None: return np.nan, np.nan, np.nan
    return p, p - num(c[0]), num(c[1]) - p

# ---------------- Fig. 4: localisation lengths
fig, ax = plt.subplots(1, 3, figsize=(7.05, 2.25), constrained_layout=True)
a = ax[0]
for key, lab, col, mk in (("Rc_S", r"strain $S$", "#0072B2", "o"), ("Rc_H", r"pressure Hessian $H$", "#D55E00", "s")):
    v = np.array([pt_ci(ZB[z][key]) for z in ZB])
    a.errorbar(zmed, v[:, 0], yerr=v[:, 1:].T, fmt=mk, color=col, ms=3.6, lw=.8, capsize=1.3, label=lab)
vs = np.array([ZB[z]["Rc_S"]["point"] for z in ZB]); x0 = np.exp(np.mean(np.log(zmed))); y0 = np.exp(np.mean(np.log(vs)))
xx = np.array([zmed.min() * .8, zmed.max() * 1.25])
for s_, ls in ((-0.17, "--"), (-0.19, ":")): a.plot(xx, y0 * (xx / x0) ** s_, ls, color="0.45", lw=.8)
a.text(.03, .05, "grey: slopes $-0.17$, $-0.19$\n(Buaria and Pumir)", transform=a.transAxes, fontsize=6.2, color="0.3")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"band-median $Z$"); a.set_ylabel(r"$R_c/\eta$ (equal mean square)")
a.set_yticks([4, 5, 7, 10]); a.set_yticklabels(["4", "5", "7", "10"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.legend(frameon=False, loc="upper right", handlelength=1.2)
a = ax[1]
a.axhspan(.9, 1.1, color="0.92", lw=0)
for key, lab, col, mk, dx in (("ratio_H_over_S_BP", "equal mean square", "k", "o", .95), ("ratio_H_over_S_eventwise", "eventwise median", "#009E73", "D", 1.05)):
    v = np.array([pt_ci(ZB[z][key]) for z in ZB])
    a.errorbar(zmed * dx, v[:, 0], yerr=v[:, 1:].T, fmt=mk, color=col, ms=3.4, lw=.8, capsize=1.3, label=lab, mfc="none" if mk == "D" else col)
    first = ZB[list(ZB)[0]][key]
    if first["point"] is None:
        xa, ya = zmed[0] * dx, first["ci95"][1]
        a.plot([xa / 1.12, xa * 1.12], [ya, ya], "-", color=col, lw=.9)
        a.annotate("", xy=(xa, ya - .09), xytext=(xa, ya), arrowprops=dict(arrowstyle="->", color=col, lw=.9))
a.set_xscale("log"); a.set_ylim(.45, 1.15); a.set_xlabel(r"band-median $Z$"); a.set_ylabel(r"$R^H/R^S$ at the same points")
a.text(.03, .9, "grey band: within $\\pm10\\,\\%$", transform=a.transAxes, fontsize=6.2, color="0.3")
a.legend(frameon=False, loc="lower right", handlelength=1.2)
a = ax[2]
a.axhline(0, color="k", lw=.7)
for grp, lab, col, mk, xk in ((KB, "strain bins", "#D55E00", "o", "K_median"), (ZB, "enstrophy bands", "#0072B2", "s", "Z_median")):
    x = np.array([grp[k][xk] for k in grp]); c = np.array([grp[k]["R_Q_minus_R_T_relative"]["ci95"] for k in grp]); mid = c.mean(1)
    a.errorbar(x, mid, yerr=[mid - c[:, 0], c[:, 1] - mid], fmt=mk, color=col, ms=0.1, lw=1.6, capsize=2, label=lab, alpha=.85)
a.set_xscale("log"); a.set_xlabel(r"bin-median $K$ or $Z$"); a.set_ylabel(r"$(R_Q-R_T)/R_T$, 95% interval")
a.legend(frameon=False, loc="upper left", handlelength=1.2)
for a_, t in zip(ax, "abc"): a_.set_title(f"({t})", loc="left", fontsize=8.5, pad=2)
fig.savefig(FIG / "fig_prf_lengths.pdf"); fig.savefig(FIG / "fig_prf_lengths.png", dpi=200); plt.close(fig)

# ---------------- Fig. 5: synthetic fields
fig, ax = plt.subplots(1, 3, figsize=(7.05, 2.75), constrained_layout=True)
a = ax[0]
LAD = V["R1a_ladder"]; keys = ["R_med", "R_N_med", "R_s", "R_T"]; labs = [r"$R_{\rm med}$", r"$R_{N,\rm med}$", r"$R_s$", r"$R_T$"]
for arm, lab, col, mk, dx in (("dns", "turbulence", "k", "o", -.18), ("mlm", "Lagrangian map", "#E69F00", "s", .0)):
    ex = LAD[arm]["strain_bins_exponents"]
    p = np.array([ex[k]["point"] for k in keys]); lo = np.array([ex[k]["ci95"][0] for k in keys]); hi = np.array([ex[k]["ci95"][1] for k in keys])
    a.errorbar(np.arange(4) + dx, p, yerr=[p - lo, hi - p], fmt=mk, color=col, ms=3.6, lw=.8, capsize=1.3, label=lab, mfc=col)
gf = E["gaussian"]["slope_four_K<8"]; df = E["slopes"]["R_med"]["four_K<8"]["point"]
a.errorbar([0.36], [gf["point"]], yerr=[[gf["point"] - gf["ci95"][0]], [gf["ci95"][1] - gf["point"]]], fmt="x", color="#0072B2", ms=4.5, lw=.8, capsize=1.3, label="Gaussian ($K<8$)")
a.plot([0.18], [df], "+", color="k", ms=6, label="turbulence ($K<8$)")
mh4 = E["mlm"]["slope_four_K<8"]
a.errorbar([0.54], [mh4["point"]], yerr=[[mh4["point"] - mh4["ci95"][0]], [mh4["ci95"][1] - mh4["point"]]], fmt="s", color="#E69F00", ms=3.0, lw=.8,
           capsize=1.3, label="Lagrangian map ($K<8$)")
if SUR:
    g4 = SUR["gaussian"]["slope_four_K<8"]; m4 = SUR["mlm"]["slope_four_K<8"]
    a.errorbar([0.45], [g4["point"]], yerr=[[g4["point"] - g4["ci95"][0]], [g4["ci95"][1] - g4["point"]]], fmt="x", color="#56B4E9", ms=4.5, lw=.8, capsize=1.3,
               label="Gaussian, gradient-matched ($K<8$)")
    a.errorbar([0.63], [m4["point"]], yerr=[[m4["point"] - m4["ci95"][0]], [m4["ci95"][1] - m4["point"]]], fmt="s", color="#E69F00", mfc="white", ms=3.0, lw=.8,
               capsize=1.3, label="Lagrangian map, gradient-matched ($K<8$)")
a.axhline(-.25, ls="--", color="0.6", lw=.7)
a.set_xticks(range(4)); a.set_xticklabels(labs); a.set_ylabel(r"exponent against $K$"); a.set_ylim(-.34, 0.04); a.set_xlim(-.5, 3.5)
h_a, l_a = a.get_legend_handles_labels()
cells = B["secondary"]["S3_B_cells"]
ZE = [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4]; KE = [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
ZS = ["0", "1/16", "1/8", "1/4", "1/2", "1", "2", "4"]; KS_ = ["0", "1/16", "1/8", "1/4", "1/2", "1"]
zc = [ZE[1] / 2] + [np.sqrt(ZE[j] * ZE[j + 1]) for j in range(1, 7)]
BL = plt.get_cmap("Blues")(np.linspace(.4, 1.0, 5))
KLAB = [r"$[0,1/16)$", r"$[1/16,1/8)$", r"$[1/8,1/4)$", r"$[1/4,1/2)$", r"$[1/2,1)$"]
rmax = B["common_radii_eta"][-1]
for a, arm, title in ((ax[1], "R_D", "turbulence"), (ax[2], "R_Mstar", "Lagrangian map")):
    for i in range(5):
        xs, ys, cens = [], [], []
        for j in range(7):
            c = cells.get(f"K[{KS_[i]},{KS_[i + 1]}) x Z[{ZS[j]},{ZS[j + 1]})")
            if c is None: continue
            r = c[arm]
            if isinstance(r, list): xs.append(zc[j]); ys.append(rmax); cens.append(True)
            else: xs.append(zc[j]); ys.append(r); cens.append(False)
        col = BL[i]; a.plot(xs, ys, "-", color=col, lw=1.0, label=KLAB[i])
        xs = np.array(xs); ys = np.array(ys); cens = np.array(cens)
        a.plot(xs[~cens], ys[~cens], "o", color=col, ms=3.0)
        if cens.any(): a.plot(xs[cens], ys[cens], "^", color=col, ms=4.0)
    a.axhline(rmax, ls=":", color="0.6", lw=.7)
    a.set_xscale("log"); a.set_ylim(5.5, 19.2); a.set_xlabel(r"$Z$ (cell centre)"); a.set_ylabel(r"$R_{\rm med}(1/2)/\eta$")
    a.text(.97, .93, title, transform=a.transAxes, ha="right", fontsize=7.5)
ax[1].legend(frameon=False, loc="lower left", fontsize=6.4, handlelength=1.0, labelspacing=.12, title=r"$K$ cell", title_fontsize=6.6)
ax[2].text(.97, .62, "triangles: right-censored\nat %.1f$\\,\\eta$" % rmax, transform=ax[2].transAxes, ha="right", fontsize=6.0, color="0.3")
for a_, t in zip(ax, "abc"): a_.set_title(f"({t})", loc="left", fontsize=8.5, pad=2)
fig.legend(h_a, l_a, loc="outside upper center", ncol=4, fontsize=6.6, frameon=False, handlelength=1.0, columnspacing=1.0)
fig.savefig(FIG / "fig_prf_synthetic.pdf"); fig.savefig(FIG / "fig_prf_synthetic.png", dpi=200); plt.close(fig)
print("wrote fig_prf_lengths and fig_prf_synthetic; refitted surrogates:", SUR is not None)
