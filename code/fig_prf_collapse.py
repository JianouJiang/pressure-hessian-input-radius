#!/usr/bin/env python3
"""Fig. 2 of the paper: the median source radius and its collapse on the local Kolmogorov length.
(a) median relative remainder by strain bin against R/eta (40 C613 cubes, dense ladder); (b) the same against s = R/eta_loc; (c) R_med(1/2)
against the bin-median K for C613, C1301 and the 1024^3 simulation, with the Gaussian control; (d) half-crossings s*, including the 320^3
cubes with radii to 40 eta.
Inputs: data/pooled_dense/{c613,big,hier (else s4),iso1024}.json (code/pool_dense.py) and the Gaussian control of
data/pooled/ensemble_C613.json.  Output: results/figures/fig_prf_collapse.{pdf,png}."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); FIG = ROOT / "results/figures"
L = lambda k: json.loads((ROOT / f"data/pooled_dense/{k}.json").read_text()) if (ROOT / f"data/pooled_dense/{k}.json").exists() else None
C, B, I = L("c613"), L("big"), L("iso1024"); H = L("hier"); HLAB = "C1301, five snapshots"
if H is None: H, HLAB = L("s4"), "C1301, one snapshot"
E = json.loads((ROOT / "data/pooled/ensemble_C613.json").read_text())
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42, "ps.fonttype": 42})
LAB = ["$K<1$", "$[1,2)$", "$[2,4)$", "$[4,8)$", "$[8,16)$", r"$\geq16$"]
BLUES = plt.get_cmap("Blues")(np.linspace(.38, 1.0, 6))                 # sequential: one hue, light (weak) to dark (strong)
# dataset identity: Okabe-Ito subset (validated earlier for CVD separation); marker shape is the secondary encoding
DS = dict(c613=("C613", "#000000", "o", True), big=(r"C613, $320^3$ cubes", "#56B4E9", "D", True),
          hier=(HLAB, "#D55E00", "s", False), iso=(r"$1024^3$", "#009E73", "^", False))
fig, ax = plt.subplots(1, 4, figsize=(7.05, 2.45), constrained_layout=True)
S = C["stats"]; r = np.array(C["radii_eta"]); sg = np.array(C["s_grid"])

def band(a, x, key, b, col):
    p = np.array(S[key]["point"][b], float); lo = np.array(S[key]["lo"][b], float); hi = np.array(S[key]["hi"][b], float)
    ok = np.isfinite(p)
    a.fill_between(x[ok], lo[ok], hi[ok], color=col, alpha=.22, lw=0); a.plot(x[ok], p[ok], color=col, lw=1.1, label=LAB[b])

for b in range(6):
    band(ax[0], r, "medE", b, BLUES[b]); band(ax[1], sg, "medC_K", b, BLUES[b])
for a, xl in ((ax[0], r"$R/\eta$"), (ax[1], r"$s=R/\eta_{\rm loc}$")):
    a.axhline(.5, color="0.55", lw=.6, ls=":"); a.set_xlabel(xl); a.set_ylim(0, 1.02)
ax[0].set_xlim(0, 18); ax[1].set_xlim(0, 30); ax[0].set_xticks([0, 5, 10, 15]); ax[0].set_ylabel(r"median error $m$")
ax[0].legend(frameon=False, loc="upper right", handlelength=1.1, labelspacing=.15, title=r"$K$ bin", title_fontsize=6.8)

# (c) radii against K
def pts(d, key):
    s = d["stats"][key]; K = np.array(d["K_median"]); p = np.array(s["point"], float); lo = np.array(s["lo"], float); hi = np.array(s["hi"], float)
    A = np.array(d["adequate_bins"]); return K[A], p[A], lo[A], hi[A]
for key, d in (("c613", C), ("hier", H), ("iso", I)):
    if d is None: continue
    lab, col, mk, filled = DS[key]; K, p, lo, hi = pts(d, "Rd_0.5")
    ax[2].errorbar(K, p, yerr=[p - lo, hi - p], fmt=mk, color=col, mfc=col if filled else "white", ms=3.6, lw=.8, capsize=1.3, label=lab)
g = E["gaussian"]["bins"]; Kg = np.array([x["K_median"] for x in g if x.get("n", 0) >= 20000]); Rg = np.array([x["R_med"] for x in g if x.get("n", 0) >= 20000], float)
ax[2].plot(Kg, Rg, "x", color="0.35", ms=4.2, mew=1.0, label="C613, Gaussian")
xx = np.array([.2, 30]); K0 = np.exp(np.mean(np.log(C["K_median"]))); R0 = np.exp(np.mean(np.log(np.array(S["Rd_0.5"]["point"]))))
ax[2].plot(xx, R0 * (xx / K0) ** -.25, "--", color="0.5", lw=.8)
ax[2].text(.06, .07, r"dashed: slope $-1/4$", transform=ax[2].transAxes, fontsize=6.8, color="0.4", ha="left")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel(r"bin-median $K$"); ax[2].set_ylabel(r"$R_{\rm med}(1/2)/\eta$")
ax[2].set_yticks([3, 4, 6, 8, 12, 16]); ax[2].set_yticklabels(["3", "4", "6", "8", "12", "16"]); ax[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


# (d) half-crossings in s
ax[3].axhspan(8, 10, color="0.92", lw=0)
off = dict(c613=.94, big=.98, hier=1.02, iso=1.06)
for key, d in (("c613", C), ("big", B), ("hier", H), ("iso", I)):
    if d is None: continue
    lab, col, mk, filled = DS[key]; K, p, lo, hi = pts(d, "sstar_K")
    ax[3].errorbar(K * off[key], p, yerr=[p - lo, hi - p], fmt=mk, color=col, mfc=col if filled else "white", ms=3.6, lw=.8, capsize=1.3, label=lab)
ax[3].set_xscale("log"); ax[3].set_ylim(6.5, 11.0); ax[3].set_xlabel(r"bin-median $K$"); ax[3].set_ylabel(r"half-crossing $s^\ast$")

for a, t in zip(ax, "abcd"):
    a.set_title(f"({t})", loc="left", fontsize=8.5, pad=2); a.tick_params(which="both", direction="out", length=2.5)
hh, ll = [], []
for a_ in (ax[3], ax[2]):
    for h_, l_ in zip(*a_.get_legend_handles_labels()):
        if l_ not in ll: hh.append(h_); ll.append(l_)
fig.legend(hh, ll, loc="outside upper right", ncol=5, fontsize=6.6, frameon=False, handlelength=1.0, columnspacing=0.9)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "fig_prf_collapse.pdf"); fig.savefig(FIG / "fig_prf_collapse.png", dpi=200)
print("wrote", FIG / "fig_prf_collapse.pdf", "C1301 set:", HLAB)
