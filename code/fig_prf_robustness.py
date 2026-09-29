#!/usr/bin/env python3
"""Fig. 3 of the paper: robustness of the median source radius.
(a) manufactured solution (code/manufactured_solution.py): RMS error of B_ext(R) of the full pipeline against R/h;
(b) effective exponent of R_med against K for every variant, including the 40 C613 cubes low-passed at k eta = 1.93 and 1.35
    (code/pool_dense.py pools);
(c) half-crossings of the 30 C613 320^3 cubes with radii to 40 eta and, on the same points, capped at 17.8 eta;
(d) R_med(1/2) in the five C1301 snapshots.
Inputs: data/pooled_dense/*.json, data/manufactured_solution/*.json.  Output: results/figures/fig_prf_robustness.{pdf,png}."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); FIG = ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
def L(p):
    p = ROOT / p; return json.loads(p.read_text()) if p.exists() else None
P = {k: L(f"data/pooled_dense/{k}.json") for k in ("c613", "fresh", "big", "bigcap", "hier", "iso1024", "s0", "s1", "s2", "s3", "s4", "lp193", "lp135")}
SYN = {k: L(f"data/manufactured_solution/{k}.json") for k in ("h0555_disc", "h153_ana", "h219_ana")}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.6,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42, "ps.fonttype": 42})
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7"]      # Okabe-Ito
fig = plt.figure(figsize=(7.05, 2.75), constrained_layout=True)
gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.25, 0.95, 0.95])
ax = [fig.add_subplot(gs[0, j]) for j in range(4)]

# (a) manufactured solution
for (k, lab, col, mk) in (("h0555_disc", r"$h=0.555\,\eta$, discrete ball", OI[0], "o"), ("h153_ana", r"$h=1.53\,\eta$, multiplier", OI[4], "s"),
                          ("h219_ana", r"$h=2.19\,\eta$, multiplier", OI[3], "^")):
    d = SYN[k]
    if d is None: continue
    x = np.array([q["R_over_h"] for q in d["by_radius"]]); y = np.array([q["pipeline_rel_rms"] for q in d["by_radius"]]) * 100
    ax[0].plot(x, y, "-", color=col, lw=.9, marker=mk, ms=2.4, mfc="white", label=lab)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"$R/h$"); ax[0].set_ylabel(r"error of $B_{\rm ext}$ (% of RMS $B_p$)")
ax[0].legend(frameon=False, loc="lower left", handlelength=1.1, labelspacing=.15, fontsize=6.5)
ax[0].set_ylim(2e-4, 20)

# (b) forest plot of exponents
rows = [("C613, reference", "c613", "exp_Rd_0.5", True), ("  8 radii", "c613", "exp_Rp_0.5", False),
        ("  $\\lambda=1/4$ (5 bins)", "c613", "exp_Rd_0.25", False), ("  $\\lambda=3/4$", "c613", "exp_Rd_0.75", False),
        ("  symmetric error", "c613", "exp_Rsym", False), ("  absolute remainder", "c613", "exp_Rabs", False),
        ("  $|B_p|\\geq0.1$ RMS", "c613", "exp_Rbp_0.1", False), ("  $|B_p|\\geq0.25$ RMS", "c613", "exp_Rbp_0.25", False),
        ("  $|B_p|\\geq0.5$ RMS", "c613", "exp_Rbp_0.5", False),
        ("  cut at $k\\eta=1.93$", "lp193", "exp_Rd_0.5", False), ("  cut at $k\\eta=1.35$", "lp135", "exp_Rd_0.5", False),
        ("C613, further cubes", "fresh", "exp_Rd_0.5", True), ("C613, $320^3$ cubes", "big", "exp_Rd_0.5", True),
        ("C1301, five snapshots", "hier", "exp_Rd_0.5", True)] + \
       [(f"  snapshot {k[1]}", k, "exp_Rd_0.5", False) for k in ("s0", "s1", "s2", "s3", "s4")] + [("$1024^3$", "iso1024", "exp_Rd_0.5", True)]
y = 0; yt, yl = [], []
for lab, k, key, main in rows:
    d = P[k]
    if d is not None and key in d["stats"]:
        s = d["stats"][key]; p, lo, hi = s["point"], s["lo"], s["hi"]
        ax[1].errorbar([p], [y], xerr=[[p - lo], [hi - p]], fmt="o" if main else "s", color="k" if main else "0.35", mfc="k" if main else "white",
                       ms=3.2 if main else 2.8, lw=.8, capsize=1.2)
    else:
        ax[1].text(-0.25, y, "pending", fontsize=5.5, color="0.5", va="center", ha="center")
    yt.append(y); yl.append(lab); y -= 1
ax[1].axvline(-.25, ls="--", color="0.55", lw=.7)
ax[1].set_yticks(yt); ax[1].set_yticklabels(yl, fontsize=6.6); ax[1].set_ylim(y + .4, .6); ax[1].set_xlim(-.40, -.13)
ax[1].set_xlabel(r"exponent of $R_{\rm med}$ against $K$"); ax[1].tick_params(axis="y", length=0)

# (c) censoring: same points, radii to 40 eta against radii capped at 17.8 eta
for k, lab, mk, fill in (("big", r"radii to $40\,\eta$", "D", True), ("bigcap", r"capped at $17.8\,\eta$", "D", False)):
    d = P[k]
    if d is None: continue
    s = d["stats"]["sstar_K"]; A = np.array(d["adequate_bins"]); K = np.array(d["K_median"])[A]
    p = np.array(s["point"], float)[A]; lo = np.array(s["lo"], float)[A]; hi = np.array(s["hi"], float)[A]
    ax[2].errorbar(K * (0.96 if fill else 1.04), p, yerr=[p - lo, hi - p], fmt=mk, color=OI[2], mfc=OI[2] if fill else "white", ms=3.4, lw=.8, capsize=1.2, label=lab)
    cov = d["stats"]["cov_at_sstar_K"]["point"][0]
    if cov is not None: ax[2].annotate(f"{100 * cov:.0f}%", (K[0], p[0]), textcoords="offset points", xytext=(4, 8 if fill else -12), fontsize=6.0, color="0.3")
ax[2].axhspan(8, 10, color="0.92", lw=0, zorder=0)
ax[2].set_xscale("log"); ax[2].set_ylim(6.5, 11); ax[2].set_xlabel(r"bin-median $K$"); ax[2].set_ylabel(r"$s^\ast$")
ax[2].legend(frameon=False, loc="lower left", handlelength=1.0, fontsize=6.6)

# (d) five C1301 snapshots
for j, k in enumerate(("s0", "s1", "s2", "s3", "s4")):
    d = P[k]
    if d is None: continue
    s = d["stats"]["Rd_0.5"]; A = np.array(d["adequate_bins"]); K = np.array(d["K_median"])[A]; p = np.array(s["point"], float)[A]
    ax[3].plot(K, p, "-", color=OI[j + 1], lw=.8, marker="s", ms=2.6, mfc="white", label=f"snapshot {k[1]}")
d = P["hier"]
if d is not None:
    s = d["stats"]["Rd_0.5"]; A = np.array(d["adequate_bins"]); K = np.array(d["K_median"])[A]
    p = np.array(s["point"], float)[A]; lo = np.array(s["lo"], float)[A]; hi = np.array(s["hi"], float)[A]
    ax[3].errorbar(K, p, yerr=[p - lo, hi - p], fmt="o", color="k", ms=3.0, lw=.8, capsize=1.2, label="pooled", zorder=5)
ax[3].set_xscale("log"); ax[3].set_yscale("log"); ax[3].set_xlabel(r"bin-median $K$"); ax[3].set_ylabel(r"$R_{\rm med}(1/2)/\eta$")
ax[3].set_yticks([3, 4, 6, 8, 12]); ax[3].set_yticklabels(["3", "4", "6", "8", "12"]); ax[3].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[3].legend(frameon=False, loc="upper right", handlelength=1.0, labelspacing=.1, fontsize=6.4)
for a, t in zip(ax, "abcd"):
    a.set_title(f"({t})", loc="left", fontsize=8.5, pad=2); a.tick_params(which="both", direction="out", length=2.5)
fig.savefig(FIG / "fig_prf_robustness.pdf"); fig.savefig(FIG / "fig_prf_robustness.png", dpi=200)
print("wrote", FIG / "fig_prf_robustness.pdf", "missing:", [k for k, v in P.items() if v is None])
