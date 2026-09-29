#!/usr/bin/env python3
"""Fig. 8 of the paper: local predictors of B_p by strain bin.
(a) unit-gain score F on the 40 C613 cubes, broken axis (upper part linear, lower part compressed);
(b) score with one gain per predictor fitted on the 40 cubes over the four bins K < 8, applied to the 20 further cubes;
(c) best gain g* on the 40 cubes.
Inputs: data/pooled_dense/c613.json and fresh.json (code/pool_dense.py; fresh with --gains-from c613).
Output: results/figures/fig_prf_closure.{pdf,png}."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); FIG = ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
C = json.loads(Path("data/pooled_dense/c613.json").read_text()); F20 = json.loads(Path("data/pooled_dense/fresh.json").read_text())
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.6,
                     "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42})
PRED = C["closure_sums"]["predictors"]
SPEC = [("ball_4p44", r"ball interior, $4.4\,\eta$", "#0072B2", "o"), ("ball_2p22", r"ball interior, $2.2\,\eta$", "#56B4E9", "s"),
        ("curv", r"$X_C$ (fixed $\eta_C=1.83\,\eta$)", "#D55E00", "^"), ("curv_loc", r"$X_{\rm loc}=X_C K^{-1/2}$", "#009E73", "D")]
OFF = dict(ball_4p44=0.955, ball_2p22=0.985, curv=1.015, curv_loc=1.045)
fig = plt.figure(figsize=(7.05, 2.45), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[2.3, 1])
aT = fig.add_subplot(gs[0, 0]); aB = fig.add_subplot(gs[1, 0], sharex=aT); ab = fig.add_subplot(gs[:, 1]); ac = fig.add_subplot(gs[:, 2])

def series(d, key, j):
    s = d["stats"][key]; p = np.array([x[j] for x in s["point"]]); lo = np.array([x[j] for x in s["lo"]]); hi = np.array([x[j] for x in s["hi"]])
    return p, lo, hi
K = np.array(C["K_median"]); K20 = np.array(F20["K_median"])
for key, lab, col, mk in SPEC:
    j = PRED.index(key)
    p, lo, hi = series(C, "F", j)
    for a in (aT, aB): a.errorbar(K * OFF[key], p, yerr=[p - lo, hi - p], color=col, marker=mk, ms=3.4, lw=.9, elinewidth=.7, capsize=1.3, label=lab)
    p, lo, hi = series(F20, "F_at_ext_global4", j)
    ab.errorbar(K20 * OFF[key], p, yerr=[p - lo, hi - p], color=col, marker=mk, ms=3.4, lw=.9, elinewidth=.7, capsize=1.3)
    p, lo, hi = series(C, "g", j)
    ac.errorbar(K * OFF[key], p, yerr=[p - lo, hi - p], color=col, marker=mk, ms=3.4, lw=.9, elinewidth=.7, capsize=1.3)
aT.set_ylim(-0.25, 1.0); aB.set_ylim(-6.2, -0.6)
aT.spines["bottom"].set_visible(False); aB.spines["top"].set_visible(False); aT.tick_params(which="both", labelbottom=False, bottom=False)
dd = .012
for a, ys in ((aT, (0, 0)), (aB, (1, 1))):
    kw = dict(transform=a.transAxes, color="k", clip_on=False, lw=.7)
    a.plot((-dd, +dd), (ys[0] - dd * 3, ys[0] + dd * 3), **kw); a.plot((1 - dd, 1 + dd), (ys[1] - dd * 3, ys[1] + dd * 3), **kw)
aT.axhline(0, color="0.5", lw=.6, ls=":"); aT.set_ylabel(r"unit-gain score $F$"); aT.yaxis.set_label_coords(-0.2, 0.3)
aB.set_yticks([-6, -4, -2]); aB.set_xscale("log"); aB.set_xlabel(r"bin-median $K$")
ab.axhline(0, color="0.5", lw=.6, ls=":"); ab.set_ylim(-0.1, 1.0); ab.set_xscale("log"); ab.set_xlabel(r"bin-median $K$")
ab.set_ylabel(r"$F$ at one refitted gain, further cubes")
ac.axhline(1, color="0.5", lw=.6, ls=":"); ac.set_yscale("log"); ac.set_yticks([0.25, 0.5, 1, 2, 4]); ac.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
ac.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ac.set_xscale("log"); ac.set_xlabel(r"bin-median $K$"); ac.set_ylabel(r"best gain $g^\ast$")
aT.set_title("(a)", loc="left", fontsize=8.5, pad=2); ab.set_title("(b)", loc="left", fontsize=8.5, pad=2); ac.set_title("(c)", loc="left", fontsize=8.5, pad=2)
h, l = aT.get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=4, fontsize=6.8, frameon=False, handlelength=1.6)
fig.savefig(FIG / "fig_prf_closure.pdf"); fig.savefig(FIG / "fig_prf_closure.png", dpi=200)
print("wrote", FIG / "fig_prf_closure.pdf")
