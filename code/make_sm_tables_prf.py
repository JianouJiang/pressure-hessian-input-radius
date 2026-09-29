#!/usr/bin/env python3
"""Supplemental tables of the dense-radius analysis from the pooled statistics (code/pool_dense.py) and the manufactured solution
(code/manufactured_solution.py): radial sampling and thresholds, error definitions and small-|B_p| exclusions, the censoring test on the
320^3 cubes, the spectral-resolution test (the 40 C613 cubes low-passed at the resolutions of C1301 and of the 1024^3 simulation), the
C1301 snapshots and the 1024^3 times, the manufactured solution, and the out-of-sample closure scores.
A missing input gives a [pending] row.  Writes results/supplement/table_sm_*.tex (LaTeX labels tab:sm_...)."""
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); OUT = Path("results/supplement"); OUT.mkdir(parents=True, exist_ok=True); PEND = r"\textbf{[pending]}"
def L(p):
    p = Path(p); return json.loads(p.read_text()) if p.exists() else None
P = {k: L(f"data/pooled_dense/{k}.json") for k in ("c613", "fresh", "big", "bigcap", "hier", "iso1024", "s0", "s1", "s2", "s3", "s4", "lp193", "lp135")}
SYN = {k: L(f"data/manufactured_solution/{k}.json") for k in ("h0555_disc", "h153_ana", "h219_ana", "h153_disc")}
LAB = ["$[0,1)$", "$[1,2)$", "$[2,4)$", "$[4,8)$", "$[8,16)$", r"$\geq16$"]


def f(x, d=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"
def cell(d, key, b, dd=2, ci=True):
    s = d["stats"][key]; p, lo, hi = s["point"][b], s["lo"][b], s["hi"][b]
    if p is None: return r"$>R_{\max}$" if key.startswith("R") else "--"
    return f"{f(p, dd)} $[{f(lo, dd)},{f(hi, dd)}]$" if ci else f(p, dd)
def expo(d, key):
    s = d["stats"][key]; return f"${s['point']:.3f}$ $[{s['lo']:.3f},{s['hi']:.3f}]$"
def table(name, caption, head, rows, colspec, size="footnotesize", sep="3.5pt"):
    body = [rf"\begin{{table}}[!htb]\centering\{size}\setlength{{\tabcolsep}}{{{sep}}}", rf"\caption{{{caption}}}\label{{tab:{name}}}",
            rf"\begin{{tabular}}{{{colspec}}}\toprule", head + r" \\ \midrule"] + [r + r" \\" for r in rows] + [r"\bottomrule\end{tabular}\end{table}"]
    (OUT / f"table_{name}.tex").write_text("\n".join(body) + "\n")


# ---------------- radial sampling and threshold (C613, 40 cubes)
c = P["c613"]; rows = []
if c:
    for key, lab in (("Rp_0.5", r"8 radii, $\lambda=\frac12$"), ("Rd_0.5", r"31 radii, $\lambda=\frac12$"), ("Rd_0.25", r"31 radii, $\lambda=\frac14$"),
                     ("Rd_0.75", r"31 radii, $\lambda=\frac34$")):
        rows.append(lab + " & " + " & ".join(cell(c, key, b, 2, ci=False) for b in range(6)) + " & " + expo(c, "exp_" + key))
    rows.append(r"difference, 31 minus 8 radii & " + " & ".join(cell(c, "dR_0.5", b, 2, ci=False) for b in range(6)) + " & " + expo(c, "dexp_0.5"))
table("sm_radial", r"Median source radius $\Rmed(\lambda)/\eta$ of the 40 C613 cubes on the original eight radii and on the dense ladder of 31 "
      r"radii ($0.555\,\eta$ apart), at three thresholds, with the effective exponent (95\,\% interval). $>R_{\max}$: the threshold is not reached "
      r"within $17.8\,\eta$; the exponent then uses the five remaining bins.", r"estimator & " + " & ".join(LAB) + " & exponent", rows, "l" + "c" * 7)
# ---------------- error definitions and exclusions
rows = []
if c:
    for key, lab in (("Rd_0.5", r"$E=|\Bext|/|B_p|$ (reference)"), ("Rsym", r"$E_{\rm sym}=2|\Bext|/(|B_p|+|\Bin|)$ at $\frac23$"),
                     ("Rabs", r"$|\Bext|$, half of its small-radius value"), ("Rbp_0.1", r"$E$, $|B_p|\geq0.1$ RMS"), ("Rbp_0.25", r"$E$, $|B_p|\geq0.25$ RMS"),
                     ("Rbp_0.5", r"$E$, $|B_p|\geq0.5$ RMS")):
        rows.append(lab + " & " + " & ".join(cell(c, key, b, 1, ci=False) for b in range(6)) + " & " + expo(c, "exp_" + key))
table("sm_definitions", r"Alternative error definitions and small-$|B_p|$ exclusions on the 40 C613 cubes (radii in $\eta$, dense ladder). The absolute "
      r"remainder is the conditional median of $|\Bext|$ normalised by the conditional RMS of $B_p$; the exclusion bands use the pooled C613 RMS of $B_p$ "
      r"in each strain bin, fixed before the analysis.", r"statistic & " + " & ".join(LAB) + " & exponent", rows, "l" + "c" * 7)
# ---------------- censoring: same points, capped and uncapped
rows = []
for k, lab in (("big", r"radii to $40\,\eta$"), ("bigcap", r"capped at $17.8\,\eta$")):
    d = P[k]
    if d is None: rows.append(lab + " & " + r" & ".join([PEND] * 6) + " & "); continue
    rows.append(lab + ", $s^\\ast$ & " + " & ".join(cell(d, "sstar_K", b, 2, ci=False) if b in d["adequate_bins"] else "--" for b in range(6)) + " & " +
                f"{d['stats']['spread_K']['point']:.3f}")
    rows.append(lab + ", coverage at $s^\\ast$ & " + " & ".join(f(d["stats"]["cov_at_sstar_K"]["point"][b], 3) if b in d["adequate_bins"] else "--" for b in range(6)) + " & ")
table("sm_censoring", r"Censoring test on the 30 C613 $320^3$ cubes: half-crossings $s^\ast$ over the adequately sampled bins with radii up to $40\,\eta$ and, "
      r"on the same $168^3$ points of each cube, with radii capped at $17.8\,\eta$ (central $240^3$ crop), with the fraction of each bin inside the "
      r"computed radii at $s^\ast$ and the spread of $\ln s^\ast$.", r"radii & " + " & ".join(LAB) + " & spread", rows, "l" + "c" * 7)
# ---------------- spectral resolution
rows = []
for k, lab in (("c613", r"full resolution, $k_{\max}\eta=5.34$"), ("lp193", r"cut at $k\eta=1.93$ (C1301)"), ("lp135", r"cut at $k\eta=1.35$ ($1024^3$)")):
    d = P[k]
    if d is None: rows.append(lab + " & " + " & ".join([PEND] * 6) + " & & "); continue
    rows.append(lab + " & " + " & ".join(cell(d, "Rd_0.5", b, 2, ci=False) if b in d["adequate_bins"] else f"({cell(d, 'Rd_0.5', b, 2, ci=False)})" for b in range(6)) +
                " & " + expo(d, "exp_Rd_0.5") + " & " + f"{min(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}--{max(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}")
table("sm_lowpass", r"Spectral resolution: $\Rmed(\frac12)/\eta$ of the 40 C613 cubes at full resolution and after a sharp spectral cut of the "
      r"velocity and pressure at the resolutions of C1301 and of the $1024^3$ simulation (mirror padding, same grid, ball kernel, radii and "
      r"normalisation). Radii in parentheses: bins below the adequacy threshold.", r"field & " + " & ".join(LAB) + r" & exponent & $s^\ast$",
      rows, "l" + "c" * 8, size="scriptsize", sep="2.5pt")
# ---------------- snapshots and coarse grids
rows = []
meta = dict(s0="0 (7N.apr03, 1257)", s1="1 (6A.dec22, 1285)", s2="2 (q6.lag, 1272)", s3="3 (F6.lag, 1285)", s4="4 (Q5.lag, 1301)")
for k in ("s0", "s1", "s2", "s3", "s4"):
    d = P[k]
    if d is None: rows.append(f"C1301, snapshot {meta[k]} & " + " & ".join([PEND] * 6) + " & & "); continue
    rows.append(f"C1301, snapshot {meta[k]} & " + " & ".join(cell(d, "Rd_0.5", b, 2, ci=False) for b in range(6)) + " & " +
                f"${d['stats']['exp_Rd_0.5']['point']:.3f}$ & " + f"{min(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}--{max(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}")
for k, lab in (("hier", "C1301, five snapshots"), ("iso1024", r"$1024^3$, ten stored times")):
    d = P[k]
    if d is None: rows.append(lab + " & " + " & ".join([PEND] * 6) + " & & "); continue
    st = d["stats"]["Rd_0.5"]; ex = d["stats"]["exp_Rd_0.5"]
    rows.append(lab + " & " + " & ".join(cell(d, "Rd_0.5", b, 2, ci=False) for b in range(6)) + f" & ${ex['point']:.3f}$ & " +
                f"{min(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}--{max(d['stats']['sstar_K']['point'][b] for b in d['adequate_bins']):.1f}")
    rows.append(r"\quad 95\,\% interval & " + " & ".join(f"$[{f(st['lo'][b], 2)},{f(st['hi'][b], 2)}]$" for b in range(6)) + f" & $[{ex['lo']:.3f},{ex['hi']:.3f}]$ & ")
    hh = 1.53 if k == "hier" else 2.19
    rows.append(r"\quad in grid spacings, $\Rmed/h$ & " + " & ".join(f(d["stats"]["Rd_0.5"]["point"][b] / hh, 1) for b in range(6)) + " & & ")
table("sm_snapshots", r"Median source radius $\Rmed(\frac12)/\eta$ (dense ladder) in the five stored C1301 snapshots (README number, run label, $\Relam$) and "
      r"pooled with snapshot-level resampling, and in the ten stored times of the $1024^3$ simulation. Pooled intervals are 95\,\% (C1301: snapshots "
      r"resampled first, cubes within snapshots second); the exponent of each snapshot is its point value.",
      r"sample & " + " & ".join(LAB) + r" & exponent & $s^\ast$", rows, "l" + "c" * 8, size="scriptsize", sep="2.2pt")
# ---------------- manufactured solution
rows = []
for k, lab in (("h0555_disc", r"$0.555$, discrete ball (C613)"), ("h153_ana", r"$1.53$, multiplier (C1301)"), ("h219_ana", r"$2.19$, multiplier ($1024^3$)"),
               ("h153_disc", r"$1.53$, discrete ball")):
    d = SYN[k]
    if d is None: continue
    br = d["by_radius"]; e = lambda Rmin: max(q["pipeline_rel_rms"] for q in br if q["R_eta"] >= Rmin - 1e-6) * 100
    tb = [x for x in d["bins"] if "Rmed_dense_true" in x]
    tv = [x["Rmed_dense_true"]["value"] for x in tb]; tr = f"{min(tv):.2f}--{max(tv):.2f}"
    dm = max(abs(x["Rmed_dense_pipeline"]["value"] / x["Rmed_dense_true"]["value"] - 1) for x in tb) * 100
    rows.append(f"{lab} & {f(d['pipeline_Bp_rel_rms_error'] * 100, 2)} & {f(e(1.1), 2)} & {f(e(2.2), 2)} & {f(e(4.4), 2)} & {tr} & {f(dm, 1)}")
table("sm_manufactured", r"Manufactured solution: periodic Gaussian field ($256^3$, model spectrum, exact spectral pressure) analysed by the full evaluation on its "
      r"non-periodic central $192^3$ crop. Errors are RMS differences from the exact fields in \% of the RMS of $B_p$ (for $B_p$ itself and the largest over "
      r"radii $R\geq R_0$ for $\Bext$); crossings are the exact $\Rmed(\frac12)/\eta$ in the four populated strain bins and the largest relative change of the evaluated crossings.",
      r"$h/\eta$, kernel & $B_p$ & $\Bext$, $R\geq1.1\,\eta$ & $R\geq2.2\,\eta$ & $R\geq4.4\,\eta$ & exact crossings & change (\%)",
      rows, "lcccccc")
# ---------------- closure out of sample
f20 = P["fresh"]; rows = []
if c and f20 and "F_at_ext_global4" in f20["stats"]:
    names = c["closure_sums"]["predictors"]; lab = dict(ball_2p22=r"ball interior, $2.2\,\eta$", ball_4p44=r"ball interior, $4.4\,\eta$", curv=r"$X_C$", curv_loc=r"$X_{\rm loc}$")
    g = c["stats"]["g_global4"]["point"]
    for j, nm in enumerate(names):
        rows.append(lab[nm] + f" & {g[j]:.3f} & " + " & ".join(f"${f20['stats']['F_at_ext_global4']['point'][b][j]:.2f}$" for b in range(6)) + " & " +
                    " & ".join(f"${f20['stats']['F']['point'][b][j]:.2f}$" for b in (0, 5)))
table("sm_closure_oos", r"Closure scores on the 20 further C613 cubes with one gain per predictor fitted on the 40 original cubes over the four bins $K<8$ "
      r"(out of sample), by strain bin, and the unit-gain score in the weakest and strongest bins.",
      r"predictor & gain & " + " & ".join(LAB) + r" & $F$, $[0,1)$ & $F$, $\geq16$", rows, "l" + "c" * 9)
print("wrote", sorted(p.name for p in OUT.glob("table_sm_*.tex")))
