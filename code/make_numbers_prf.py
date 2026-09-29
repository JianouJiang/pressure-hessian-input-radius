#!/usr/bin/env python3
r"""LaTeX macros (\Jr...) and Table I of the paper from the pooled dense-radius statistics.
Inputs (a missing input gives a visible [pending] marker, so that a draft still compiles):
  data/pooled_dense/{c613,fresh,big,bigcap,hier,iso1024,s0,s1,s2,s3,s4,lp193,lp135}.json   code/pool_dense.py (lp: code/dense_lowpass.py exports)
  data/manufactured_solution/{h0555_disc,h153_ana,h219_ana}.json              code/manufactured_solution.py
  data/pooled_dense/comparator_fitting_range.json                               code/comparator_fitting_range.py
  data/pooled_dense/surrogates_model.json                                       code/pool_ensemble.py on Gaussian and Lagrangian-map
                                                                                surrogates whose spectra match the parent gradient variance
  data/pooled_dense/poisson_C1301.json                                          Poisson-residual range of the C1301 cubes (code/poisson_range.py)
  data/pooled/ensemble_C613.json                                                code/pool_ensemble.py (surrogates with the Hann spectrum)
Outputs: results/numbers_prf.tex, results/table_prf_datasets.tex."""
import json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
PD = Path("data/pooled_dense"); PEND = r"\textbf{[pending]}"
M = {}


def load(p):
    p = Path(p); return json.loads(p.read_text()) if p.exists() else None


P = {k: load(PD / f"{k}.json") for k in ("c613", "fresh", "big", "bigcap", "hier", "iso1024", "s0", "s1", "s2", "s3", "s4", "lp193", "lp135")}
SYN = {k: load(f"data/manufactured_solution/{k}.json") for k in ("h0555_disc", "h153_ana", "h219_ana")}
BPR = load("data/pooled_dense/comparator_fitting_range.json"); SUR = load("data/pooled_dense/surrogates_model.json")


def m(x): return f"$-{abs(x):.3f}$" if x < 0 else f"${x:.3f}$"
def ci3(lo, hi): return f"$[{lo:.3f},{hi:.3f}]$".replace("[-", "[-").replace(",-", ",-")
def st(d, k): return d["stats"][k]
def exp_ci(d, k):
    s = st(d, k); return m(s["point"]), ci3(s["lo"], s["hi"])
def adq(d): return d["adequate_bins"]
def rng1(v, sep="--"):
    v = [x for x in v if x is not None and np.isfinite(x)]; lo, hi = min(v), max(v)
    return f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}{sep}{hi:.1f}"
def lst1(v, bins=None):
    out = [f"{x:.1f}" if x is not None else "--" for i, x in enumerate(v) if bins is None or i in bins]
    return ", ".join(out)


# ---------------- C613 (40 cubes, dense ladder)
c = P["c613"]
if c:
    R = st(c, "Rd_0.5")["point"]; M["JrCRList"] = lst1(R); M["JrCRWeak"] = f"{R[0]:.1f}"; M["JrCRStrong"] = f"{R[5]:.1f}"
    M["JrCExp"], M["JrCExpCI"] = exp_ci(c, "exp_Rd_0.5")
    ss = st(c, "sstar_K")["point"]; M["JrCSstarList"] = lst1(ss); M["JrCSstarRange"] = rng1([ss[b] for b in adq(c)])
    M["JrCSpread"] = f"{st(c, 'spread_K')['point']:.3f}"; M["JrCSpreadCI"] = ci3(st(c, "spread_K")["lo"], st(c, "spread_K")["hi"])
    d = st(c, "dR_0.5")["point"]; M["JrCProdMaxDiff"] = f"{max(abs(x) for x in d):.2f}"
    M["JrCProdDexp"] = m(st(c, "dexp_0.5")["point"])
    for lam, key in ((0.25, "JrCExpLamQ"), (0.75, "JrCExpLamTQ")):
        a, b = exp_ci(c, f"exp_Rd_{lam}"); M[key] = f"{a} {b}"
    for k, key in (("Rsym", "JrCExpSym"), ("Rabs", "JrCExpAbs")):
        a, b = exp_ci(c, f"exp_{k}"); M[key] = f"{a} {b}"
    M["JrCRbpWeakList"] = ", ".join(f"{st(c, f'Rbp_{t}')['point'][0]:.1f}" for t in (0.1, 0.25)) + f" and {st(c, 'Rbp_0.5')['point'][0]:.1f}"
    M["JrCExpBpList"] = ", ".join(m(st(c, f"exp_Rbp_{t}")["point"]) for t in (0.1, 0.25)) + f" and {m(st(c, 'exp_Rbp_0.5')['point'])}"
    M["JrCCovWeak"] = f"{100 * st(c, 'cov_at_sstar_K')['point'][0]:.0f}"
    M["JrCNCells"] = str(len(c["adequate_cells"]))
    for V, key in (("K", "JrCCellK"), ("Z", "JrCCellZ"), ("AA", "JrCCellAA"), ("maxKZ", "JrCCellMX")):
        M[key] = f"{st(c, 'spreadc_' + V)['point']:.3f}"
    s = st(c, "spreadc_AA_minus_K"); M["JrCCellDiffAA"] = f"{m(s['point'])} {ci3(s['lo'], s['hi'])}"
    F = st(c, "F")["point"]; M["JrClosCurvFWeak"] = f"{F[0][2]:.2f}"; M["JrClosCurvFStrong"] = f"$-{abs(F[5][2]):.2f}$"
f = P["fresh"]
if f:
    M["JrFExp"], M["JrFExpCI"] = exp_ci(f, "exp_Rd_0.5"); M["JrFSstarRange"] = rng1([st(f, "sstar_K")["point"][b] for b in adq(f)])
    F = st(f, "F")["point"]; M["JrClosFreshLocF"] = f"{min(x[3] for x in F):.2f}--{max(x[3] for x in F):.2f}"
    M["JrClosFreshCurvFStrong"] = f"$-{abs(F[5][2]):.2f}$"
    if "F_at_ext_global4" in f["stats"]:
        G = st(f, "F_at_ext_global4")["point"]
        M["JrClosOosCurv"] = f"{min(x[2] for x in G):.2f}--{max(x[2] for x in G):.2f}"; M["JrClosOosLoc"] = f"{min(x[3] for x in G):.2f}--{max(x[3] for x in G):.2f}"
b = P["big"]
if b:
    M["JrBExp"], M["JrBExpCI"] = exp_ci(b, "exp_Rd_0.5"); M["JrBSstarRange"] = rng1([st(b, "sstar_K")["point"][i] for i in adq(b)])
    s = st(b, "sstar_K"); M["JrBSstarWeak"] = f"{s['point'][0]:.2f} ${ci3(s['lo'][0], s['hi'][0])[1:-1].replace('.000', '')}$".replace("$$", "$")
    M["JrBSstarWeak"] = f"{s['point'][0]:.2f} $[{s['lo'][0]:.2f},{s['hi'][0]:.2f}]$"
    a, bb = exp_ci(b, "exp_Rd_0.25"); M["JrBExpLamQ"] = f"{a} {bb}"
bc = P["bigcap"]
if bc:
    s = st(bc, "sstar_K"); M["JrBCapSstarWeak"] = f"{s['point'][0]:.2f} $[{s['lo'][0]:.2f},{s['hi'][0]:.2f}]$"
    M["JrBCapCovWeak"] = f"{100 * st(bc, 'cov_at_sstar_K')['point'][0]:.0f}"
# ---------------- C1301: five snapshots, hierarchical pool, and single snapshots
h = P["hier"]
if h:
    M["JrHRList"] = lst1(st(h, "Rd_0.5")["point"]); M["JrHExp"], M["JrHExpCI"] = exp_ci(h, "exp_Rd_0.5")
    M["JrHSstarRange"] = rng1([st(h, "sstar_K")["point"][i] for i in adq(h)])
    M["JrHStrongOverH"] = f"{st(h, 'Rd_0.5')['point'][5] / 1.53:.1f}"
snaps = [k for k in ("s0", "s1", "s2", "s3", "s4") if P[k]]
if len(snaps) >= 2:
    ex = [st(P[k], "exp_Rd_0.5")["point"] for k in snaps]; rs = [st(P[k], "Rd_0.5")["point"][5] for k in snaps]
    M["JrHSnapExpRange"] = f"$-{abs(max(ex)):.3f}$ to $-{abs(min(ex)):.3f}$"; M["JrHSnapStrongRange"] = f"{min(rs):.2f}--{max(rs):.2f}"
    M["JrHNSnaps"] = str(len(snaps))
i = P["iso1024"]
if i:
    M["JrIExp"], M["JrIExpCI"] = exp_ci(i, "exp_Rd_0.5"); M["JrISstarRange"] = rng1([st(i, "sstar_K")["point"][j] for j in adq(i)])
    M["JrIStrongOverH"] = f"{st(i, 'Rd_0.5')['point'][max(adq(i))] / 2.19:.1f}"
# ---------------- s* ranges over samples: three C613 samples, the two coarse simulations, single C1301 snapshots
def srange(keys):
    v = [st(P[k], "sstar_K")["point"][b] for k in keys if P[k] for b in adq(P[k])]
    return rng1(v) if v else None
if all(P[k] for k in ("c613", "fresh", "big")): M["JrCThreeSstarRange"] = srange(("c613", "fresh", "big"))
if P["hier"] and P["iso1024"]: M["JrCoarseSstarRange"] = srange(("hier", "iso1024"))
if all(P[k] for k in ("s0", "s1", "s2", "s3", "s4")): M["JrSnapSstarRange"] = srange(("s0", "s1", "s2", "s3", "s4"))
if c: M["JrClosLocFWeak"] = f"{st(c, 'F')['point'][0][3]:.2f}"
E7 = load("data/pooled/ensemble_C613.json")
if E7:
    g = E7["mlm"]["slope_four_K<8"]; M["JrMlmHannExpFour"] = f"{m(g['point'])} {ci3(*g['ci95'])}"
# ---------------- spectral resolution: the 40 C613 cubes low-passed at k eta = 1.93 and 1.35
for k, key in (("lp193", "A"), ("lp135", "B")):
    d = P[k]
    if d is None or c is None: continue
    A = [b for b in adq(c) if b in adq(d)]
    rel = [abs(st(d, "Rd_0.5")["point"][b] / st(c, "Rd_0.5")["point"][b] - 1) * 100 for b in A]
    M[f"JrLp{key}Max"] = f"{max(rel):.1f}"; M[f"JrLp{key}Exp"] = m(st(d, "exp_Rd_0.5")["point"])
    M[f"JrLp{key}SstarRange"] = rng1([st(d, "sstar_K")["point"][b] for b in adq(d)])
    M[f"JrLp{key}Strong"] = f"{st(d, 'Rd_0.5')['point'][5]:.2f}"
# ---------------- manufactured solution
def synmax(d):
    v = [abs(x["Rmed_dense_pipeline"]["value"] / x["Rmed_dense_true"]["value"] - 1) * 100 for x in d["bins"] if "Rmed_dense_true" in x]
    return f"{max(v):.1f}"
for k, key in (("h0555_disc", "JrSynDiscMax"), ("h153_ana", "JrSynAnaA"), ("h219_ana", "JrSynAnaB")):
    if SYN[k]: M[key] = synmax(SYN[k])
# ---------------- Biot-Savart fitting range
if BPR:
    s = BPR["Z_ge_half"]["Rc_S"]; M["JrBPSlopeHalf"] = f"{m(s['slope'])} {ci3(*s['ci95'])}"
# ---------------- surrogates with tail-fitted spectra
if SUR:
    g = SUR["gaussian"]["slope_four_K<8"]; M["JrGaussModExpFour"] = f"{m(g['point'])} {ci3(*g['ci95'])}"
    mm = SUR["mlm"]["slope_R_med"]; M["JrMlmModExp"] = f"{m(mm['point_populated'])} {ci3(*mm['populated_ci95'])}"
    mm4 = SUR["mlm"]["slope_four_K<8"]; M["JrMlmModExpFour"] = f"{m(mm4['point'])} {ci3(*mm4['ci95'])}"

USED = ["JrBCapSstarWeak", "JrBExp", "JrBExpCI", "JrBExpLamQ", "JrBPSlopeHalf", "JrBSstarRange", "JrBSstarWeak", "JrCCellAA", "JrCCellDiffAA",
        "JrCCellK", "JrCCellMX", "JrCCellZ", "JrCCovWeak", "JrCExp", "JrCExpAbs", "JrCExpBpList", "JrCExpCI", "JrCExpLamQ", "JrCExpLamTQ",
        "JrCExpSym", "JrClosCurvFStrong", "JrClosCurvFWeak", "JrClosFreshCurvFStrong", "JrClosFreshLocF", "JrClosOosCurv", "JrClosOosLoc",
        "JrCNCells", "JrCProdDexp", "JrCProdMaxDiff", "JrCRbpWeakList", "JrCRList", "JrCRStrong", "JrCRWeak", "JrCSpread", "JrCSpreadCI",
        "JrCSstarList", "JrCSstarRange", "JrFExp", "JrFExpCI", "JrFSstarRange", "JrGaussModExpFour", "JrHExp", "JrHExpCI", "JrHRList",
        "JrHSnapExpRange", "JrHSnapStrongRange", "JrHSstarRange", "JrHStrongOverH", "JrIExp", "JrIExpCI", "JrISstarRange", "JrIStrongOverH",
        "JrMlmModExp", "JrMlmModExpFour", "JrCThreeSstarRange", "JrCoarseSstarRange", "JrSnapSstarRange", "JrClosLocFWeak", "JrMlmHannExpFour", "JrLpAMax", "JrLpAExp", "JrLpASstarRange", "JrLpAStrong", "JrLpBMax", "JrLpBExp", "JrLpBSstarRange", "JrLpBStrong", "JrSynAnaA", "JrSynAnaB", "JrSynDiscMax", "JrBCapCovWeak", "JrHNSnaps"]
lines = ["% Generated by code/make_numbers_prf.py -- do not edit"]
for k in USED:
    lines.append(f"\\newcommand{{\\{k}}}{{{M.get(k, PEND)}}}")
Path("results").mkdir(exist_ok=True); Path("results/numbers_prf.tex").write_text("\n".join(lines) + "\n")
missing = [k for k in USED if k not in M]
print("wrote results/numbers_prf.tex;", len(USED) - len(missing), "set,", len(missing), "pending:", missing)

# ---------------- Table I
POIS = load("data/pooled_dense/poisson_C1301.json") or {}
rows = []
def row(name, d, relam, h, kmax, samp, kern, pois, strong_over_h=True):
    if d is None:
        return f"{name} & {relam} & {h} & {samp} & {kern} & {pois} & \\multicolumn{{4}}{{c}}{{{PEND}}} \\\\"
    R = st(d, "Rd_0.5")["point"]; A = adq(d)
    Rs = ", ".join((f"{x:.1f}" if j in A else f"({x:.1f})") if x is not None else "--" for j, x in enumerate(R))
    meta_margin = d.get("margin_eta")
    ss = rng1([st(d, "sstar_K")["point"][j] for j in A]); e, eci = exp_ci(d, "exp_Rd_0.5")
    hs = f"{R[max(A)] / float(h):.1f}"
    return f"{name} & {relam} & {h} & {samp} & {kern} & {pois} & {Rs} & {ss} & {e} & {hs} \\\\"
rows.append(row("C613", P["c613"], "613", "0.555", "5.34", "$1\\times40$", "discrete", "0.04--1.1"))
rows.append(row("C613, further cubes", P["fresh"], "613", "0.555", "5.34", "$1\\times20$", "discrete", "0.04--1.1"))
rows.append(row("C613, $320^3$ cubes", P["big"], "613", "0.555", "5.34", "$1\\times30$", "discrete", "0.04--1.1"))
rows.append(row("C1301", P["hier"], "1257--1301", "1.53", "1.93", f"$5\\times10$", "analytic", POIS.get("range", "2--6")))
rows.append(row("$1024^3$", P["iso1024"], "418", "2.19", "1.35", "$10\\times1$", "analytic", "6--17"))
tab = [r"\setlength{\tabcolsep}{2.7pt}\begin{tabular}{lccclccccc}\toprule",
       r"Sample & $\Relam$ & $h/\eta$ & Times$\times$cubes & Kernel & Poisson (\%) & "
       r"$\Rmed(\tfrac12)/\eta$, six strain bins & $s^\ast$ & Exponent & $\Rmed/h$ \\ \midrule"] + rows + [
       r"\bottomrule\end{tabular}",
       r"\par\smallskip\raggedright Radii in parentheses: bins below the adequacy threshold. Analysed points lie at least "
       r"$R_{\max}+4h$ from the cube faces ($R_{\max}=17.8\,\eta$, $40\,\eta$ for the $320^3$ cubes)."]
Path("results/table_prf_datasets.tex").write_text("\n".join(tab) + "\n")
print("wrote results/table_prf_datasets.tex")
