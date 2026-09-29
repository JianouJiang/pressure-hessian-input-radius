"""Generate the LaTeX macros, tables and the ensemble figure of the paper from the pooled ensemble statistics (data/pooled),
the campaign and screen statistics (data/campaigns) and the single-core records (data/core).  Writes results/numbers.tex,
results/table_*.tex and results/figures/fig2_ensemble.{pdf,png}.  No database access."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); M = ROOT / "results"
E = json.loads(Path("data/pooled/ensemble_C613.json").read_text())
PAD = json.loads(Path("data/core/padding_check.json").read_text()) if Path("data/core/padding_check.json").exists() else None
S5 = json.loads(Path("data/campaigns/campaign_statistics.json").read_text())
SCR = json.loads(Path("data/campaigns/screen_C613.json").read_text()); SCR4 = json.loads(Path("data/campaigns/screen_C1301.json").read_text())
LAB = ["$[0,1)$", "$[1,2)$", "$[2,4)$", "$[4,8)$", "$[8,16)$", r"$\geq16$"]; BAND = ["$[0,1)$", "$[1,4)$", "$[4,16)$", r"$\geq16$"]
FINE = ["$[0,\\tfrac14)$", "$[\\tfrac14,\\tfrac12)$", "$[\\tfrac12,1)$", "$[1,2)$", "$[2,4)$", "$[4,8)$", "$[8,16)$", r"$\geq16$"]
NUMW = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
def f1(x): return "--" if x is None or not np.isfinite(x) else f"{x:.1f}"
def f2(x): return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"
def f3(x): return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"
def sg(x, f=f1): return "--" if x is None or not np.isfinite(x) else (f"${f(x)}$" if x < 0 else f(x))
def ci(c, f=f1): return "--" if not c or c[0] is None else f"$[{f(c[0])},{f(c[1])}]$"
def civ(v, c, f=f1): return f"{sg(v, f)} {ci(c, f)}" if v is not None else "--"
def rng(a, f=f1):
    a = np.asarray([x for x in a if x is not None], float); a = a[np.isfinite(a)]
    if not a.size: return "--"
    if abs(a.min() - a.max()) < 1e-12: return sg(a.min(), f)
    return f"{f(a.min())}--{f(a.max())}" if a.min() >= 0 else f"${f(a.min())}$ to ${f(a.max())}$"
def pct(x): return "--" if x is None or not np.isfinite(x) else f"{100*x:.0f}"
def andlist(a):
    a = list(a)
    return a[0] if len(a) == 1 else (", ".join(a[:-1]) + " and " + a[-1] if a else "")
m = {}; T = {}
B = [b for b in E["bins"] if b.get("n", 0) > 0]; nb = len(B); ADQ = E["collapse"]["adequately_sampled_bins"]; nadq = len(ADQ)
SL = E["slopes"]; MS = E["mean_strain"]

# ---------------- ensemble basics
m["SevNCubes"] = str(E["n_cubes"]); ntot = sum(b["n"] for b in B); m["SevNPoints"] = f"${ntot/1e7:.2f}\\times10^{{7}}$"
m["SevCubeSideEta"] = "107"; m["SevValidSideEta"] = "67"
m["SevRmedList"] = ",\\,".join(f1(b["R_med"]) for b in B); m["SevRmedCIList"] = "; ".join(ci(b["R_med_ci95_between_cubes"]) for b in B)
m["SevNCubesList"] = ", ".join(str(b["n_cubes"]) for b in B); m["SevNList"] = ", ".join(f"{b['n']:,}".replace(",", "\\,") for b in B)
last = B[-1]; m["SevShareLargestLast"] = pct(last["share_of_largest_cube"]); m["SevEmptyFracLast"] = f"{last['draws_empty_fraction']:.2f}"
m["SevStrongBinsPhrase"] = (f"the two strongest bins draw most of their points from one region" if last["share_of_largest_cube"] > 0.5 else
    f"the two strongest bins are populated by {B[4]['n_cubes'] if nb > 4 else '--'} and {last['n_cubes']} cubes, none contributing more than {pct(max(last['share_of_largest_cube'], B[4]['share_of_largest_cube'] if nb > 4 else 0))}\\,\\% of their points")
m["SevSingleFracLast"] = f"{last['draws_single_cube_fraction']:.2f}"; m["SevEmptyFracFive"] = f"{B[4]['draws_empty_fraction']:.3f}" if nb > 4 else "--"
m["SevRsList"] = ",\\,".join(f1(b["R_s"]) for b in B); m["SevRNList"] = ",\\,".join(f1(b["R_N_med"]) for b in B); m["SevRTList"] = ",\\,".join(f1(b["R_T"]) for b in B)
m["SevRsOverRmedList"] = ", ".join(f2(b["Rs_over_Rmed"]) for b in B)
m["SevKmedList"] = ", ".join(f2(b["K_median"]) for b in B)
m["SevKmedLo"] = f2(B[0]["K_median"]); m["SevKmedHi"] = f"{B[-1]['K_median']:.0f}"
def slope_macros(key, tag):
    s = SL[key]; m[f"Sev{tag}Exp"] = f3(s["point_populated"]); m[f"Sev{tag}ExpLo"] = f3(s["populated_ci95"][0]); m[f"Sev{tag}ExpHi"] = f3(s["populated_ci95"][1])
    for nm, k in (("Four", "four_K<8"), ("Five", "five_K<16"), ("AboveOne", "above_K=1")):
        m[f"Sev{tag}Exp{nm}"] = f3(s[k]["point"]); m[f"Sev{tag}Exp{nm}Lo"] = f3(s[k]["ci95"][0]); m[f"Sev{tag}Exp{nm}Hi"] = f3(s[k]["ci95"][1])
    lo, hi = s["loo_range"]; m[f"Sev{tag}LOOLo"] = f3(lo); m[f"Sev{tag}LOOHi"] = f3(hi)
for key, tag in (("R_med", ""), ("R_s", "Rs"), ("R_N_med", "RN"), ("R_T", "RT")): slope_macros(key, tag)
d6 = SL["R_med"]["draws_with_n_bins"]; m["SevDrawsSixBinsPct"] = pct(d6.get("6", 0) / E["draws"]); m["SevDrawsFiveBinsPct"] = pct(d6.get("5", 0) / E["draws"])
for k2, tag in (("R_s_minus_R_med", "RsMinusRmed"), ("R_N_med_minus_R_med", "RNMinusRmed"), ("R_T_minus_R_med", "RTMinusRmed")):
    c = SL[k2]; m[f"Sev{tag}Slope"] = f3(c["point"]); m[f"Sev{tag}SlopeLo"] = f3(c["ci95"][0]); m[f"Sev{tag}SlopeHi"] = f3(c["ci95"][1])
# eventwise spread at R_med (pooled quantile curves interpolated at R_med)
rc = np.array(E["common_radii_eta"]); p25 = []; p75 = []; p10 = []; p90 = []
for b in [B[i] for i in ADQ]:
    q = b["quantiles_E"]; R = b["R_med"]
    for key, lst in (("E_p25", p25), ("E_p75", p75), ("E_p10", p10), ("E_p90", p90)): lst.append(float(np.interp(R, rc, q[key])))
m["SevPtwofiveRange"] = rng(p25, f2); m["SevPsevenfiveRange"] = rng(p75, f2); m["SevPtenRange"] = rng(p10, f2); m["SevPninetyRange"] = rng(p90, f2)
m["SevNAdq"] = NUMW.get(nadq, str(nadq)); m["SevAdqBins"] = ", ".join(LAB[b] for b in ADQ)
# ---------------- mean strain
m["SevMeanK"] = f2(MS["pooled_K_over_documented"]); m["SevMeanKLo"] = f2(MS["ci95_between_cubes"][0]); m["SevMeanKHi"] = f2(MS["ci95_between_cubes"][1])
m["SevMeanKMin"] = f2(MS["min_max"][0]); m["SevMeanKMax"] = f2(MS["min_max"][1]); m["SevHomog"] = f3(MS["homogeneity_ratio_pooled"])
m["SevHomogLo"] = f3(MS["homogeneity_ratio_ci95"][0]); m["SevHomogHi"] = f3(MS["homogeneity_ratio_ci95"][1])
m["SevScreenMeanK"] = f2(SCR["K_S_sample_mean_over_identity"]); m["SevCthirteenScreenMeanK"] = f2(SCR4["K_S_sample_mean_over_identity"])
m["SevGaussMeanK"] = f2(MS["gauss_pooled_K_over_documented"]) if MS.get("gauss_pooled_K_over_documented") else "--"
m["SevMeanStrainSentence"] = (f"On the uniform screen of {SCR['points_total']:,} points over the {SCR['eligible_tiles']} eligible tiles, the served gradients give "
    f"$\\langle\\KS\\rangle={SCR['K_S_sample_mean_over_identity']*0.25:.3f}\\,\\tau_\\eta^{{-2}}$ against the documented $0.25$, a ratio of {m['SevScreenMeanK']}; on the "
    f"{E['n_cubes']} random cubes of \\S\\ref{{sec:subcube}}, which sample the whole box without any eligibility restriction, the ratio is {m['SevMeanK']} "
    f"$[{m['SevMeanKLo']},{m['SevMeanKHi']}]$ between cubes, with per-cube values from {m['SevMeanKMin']} to {m['SevMeanKMax']} (the mean strain of a $107\\,\\eta$ region "
    f"fluctuates by more than an order of magnitude). "
    + ("This interval includes the documented value; the screen's lower value is consistent with its eligible-tile frame, which excluded tiles already used by "
       "other centre samples and so under-represents intense regions. " if MS["ci95_between_cubes"][1] >= 1.0 else
       f"This interval excludes the documented value, so the served snapshot carries about {100-round(100*float(m['SevMeanK']))}\\,\\% less strain than documented, independently of the screen's frame; whether the documented $\\epsilon$ refers to a different instant or to a time average, the archive does not say. ")
    + f"The same fields satisfy the homogeneity relation $\\langle\\Omega\\rangle=2\\langle\\KS\\rangle$ to {m['SevHomog']} $[{m['SevHomogLo']},{m['SevHomogHi']}]$ ($1.001$ on the screen), and "
    f"the eighth-order differences capture 1.00002 of the spectral-derivative variance (appendix~\\ref{{app:numerics}}). The C1301 screen "
    f"({SCR4['points_total']:,} points on {SCR4['free_tiles']} tiles) gives {m['SevCthirteenScreenMeanK']} of its documented mean.")
m["SevMeanStrainOpening"] = ("The mean strain of the served C613 field on the uniform screen is below the documented value, but an unrestricted sample does not confirm it."
    if MS["ci95_between_cubes"][1] >= 1.0 else "The mean strain of the served C613 field is below the documented value.")
m["SevMeanStrainShort"] = (f"its mean strain is {m['SevMeanK']} $[{m['SevMeanKLo']},{m['SevMeanKHi']}]$ of the documented value on the random cubes, consistent with it, and {m['SevScreenMeanK']} on the restricted screen"
    if MS["ci95_between_cubes"][1] >= 1.0 else f"its mean strain is {m['SevMeanK']} of the documented value on the random cubes and {m['SevScreenMeanK']} on the screen")
m["SevBootstrapSentence"] = (f"intervals are percentiles over {E['draws']} draws in which the {E['n_cubes']} cubes are resampled with replacement and every statistic is recomputed from the "
    f"pooled draw. A bin that receives no point in a draw has no radius in that draw (it is never imputed), the interval is taken over the draws in which the statistic is defined, "
    f"and the fraction of undefined draws is reported beside it; exponents are fitted over the bins populated in the draw and, as a fixed-bin check, over the four bins "
    f"$K<8$ that every draw populates. The two strongest bins are populated by {B[4]['n_cubes'] if nb > 4 else '--'} and {last['n_cubes']} cubes "
    f"({B[4]['n_cubes_ge2000'] if nb > 4 else '--'} and {last['n_cubes_ge2000']} of them with at least 2000 points), the largest single cube contributing "
    f"{pct(B[4]['share_of_largest_cube']) if nb > 4 else '--'} and {m['SevShareLargestLast']}\\,\\% of their points"
    + (", so their radii are in effect one- or two-region estimates" if last["n_cubes_ge2000"] <= 2 else "")
    + (f"; the strongest bin is empty in {m['SevEmptyFracLast']} of the draws and drawn from a single cube in another {m['SevSingleFracLast']}" if (last['draws_empty_fraction'] >= 0.005 or last['draws_single_cube_fraction'] >= 0.005) else "; no draw leaves the strongest bin empty or drawn from a single cube")
    + f", and the leave-one-cube-out exponents span ${m['SevLOOLo']}$ to ${m['SevLOOHi']}$.")
def quarter_statement():
    s_ = SL["R_med"]; inside = [nm for nm, k in (("all populated bins", None), ("the four bins $K<8$", "four_K<8"), ("the five bins $K<16$", "five_K<16")) if (s_["populated_ci95"] if k is None else s_[k]["ci95"])[0] <= -0.25 <= (s_["populated_ci95"] if k is None else s_[k]["ci95"])[1]]
    outside = [nm for nm, k in (("all populated bins", None), ("the four bins $K<8$", "four_K<8"), ("the five bins $K<16$", "five_K<16")) if not ((s_["populated_ci95"] if k is None else s_[k]["ci95"])[0] <= -0.25 <= (s_["populated_ci95"] if k is None else s_[k]["ci95"])[1])]
    t = ("The value $-1/4$ lies inside the all-bin, four-bin and five-bin intervals" if len(inside) == 3 else ("The value $-1/4$ lies inside the interval for " + " and ".join(inside) if inside else "The value $-1/4$ lies outside every interval"))
    if outside and inside: t += " and outside it, on the shallow side, for " + " and ".join(outside)
    pv = s_["point_populated"]; rel = ("steeper than" if pv < -0.253 - 0.02 else ("shallower than" if pv > -0.253 + 0.02 else "close to"))
    m["SevExpRelPhrase"] = rel
    return t + f"; the volume-weighted exponent is {rel} the centres' $\\RevSMedExp$."
# ---------------- ensemble headline sentence
m["SevEnsSentence"] = (f"Pooled over the {E['n_cubes']} cubes, $\\Rmed/\\eta=\\SevRmedList$ across the six bins, with between-cube intervals \\SevRmedCIList\\ and bins populated by "
    f"\\SevNCubesList\\ cubes. The exponent over all populated bins is ${m['SevExp']}$ $[{m['SevExpLo']},{m['SevExpHi']}]$, over the fixed four bins $K<8$ "
    f"${m['SevExpFour']}$ $[{m['SevExpFourLo']},{m['SevExpFourHi']}]$ and over the five bins $K<16$ ${m['SevExpFive']}$ $[{m['SevExpFiveLo']},{m['SevExpFiveHi']}]$; dropping the "
    f"weakest bin, which carries about half of the leverage of a six-bin fit, gives ${m['SevExpAboveOne']}$ $[{m['SevExpAboveOneLo']},{m['SevExpAboveOneHi']}]$, and leaving one "
    f"cube out at a time moves the all-bin exponent between ${m['SevLOOLo']}$ and ${m['SevLOOHi']}$. " + quarter_statement())
# ---------------- statistic dependence
m["SevStatSentence"] = (f"The other three radii follow the same decrease with shallower fitted slopes: the matched median tensor-norm radius $R_{{N,\\mathrm{{med}}}}$ "
    f"($\\SevRNList\\,\\eta$) has exponent ${m['SevRNExp']}$ $[{m['SevRNExpLo']},{m['SevRNExpHi']}]$, the mean-square radius $\\Rs(0.7)$ ($\\SevRsList\\,\\eta$) "
    f"${m['SevRsExp']}$ $[{m['SevRsExpLo']},{m['SevRsExpHi']}]$ and the mean-square tensor radius $\\RT(0.7)$ ($\\SevRTList\\,\\eta$) ${m['SevRTExp']}$ "
    f"$[{m['SevRTExpLo']},{m['SevRTExpHi']}]$, with paired slope differences from $\\Rmed$ of ${m['SevRsMinusRmedSlope']}$ $[{m['SevRsMinusRmedSlopeLo']},{m['SevRsMinusRmedSlopeHi']}]$ "
    f"and ${m['SevRTMinusRmedSlope']}$ $[{m['SevRTMinusRmedSlopeLo']},{m['SevRTMinusRmedSlopeHi']}]$ in the same draws. The ratio $\\Rs/\\Rmed$ " + ("rises steadily" if all(np.diff([b["Rs_over_Rmed"] for b in B]) > -0.02) else "rises overall") + " with strain, "
    f"\\SevRsOverRmedList\\ across the six bins: the mean-square radius is carried by the largest $|B_p|$ events, and those events are more local than the typical ones, most "
    f"strongly in the weak bins, where a weak-strain point can sit next to an intense structure whose Hessian dominates its $B_p$ from close range; the strain alone is "
    f"not a sufficient conditioning variable for the amplitude-weighted radius there, whereas the rank statistic follows the typical event of the bin. The eventwise spread at the crossing is the same in every adequately sampled bin (25th percentile {m['SevPtwofiveRange']}, 75th "
    f"{m['SevPsevenfiveRange']}, 10th {m['SevPtenRange']}, 90th {m['SevPninetyRange']}), so the whole conditional distribution of the relative remainder, not only its median, "
    f"is what collapses.")
# ---------------- Gaussian ensemble
G = E.get("gaussian"); GB = [g for g in G["bins"] if g.get("n", 0) > 0] if G else []
if G:
    m["SevGaussNBins"] = NUMW.get(len(GB), str(len(GB))); m["SevGaussRmedList"] = ",\\,".join(f1(g["R_med"]) for g in GB); m["SevGaussCIList"] = "; ".join(ci(g["R_med_ci95_between_cubes"]) for g in GB)
    gs = G["slope_R_med"]; ds_ = G["dns_slope_same_bins"]
    g4 = G["slope_four_K<8"]; d4 = SL["R_med"]["four_K<8"]; gfrac = abs(g4["point"]) / abs(d4["point"]) if d4["point"] else float("nan")
    gR = {g["bin"]: g["R_med"] for g in GB if g.get("R_med")}; lev = [gR[b] for b in (3, 4, 5) if b in gR]
    levels = len(lev) >= 2 and max(lev) / min(lev) < 1.06; m["SevGaussLevel"] = f1(np.mean(lev)) if lev else "--"
    lev_txt = (f", and above $K\\approx4$ the Gaussian radius levels off near {m['SevGaussLevel']}\\,$\\eta$ while the turbulence radius keeps shrinking" if levels else "")
    if g4["ci95"][1] >= 0: gauss_verdict_text = f"Over the four bins $K<8$ that both fields populate well, the Gaussian fields show no strain dependence that their interval can resolve (${f3(g4['point'])}$ $[{f3(g4['ci95'][0])},{f3(g4['ci95'][1])}]$ against ${f3(d4['point'])}$ for the turbulence){lev_txt}"
    else: gauss_verdict_text = f"Over the four bins $K<8$ that both fields populate well, a Gaussian field with the right spectrum produces a strain dependence of the same sign but weaker, ${f3(g4['point'])}$ $[{f3(g4['ci95'][0])},{f3(g4['ci95'][1])}]$ against ${f3(d4['point'])}$ for the turbulence, about {100*gfrac:.0f}\\,\\% of it{lev_txt}"
    g45 = [g for g in GB if g["bin"] in (4, 5) and g.get("dns_minus_gauss") and g["n_cubes"] >= 3]
    if g45 and all(g["dns_minus_gauss"]["ci95"][1] < 0 for g in g45): intense_text = f"In the intense bins that the Gaussian fields do populate ({', '.join(LAB[g['bin']] for g in g45)}) their radii are larger than the turbulence's, so where the two overlap at intense strain the turbulence is the more local field."
    elif g45: intense_text = f"In the intense bins that the Gaussian fields populate ({', '.join(LAB[g['bin']] for g in g45)}) the two radii are not resolved from each other in every bin."
    else: intense_text = "The Gaussian fields populate the intense bins too thinly for a comparison there."
    m["SevGaussFrac"] = f"{100*gfrac:.0f}"; m["SevGaussResolved"] = "0" if g4["ci95"][1] >= 0 else "1"; m["SevGaussLevelsOff"] = "1" if levels else "0"
    m["SevGaussExp"] = f3(gs["point_populated"]); m["SevGaussExpLo"] = f3(gs["populated_ci95"][0]); m["SevGaussExpHi"] = f3(gs["populated_ci95"][1])
    g4 = G["slope_four_K<8"]; m["SevGaussExpFour"] = f3(g4["point"]); m["SevGaussExpFourLo"] = f3(g4["ci95"][0]); m["SevGaussExpFourHi"] = f3(g4["ci95"][1])
    ds = G["dns_slope_same_bins"]; m["SevDnsSameExp"] = f3(ds["point"]); m["SevDnsSameExpLo"] = f3(ds["ci95"][0]); m["SevDnsSameExpHi"] = f3(ds["ci95"][1])
    cs = G["slope_contrast_dns_minus_gauss"]; m["SevSlopeContrast"] = f3(cs["point"]); m["SevSlopeContrastLo"] = f3(cs["ci95"][0]); m["SevSlopeContrastHi"] = f3(cs["ci95"][1]); m["SevSlopeContrastFrac"] = pct(cs["frac_dns_steeper"])
    fk = [0, .25, .5, 1, 2, 4, 8, 16, np.inf]; sup = G["support_max_fine_bin"]; m["SevGaussSupportK"] = ("\\infty" if sup >= 7 else f"{fk[sup+1]:g}")   # used inside math
    con = [(g["bin"], g["dns_minus_gauss"]) for g in GB if g.get("dns_minus_gauss")]
    m["SevGaussContrastList"] = ", ".join(f"${c['point']:+.1f}$ $[{c['ci95'][0]:+.1f},{c['ci95'][1]:+.1f}]\\,\\eta$ in {LAB[b]}" for b, c in con)
    above = [LAB[b] for b, c in con if c["ci95"][0] > 0]; below = [LAB[b] for b, c in con if c["ci95"][1] < 0]; same = [LAB[b] for b, c in con if c["ci95"][0] <= 0 <= c["ci95"][1]]
    verdict = ", and ".join(x for x in [("the turbulence radius exceeds the Gaussian one in " + andlist(above)) if above else "", ("falls below it in " + andlist(below)) if below else "",
                                    ("the two are not resolved from each other in " + andlist(same)) if same else ""] if x)
    fine = [f for f in E["fine_bins"] if f.get("dns_minus_gauss") and f["gauss"]["n"] >= 2000 and f["n"] >= 2000]
    m["SevFineContrastList"] = ", ".join(f"${f['dns_minus_gauss']['point']:+.1f}$ $[{f['dns_minus_gauss']['ci95'][0]:+.1f},{f['dns_minus_gauss']['ci95'][1]:+.1f}]$ at $K={f['K_median']:.2f}$" for f in fine)
    grf = [pc.get("gauss_gradvar_over_parent") for pc in E["per_cube"] if pc.get("gauss_gradvar_over_parent")]
    if grf: gr = np.array(grf); fair = True
    else: gr = np.array([pc["gauss_mean_K_over_documented"] / pc["mean_K_over_documented"] for pc in E["per_cube"] if pc.get("gauss_mean_K_over_documented")]); fair = False
    m["SevGaussVarRatioLo"] = f2(gr.min()); m["SevGaussVarRatioHi"] = f2(gr.max()); m["SevGaussVarRatioMean"] = f2(gr.mean()); m["SevGaussVarFair"] = "1" if fair else "0"
    gmk = MS.get("gauss_pooled_K_over_documented") or 1.0
    thin = [g for g in GB if g["bin"] in (4, 5)]
    m["SevGaussSentence"] = (f"Each cube's Gaussian field is binned by the same documented mean as the turbulence; the fields' mean strain is {f2(gmk)} of that value, so binning them by their own mean "
        f"instead would move every bin edge by {100*abs(1-gmk):.0f}\\,\\%. "
        + (f"The fields carry {m['SevGaussVarRatioLo']}--{m['SevGaussVarRatioHi']} times the gradient variance of their parents' interiors (mean {m['SevGaussVarRatioMean']}), because the windowed spectrum of a $107\\,\\eta$ crop "
           "smears its dissipative range; supplement \\S S2 compares four alternative spectrum estimators and gives the sensitivity of the Gaussian radii to this choice on one cube. ")
        + f"The pooled Gaussian radii are $\\SevGaussRmedList\\,\\eta$ in the {m['SevGaussNBins']} bins the fields populate"
        + (f" (the two intense bins by only {thin[0]['n_cubes']} and {thin[1]['n_cubes']} cubes)" if len(thin) == 2 else "")
        + f", with between-cube intervals \\SevGaussCIList; their exponent over all these bins is ${m['SevGaussExp']}$ $[{m['SevGaussExpLo']},{m['SevGaussExpHi']}]$ against ${m['SevDnsSameExp']}$ for the turbulence, "
        f"a paired contrast of ${m['SevSlopeContrast']}$ $[{m['SevSlopeContrastLo']},{m['SevSlopeContrastHi']}]$ with the turbulence steeper in {m['SevSlopeContrastFrac']}\\,\\% of the draws. "
        + gauss_verdict_text + f". Bin by bin, in paired draws, {verdict}; in finer bins at matched strain the contrast "
        f"is positive and resolved below $K\\approx2$ and not resolved above (supplement \\S S2). Conditioning on large $K$ selects small-scale-dominated neighbourhoods in any field with a Hessian spectrum, and the "
        f"Gaussian field shows how much of the trend that selection alone produces, with a much smaller weak-strain radius than the turbulence; because matching the energy "
        f"spectrum fixes neither the pressure spectrum nor the gradient-conditioned statistics \\citep{{wilczek2014,carbone_wilczek2024}}, it measures this selection effect rather than bounding a kinematic part.")
# ---------------- cells (strain x enstrophy)
C = E["cells"]; CS = E["cell_slopes"]
def cell(b, t):
    return next((c for c in C if c["bin"] == b and c["band"] == t), None)
rows = []
for b in range(6):
    cells_ = [cell(b, t) for t in range(4)]
    if not any(cells_): continue
    rows.append(LAB[b] + " & " + " & ".join((f"{civ(c['R_med'], c['R_med_ci95_between_cubes'])} ({c['n_cubes_ge2000']}; {c['K_median']:.1f}/{c['Z_median']:.1f})" if c else "--") for c in cells_) + " \\\\")
T["table_cells.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n"
    "\\caption{Ensemble median-error radius $R_{\\rm med}(0.5)/\\eta$ in absolute bands of $Z=\\Omega/\\langle\\Omega\\rangle$ within each strain bin, pooled over the cubes with 95\\,\\% between-cube "
    "intervals; in parentheses the number of cubes contributing at least 2000 points to the cell and the cell medians of $K$ and $Z$ (the larger of the two is the dominant invariant of the cell). "
    "Cells with fewer than 2000 pooled points are omitted.}\\label{tab:s-cells}\n\\begin{tabular}{lcccc}\\toprule\nstrain bin $\\backslash$ $Z$ & " + " & ".join(BAND) + " \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
bs = CS["along_strain_at_fixed_band"]; es = CS["along_enstrophy_at_fixed_strain"]
ZL = {0: "Z\\in[0,1)", 1: "Z\\in[1,4)", 2: "Z\\in[4,16)", 3: "Z\\geq16"}; KLAB = {0: "K\\in[0,1)", 1: "K\\in[1,2)", 2: "K\\in[2,4)", 3: "K\\in[4,8)", 4: "K\\in[8,16)", 5: "K\\geq16"}
m["SevBandSlopeList"] = "; ".join(f"${f2(x['point'])}$ $[{f2(x['ci95'][0])},{f2(x['ci95'][1])}]$ for ${ZL[x['band']]}$ ({len(x['bins'])} strain bins)" for x in bs)
f2z = lambda v: f3(v) if abs(v) < 0.005 else f2(v)
m["SevEnstrophySlopeList"] = "; ".join(f"${f2(x['point'])}$ $[{f2z(x['ci95'][0])},{f2z(x['ci95'][1])}]$ for ${KLAB[x['bin']]}$" for x in es)
c48 = [cell(3, t) for t in range(4)]; c48s = ", ".join(f1(c["R_med"]) for c in c48 if c)
def sl_word(x):
    lo_, hi_ = x["ci95"]
    if lo_ is None: return "unresolved"
    return "negative and resolved" if hi_ < 0 else ("positive and resolved" if lo_ > 0 else "not resolved from zero")
b0 = next((x for x in bs if x["band"] == 0), None)
words = [sl_word(x) for x in es]
es_desc = (f"{words[0]} in each of the {NUMW.get(len(es), str(len(es)))} strain bins where it can be fitted" if len(set(words)) == 1 else "; ".join(f"{sl_word(x)} for ${KLAB[x['bin']]}$" for x in es))
m["SevCellSentence"] = (f"On the ensemble, with between-cube intervals, the slope of $\\Rmed$ against $K$ at fixed absolute enstrophy band is {m['SevBandSlopeList']} "
    f"(supplement \\S S7), and the slope against $Z$ at fixed strain bin is {m['SevEnstrophySlopeList']}. "
    + (f"The strain dependence is steepest in the band $Z<1$, where the strain is the larger invariant in every cell, and weaker where the enstrophy is larger; " if b0 and b0["point"] == min(x["point"] for x in bs) else "")
    + f"at fixed strain the dependence on enstrophy is {es_desc}, and in the bin $[4,8)$ the radius runs {c48s}\\,$\\eta$ across the bands. "
    f"The cell medians of $K$ and $Z$ identify the dominant invariant of every cell; the band $Z\\in[1,4)$, for example, is strain-dominated in its intense-strain cells.")
# ---------------- collapse and exponent scan
CO = E["collapse"]; sp = CO["spread_log_sstar"]; SC = CO["exponent_scan"]
m["SevSstarRange"] = f"{sp['s_star_range'][0]:.1f}--{sp['s_star_range'][1]:.1f}" if sp["s_star_range"][0] is not None else "--"
m["SevSstarList"] = ", ".join(f1(c["s_star"]) for c in CO["bins"] if c["bin"] in ADQ); m["SevSpread"] = f3(sp["point"]); m["SevSpreadLo"] = f3(sp["ci95"][0]); m["SevSpreadHi"] = f3(sp["ci95"][1])
for nm, key in (("Four", "four_K<8"), ("Five", "five_K<16")):
    s_ = SC["sets"][key]; m[f"SevBestP{nm}"] = f3(s_["best_p"]) if s_["best_p"] is not None else "--"; m[f"SevBestP{nm}Lo"] = f3(s_["best_p_ci95"][0]); m[f"SevBestP{nm}Hi"] = f3(s_["best_p_ci95"][1])
    m[f"SevSpreadQuarter{nm}"] = f3(s_["spread_at_minus_quarter"])
P = SC["p"]; rows = []
for nm, key in (("four bins $K<8$", "four_K<8"), ("five bins $K<16$", "five_K<16")):
    s_ = SC["sets"][key]
    rows.append(nm + " & " + " & ".join(f"{f3(v)}" for v in s_["spread_log_sstar"]) + " \\\\")
T["table_scan.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}\n"
    "\\caption{Exponent scan on the ensemble. For each exponent $p$ the median relative remainder of every strain bin is formed against $s=R/(\\eta K^{p})$ (pooled over cubes, 80\\,\\% coverage rule) "
    "and its half-crossing $s^\\ast$ read; the entries are the standard deviation of $\\log s^\\ast$ over the bin set (main-text Fig.~2d shows the between-cube bands). The minimum marks the best-collapse exponent; "
    f"its between-cube interval is $[{m['SevBestPFourLo']},{m['SevBestPFourHi']}]$ for the four-bin set and $[{m['SevBestPFiveLo']},{m['SevBestPFiveHi']}]$ for the five-bin set.}}\\label{{tab:s-scan}}\n"
    "\\begin{tabular}{l" + "c" * len(P) + "}\\toprule\nbin set $\\backslash$ $p$ & " + " & ".join(f"${p:.3f}$" for p in P) + " \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
s4 = SC["sets"]["four_K<8"]; s5 = SC["sets"]["five_K<16"]
m["SevScanSentence"] = (f"Scanning the exponent from $-0.10$ to $-0.35$ (supplement \\S S2), the spread of $\\log s^\\ast$ over the four bins $K<8$ is smallest at $p={m['SevBestPFour']}$ "
    f"with between-cube interval $[{m['SevBestPFourLo']},{m['SevBestPFourHi']}]$, and over the five bins $K<16$ at $p={m['SevBestPFive']}$ $[{m['SevBestPFiveLo']},{m['SevBestPFiveHi']}]$; "
    f"at $p=-1/4$ the spreads are {m['SevSpreadQuarterFour']} and {m['SevSpreadQuarterFive']}, so the crossings at $-1/4$ still lie within {m['SevSstarRange']}. The best-collapse exponent is "
    f"determined to about $\\pm{(s4['best_p_ci95'][1]-s4['best_p_ci95'][0])/2:.2f}$ by this design, and $-1/4$ lies " + ("inside" if s4["best_p_ci95"][0] < -0.25 < s4["best_p_ci95"][1] else ("at the edge of" if s4["best_p_ci95"][0] <= -0.25 <= s4["best_p_ci95"][1] else "outside")) + " its interval.")
m["SevQuarterPhrase"] = ("inside" if s4["best_p_ci95"][0] < -0.25 < s4["best_p_ci95"][1] else ("at the edge of" if s4["best_p_ci95"][0] <= -0.25 <= s4["best_p_ci95"][1] else "outside"))
VC = CO["variable_comparison"]; VN = {"K": "$K$", "AA": "$A{:}A/\\langle A{:}A\\rangle$", "maxKZ": "$\\max(K,Z)$"}
rows = []
for V in ("K", "AA", "maxKZ"):
    c_ = VC["cells"][V]; b_ = VC["strain_bins"][V]
    rows.append(VN[V] + f" & {f3(c_['spread'])} {ci(c_['spread_ci95'], f3)} & " + (f"${c_['spread_minus_K']['point']:+.3f}$ $[{c_['spread_minus_K']['ci95'][0]:+.3f},{c_['spread_minus_K']['ci95'][1]:+.3f}]$" if "spread_minus_K" in c_ else "--")
                + f" & {f3(b_['spread'])} {ci(b_['spread_ci95'], f3)} & " + (f"${b_['spread_minus_K']['point']:+.3f}$ $[{b_['spread_minus_K']['ci95'][0]:+.3f},{b_['spread_minus_K']['ci95'][1]:+.3f}]$" if "spread_minus_K" in b_ else "--") + " \\\\")
T["table_variables.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
    f"\\caption{{Which variable collapses the curves: on the same observations and the same strain bins, the median relative remainder is formed against $s=R/(\\eta V^{{-1/4}})$ with $V$ the strain $K$, "
    f"the gradient norm $A{{:}}A/\\langle A{{:}}A\\rangle$ or $\\max(K,Z)$, and the spread of $\\log s^\\ast$ is taken over the {VC['cells']['K']['n_cells']} adequately sampled strain$\\times$enstrophy cells "
    f"and over the {nadq} adequately sampled strain bins, pooled over cubes with 95\\,\\% between-cube intervals; the difference columns are paired against $K$ in the same draws (negative = tighter than $K$).}}\\label{{tab:s-variables}}\n"
    "\\begin{tabular}{lcccc}\\toprule\nvariable & spread over cells & minus $K$ & spread over strain bins & minus $K$ \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
cK, cA, cM = VC["cells"]["K"], VC["cells"]["AA"], VC["cells"]["maxKZ"]
m["SevVarK"] = f3(cK["spread"]); m["SevVarAA"] = f3(cA["spread"]); m["SevVarMX"] = f3(cM["spread"])
rmin, rmax = sorted([cK["spread"] / cA["spread"], cK["spread"] / cM["spread"]]); m["SevVarRatioPhrase"] = (f"{rmin:.1f} to {rmax:.1f} times" if rmax - rmin >= 0.2 else f"about {0.5*(rmin+rmax):.1f} times")
m["SevVarDiffAA"] = f"{cA['spread_minus_K']['point']:+.3f}"; m["SevVarDiffAALo"] = f"{cA['spread_minus_K']['ci95'][0]:+.3f}"; m["SevVarDiffAAHi"] = f"{cA['spread_minus_K']['ci95'][1]:+.3f}"
m["SevVarDiffMX"] = f"{cM['spread_minus_K']['point']:+.3f}"; m["SevVarDiffMXLo"] = f"{cM['spread_minus_K']['ci95'][0]:+.3f}"; m["SevVarDiffMXHi"] = f"{cM['spread_minus_K']['ci95'][1]:+.3f}"
def tighter(c): return "tighter" if c["spread_minus_K"]["ci95"][1] < 0 else ("looser" if c["spread_minus_K"]["ci95"][0] > 0 else "not resolvably different")
m["SevVarSentence"] = (f"Scaling the same observations by $\\max(K,Z)^{{-1/4}}$ or by $(A{{:}}A)^{{-1/4}}$ instead of $K^{{-1/4}}$ and measuring the spread of the half-crossing over the "
    f"{cK['n_cells']} adequately sampled strain$\\times$enstrophy cells gives {m['SevVarMX']} and {m['SevVarAA']} against {m['SevVarK']} for $K$ (supplement \\S S7); the paired "
    f"differences, ${m['SevVarDiffMX']}$ $[{m['SevVarDiffMXLo']},{m['SevVarDiffMXHi']}]$ and ${m['SevVarDiffAA']}$ $[{m['SevVarDiffAALo']},{m['SevVarDiffAAHi']}]$, make " + (f"both {tighter(cM)}" if tighter(cM) == tighter(cA) else f"$\\max(K,Z)$ {tighter(cM)} and the gradient norm {tighter(cA)}") + f" than the strain as the scaling variable across cells that differ in enstrophy at fixed strain.")
# ---------------- closure on the ensemble
CL = E["closure"]; PN = {"ball_2p22": "ball, $2.2\\,\\eta$", "ball_4p44": "ball, $4.4\\,\\eta$", "curv": "$X_C$", "curv_loc": "$X_{\\rm loc}$"}
rows = []
for q in ("ball_2p22", "ball_4p44", "curv", "curv_loc"):
    for st, lab in (("rho2", "$\\rho^2$"), ("F", "$F$"), ("g", "$g^\\ast$")):
        cells_ = []
        for b in CL["bins"]:
            c = b[q]; v = c[st]; cc = c.get(st + "_ci95")
            cells_.append(f"{sg(v, f2)} {ci(cc, f2z)}" if st in ("rho2", "F") else sg(v, f2))
        rows.append((PN[q] if st == "rho2" else "") + f" & {lab} & " + " & ".join(cells_) + " \\\\")
    rows.append("\\addlinespace")
T["table_closure.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}\n"
    "\\caption{Closure scores of four local predictors of $B_p=-S{:}H$ on the ensemble (every valid grid point one sample, pooled over cubes), by strain bin: best-gain score "
    "$\\rho^2$ and unit-gain score $F$ with 95\\,\\% between-cube intervals, and best gain $g^\\ast$, for the ball interiors at $2.2$ and $4.4\\,\\eta$ and the curvature expressions. "
    "$X_C=\\eta_C^2S{:}\\mathrm{dev}(\\nabla\\nabla Q)$ with $\\eta_C=1.83\\,\\eta$; $X_{\\rm loc}$ rescales it by $K^{-1/2}$ pointwise.}\\label{tab:s-closure-ens}\n"
    "\\begin{tabular}{ll" + "c" * len(CL["bins"]) + "}\\toprule\npredictor & score & " + " & ".join(LAB[b["bin"]] for b in CL["bins"]) + " \\\\ \\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
adqb = [b for b in CL["bins"] if b["bin"] in ADQ]
def cr(q, st): return rng([b[q][st] for b in adqb], f2)
m["SevBallTwoRhoRange"] = cr("ball_2p22", "rho2"); m["SevBallFourRhoRange"] = cr("ball_4p44", "rho2"); m["SevCurvRhoRange"] = cr("curv", "rho2"); m["SevLocRhoRange"] = cr("curv_loc", "rho2")
m["SevBallTwoFRange"] = cr("ball_2p22", "F"); m["SevBallFourFRange"] = cr("ball_4p44", "F"); m["SevCurvFRange"] = cr("curv", "F"); m["SevLocFRange"] = cr("curv_loc", "F")
GG = CL["global_gain"].get("adequately_sampled") or CL["global_gain"]["four_K<8"]
m["SevGlobalGCurv"] = f2(GG["curv"]["g_global"]); m["SevGlobalGLoc"] = f2(GG["curv_loc"]["g_global"]); m["SevGlobalRhoCurv"] = f2(GG["curv"]["rho2_pooled"]); m["SevGlobalRhoLoc"] = f2(GG["curv_loc"]["rho2_pooled"])
m["SevGlobalRhoBallTwo"] = f2(GG["ball_2p22"]["rho2_pooled"]); m["SevGlobalRhoBallFour"] = f2(GG["ball_4p44"]["rho2_pooled"])
m["SevGlobalFCurvList"] = ", ".join(f"{v:.2f}" for v in GG["curv"]["F_at_global_gain_per_bin"].values()); m["SevGlobalFLocList"] = ", ".join(f"{v:.2f}" for v in GG["curv_loc"]["F_at_global_gain_per_bin"].values())
m["SevGlobalFBallTwoList"] = ", ".join(f"{v:.2f}" for v in GG["ball_2p22"]["F_at_global_gain_per_bin"].values()); m["SevGlobalFBallFourList"] = ", ".join(f"{v:.2f}" for v in GG["ball_4p44"]["F_at_global_gain_per_bin"].values())
m["SevClosureSentence"] = (f"On the ensemble, where every valid point is a sample and the intervals are between cubes (supplement \\S S2), the best-gain scores over the "
    f"{m['SevNAdq']} adequately sampled bins are {m['SevBallTwoRhoRange']} for the ball interior at $2.2\\,\\eta$, {m['SevBallFourRhoRange']} at $4.4\\,\\eta$, {m['SevCurvRhoRange']} for $X_C$ and "
    f"{m['SevLocRhoRange']} for $X_{{\\rm loc}}$; these volume-weighted values are the ones quoted from here on, because the upper end of the centre values rests on two bins with participation ratios below ten, and "
    + ("the ordering ball at $4.4\\,\\eta$ $>$ ball at $2.2\\,\\eta$ $>$ curvature holds in every bin." if all(b["ball_4p44"]["rho2"] > b["ball_2p22"]["rho2"] > b["curv"]["rho2"] for b in adqb) else "the ordering ball at $4.4\\,\\eta$ $>$ ball at $2.2\\,\\eta$ $>$ curvature holds in most bins."))
FCg = np.array(list(GG["curv"]["F_at_global_gain_per_bin"].values())); FLg = np.array(list(GG["curv_loc"]["F_at_global_gain_per_bin"].values())); same = np.max(np.abs(FCg - FLg)) < 0.03
m["SevGlobalFUnitCurv"] = f2(GG["curv"]["F_unit_gain_pooled"]); m["SevGlobalFUnitLoc"] = f2(GG["curv_loc"]["F_unit_gain_pooled"])
m["SevGlobalGainSentence"] = (f"Pooled over all points of those bins, the transferred coefficient at unit gain scores $F={m['SevGlobalFUnitCurv']}$ against {m['SevGlobalFUnitLoc']} for the rescaled one, "
    f"which is the amplitude failure seen from a volume-weighted sample in which the intense points carry most of $\\sum B_p^2$. With one gain fitted across the same points the pooled best-gain "
    f"scores are {m['SevGlobalRhoCurv']} for $X_C$ (gain {m['SevGlobalGCurv']}) and {m['SevGlobalRhoLoc']} for $X_{{\\rm loc}}$ (gain {m['SevGlobalGLoc']}; balls {m['SevGlobalRhoBallTwo']} and "
    f"{m['SevGlobalRhoBallFour']}), and the score at that single gain, bin by bin, is {m['SevGlobalFCurvList']} for $X_C$ against {m['SevGlobalFLocList']} for $X_{{\\rm loc}}$"
    + (": the two coefficient laws score the same in every bin once one gain is allowed, because the best coefficient falls with strain about six tenths as fast as $\\etaloc$ "
       "(\\S\\ref{sec:closure}), midway between a fixed coefficient and the $\\etaloc$ law, so that each law is equally far from the optimum on one side; the $K^{-1/4}$ rescaling is one "
       "member of a family that removes the unit-gain amplitude failure, not the coefficient law" if same else
       ": a single coefficient serves the strain-rescaled expression better across the bins than the fixed one") + ".")
# ---------------- padding check
if PAD:
    fp = PAD["filtered_pressure"]["crop_192"]["rows"]; pp = PAD["poisson_from_filtered_velocity"]["crop_192"]["rows"]
    m["SevPadBpErr"] = f"{100*fp['Bp']['36-200']:.1f}"; m["SevPadBextErr"] = f"{100*fp['Bext_8.9eta']['36-200']:.1f}"; m["SevPadPErr"] = f"{100*fp['p_filtered']['36-200']:.2f}"
    m["SevPadPoissonBpErr"] = f"{100*pp['Bp']['36-200']:.0f}"; m["SevPadPoissonBextErr"] = f"{100*pp['Bext_8.9eta']['36-200']:.0f}"
    rl = PAD.get("radius_level_192", {})
    dev = [abs(r["ratio"] - 1) for r in rl.get("filtered_pressure", []) if r.get("ratio")]; devp = [r["ratio"] - 1 for r in rl.get("poisson_from_filtered_velocity", []) if r.get("ratio")]
    m["SevPadRmedMaxDev"] = f"{100*max(dev):.1f}" if dev else "--"; m["SevPadPoissonRmedMaxDev"] = (f"+{100*max(devp):.0f}" if devp else "--")
    m["SevPaddingSentence"] = (f"On a periodic Gaussian field with the core's spectrum, for which the filtered fields are known exactly, the crop-and-filter pipeline applied to a $192^3$ crop has, at the "
        f"analysis margin of 36 points, an RMS error of {m['SevPadPErr']}\\,\\% of the filtered pressure, {m['SevPadBpErr']}\\,\\% of $B_p$ (the Hessian weights the ringing near the cutoff) and "
        f"{m['SevPadBextErr']}\\,\\% of $\\Bext(8.9\\,\\eta)$, and moves the per-bin $\\Rmed$ by at most {m['SevPadRmedMaxDev']}\\,\\%; the Poisson-from-filtered-velocity variant has "
        f"{m['SevPadPoissonBpErr']}\\,\\% of $B_p$ and {m['SevPadPoissonBextErr']}\\,\\% of $\\Bext(8.9\\,\\eta)$ and biases $\\Rmed$ by {m['SevPadPoissonRmedMaxDev']}\\,\\%.")
# ---------------- C1301 vs ensemble
c13 = np.array(S5["C1301"]["grids"]["common"]["stats"]["Rmed05"]["point_values"]); c6 = np.array(S5["C613"]["grids"]["common"]["stats"]["Rmed05"]["point_values"])
ens = np.array([b["R_med"] for b in B]); m["SevCthirteenVsEnsList"] = ", ".join(f"${100*(a/b-1):+.0f}$" for a, b in zip(c13, ens))
m["SevEnsVsCsixList"] = ", ".join(f"${100*(a/b-1):+.0f}$" for a, b in zip(ens, c6))
# ---------------- main-text ensemble table (Table 2)
def cens(b):
    k = sum(1 for p in b["per_cube"] if p["R_med"] is not None and not np.isfinite(p["R_med"]))
    return f"; {k} $>17.8$" if k else ""
rows = []
for b in B:
    g = next((x for x in GB if x["bin"] == b["bin"]), None)
    rows.append(f"{LAB[b['bin']]} & {b['n']:,} & {b['n_cubes']} & {b['K_median']:.2f} & {civ(b['R_med'], b['R_med_ci95_between_cubes'])} & {rng([p['R_med'] for p in b['per_cube']])}{cens(b)} & "
                f"{civ(b['R_N_med'], b['R_N_med_ci95_between_cubes'])} & {civ(b['R_s'], b['R_s_ci95_between_cubes'])} & {civ(b['R_T'], b['R_T_ci95_between_cubes'])} & "
                + (civ(g["R_med"], g["R_med_ci95_between_cubes"]) if g else "--") + " \\\\")
rows_slim = []
for b in B:
    g = next((x for x in GB if x["bin"] == b["bin"]), None)
    rows_slim.append(f"{LAB[b['bin']]} & {b['n']:,} & {b['n_cubes']} & {b['K_median']:.2f} & {civ(b['R_med'], b['R_med_ci95_between_cubes'])} & {f1(b['R_N_med'])} & {f1(b['R_s'])} & {f1(b['R_T'])} & "
                     + (civ(g["R_med"], g["R_med_ci95_between_cubes"]) if g else "--") + " \\\\")
T["table_ensemble.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}\\centering\\footnotesize\\setlength{\\tabcolsep}{2.4pt}\n"
    f"\\caption{{Volume-weighted source radii of the ensemble of {E['n_cubes']} random $192^3$ cubes of C613, pooled with equal weight per point. Columns: strain bin; pooled points $n$; cubes "
    "contributing; pooled median $K$; median-error radius $R_{\\rm med}(0.5)$ with its 95\\,\\% between-cube interval; matched median tensor-norm radius $R_{N,\\rm med}(0.5)$; mean-square "
    "radius $R_s(0.7)$; mean-square tensor radius $R_T(0.7)$ (their intervals and the per-cube values are in the supplement); $R_{\\rm med}$ of the matched-spectrum Gaussian fields of the "
    f"same cubes, binned by the same documented mean. In the bins $[8,16)$ and $\\geq16$ the largest single cube contributes {pct(B[4]['share_of_largest_cube']) if nb > 4 else '--'}\\,\\% and {m['SevShareLargestLast']}\\,\\% of the "
    "points.}\\label{tab:ensemble}\n"
    "\\begin{tabular}{lrrccrrrc}\\toprule\nBin & $n$ & cubes & med.\\,$K$ & $R_{\\rm med}/\\eta$ & $R_{N,\\rm med}/\\eta$ & $R_s/\\eta$ & $R_T/\\eta$ & Gaussian $R_{\\rm med}/\\eta$ \\\\ \\midrule\n"
    + "\n".join(rows_slim) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
T["table_ensemble_full.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n"
    f"\\caption{{Volume-weighted source radii of the ensemble of {E['n_cubes']} random $192^3$ cubes of C613, pooled with equal weight per point, with 95\\,\\% between-cube intervals "
    f"({E['draws']} resamplings of cubes; a bin empty in a draw has no radius in that draw). Columns: strain bin; pooled points $n$; cubes contributing; pooled median $K$; median-error radius "
    "$R_{\\rm med}(0.5)$ and the range of the per-cube values; matched median tensor-norm radius $R_{N,\\rm med}(0.5)$; mean-square radius $R_s(0.7)$; mean-square tensor radius $R_T(0.7)$; "
    "$R_{\\rm med}$ of the matched-spectrum Gaussian fields of the same cubes, binned by the same documented mean. The two strongest bins are populated by "
    f"{B[4]['n_cubes'] if nb > 4 else '--'} and {last['n_cubes']} cubes, the largest single cube contributing {pct(B[4]['share_of_largest_cube']) if nb > 4 else '--'} and {m['SevShareLargestLast']}\\,\\% of their points.}}\\label{{tab:s-ensemble-full}}\n"
    "\\begin{tabular}{lrrcccccc c}\\toprule\nBin & $n$ & cubes & med.\\,$K$ & $R_{\\rm med}/\\eta$ & per cube & $R_{N,\\rm med}/\\eta$ & $R_s/\\eta$ & $R_T/\\eta$ & Gaussian $R_{\\rm med}/\\eta$ \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
# ---------------- supplement: per-cube populations and radii, LOO exponents
rows = []
for pc in E["per_cube"]:
    i = pc["cube"]; rm = []
    for b in B:
        v = next((p["R_med"] for p in b["per_cube"] if p["cube"] == i), None); rm.append(f1(v) if v is not None else "--")
    r0 = next((p_["R_med"] for p_ in B[0]["per_cube"] if p_["cube"] == i), None)
    rows.append(f"{i} & ({pc['lo'][0]},{pc['lo'][1]},{pc['lo'][2]}) & {pc['mean_K_over_documented']:.2f} & {pc['homogeneity_ratio']:.2f} & {(pc.get('gauss_gradvar_over_parent') or float('nan')):.2f} & " + " & ".join(f"{n:,}".replace(",", "\\,") for n in pc["n_per_bin"])
                + f" & {(f1(r0) if np.isfinite(r0) else '$>17.8$') if r0 is not None else '--'} & {f3(SL['R_med']['leave_one_cube_out'][i])} \\\\")
T["table_percube.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}\n"
    f"\\caption{{The {E['n_cubes']} ensemble cubes of C613: native origin (0-based), mean strain relative to the documented mean, homogeneity ratio $\\langle\\Omega\\rangle/(2\\langle K_S\\rangle)$, gradient variance of the "
    f"cube's Gaussian field relative to its parent's interior, number of valid points in each strain bin, the cube's weakest-bin $R_{{\\rm med}}/\\eta$, and the all-bin exponent of the pooled ensemble with that cube left out "
    f"($>17.8$: the median remainder stays above one half within the acquired range; per-cube radii in every bin are in the accompanying data).}}\\label{{tab:s-percube}}\n"
    "\\begin{tabular}{llccc" + "r" * 6 + "cc}\\toprule\ncube & origin & $\\bar K$ & hom. & Gauss/DNS & " + " & ".join(f"$n$ {l}" for l in LAB) + " & $R_{\\rm med}[0,1)$ & LOO exp. \\\\ \\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
# fine bins with the Gaussian contrast
rows = []
for f in E["fine_bins"]:
    g = f.get("gauss") or {}; c = f.get("dns_minus_gauss") or {}
    rows.append(f"{FINE[f['fine_bin']]} & {f['n']:,} & {f2(f['K_median']) if f['K_median'] else '--'} & {civ(f['R_med'], f['R_med_ci95'])} & {g.get('n', 0):,} & {f2(g['K_median']) if g.get('K_median') else '--'} & "
                + (civ(g.get("R_med"), g.get("R_med_ci95")) if g.get("n") else "--") + " & " + (f"${c['point']:+.1f}$ $[{c['ci95'][0]:+.1f},{c['ci95'][1]:+.1f}]$" if c.get("point") is not None and c.get("ci95", [None])[0] is not None else "--") + " \\\\")
T["table_fine_gauss.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
    "\\caption{Matched-strain comparison of the ensemble and its Gaussian fields in finer strain bins (both binned by the documented mean): pooled points, bin-median $K$ and $R_{\\rm med}/\\eta$ "
    "with between-cube intervals for the turbulence and for the Gaussian fields, and the DNS minus Gaussian radius from paired draws (the same cube multiplicities in both fields).}\\label{tab:s-fine}\n"
    "\\begin{tabular}{lrccrccc}\\toprule\n$K$ bin & $n$ & med.\\,$K$ & $R_{\\rm med}$ & $n$ (Gauss) & med.\\,$K$ (Gauss) & $R_{\\rm med}$ (Gauss) & DNS $-$ Gauss \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
# ---------------- figure
FIG = M / "figures"; FIG.mkdir(parents=True, exist_ok=True); cols = plt.cm.viridis(np.linspace(0, .9, 6)); SG = np.array(CO["s_grid"])
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(2, 2, figsize=(6.3, 5.3))
a = ax[0, 0]
for c in CO["bins"]:
    b = c["bin"]; y = np.array(c["median_E_vs_s"], float); lo = np.array([x[0] if x[0] is not None else np.nan for x in c["median_E_vs_s_ci95"]], float); hi = np.array([x[1] if x[1] is not None else np.nan for x in c["median_E_vs_s_ci95"]], float)
    if B[b]["n_cubes_ge2000"] >= 3: a.fill_between(SG, lo, hi, color=cols[b], alpha=.18, lw=0)
    a.plot(SG, y, color=cols[b], lw=1.6, label=(f"$K\\in{LAB[b].strip('$')}$" if b < 5 else "$K\\geq16$") + f" ({B[b]['n_cubes']} cubes)")
a.axhline(.5, ls="--", color="k", lw=.8); a.set_xlabel("$s=R/\\eta_{\\rm loc}$"); a.set_ylabel("median $|B_{\\rm ext}|/|B_p|$"); a.set_xlim(2, 24); a.set_ylim(0, 1.05); a.legend(frameon=False, handlelength=1.4, labelspacing=.3)
a = ax[0, 1]
Km = np.array([b["K_median"] for b in B]); Rm = ens; lo = np.array([b["R_med_ci95_between_cubes"][0] for b in B]); hi = np.array([b["R_med_ci95_between_cubes"][1] for b in B])
for b in B:
    for p in b["per_cube"]: a.plot(b["K_median"] * (1 + .04 * (p["cube"] - 4.5) / 4.5), p["R_med"], ".", color="0.6", ms=4, zorder=1)
a.errorbar(Km, Rm, yerr=[Rm - lo, hi - Rm], fmt="o", color="k", ms=5, capsize=2, label="ensemble, pooled", zorder=3)
K6 = np.array(S5["C613"]["K_median"]); K13 = np.array(S5["C1301"]["K_median"])
a.plot(K6, c6, "s", mfc="none", color="C0", ms=6, label="C613 centres"); a.plot(K13, c13, "^", mfc="none", color="C3", ms=6, label="C1301 centres")
GBp = [g for g in GB if g["n"] >= 2000]
if GBp:
    Kg = np.array([g["K_median"] for g in GBp]); Rg = np.array([g["R_med"] for g in GBp]); glo = np.array([g["R_med_ci95_between_cubes"][0] for g in GBp]); ghi = np.array([g["R_med_ci95_between_cubes"][1] for g in GBp])
    a.errorbar(Kg, Rg, yerr=[Rg - glo, ghi - Rg], fmt="x", color="C2", ms=6, capsize=2, label="Gaussian fields, pooled")
kk = np.array([.15, 30]); a.plot(kk, Rm[0] * (kk / Km[0]) ** -.25, "--", color="0.3", lw=.9, label="slope $-1/4$")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("bin-median $K$"); a.set_ylabel("$R_{\\rm med}(0.5)/\\eta$"); a.legend(frameon=False, handlelength=1.2, labelspacing=.25, loc="lower left", fontsize=6.3); a.set_ylim(1.6, 22); a.set_yticks([3, 4, 5, 7, 10, 15]); a.set_yticklabels(["3", "4", "5", "7", "10", "15"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a = ax[1, 0]
for c in CO["bins"]:
    if c["bin"] not in ADQ: continue
    b = c["bin"]; a.plot(SG, np.array(c["median_E_vs_s"], float), color=cols[b], lw=1.6); a.plot(SG, np.array(c["q25_vs_s"], float), ":", color=cols[b], lw=1.1); a.plot(SG, np.array(c["q75_vs_s"], float), ":", color=cols[b], lw=1.1)
a.axhline(.5, ls="--", color="k", lw=.8); a.set_xlabel("$s=R/\\eta_{\\rm loc}$"); a.set_ylabel("quartiles of $|B_{\\rm ext}|/|B_p|$"); a.set_xlim(2, 24); a.set_ylim(0, 1.6); a.text(.03, .93, "solid: median; dotted: 25th and 75th percentiles", transform=a.transAxes, fontsize=6.8)
a = ax[1, 1]
for key, lab, col in (("four_K<8", "four bins $K<8$", "C0"), ("five_K<16", "five bins $K<16$", "C1")):
    s_ = SC["sets"][key]; y = np.array(s_["spread_log_sstar"], float); lo = np.array([c[0] if c[0] is not None else np.nan for c in s_["spread_ci95"]]); hi = np.array([c[1] if c[1] is not None else np.nan for c in s_["spread_ci95"]])
    a.fill_between(P, lo, hi, color=col, alpha=.2, lw=0); a.plot(P, y, "o-", color=col, ms=4, label=lab)
a.axvline(-.25, ls="--", color="k", lw=.8); a.set_xlabel("exponent $p$ in $\\eta_{\\rm loc}=\\eta K^{p}$"); a.set_ylabel("spread of $\\log s^\\ast$ over bins"); a.legend(frameon=False)
for a_, t in zip(ax.ravel(), ["(a)", "(b)", "(c)", "(d)"]): a_.text(-.2, 1.02, t, transform=a_.transAxes, fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig2_ensemble.pdf"); fig.savefig(FIG / "fig2_ensemble.png", dpi=150); plt.close(fig)
# ---------------- MLM intermittent surrogate (second control)
MLM = E.get("mlm")
mlm_sens_text = ""
MS_ = {}
for tag, lab in (("adopted", "the adopted construction (six generations, displacement of 0.6 of a band turnover)"), ("displacement0p3", "displacement 0.3"), ("displacement1p2", "displacement 1.2"), ("generations4", "four generations")):
    f = Path(f"data/pooled/surrogate_{tag}.json")
    if f.exists():
        J_ = json.loads(f.read_text()); sm = J_.get("mlm", {}).get("slope_R_med")
        if sm: MS_[lab] = (sm["point_populated"], sm["populated_ci95"], J_["n_cubes"])
if len(MS_) >= 2: mlm_sens_text = "On " + ("ten" if list(MS_.values())[0][2] == 10 else str(list(MS_.values())[0][2])) + " of the cubes its exponent is " + andlist([f"${f3(v[0])}$ with {k}" for k, v in MS_.items()])
if MLM:
    mb = [g for g in MLM["bins"] if g.get("n", 0) >= 2000]; ms_ = MLM["slope_R_med"]; mc = MLM["slope_contrast_dns_minus_gauss"]
    m["SevMlmRmedList"] = ",\\,".join(f1(g["R_med"]) for g in mb); m["SevMlmCIList"] = "; ".join(ci(g["R_med_ci95_between_cubes"]) for g in mb)
    m["SevMlmExp"] = f3(ms_["point_populated"]); m["SevMlmExpLo"] = f3(ms_["populated_ci95"][0]); m["SevMlmExpHi"] = f3(ms_["populated_ci95"][1]); m["SevMlmNBins"] = NUMW.get(len(mb), str(len(mb)))
    m["SevMlmContrast"] = f3(mc["point"]); m["SevMlmContrastLo"] = f3(mc["ci95"][0]); m["SevMlmContrastHi"] = f3(mc["ci95"][1]); m["SevMlmContrastFrac"] = pct(mc["frac_dns_steeper"])
    mgr = [pc.get("mlm_gradvar_over_parent") for pc in E["per_cube"] if pc.get("mlm_gradvar_over_parent")]; m["SevMlmVarRatio"] = rng(mgr, f2) if mgr else "--"
    con = [(g["bin"], g["dns_minus_gauss"]) for g in mb if g.get("dns_minus_gauss")]
    m["SevMlmContrastList"] = ", ".join(f"${c['point']:+.1f}$ $[{c['ci95'][0]:+.1f},{c['ci95'][1]:+.1f}]\\,\\eta$ in {LAB[b]}" for b, c in con)
    rows = []
    for g in mb: rows.append(f"{LAB[g['bin']]} & {g['n']:,} & {g['n_cubes']} & {g['K_median']:.2f} & {civ(g['R_med'], g['R_med_ci95_between_cubes'])} & " + (f"${g['dns_minus_gauss']['point']:+.1f}$ $[{g['dns_minus_gauss']['ci95'][0]:+.1f},{g['dns_minus_gauss']['ci95'][1]:+.1f}]$" if g.get("dns_minus_gauss") else "--") + " \\\\")
    T["table_mlm.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        f"\\caption{{Intermittent surrogate (minimal Lagrangian map applied hierarchically to a Gaussian field with each cube's spectrum, {E['n_cubes']} fields): pooled points, cubes, bin-median $K$, "
        "$R_{\\rm med}/\\eta$ with between-cube intervals, and the DNS minus surrogate radius from paired draws. The surrogate's longitudinal-gradient skewness is about $-0.35$ and its flatness about 8 "
        f"against $0$ and $3$ for the Gaussian field (self-test at $96^3$); its exponent is ${m['SevMlmExp']}$ $[{m['SevMlmExpLo']},{m['SevMlmExpHi']}]$.}}\\label{{tab:s-mlm}}\n"
        "\\begin{tabular}{lrrccc}\\toprule\nBin & $n$ & cubes & med.\\,$K$ & $R_{\\rm med}/\\eta$ & DNS $-$ MLM \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    dsm = MLM["dns_slope_same_bins"]["point"]; mfrac = abs(ms_["point_populated"]) / abs(dsm) if dsm else float("nan"); m["SevMlmFrac"] = f"{100*mfrac:.0f}"
    mres = "resolved" if (mc["ci95"][1] < 0 or mc["ci95"][0] > 0) else "not resolved"
    gs0 = E["gaussian"]["slope_R_med"] if "gaussian" in E else None
    frac_word = lambda f: ("a quarter" if f < 0.3 else "a third" if f < 0.42 else "half" if f < 0.6 else f"{100*f:.0f}\\,\\%")
    gph = ((f"shows about {m['SevGaussFrac']}\\,\\% of the strain dependence over $K<8$" if m.get("SevGaussResolved") == "1" else "shows no resolvable strain dependence over $K<8$")
           + (" and levels off above $K\\approx4$" if m.get("SevGaussLevelsOff") == "1" else ""))
    m["SevControlsShort"] = f"a Gaussian field with the same spectrum {gph}, whereas an intermittent synthetic field reproduces {m['SevMlmFrac']}\\,\\% of the exponent"
    m["SevControlsAbstractSentence"] = (f"A Gaussian field with the same spectrum {gph}, whereas an intermittent synthetic field reproduces {m['SevMlmFrac']}\\,\\% of it, "
        + ("so most of the strain dependence is shared by intermittent kinematics." if mfrac >= 0.6 else "so intermittent kinematics accounts for part of the strain dependence."))
    m["SevControlsDiscussionSentence"] = (f"A Gaussian field with the same spectrum {gph}, with a much smaller weak-strain radius than the turbulence, and an intermittent synthetic field "
        f"built by a minimal Lagrangian map reproduces {m['SevMlmFrac']}\\,\\% of the exponent, the remaining difference being {mres} by the between-cube interval "
        f"(${m['SevMlmContrast']}$ $[{m['SevMlmContrastLo']},{m['SevMlmContrastHi']}]$). The strain dependence of the radius is therefore "
        + ("largely a property of intermittent velocity-gradient fields, which condition intense strain on small-scale structure, rather than a signature specific to the Navier--Stokes dynamics; "
           "what the turbulence adds is a larger weak-strain radius and a slightly steeper trend." if mfrac >= 0.6 else
           "partly a property of intermittent velocity-gradient fields and partly specific to the turbulence."))
    m["SevMlmCaveat"] = (mlm_sens_text + ".") if mlm_sens_text else ""
    m["SevMlmSentence"] = (f"The second control is intermittent: a minimal Lagrangian map \\citep{{rosales2006}} was applied hierarchically to a Gaussian field with each cube's spectrum (supplement \\S S2), which "
        f"gives the longitudinal gradient a skewness of about $-0.35$ and a flatness of about 8, and its fields carry {m['SevMlmVarRatio']} times their parents' gradient variance (mean {f2(np.mean(mgr)) if mgr else '--'}). Its pooled radii are "
        f"$\\SevMlmRmedList\\,\\eta$ over {m['SevMlmNBins']} bins and its exponent ${m['SevMlmExp']}$ $[{m['SevMlmExpLo']},{m['SevMlmExpHi']}]$, with a paired slope contrast against the turbulence of "
        f"${m['SevMlmContrast']}$ $[{m['SevMlmContrastLo']},{m['SevMlmContrastHi']}]$ (turbulence steeper in {m['SevMlmContrastFrac']}\\,\\% of the draws) and bin contrasts {m['SevMlmContrastList']}. " + m["SevMlmCaveat"])
# ---------------- measured-mean rebinning of the ensemble
KM_ = E.get("kmeas")
if KM_:
    kb = KM_["bins"]; ks = KM_["slope_R_med"]
    m["SevKmeasRmedList"] = ",\\,".join(f1(b["R_med"]) for b in kb); m["SevKmeasExp"] = f3(ks["point_populated"]); m["SevKmeasExpLo"] = f3(ks["populated_ci95"][0]); m["SevKmeasExpHi"] = f3(ks["populated_ci95"][1])
    m["SevKmeasExpFour"] = f3(ks["four_point"]); m["SevKmeasExpFourLo"] = f3(ks["four_ci95"][0]); m["SevKmeasExpFourHi"] = f3(ks["four_ci95"][1])
    m["SevKmeasSentence"] = (f"Rebinning the ensemble by the measured screen mean ($0.82$ of the documented one) instead of the documented mean gives $\\Rmed/\\eta=\\SevKmeasRmedList$ over the populated bins "
        f"and exponents ${m['SevKmeasExp']}$ $[{m['SevKmeasExpLo']},{m['SevKmeasExpHi']}]$ (four bins ${m['SevKmeasExpFour']}$ $[{m['SevKmeasExpFourLo']},{m['SevKmeasExpFourHi']}]$), so the choice of mean moves the bin labels and not the trend.")
# ---------------- |B_p| bands within strain bins
BPC = E.get("bp_cells")
if BPC:
    BL_ = ["$[0,\\tfrac12)$", "$[\\tfrac12,1)$", "$[1,2)$", "$\\geq2$"]; rows = []
    for b in range(6):
        cs = [next((c for c in BPC["cells"] if c["bin"] == b and c["band"] == j), None) for j in range(4)]
        if not any(cs): continue
        rows.append(LAB[b] + " & " + " & ".join(((f"{civ(c['R_med'], c['R_med_ci95_between_cubes'])} ({c['n_cubes_ge2000']})" if c.get('R_med') else f"$>17.8$ ({c['n_cubes_ge2000']})") if c else "--") for c in cs) + " \\\\")
    T["table_bp.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}[htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Ensemble median-error radius $R_{\\rm med}(0.5)/\\eta$ in bands of $|B_p|$ relative to the bin's RMS within each strain bin, with 95\\,\\% between-cube intervals (number of cubes with at least 2000 points in the cell in parentheses; cells with fewer than 2000 pooled points omitted; $>17.8$: right-censored).}\\label{tab:s-bp}\n"
        "\\begin{tabular}{lcccc}\\toprule\nstrain bin $\\backslash$ $|B_p|/{\\rm RMS}$ & " + " & ".join(BL_) + " \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    def bpc(b, j): c = next((c for c in BPC["cells"] if c["bin"] == b and c["band"] == j), None); return (c["R_med"] if c["R_med"] else "$>17.8$") if c else "--"
    def bpf(x): return x if isinstance(x, str) else f1(x)
    weak = [bpf(bpc(0, j)) for j in range(4)]; mid = [bpf(bpc(2, j)) for j in range(4)]
    m["SevBpSentence"] = (f"Conditioning jointly on the strain bin and on $|B_p|$ relative to the bin's RMS (supplement \\S S2) shows the amplitude dependence directly: in the weakest bin the radius runs "
        f"{', '.join(weak)}\\,$\\eta$ across the $|B_p|/{{\\rm RMS}}$ bands $[0,\\tfrac12)$, $[\\tfrac12,1)$, $[1,2)$ and $\\geq2$ (a value beyond $17.8\\,\\eta$ is right-censored), and in $[2,4)$ it runs {', '.join(mid)}\\,$\\eta$: the large events are sourced from closer in, most strongly where the strain is weak, which is what makes the mean-square radius shallower than the median radius.")
# ---------------- other datasets' ensembles (C1301, isotropic1024) when pooled
DSJ = {}
for lab, fn in (("c1301", "data/pooled/ensemble_C1301.json"), ("iso1024", "data/pooled/ensemble_1024.json")):
    if Path(fn).exists():
        J_ = json.loads(Path(fn).read_text())
        if J_["n_cubes"] >= 5: DSJ[lab] = J_                      # a cross-dataset comparison needs an ensemble, not a first cube
if DSJ:
    DSALL = [("c613", E)] + [(l, DSJ[l]) for l in ("c1301", "iso1024") if l in DSJ]
    CONST = {"c613": ("613", "0.555", "5.34", "107", "1"), "c1301": ("1301", "1.53", "1.93", "294", "1"), "iso1024": ("418", "2.19", "1.35", "421", "10")}
    HEAD = {"c613": "C613", "c1301": "C1301", "iso1024": "$1024^3$"}
    def col(J, what):
        bb = {b["bin"]: b for b in J["bins"] if b.get("n", 0) > 0}
        return what(bb)
    lines = []
    lines.append("$\\Relam$ & " + " & ".join(CONST[l][0] for l, _ in DSALL) + " \\\\")
    lines.append("$h/\\eta$ & " + " & ".join(CONST[l][1] for l, _ in DSALL) + " \\\\")
    lines.append("$k_{\\max}\\eta$ & " + " & ".join(CONST[l][2] for l, _ in DSALL) + " \\\\")
    lines.append("cubes (side$/\\eta$) & " + " & ".join(f"{J['n_cubes']} ({CONST[l][3]})" for l, J in DSALL) + " \\\\")
    lines.append("stored times & " + " & ".join(CONST[l][4] for l, _ in DSALL) + " \\\\")
    lines.append("mean $K$ & " + " & ".join(f"{f2(J['mean_strain']['pooled_K_over_documented'])} {ci(J['mean_strain']['ci95_between_cubes'], f2)}" for l, J in DSALL) + " \\\\ \\midrule")
    for k in range(6):
        cells_ = []
        for l, J in DSALL:
            b = next((b for b in J["bins"] if b["bin"] == k and b.get("n", 0) > 0), None)
            cells_.append(civ(b["R_med"], b["R_med_ci95_between_cubes"]) + f" ({b['n_cubes']})" if b and b.get("R_med") else "--")
        if k == 0: lines.append("\\multicolumn{" + str(len(DSALL) + 1) + "}{l}{$\\Rmed(0.5)/\\eta$ by strain bin $K$} \\\\")
        lines.append(f"\\quad {LAB[k]} & " + " & ".join(cells_) + " \\\\")
    lines.append("\\midrule")
    lines.append("exponent & " + " & ".join(civ(J["slopes"]["R_med"]["point_populated"], J["slopes"]["R_med"]["populated_ci95"], f3) for l, J in DSALL) + " \\\\")
    lines.append("exp., $K<8$ & " + " & ".join(civ(J["slopes"]["R_med"]["four_K<8"]["point"], J["slopes"]["R_med"]["four_K<8"]["ci95"], f3) for l, J in DSALL) + " \\\\")
    lines.append("$s^\\ast$ & " + " & ".join((lambda r: f"{r[0]:.1f}--{r[1]:.1f}" if r[0] is not None else "--")(J["collapse"]["spread_log_sstar"]["s_star_range"]) for l, J in DSALL) + " \\\\")
    lines.append("Gaussian exp. & " + " & ".join((f"${f3(J['gaussian']['slope_R_med']['point_populated'])}$" if J.get("gaussian") else "--") for l, J in DSALL) + " \\\\")
    T["table_datasets.tex"] = ("% Generated by code/make_tables_figures.py\n\\begin{table}\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Cube ensembles processed with the same field pipeline in three simulations: constants, pooled $R_{\\rm med}(0.5)/\\eta$ by strain bin with 95\\,\\% between-cube intervals "
        "(number of cubes populating the bin in parentheses), exponents over all populated bins and over the four bins $K<8$, the range of the half-crossings $s^\\ast$ over the adequately "
        "sampled bins, and the exponent of the matched-spectrum Gaussian fields; mean $K$ is the pooled mean strain relative to the documented mean. Bins use each simulation's documented mean strain. C1301 and the $1024^3$ simulation use the analytic ball "
        "multiplier; their $2.2\\,\\eta$ ball spans 1.5 and 1.0 grid spacings and is not used for any statement. The ten cubes of the $1024^3$ simulation are taken at ten stored times "
        "$0.5\\,T_L$ apart, so its intervals include temporal variability.}\\label{tab:datasets-ens}\n"
        "\\begin{tabular}{l" + "c" * len(DSALL) + "}\\toprule\n & " + " & ".join(HEAD[l] for l, _ in DSALL) + " \\\\ \\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    parts = []
    for lab, nm in (("c1301", "C1301"), ("iso1024", "the $1024^3$ simulation at $\\Relam=418$, one at each of ten stored times,")):
        if lab not in DSJ: continue
        J = DSJ[lab]; bb = [b for b in J["bins"] if b.get("n", 0) > 0]; sl = J["slopes"]["R_med"]; sr = J["collapse"]["spread_log_sstar"]["s_star_range"]; gs = J.get("gaussian", {}).get("slope_R_med")
        ens613 = np.array([b["R_med"] for b in B]); rd = np.array([b["R_med"] for b in bb]); pctl = ", ".join(f"${int(round(100*(a/c-1))):+d}$" for a, c in zip(rd, ens613[:len(rd)]))
        parts.append(f"{'ten' if J['n_cubes'] == 10 else J['n_cubes']} cubes of {nm} give $\\Rmed/\\eta={f1(bb[0]['R_med'])}$, " + ", ".join(f1(b["R_med"]) for b in bb[1:]) + f" in {NUMW.get(len(bb), str(len(bb)))} populated bins "
                     f"({pctl}\\,\\% relative to the C613 ensemble), with exponent ${f3(sl['point_populated'])}$ $[{f3(sl['populated_ci95'][0])},{f3(sl['populated_ci95'][1])}]$ and half-crossings at $s^\\ast=$"
                     + (f"{sr[0]:.1f}--{sr[1]:.1f}" if sr[0] is not None else "--") + (f" (Gaussian fields ${f3(gs['point_populated'])}$)" if gs else ""))
    m["SevDatasetsSentence"] = ("On cubes processed with the same field pipeline the Reynolds-number comparison is free of the campaign designs (table~\\ref{tab:datasets-ens}): " + "; ".join(parts) + ".")
    shorts = []; alldev = []
    for lab, nm in (("c1301", "C1301"), ("iso1024", "the $1024^3$ simulation")):
        if lab not in DSJ: continue
        J = DSJ[lab]; bb = [b for b in J["bins"] if b.get("n", 0) > 0]; rd = np.array([b["R_med"] for b in bb]); e6 = np.array([b["R_med"] for b in B])[:len(rd)]; dev = 100 * (rd / e6 - 1); alldev += list(dev)
        shorts.append(f"{nm} gives radii within {abs(dev[:3]).max():.0f}\\,\\% of C613's in the three weakest bins and ${dev[-1]:+.0f}$\\,\\% in the strongest (exponent ${f3(J['slopes']['R_med']['point_populated'])}$)")
    m["SevDatasetsShort"] = "with the same cube pipeline " + ", and ".join(shorts)
    m["SevDatasetsMaxDev"] = f"{max(abs(np.array(alldev))):.0f}"
    srs = [E["collapse"]["spread_log_sstar"]["s_star_range"]] + [DSJ[l]["collapse"]["spread_log_sstar"]["s_star_range"] for l in ("c1301", "iso1024") if l in DSJ]
    m["SevDatasetsSstarRange"] = f"{min(r[0] for r in srs):.1f}--{max(r[1] for r in srs):.1f}"
    exps = [SL["R_med"]["point_populated"]] + [DSJ[l]["slopes"]["R_med"]["point_populated"] for l in ("c1301", "iso1024") if l in DSJ]
    m["SevDatasetsExpRange"] = f"${f3(max(exps))}$ to ${f3(min(exps))}$"
    m["SevDatasetsSentenceS"] = ("On cubes processed with the same field pipeline (main-text table~2): " + "; ".join(parts) + ".")
    m["SevDatasetsTable"] = "1"
# ---------------- Gaussian control: spectrum-estimator sensitivity on one cube (hann = production; model, tailfit as alternatives)
SENS = {}
for nm in ("hann", "model", "tailfit"):
    f = Path(f"data/spectrum_sensitivity/cube00_gauss_{nm}.json")
    if f.exists():
        J_ = json.loads(f.read_text()); SENS[nm] = dict(radii=[(b["R_med"]["value"] if b.get("R_med", {}).get("status") == "observed" else None) for b in J_["bins"] if b.get("n", 0) >= 2000], ratio=J_.get("gradvar_over_parent"), energy=(J_.get("tailfit") or {}).get("energy_ratio"))
if len(SENS) >= 2:
    parts = []
    for nm, lab in (("hann", "the windowed estimate"), ("tailfit", "the windowed estimate with an exponential tail fitted to the parent's gradient variance"), ("model", "a model spectrum matched to the crop's energy and gradient variance"), ("pps", "a periodic-plus-smooth estimate")):
        if nm in SENS: parts.append(f"{lab}: $\\Rmed/\\eta=$" + ",\\,".join(f1(x) for x in SENS[nm]["radii"]) + (f" (gradient-variance ratio {f2(SENS[nm]['ratio'])})" if SENS[nm]["ratio"] else ""))
    rr = [SENS["model"]["radii"][i] / SENS["hann"]["radii"][i] for i in range(min(len(SENS["model"]["radii"]), len(SENS["hann"]["radii"]))) if "model" in SENS and SENS["model"]["radii"][i] and SENS["hann"]["radii"][i]]
    m["SevGaussShapeSentence"] = ("On one cube the Gaussian radii under different spectrum estimators are " + "; ".join(parts) + (f"; the model spectrum, which has less large-scale energy than the crop, shortens every radius by {100*(1-max(rr)):.0f}--{100*(1-min(rr)):.0f}\\,\\%" if rr else "") + ". The Gaussian control is therefore read for the sign and rough size of the selection effect, not for its bin values.")
# ---------------- low-pass control at the isotropic1024 resolution (k eta = 1.35, h = 2.2 eta) on the 256^3 core
LP4 = Path("data/core/lowpass_kcut1p35_every4.json")
if LP4.exists():
    L4 = json.loads(LP4.read_text()); lb = [d for d in L4["bins"] if "median_E" in d]; R0 = json.loads(Path("data/core/core_dns.json").read_text())
    r0 = [d for d in R0["bins"] if "median_E" in d]; rl4 = [d["R_med"]["value"] if d["R_med"]["status"] == "observed" else None for d in lb]; r0v = [d["R_med"]["value"] for d in r0]
    ok = [i for i, d in enumerate(lb) if d.get("n", 0) >= 1000 and rl4[i]]; ratios = [rl4[i] / r0v[i] for i in ok]
    thin_ = [i for i, d in enumerate(lb) if d.get("n", 0) < 1000 and d.get("n", 0) > 0]
    m["SevLowpassIsoRmedList"] = ",\\,".join(f1(rl4[i]) for i in ok); m["SevLowpassIsoExp"] = f3(L4["R_med_slope"]["point"]); m["SevLowpassIsoRatioRange"] = rng(ratios, f2)
    m["SevLowpassIsoSentence"] = (f"Degrading the core to the resolution of the $1024^3$ simulation instead ($k\\eta\\le1.35$, every fourth point, $h=2.2\\,\\eta$, analytic multiplier) gives $\\Rmed/\\eta=\\SevLowpassIsoRmedList$ "
        f"in the {NUMW.get(len(ok), str(len(ok)))} bins that keep more than 1000 points, ratios {m['SevLowpassIsoRatioRange']} to the full-resolution values"
        + (f"; the subsampled core keeps only {lb[thin_[0]]['n']} points in {LAB[thin_[0]]} and too few above, so the resolution of the $1024^3$ simulation is not tested in its intense bins by this control" if thin_ else "") + ".")
# ---------------- write
import sys as _sys; _sys.path.insert(0, str(ROOT / "code")); from elsevier_style import convert as _els
m = {k: _els(v) for k, v in m.items()}; T = {k: _els(v) for k, v in T.items()}
(M / "numbers.tex").write_text("% Generated by code/make_tables_figures.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
for name, body in T.items():
    body = body.replace("\\setlength{\\tabcolsep}", "\n\\setlength{\\tabcolsep}").replace("}\\label{tab", "}\n\\label{tab").replace("\\end{tabular}\\end{table}", "\\end{tabular}\n\\end{table}")
    (M / name).write_text(body)   # jfm.cls needs the caption, label and tabular on separate lines
print("macros:", len(m), "tables:", sorted(T)); print(json.dumps({k: v for k, v in m.items() if not k.endswith("Sentence")}, indent=1))
for k in m:
    if k.endswith("Sentence"): print("\n" + k + ":", m[k])
