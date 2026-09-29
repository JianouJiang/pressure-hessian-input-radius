"""Pool the per-cube exports of analyse_cube.py into volume-weighted ensemble statistics with between-cube uncertainty:
radii R_med, R_N,med, R_s, R_T and their exponents; quartile curves; fine strain bins and the matched-strain DNS-minus-Gaussian
contrast; strain x enstrophy cells; collapse quality for K, A:A and max(K, Z); the exponent scan; closure scores; mean strain and
the homogeneity ratio.
Usage: python3 code/pool_ensemble.py --dns <dns.npz ...> --gauss <gauss.npz ...> [--mlm ...] [--kmeas ...] --out ensemble.json
BOOTSTRAP.  The n cubes are resampled with replacement (1000 draws, numpy default_rng(26092121)).  In every draw the per-cube
histograms and sums are added with the drawn multiplicities and every statistic is recomputed from the pooled draw.  A strain bin
that receives no point in a draw has no radius in that draw (never imputed); intervals are percentiles over the draws in which
the statistic is defined, and the fraction of undefined draws is reported."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_base import crossing, cval, fit, hist_median
from analyse_cube import NFK, NZ, NCELL, COARSE_K, COARSE_Z, PRED

ap = argparse.ArgumentParser(); ap.add_argument("--dns", nargs="+", required=True); ap.add_argument("--gauss", nargs="*", default=[])
ap.add_argument("--out", default="reports/pool_ensemble.json"); ap.add_argument("--draws", type=int, default=1000); ap.add_argument("--seed", type=int, default=26092121)
ap.add_argument("--mlm", nargs="*", default=[], help="MLM surrogate exports (same order as --dns)"); ap.add_argument("--kmeas", nargs="*", default=[], help="measured-mean DNS exports (same order as --dns)")
a = ap.parse_args()
D = [np.load(f, allow_pickle=False) for f in a.dns]; Gz = [np.load(f, allow_pickle=False) for f in a.gauss]; nc = len(D)
DM = [json.loads(Path(f).with_suffix(".json").read_text()) for f in a.dns]; GM = [json.loads(Path(f).with_suffix(".json").read_text()) for f in a.gauss]
Mz = [np.load(f, allow_pickle=False) for f in a.mlm]; MM = [json.loads(Path(f).with_suffix(".json").read_text()) for f in a.mlm]
Kz = [np.load(f, allow_pickle=False) for f in a.kmeas]; KMM = [json.loads(Path(f).with_suffix(".json").read_text()) for f in a.kmeas]
if Gz and len(Gz) != nc: raise SystemExit("gauss list must match the dns list")
if Mz and len(Mz) != nc: raise SystemExit("mlm list must match the dns list")
if Kz and len(Kz) != nc: raise SystemExit("kmeas list must match the dns list")
LE = D[0]["edges_E"]; LEC = D[0]["edges_Ec"]; LEP = D[0]["edges_Ep"]; LK = D[0]["edges_K"]; SG = D[0]["s_grid"]; PEXP = D[0]["p_exp"]; rc = D[0]["common_radii"]
rng = np.random.default_rng(a.seed); ND = a.draws
mult = np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(ND)]).astype(float)   # (ND, nc)
LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]; BAND = ["[0,1)", "[1,4)", "[4,16)", ">=16"]
FINE = ["[0,.25)", "[.25,.5)", "[.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
cellK = np.arange(NCELL) // NZ; cellZ = np.arange(NCELL) % NZ
SEL_BIN = [np.flatnonzero(COARSE_K[cellK] == b) for b in range(6)]
SEL_FINE = [np.flatnonzero(cellK == f) for f in range(NFK)]
SEL_CELL = {(b, t): np.flatnonzero((COARSE_K[cellK] == b) & (COARSE_Z[cellZ] == t)) for b in range(6) for t in range(4)}


def stack(zs, key, sel=None):
    A = np.stack([z[key] for z in zs]).astype(float)
    return A if sel is None else A[:, sel].sum(1)                       # sum over the selected cells -> (nc, ...)


def hq(counts, edges, q):
    """Quantile q of the underlying variable from a histogram (counts (..., nbins)); linear within the bin."""
    c = np.cumsum(counts, axis=-1); tot = c[..., -1:]; target = q * tot
    k = np.argmax(c >= target, axis=-1)
    cprev = np.take_along_axis(c, np.maximum(k - 1, 0)[..., None], -1)[..., 0] * (k > 0)
    ck = np.take_along_axis(counts, k[..., None], -1)[..., 0]
    frac = np.where(ck > 0, (target[..., 0] - cprev) / np.maximum(ck, 1), 0.5)
    out = edges[k] + frac * (edges[1] - edges[0]); out = np.where(tot[..., 0] > 0, out, np.nan)
    return out


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float); ok = np.isfinite(x)
    return [float(np.percentile(x[ok], lo)), float(np.percentile(x[ok], hi))] if ok.sum() >= 2 else [None, None]


def cross_curve(y, thr=.5, up=False):
    return cval(crossing(rc, y, thr, up=up))


def radii_from_pooled(hE, hN, x2, b2, nT2, nH2):
    """Pooled radii (R_med, R_N_med, R_s, R_T) from pooled histograms/sums; arrays may carry a leading draw axis."""
    medE = 10 ** hq(hE, LE, .5); medN = 10 ** hq(hN, LE, .5)
    with np.errstate(invalid="ignore", divide="ignore"):
        Fs = 1 - x2 / b2[..., None]; FT = 1 - nT2 / nH2[..., None]
    if medE.ndim == 1: return dict(R_med=cross_curve(medE), R_N_med=cross_curve(medN), R_s=cross_curve(Fs, .7, True), R_T=cross_curve(FT, .7, True)), medE
    return dict(R_med=np.array([cross_curve(m) for m in medE]), R_N_med=np.array([cross_curve(m) for m in medN]),
                R_s=np.array([cross_curve(f, .7, True) for f in Fs]), R_T=np.array([cross_curve(f, .7, True) for f in FT])), medE


def bin_block(zs, sel):
    """Per-cube arrays for one set of cells: histograms (nc, 8, nb), sums (nc, 8) / (nc,)."""
    return dict(hE=stack(zs, "hist_E", sel), hN=stack(zs, "hist_N", sel), x2=stack(zs, "sum_x2", sel), b2=stack(zs, "sum_b2", sel), b4=stack(zs, "sum_b4", sel),
                nT2=stack(zs, "sum_nT2", sel), nH2=stack(zs, "sum_nH2", sel), n=stack(zs, "n_cell", sel), hK=stack(zs, "hist_K", sel), hZ=stack(zs, "hist_Z", sel),
                X2=stack(zs, "sum_X2", sel), BX=stack(zs, "sum_BX", sel), sg=stack(zs, "sum_sign", sel))


def pooled_and_draws(B):
    """Point estimates from the full pool and per-draw estimates for one block of cells."""
    tot = {k: v.sum(0) for k, v in B.items()}
    pt, medE = radii_from_pooled(tot["hE"], tot["hN"], tot["x2"], tot["b2"], tot["nT2"], tot["nH2"])
    dr = {k: np.tensordot(mult, v, axes=(1, 0)) for k, v in B.items() if k in ("hE", "hN", "x2", "b2", "nT2", "nH2", "n")}
    dd, medD = radii_from_pooled(dr["hE"], dr["hN"], dr["x2"], dr["b2"], dr["nT2"], dr["nH2"])
    empty = dr["n"] == 0
    for k in dd: dd[k] = np.where(empty, np.nan, dd[k])
    # distinct cubes contributing in each draw (cubes with >= 1 point and multiplicity > 0)
    has = (B["n"] > 0).astype(float); distinct = (mult * has[None, :] > 0).sum(1)
    return tot, pt, medE, dd, medD, empty, distinct


res = dict(n_cubes=nc, files_dns=a.dns, files_gauss=a.gauss, draws=ND, seed=a.seed, common_radii_eta=rc.tolist(),
           bootstrap=("cubes resampled with replacement; every statistic recomputed from the pooled draw; a bin with no point in a draw has no "
                      "radius in that draw (undefined, not imputed); intervals are percentiles over defined draws; fractions of undefined draws reported"),
           per_cube=[dict(cube=i, mean_K_over_documented=m["mean_K_over_documented"], mean_Omega_over_documented=m["mean_Omega_over_documented"],
                          homogeneity_ratio=m["homogeneity_ratio_Om_over_2KS"], n_per_bin=[int(D[i]["n_cell"][SEL_BIN[b]].sum()) for b in range(6)],
                          Bp_rms_tau3=m["Bp_rms_tau3"], poisson_residual=m["poisson_residual_rms_over_rms_2Q"], lo=m["lo"],
                          gauss_seed=(GM[i]["seed"] if i < len(GM) else None), gauss_mean_K_over_documented=(GM[i]["mean_K_over_documented"] if i < len(GM) else None),
                          gradvar_full_crop=m.get("gradvar_full_crop"), gauss_gradvar_over_parent=((4 * {"c613": 1.4245 / (4 * 1.732e-4), "c1301": 1.3462 / (4 * 4.385e-5), "iso1024": 0.103 / (4 * 0.000185)}[m.get("dataset", "c613")] * GM[i]["mean_K_over_documented"] / m["gradvar_valid"]) if (i < len(GM) and m.get("gradvar_valid")) else None),
                          mlm_gradvar_over_parent=(MM[i].get("gradvar_over_parent") if i < len(MM) else None), mlm_mean_K_over_documented=(MM[i]["mean_K_over_documented"] if i < len(MM) else None),
                          dataset=m.get("dataset", "c613"), grid_spacing_over_eta=m.get("grid_spacing_over_eta"))
                     for i, m in enumerate(DM)])
# ---------------- mean strain of the ensemble (each cube has the same number of valid points -> equal weight per point = equal weight per cube)
mk = np.array([m["mean_K_over_documented"] for m in DM]); mo = np.array([m["mean_Omega_over_documented"] for m in DM])
res["mean_strain"] = dict(pooled_K_over_documented=float(mk.mean()), ci95_between_cubes=ci((mult @ mk) / nc), per_cube=mk.tolist(),
                          pooled_Omega_over_documented=float(mo.mean()), homogeneity_ratio_pooled=float(mo.mean() / mk.mean()),
                          homogeneity_ratio_ci95=ci((mult @ mo) / (mult @ mk)), min_max=[float(mk.min()), float(mk.max())],
                          gauss_pooled_K_over_documented=(float(np.mean([m["mean_K_over_documented"] for m in GM])) if GM else None))
vol = np.stack([D[i]["n_cell"][SEL_BIN[b]].sum() for i in range(nc) for b in range(6)]).reshape(nc, 6).astype(float)
res["bin_volume_fraction"] = dict(pooled=(vol.sum(0) / vol.sum()).tolist(), ci95=[ci(((mult @ vol) / (mult @ vol.sum(1))[:, None])[:, b]) for b in range(6)])
# ---------------- standard strain bins
res["bins"] = []; DRAWS = {}; PT = {}; KM = []
for b in range(6):
    B = bin_block(D, SEL_BIN[b]); tot, pt, medE, dd, medD, empty, distinct = pooled_and_draws(B)
    n = int(tot["n"]);
    if n == 0: res["bins"].append(dict(bin=b, label=LAB[b], n=0)); continue
    Kmed = float(10 ** hq(tot["hK"], LK, .5)); KM.append(Kmed)
    per_cube = []
    for i in range(nc):
        if B["n"][i] > 0:
            p_, _ = radii_from_pooled(B["hE"][i], B["hN"][i], B["x2"][i], B["b2"][i], B["nT2"][i], B["nH2"][i]); per_cube.append(dict(cube=i, n=int(B["n"][i]), **{k: float(v) for k, v in p_.items()}))
    loo = []
    for i in range(nc):
        keep = [j for j in range(nc) if j != i]
        if B["n"][keep].sum() == 0: loo.append(None); continue
        p_, _ = radii_from_pooled(B["hE"][keep].sum(0), B["hN"][keep].sum(0), B["x2"][keep].sum(0), B["b2"][keep].sum(0), B["nT2"][keep].sum(0), B["nH2"][keep].sum(0)); loo.append(float(p_["R_med"]))
    q = {f"E_p{int(100*qq)}": (10 ** hq(tot["hE"], LE, qq)).tolist() for qq in (.1, .25, .5, .75, .9)}
    d = dict(bin=b, label=LAB[b], n=n, n_cubes=int((B["n"] > 0).sum()), n_cubes_ge2000=int((B["n"] >= 2000).sum()), n_per_cube=B["n"].astype(int).tolist(),
             share_of_largest_cube=float(B["n"].max() / n), K_median=Kmed, Z_median=float(10 ** hq(tot["hZ"], LK, .5)),
             N_eff=float(tot["b2"] ** 2 / tot["b4"]), median_E=medE.tolist(), median_E_ci95=[ci(medD[:, j]) for j in range(len(rc))], quantiles_E=q,
             F_src=(1 - tot["x2"] / tot["b2"]).tolist(), F_T=(1 - tot["nT2"] / tot["nH2"]).tolist(),
             draws_empty_fraction=float(empty.mean()), draws_single_cube_fraction=float(np.mean(distinct == 1)), per_cube=per_cube, R_med_loo=loo)
    for k in ("R_med", "R_N_med", "R_s", "R_T"):
        d[k] = float(pt[k]) if np.isfinite(pt[k]) else None; d[k + "_ci95_between_cubes"] = ci(dd[k]); d[k + "_undefined_draw_fraction"] = float(np.mean(~np.isfinite(dd[k])))
    d["Rs_over_Rmed"] = float(pt["R_s"] / pt["R_med"]) if np.isfinite(pt["R_s"]) and np.isfinite(pt["R_med"]) else None
    res["bins"].append(d); DRAWS[b] = dd; PT[b] = pt
res["K_median_pooled"] = KM
good = [b for b in range(6) if b in PT]; Km = np.array([res["bins"][b]["K_median"] for b in good])
# ---------------- exponents
res["slopes"] = {}
for k in ("R_med", "R_N_med", "R_s", "R_T"):
    pts = np.array([PT[b][k] for b in good]); DR = np.stack([DRAWS[b][k] for b in good], 1)
    ent = dict(point_populated=fit(Km, pts), n_bins_point=int(np.isfinite(pts).sum()))
    sl = np.array([fit(Km, DR[i]) or np.nan for i in range(ND)]); ent["populated_ci95"] = ci(sl); ent["populated_undefined_fraction"] = float(np.mean(~np.isfinite(sl)))
    nb_in_draw = np.isfinite(DR).sum(1); ent["draws_with_n_bins"] = {int(v): int(c) for v, c in zip(*np.unique(nb_in_draw, return_counts=True))}
    for name, sel in (("four_K<8", [0, 1, 2, 3]), ("five_K<16", [0, 1, 2, 3, 4]), ("above_K=1", [1, 2, 3, 4, 5])):
        sel = [s for s in sel if s in good]; ix = [good.index(s) for s in sel]
        sl2 = np.array([fit(Km[ix], DR[i, ix]) or np.nan for i in range(ND)])
        ent[name] = dict(point=fit(Km[ix], pts[ix]), ci95=ci(sl2), undefined_fraction=float(np.mean(~np.isfinite(sl2))), bins=sel)
    # leave-one-cube-out (populated bins of the reduced pool)
    loo = []
    for i in range(nc):
        keep = [j for j in range(nc) if j != i]; vals = []; kms = []
        for b in good:
            B = bin_block(D, SEL_BIN[b]); nn = B["n"][keep].sum()
            if nn == 0: continue
            p_, _ = radii_from_pooled(B["hE"][keep].sum(0), B["hN"][keep].sum(0), B["x2"][keep].sum(0), B["b2"][keep].sum(0), B["nT2"][keep].sum(0), B["nH2"][keep].sum(0))
            vals.append(p_[k]); kms.append(10 ** hq(B["hK"][keep].sum(0), LK, .5))
        loo.append(fit(np.array(kms), np.array(vals)))
    ent["leave_one_cube_out"] = loo; lv = [x for x in loo if x is not None]; ent["loo_range"] = [float(min(lv)), float(max(lv))] if lv else [None, None]
    res["slopes"][k] = ent
# paired slope differences (same draws): R_s - R_med, R_N_med - R_med
for k2 in ("R_s", "R_N_med", "R_T"):
    d1 = np.array([fit(Km, np.stack([DRAWS[b][k2] for b in good], 1)[i]) or np.nan for i in range(ND)]); d0 = np.array([fit(Km, np.stack([DRAWS[b]["R_med"] for b in good], 1)[i]) or np.nan for i in range(ND)])
    res["slopes"][f"{k2}_minus_R_med"] = dict(point=(res["slopes"][k2]["point_populated"] or np.nan) - (res["slopes"]["R_med"]["point_populated"] or np.nan), ci95=ci(d1 - d0))
# ---------------- fine strain bins, DNS and Gaussian, matched-strain contrast paired by cube
res["fine_bins"] = []; GS_R = {}; GS_D = {}; KMF = []
for f in range(NFK):
    B = bin_block(D, SEL_FINE[f]); tot, pt, medE, dd, medD, empty, distinct = pooled_and_draws(B)
    d = dict(fine_bin=f, label=FINE[f], n=int(tot["n"]), n_cubes=int((B["n"] > 0).sum()), K_median=(float(10 ** hq(tot["hK"], LK, .5)) if tot["n"] > 0 else None),
             R_med=(float(pt["R_med"]) if tot["n"] > 0 and np.isfinite(pt["R_med"]) else None), R_med_ci95=ci(dd["R_med"]) if tot["n"] > 0 else [None, None],
             draws_empty_fraction=float(empty.mean()))
    if Gz:
        BG = bin_block(Gz, SEL_FINE[f]); totg, ptg, medEg, ddg, medDg, emptyg, distg = pooled_and_draws(BG)
        d["gauss"] = dict(n=int(totg["n"]), n_cubes=int((BG["n"] > 0).sum()), K_median=(float(10 ** hq(totg["hK"], LK, .5)) if totg["n"] > 0 else None),
                          R_med=(float(ptg["R_med"]) if totg["n"] > 0 and np.isfinite(ptg["R_med"]) else None), R_med_ci95=ci(ddg["R_med"]) if totg["n"] > 0 else [None, None],
                          draws_empty_fraction=float(emptyg.mean()), median_E=(medEg.tolist() if totg["n"] > 0 else None))
        if tot["n"] > 0 and totg["n"] > 0:
            diff = dd["R_med"] - ddg["R_med"]; d["dns_minus_gauss"] = dict(point=(float(pt["R_med"] - ptg["R_med"]) if np.isfinite(pt["R_med"]) and np.isfinite(ptg["R_med"]) else None),
                                                                        ci95=ci(diff), frac_positive=float(np.nanmean(diff > 0)), undefined_fraction=float(np.mean(~np.isfinite(diff))))
        GS_R[f] = ptg["R_med"] if totg["n"] > 0 else np.nan; GS_D[f] = ddg["R_med"] if totg["n"] > 0 else np.full(ND, np.nan)
    res["fine_bins"].append(d); KMF.append(d["K_median"])
def surrogate_block(Gz, GM, key):
    res[key] = dict(bins=[], per_cube_mean_K=[m["mean_K_over_documented"] for m in GM])
    GPT = {}; GDR = {}; GKM = []
    for b in range(6):
        BG = bin_block(Gz, SEL_BIN[b]); totg, ptg, medEg, ddg, medDg, emptyg, distg = pooled_and_draws(BG)
        if totg["n"] == 0: res[key]["bins"].append(dict(bin=b, label=LAB[b], n=0)); continue
        per = []
        for i in range(nc):
            if BG["n"][i] > 0:
                p_, _ = radii_from_pooled(BG["hE"][i], BG["hN"][i], BG["x2"][i], BG["b2"][i], BG["nT2"][i], BG["nH2"][i]); per.append(dict(cube=i, n=int(BG["n"][i]), R_med=float(p_["R_med"])))
        res[key]["bins"].append(dict(bin=b, label=LAB[b], n=int(totg["n"]), n_cubes=int((BG["n"] > 0).sum()), K_median=float(10 ** hq(totg["hK"], LK, .5)),
                                            R_med=(float(ptg["R_med"]) if np.isfinite(ptg["R_med"]) else None), R_med_ci95_between_cubes=ci(ddg["R_med"]),
                                            R_s=(float(ptg["R_s"]) if np.isfinite(ptg["R_s"]) else None), R_N_med=(float(ptg["R_N_med"]) if np.isfinite(ptg["R_N_med"]) else None),
                                            median_E=medEg.tolist(), draws_empty_fraction=float(emptyg.mean()), per_cube=per,
                                            dns_minus_gauss=(dict(point=float(PT[b]["R_med"] - ptg["R_med"]), ci95=ci(DRAWS[b]["R_med"] - ddg["R_med"]), frac_positive=float(np.nanmean(DRAWS[b]["R_med"] - ddg["R_med"] > 0))) if b in PT else None)))
        GPT[b] = ptg; GDR[b] = ddg; GKM.append(float(10 ** hq(totg["hK"], LK, .5)))
    gg = [b for b in GPT]; Kg = np.array(GKM); ptsg = np.array([GPT[b]["R_med"] for b in gg]); DRg = np.stack([GDR[b]["R_med"] for b in gg], 1)
    slg = np.array([fit(Kg, DRg[i]) or np.nan for i in range(ND)])
    res[key]["slope_R_med"] = dict(point_populated=fit(Kg, ptsg), populated_ci95=ci(slg), undefined_fraction=float(np.mean(~np.isfinite(slg))), bins=gg,
                                         draws_with_n_bins={int(v): int(c) for v, c in zip(*np.unique(np.isfinite(DRg).sum(1), return_counts=True))})
    # like-for-like: DNS exponent over the same bins as the Gaussian support, and the paired slope contrast
    ix = [good.index(b) for b in gg if b in good]; DRd = np.stack([DRAWS[b]["R_med"] for b in gg if b in good], 1); Kd = Km[ix]
    sld = np.array([fit(Kd, DRd[i]) or np.nan for i in range(ND)])
    res[key]["dns_slope_same_bins"] = dict(point=fit(Kd, np.array([PT[b]["R_med"] for b in gg if b in good])), ci95=ci(sld), bins=[b for b in gg if b in good])
    res[key]["slope_contrast_dns_minus_gauss"] = dict(point=(res[key]["dns_slope_same_bins"]["point"] or np.nan) - (res[key]["slope_R_med"]["point_populated"] or np.nan), ci95=ci(sld - slg), frac_dns_steeper=float(np.nanmean(sld < slg)))
    # fixed four-bin Gaussian slope (K<8) where defined
    ix4 = [gg.index(b) for b in (0, 1, 2, 3) if b in gg]
    sl4 = np.array([fit(Kg[ix4], DRg[i, ix4]) or np.nan for i in range(ND)]); res[key]["slope_four_K<8"] = dict(point=fit(Kg[ix4], ptsg[ix4]), ci95=ci(sl4), undefined_fraction=float(np.mean(~np.isfinite(sl4))))
    # Gaussian max fine bin populated (support)
    res[key]["support_max_fine_bin"] = max([f["fine_bin"] for f in res["fine_bins"] if f.get("gauss", {}).get("n", 0) >= 2000] or [-1])


if Gz: surrogate_block(Gz, GM, "gaussian")
if Mz: surrogate_block(Mz, MM, "mlm")
# ---------------- strain x enstrophy cells
res["cells"] = []; CELLPT = {}; CELLDR = {}
for b in range(6):
    for t in range(4):
        sel = SEL_CELL[(b, t)]; B = bin_block(D, sel); tot, pt, medE, dd, medD, empty, distinct = pooled_and_draws(B)
        if tot["n"] < 2000: continue
        d = dict(bin=b, band=t, label=f"K {LAB[b]} x Z {BAND[t]}", n=int(tot["n"]), n_cubes_ge2000=int((B["n"] >= 2000).sum()), n_cubes=int((B["n"] > 0).sum()),
                 K_median=float(10 ** hq(tot["hK"], LK, .5)), Z_median=float(10 ** hq(tot["hZ"], LK, .5)),
                 R_med=(float(pt["R_med"]) if np.isfinite(pt["R_med"]) else None), R_med_ci95_between_cubes=ci(dd["R_med"]), R_med_undefined_fraction=float(np.mean(~np.isfinite(dd["R_med"]))),
                 draws_empty_fraction=float(empty.mean()), per_cube_R_med=[(float(radii_from_pooled(B["hE"][i], B["hN"][i], B["x2"][i], B["b2"][i], B["nT2"][i], B["nH2"][i])[0]["R_med"]) if B["n"][i] >= 2000 else None) for i in range(nc)])
        d["dominant_invariant_median"] = "strain" if d["K_median"] > d["Z_median"] else "enstrophy"
        res["cells"].append(d); CELLPT[(b, t)] = pt["R_med"]; CELLDR[(b, t)] = dd["R_med"]
# slopes along strain at fixed band, and along enstrophy at fixed strain bin (adequately sampled cells: pooled n >= 20000 and >= 3 cubes with >= 2000)
def cellok(c): return c["n"] >= 20000 and c["n_cubes_ge2000"] >= 3
res["cell_slopes"] = dict(along_strain_at_fixed_band=[], along_enstrophy_at_fixed_strain=[])
for t in range(4):
    cs = [c for c in res["cells"] if c["band"] == t and cellok(c) and c["R_med"] is not None]
    if len(cs) >= 3:
        x = np.log(np.array([c["K_median"] for c in cs])); y = np.log(np.array([c["R_med"] for c in cs]))
        sl = np.array([fit(np.exp(x), np.array([CELLDR[(c["bin"], t)][i] for c in cs])) or np.nan for i in range(ND)])
        res["cell_slopes"]["along_strain_at_fixed_band"].append(dict(band=t, label=BAND[t], bins=[c["bin"] for c in cs], point=float(np.polyfit(x, y, 1)[0]), ci95=ci(sl), undefined_fraction=float(np.mean(~np.isfinite(sl)))))
for b in range(6):
    cs = [c for c in res["cells"] if c["bin"] == b and cellok(c) and c["R_med"] is not None]
    if len(cs) >= 3:
        x = np.log(np.array([c["Z_median"] for c in cs])); y = np.log(np.array([c["R_med"] for c in cs]))
        sl = np.array([fit(np.exp(x), np.array([CELLDR[(b, c["band"])][i] for c in cs])) or np.nan for i in range(ND)])
        res["cell_slopes"]["along_enstrophy_at_fixed_strain"].append(dict(bin=b, label=LAB[b], bands=[c["band"] for c in cs], point=float(np.polyfit(x, y, 1)[0]), ci95=ci(sl), undefined_fraction=float(np.mean(~np.isfinite(sl)))))
# ---------------- collapse: V = K, p = -1/4, standard bins; exponent scan; variable comparison on cells
def s_cross(curve, cover, s):
    okc = np.isfinite(curve) & (cover >= .8)
    if okc.sum() < 2: return np.nan
    return cval(crossing(s[okc], curve[okc], .5))
CH = np.stack([z["collapse_hist"] for z in D]).astype(float); CN = np.stack([z["collapse_n"] for z in D]).astype(float)          # (nc, 3, 56, 45, 600), (nc, 3, 56, 45)
ntot_cell = np.stack([z["n_cell"] for z in D]).astype(float)                                                                        # (nc, 56)
res["collapse"] = dict(s_grid=SG.tolist(), bins=[], adequately_sampled_bins=[b for b in good if res["bins"][b]["n"] >= 20000 and res["bins"][b]["n_cubes_ge2000"] >= 3])
ADQ = res["collapse"]["adequately_sampled_bins"]; SSTAR = {}; SSTAR_D = {}
for b in good:
    sel = SEL_BIN[b]; h = CH[:, 0][:, sel].sum(1); nn = CN[:, 0][:, sel].sum(1); ntot = ntot_cell[:, sel].sum(1)                     # (nc, 45, 600), (nc, 45), (nc,)
    hp = h.sum(0); cover = nn.sum(0) / max(ntot.sum(), 1)
    med = 10 ** hq(hp, LEC, .5); q25 = 10 ** hq(hp, LEC, .25); q75 = 10 ** hq(hp, LEC, .75)
    hd = np.tensordot(mult, h, axes=(1, 0)); covd = (mult @ nn) / np.maximum((mult @ ntot)[:, None], 1)
    medd = 10 ** hq(hd, LEC, .5); sd = np.array([s_cross(medd[i], covd[i], SG) for i in range(ND)])
    sst = s_cross(med, cover, SG); SSTAR[b] = sst; SSTAR_D[b] = sd
    res["collapse"]["bins"].append(dict(bin=b, label=LAB[b], median_E_vs_s=np.where(cover >= .8, med, np.nan).tolist(), q25_vs_s=np.where(cover >= .8, q25, np.nan).tolist(), q75_vs_s=np.where(cover >= .8, q75, np.nan).tolist(),
                                        coverage=cover.tolist(), median_E_vs_s_ci95=[ci(medd[:, j]) if cover[j] >= .8 else [None, None] for j in range(len(SG))],
                                        s_star=(float(sst) if np.isfinite(sst) else None), s_star_ci95=ci(sd), s_star_undefined_fraction=float(np.mean(~np.isfinite(sd)))))
def nanrange(vals):
    v = np.asarray([x for x in vals if x is not None], float); v = v[np.isfinite(v)]
    return [float(v.min()), float(v.max())] if v.size else [None, None]


def spread(vals):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    return float(np.std(np.log(v))) if v.size >= 2 else np.nan
res["collapse"]["spread_log_sstar"] = dict(bins=ADQ, point=spread([SSTAR[b] for b in ADQ]), ci95=ci([spread([SSTAR_D[b][i] for b in ADQ]) for i in range(ND)]),
                                           s_star_range=nanrange([SSTAR[b] for b in ADQ]))
# exponent scan (V = K; standard bins; the scan histograms are per standard bin already)
SH = np.stack([z["scan_hist"] for z in D]).astype(float); SN = np.stack([z["scan_n"] for z in D]).astype(float)      # (nc, 11, 6, 45, 300), (nc, 11, 6, 45)
ntot6 = np.stack([[z["n_cell"][SEL_BIN[b]].sum() for b in range(6)] for z in D]).astype(float)                          # (nc, 6)
scan = dict(p=PEXP.tolist(), sets={})
for setname, bset in (("four_K<8", [0, 1, 2, 3]), ("five_K<16", [0, 1, 2, 3, 4]), ("adequately_sampled", ADQ)):
    bset = [b for b in bset if b in good]; sp_pt = []; sp_dr = np.zeros((ND, len(PEXP))); sstars = []
    for ip in range(len(PEXP)):
        ss = []; ssd = np.zeros((ND, len(bset)))
        for jb, b in enumerate(bset):
            hp = SH[:, ip, b].sum(0); cover = SN[:, ip, b].sum(0) / max(ntot6[:, b].sum(), 1); ss.append(s_cross(10 ** hq(hp, LEP, .5), cover, SG))
            hd = np.tensordot(mult, SH[:, ip, b], axes=(1, 0)); covd = (mult @ SN[:, ip, b]) / np.maximum((mult @ ntot6[:, b])[:, None], 1); medd = 10 ** hq(hd, LEP, .5)
            ssd[:, jb] = [s_cross(medd[i], covd[i], SG) for i in range(ND)]
        sstars.append(ss); sp_pt.append(spread(ss)); sp_dr[:, ip] = [spread(ssd[i]) for i in range(ND)]
    sp_pt = np.array(sp_pt, float); okp = np.isfinite(sp_pt); best = float(PEXP[np.nanargmin(sp_pt)]) if okp.any() else None
    bestd = np.array([PEXP[np.nanargmin(sp_dr[i])] if np.isfinite(sp_dr[i]).any() else np.nan for i in range(ND)])
    scan["sets"][setname] = dict(bins=bset, spread_log_sstar=sp_pt.tolist(), spread_ci95=[ci(sp_dr[:, ip]) for ip in range(len(PEXP))], s_star=np.array(sstars).tolist(),
                                 best_p=best, best_p_ci95=ci(bestd), best_p_draw_histogram={str(float(v)): int(c) for v, c in zip(*np.unique(bestd[np.isfinite(bestd)], return_counts=True))},
                                 spread_at_minus_quarter=(float(sp_pt[np.argmin(np.abs(PEXP + .25))]) if okp.any() else None))
res["collapse"]["exponent_scan"] = scan
# variable comparison at p = -1/4 on cells and on strain bins (same observations)
VARS = ["K", "AA", "maxKZ"]; varc = dict(variables=VARS, cells={}, strain_bins={})
okcells = [(c["bin"], c["band"]) for c in res["cells"] if cellok(c)]
for iv, V in enumerate(VARS):
    sst_c = {}; sst_cd = {}
    for (b, t) in okcells:
        sel = SEL_CELL[(b, t)]; h = CH[:, iv][:, sel].sum(1); nn = CN[:, iv][:, sel].sum(1); ntot = ntot_cell[:, sel].sum(1)
        sst_c[(b, t)] = s_cross(10 ** hq(h.sum(0), LEC, .5), nn.sum(0) / max(ntot.sum(), 1), SG)
        hd = np.tensordot(mult, h, axes=(1, 0)); covd = (mult @ nn) / np.maximum((mult @ ntot)[:, None], 1); medd = 10 ** hq(hd, LEC, .5)
        sst_cd[(b, t)] = np.array([s_cross(medd[i], covd[i], SG) for i in range(ND)])
    sst_b = {}; sst_bd = {}
    for b in ADQ:
        sel = SEL_BIN[b]; h = CH[:, iv][:, sel].sum(1); nn = CN[:, iv][:, sel].sum(1); ntot = ntot_cell[:, sel].sum(1)
        sst_b[b] = s_cross(10 ** hq(h.sum(0), LEC, .5), nn.sum(0) / max(ntot.sum(), 1), SG)
        hd = np.tensordot(mult, h, axes=(1, 0)); covd = (mult @ nn) / np.maximum((mult @ ntot)[:, None], 1); medd = 10 ** hq(hd, LEC, .5)
        sst_bd[b] = np.array([s_cross(medd[i], covd[i], SG) for i in range(ND)])
    varc["cells"][V] = dict(s_star={f"{b},{t}": (float(v) if np.isfinite(v) else None) for (b, t), v in sst_c.items()}, spread=spread(list(sst_c.values())),
                            spread_ci95=ci([spread([sst_cd[k][i] for k in okcells]) for i in range(ND)]), n_cells=len(okcells), n_crossed=int(np.isfinite(list(sst_c.values())).sum()),
                            _draw_spread=[spread([sst_cd[k][i] for k in okcells]) for i in range(ND)])
    varc["strain_bins"][V] = dict(s_star={str(b): (float(v) if np.isfinite(v) else None) for b, v in sst_b.items()}, spread=spread(list(sst_b.values())),
                                  spread_ci95=ci([spread([sst_bd[b][i] for b in ADQ]) for i in range(ND)]), _draw_spread=[spread([sst_bd[b][i] for b in ADQ]) for i in range(ND)])
for scope in ("cells", "strain_bins"):
    dK = np.array(varc[scope]["K"]["_draw_spread"])
    for V in ("AA", "maxKZ"):
        dV = np.array(varc[scope][V]["_draw_spread"]); varc[scope][V]["spread_minus_K"] = dict(point=varc[scope][V]["spread"] - varc[scope]["K"]["spread"], ci95=ci(dV - dK), frac_K_tighter=float(np.nanmean(dV > dK)))
    for V in VARS: del varc[scope][V]["_draw_spread"]
res["collapse"]["variable_comparison"] = varc
# ---------------- measured-mean rebinning (pooled radii + exponents of the kmeas exports)
if Kz:
    KPT = {}; KDR = {}; KKM = []; res["kmeas"] = dict(scale=KMM[0].get("kmean_scale"), bins=[])
    for b in range(6):
        Bk = bin_block(Kz, SEL_BIN[b]); totk, ptk, medEk, ddk, medDk, emptyk, distk = pooled_and_draws(Bk)
        if totk["n"] == 0: continue
        res["kmeas"]["bins"].append(dict(bin=b, label=LAB[b], n=int(totk["n"]), n_cubes=int((Bk["n"] > 0).sum()), K_median=float(10 ** hq(totk["hK"], LK, .5)), R_med=(float(ptk["R_med"]) if np.isfinite(ptk["R_med"]) else None), R_med_ci95=ci(ddk["R_med"]), draws_empty_fraction=float(emptyk.mean())))
        KPT[b] = ptk; KDR[b] = ddk; KKM.append(float(10 ** hq(totk["hK"], LK, .5)))
    kg = list(KPT); Kk = np.array(KKM); ptsk = np.array([KPT[b]["R_med"] for b in kg]); DRk = np.stack([KDR[b]["R_med"] for b in kg], 1)
    slk = np.array([fit(Kk, DRk[i]) or np.nan for i in range(ND)]); ix4 = [kg.index(b) for b in (0, 1, 2, 3) if b in kg]; slk4 = np.array([fit(Kk[ix4], DRk[i, ix4]) or np.nan for i in range(ND)])
    res["kmeas"]["slope_R_med"] = dict(point_populated=fit(Kk, ptsk), populated_ci95=ci(slk), four_point=fit(Kk[ix4], ptsk[ix4]), four_ci95=ci(slk4))
# ---------------- |B_p| bands within strain bins (K x |B_p|/RMS_bin cells)
if "hist_E_bp" in D[0].files:
    res["bp_cells"] = dict(band_edges=D[0]["bp_band_edges"].tolist(), cells=[])
    HB = np.stack([z["hist_E_bp"] for z in D]).astype(float); NB_ = np.stack([z["n_cell_bp"] for z in D]).astype(float)       # (nc, 24, 8, nb), (nc, 24)
    for b in range(6):
        for j in range(4):
            c_ = b * 4 + j; n_ = NB_[:, c_].sum()
            if n_ < 2000: continue
            medE = 10 ** hq(HB[:, c_].sum(0), LE, .5); pt_ = cross_curve(medE)
            hd = np.tensordot(mult, HB[:, c_], axes=(1, 0)); medD = 10 ** hq(hd, LE, .5); dr_ = np.array([cross_curve(m_) for m_ in medD]); dr_ = np.where((mult @ NB_[:, c_]) == 0, np.nan, dr_)
            res["bp_cells"]["cells"].append(dict(bin=b, band=j, label=f"K {LAB[b]} x |B_p|/RMS band {j}", n=int(n_), n_cubes_ge2000=int((NB_[:, c_] >= 2000).sum()), R_med=(float(pt_) if np.isfinite(pt_) else None), R_med_ci95_between_cubes=ci(dr_)))
# ---------------- closure: pooled per bin and global gain over the adequately sampled bins
res["closure"] = dict(predictors=list(PRED), bins=[], global_gain={})
for b in good:
    B = bin_block(D, SEL_BIN[b]); X2 = B["X2"].sum(0); BX = B["BX"].sum(0); b2 = B["b2"].sum(); sg = B["sg"].sum(0); n = B["n"].sum()
    X2d = np.tensordot(mult, B["X2"], axes=(1, 0)); BXd = np.tensordot(mult, B["BX"], axes=(1, 0)); b2d = mult @ B["b2"]; sgd = np.tensordot(mult, B["sg"], axes=(1, 0)); nd = mult @ B["n"]
    ent = dict(bin=b, label=LAB[b], n=int(n), N_eff=res["bins"][b]["N_eff"])
    for iq, q in enumerate(PRED):
        aX = X2[iq] / b2; g = BX[iq] / X2[iq]; rho = BX[iq] ** 2 / (b2 * X2[iq]); F = (2 * g - 1) * aX; s_ = sg[iq] / n
        aD = X2d[:, iq] / b2d; gD = BXd[:, iq] / X2d[:, iq]; rD = BXd[:, iq] ** 2 / (b2d * X2d[:, iq]); FD = (2 * gD - 1) * aD
        ent[q] = dict(a=float(aX), g=float(g), rho2=float(rho), F=float(F), sign=float(s_), rho2_ci95=ci(rD), F_ci95=ci(FD), g_ci95=ci(gD), a_ci95=ci(aD))
    res["closure"]["bins"].append(ent)
for setname, bset in (("four_K<8", [0, 1, 2, 3]), ("adequately_sampled", ADQ), ("all_populated", good)):
    if not [b for b in bset if b in good]: continue
    sel = np.concatenate([SEL_BIN[b] for b in bset if b in good]); B = bin_block(D, sel)
    X2 = B["X2"].sum(0); BX = B["BX"].sum(0); b2 = B["b2"].sum(); X2d = np.tensordot(mult, B["X2"], axes=(1, 0)); BXd = np.tensordot(mult, B["BX"], axes=(1, 0)); b2d = mult @ B["b2"]
    ent = dict(bins=[b for b in bset if b in good])
    for iq, q in enumerate(PRED):
        g = BX[iq] / X2[iq]; gD = BXd[:, iq] / X2d[:, iq]
        ent[q] = dict(g_global=float(g), g_global_ci95=ci(gD), rho2_pooled=float(BX[iq] ** 2 / (b2 * X2[iq])), rho2_pooled_ci95=ci(BXd[:, iq] ** 2 / (b2d * X2d[:, iq])),
                      F_unit_gain_pooled=float((2 * BX[iq] / X2[iq] - 1) * X2[iq] / b2), F_at_global_gain_per_bin={})
        for b in bset:
            if b not in good: continue
            Bb = bin_block(D, SEL_BIN[b]); X2b = Bb["X2"].sum(0)[iq]; BXb = Bb["BX"].sum(0)[iq]; b2b = Bb["b2"].sum()
            ent[q]["F_at_global_gain_per_bin"][LAB[b]] = float(1 - (b2b - 2 * g * BXb + g ** 2 * X2b) / b2b)
    res["closure"]["global_gain"][setname] = ent
# ---------------- write
json.dump(res, open(a.out, "w"), indent=1, default=lambda o: (None if isinstance(o, float) and not np.isfinite(o) else (o.tolist() if hasattr(o, "tolist") else str(o))))
print("wrote", a.out)
for b in good:
    d = res["bins"][b]; print(f"bin {LAB[b]:7s} n={d['n']:>10,d} cubes={d['n_cubes']} R_med={d['R_med']:.2f} {d['R_med_ci95_between_cubes']} empty={d['draws_empty_fraction']:.3f} single={d['draws_single_cube_fraction']:.3f} R_s={d['R_s']} R_T={d['R_T']} R_N={d['R_N_med']}")
for k, v in res["slopes"].items():
    if "point_populated" in v: print(k, "populated", v["point_populated"], v["populated_ci95"], "four", v["four_K<8"]["point"], v["four_K<8"]["ci95"], "five", v["five_K<16"]["point"], v["five_K<16"]["ci95"], "LOO", v["loo_range"])
    else: print(k, v)
print("mean strain", res["mean_strain"]); print("collapse spread", res["collapse"]["spread_log_sstar"]); print("scan", {k: (v["best_p"], v["best_p_ci95"]) for k, v in scan["sets"].items()})
print("variable comparison", {sc: {V: (varc[sc][V]["spread"], varc[sc][V].get("spread_minus_K")) for V in VARS} for sc in ("cells", "strain_bins")})
if Gz: print("gauss slope", res["gaussian"]["slope_R_med"], "dns same bins", res["gaussian"]["dns_slope_same_bins"], "contrast", res["gaussian"]["slope_contrast_dns_minus_gauss"])
if Mz: print("mlm slope", res["mlm"]["slope_R_med"], "contrast", res["mlm"]["slope_contrast_dns_minus_gauss"])
if Kz: print("kmeas", res["kmeas"]["slope_R_med"], [(x["label"], round(x["R_med"], 2) if x["R_med"] else None) for x in res["kmeas"]["bins"]])
if "bp_cells" in res: print("bp cells", [(c["label"], round(c["R_med"], 2) if c["R_med"] else None) for c in res["bp_cells"]["cells"]][:8])
