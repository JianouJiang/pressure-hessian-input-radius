#!/usr/bin/env python3
r"""Pool the exports of scalar_pressure_export.py (the ten extended 320^3 C613 cubes) with a paired between-cube bootstrap
(np.bincount(rng.integers(0, n, n)), 2000 draws, default_rng(2609260401); all statistics share the multiplicities) and label the results.
Statistics per bin c and observable X in {p, B}:
  1 conditional mean, truncated   f(r) = <X_in(r)|c>/<X_in(R_t)|c>, r_0.7 = largest crossing of |f| = 0.7 (left-censored (0, r_1) if |f| >= 0.7 everywhere)
  2 conditional mean, full        denominator <X_full|c>; right-censored (53.28, inf) if |f(53.28)| < 0.7; beyond-range fraction 1 - <X_in(R_t)>/<X_full>
  3 eventwise                     R_med = first 1/2-crossing of the median of E_X,t (admissible bounds of comparison_stats.radius_curves)
  4 elasticity                    eps = log2[R(R_t = 96)/R(R_t = 48)] for statistics 1 and 3, bounds [log2(lo96/hi48), log2(hi96/lo48)]
  5 conditioning                  a conditional-mean radius is well-conditioned iff the 95 % interval of its denominator excludes 0 and
                                  |denominator| >= 0.1 RMS
  6 profiles                      <X_in(r)|c> (p in eta^2 <Q_W>_doc, B in tau_eta^-3) and the contribution per unit radius
Primary radius grid: the full ladder (r <= R_t); every fourth point (G24) is a sensitivity.  Intervals: 95 % percentiles of admissible bounds
over draws (an unbounded bound in any draw keeps that end unbounded).
Usage: python3 code/scalar_pressure_pool.py --dir work/scalar_pressure --cubes ext_00 ext_01 ext_02 ext_03 ext_04 ext_06 ext_07 ext_08 ext_10 ext_11 \
       --out work/scalar_pressure_C613.json    (the shipped result is data/comparisons/scalar_pressure_C613.json)"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
from comparison_stats import hq, radius_curves, multiplicities, jsonable, INF, iv

K_LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
QA_LAB = ["<-10", "[-10,-3)", "[-3,-1)", "[-1,1)", "[1,2)", "[2,5)", "[5,10)", "[10,20)", ">=20"]
ENS = [4, 5, 6, 7, 8]                                                   # enstrophy-dominated Q_A bins
NU, EPS, ETA = 1.732e-4, 1.4245, 1.3819e-3; TAU = math.sqrt(NU / EPS); QW_DOC = EPS / (4 * NU)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def largest_crossing(f, r, right_censor):
    """f (..., nR): bounds of the largest radius where |f| crosses 0.7 (largest k with |f_k| < 0.7, interpolated to k+1)."""
    a = np.abs(f); below = a < 0.7; nR = f.shape[-1]; lo = np.full(f.shape[:-1], np.nan); hi = np.full(f.shape[:-1], np.nan)
    ok = np.all(np.isfinite(f), -1); anyb = below.any(-1); k = np.where(anyb, nR - 1 - np.argmax(below[..., ::-1], -1), -1)
    left = ok & ~anyb; lo[left] = 0.0; hi[left] = r[0]
    last = ok & (k == nR - 1)
    if right_censor: lo[last] = r[-1]; hi[last] = INF
    mid = ok & anyb & (k < nR - 1); kk = np.clip(k, 0, nR - 2)
    ak = np.take_along_axis(a, kk[..., None], -1)[..., 0]; ak1 = np.take_along_axis(a, (kk + 1)[..., None], -1)[..., 0]
    v = r[kk] + (0.7 - ak) * (r[kk + 1] - r[kk]) / np.where(ak1 != ak, ak1 - ak, np.nan)
    lo[mid] = v[mid]; hi[mid] = v[mid]
    return lo, hi


def ptb(lo, hi):
    return float(lo) if lo == hi else [float(lo), float(hi)]


def ratio_b(loA, hiA, loB, hiB):
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = loA / hiB; hi = np.where(loB > 0, hiA / np.where(loB > 0, loB, 1), INF)
    return lo, hi


def elas_b(lo96, hi96, lo48, hi48):
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where((lo96 > 0) & np.isfinite(hi48), np.log2(np.where(lo96 > 0, lo96, 1) / hi48), -INF)
        hi = np.where((lo48 > 0) & np.isfinite(hi96), np.log2(hi96 / np.where(lo48 > 0, lo48, 1)), INF)
    bad = np.isnan(lo96) | np.isnan(lo48); lo = np.where(bad, np.nan, lo); hi = np.where(bad, np.nan, hi)
    return lo, hi


def rho_label(ci, cond_ok=True):
    if not cond_ok: return "ILL-CONDITIONED"
    lo, hi = ci
    if lo is None: return "UNRESOLVED"
    if hi != INF and hi < 0.8: return "SHORTER"
    if lo != -INF and lo > 1.25: return "LONGER"
    if lo >= 0.8 and hi != INF and hi <= 1.25: return "SIMILAR"
    return "UNRESOLVED"


def eps_label(ci):
    lo, hi = ci
    if lo is None: return "UNRESOLVED"
    if lo != -INF and lo > 0.5: return "TRUNCATION-SET"
    if hi != INF and hi < 0.2: return "LOCAL"
    return "INTERMEDIATE"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cubes", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2609260401); ap.add_argument("--draws", type=int, default=2000); ap.add_argument("--dir", default="work/scalar_pressure")
    a = ap.parse_args(); t0 = time.time()
    files = [Path(a.dir) / f"{c}.npz" for c in a.cubes]; Z = [np.load(f, allow_pickle=False) for f in files]
    M = [json.loads(f.with_suffix(".json").read_text()) for f in files]; assert all(m["passed"] for m in M)
    nc = len(Z); req = Z[0]["radii_eta"]; rad = Z[0]["radii_pts"].tolist(); LE = Z[0]["edges_E"]; RT = Z[0]["rt_pts"].tolist(); sig = [float(z["sigmaA"]) for z in Z]
    assert len(set(sig)) == 1, "sigma_A differs between exports"
    mult = multiplicities(a.seed, nc, a.draws); ND = len(mult); one = np.ones((1, nc))
    R = dict(cubes=a.cubes, n_cubes=nc, seed=a.seed, draws=ND, sigma_A=sig[0],
             radii_eta=req, R_t_eta=[float(req[rad.index(x)]) for x in RT])
    grids = dict(full=list(range(len(rad))), G24=[k for k, x in enumerate(rad) if x % 4 == 0])
    for bs, labels in (("K", K_LAB), ("QA", QA_LAB)):
        ncat = len(labels); n = np.stack([z[f"n_{bs}"] for z in Z]).astype(float)               # (nc, ncat)
        N_pt = n.sum(0); N_dr = mult @ n; ntot_dr = N_dr.sum(1)
        res = dict(labels=labels, bins=[])
        for c in range(ncat):
            B = dict(bin=labels[c], n=int(N_pt[c]), n_cubes_ge2000=int((n[:, c] >= 2000).sum()), volume_fraction=float(N_pt[c] / N_pt.sum()),
                     volume_fraction_ci95=iv(N_dr[:, c] / ntot_dr, N_dr[:, c] / ntot_dr))
            B["adequate"] = bool(B["n"] >= 20000 and B["n_cubes_ge2000"] >= 3)
            if B["n"] == 0: res["bins"].append(B); continue
            empty = N_dr[:, c] == 0
            for x in ("p", "B"):
                Sin = np.stack([z[f"S_in_{x}_{bs}"][c] for z in Z]).astype(float); Sf = np.array([float(z[f"S_full_{x}_{bs}"][c]) for z in Z])
                SSf = np.array([float(z[f"SS_full_{x}_{bs}"][c]) for z in Z]); SSr = np.stack([z[f"SS_inRt_{x}_{bs}"][c] for z in Z]).astype(float)
                Sin_pt, Sin_dr = Sin.sum(0), mult @ Sin; Sf_pt, Sf_dr = Sf.sum(), mult @ Sf; nn_pt, nn_dr = N_pt[c], np.where(empty, np.nan, N_dr[:, c])
                X = dict()
                # statistic 6 profiles and 2 (full)
                unit = (ETA ** 2 * QW_DOC) if x == "p" else TAU ** -3
                X["profile_mean_in"] = dict(point=(Sin_pt / nn_pt / unit).tolist(), unit=("eta^2 <Q_W>_doc" if x == "p" else "tau_eta^-3"))
                dr = np.diff(req)                                                # radius steps in eta
                X["profile_contribution_per_unit_radius"] = dict(point=((np.diff(Sin_pt / nn_pt) / (dr * ETA) / (ETA * QW_DOC)) if x == "p" else (np.diff(Sin_pt / nn_pt) / dr * TAU ** 3)).tolist(),
                                                                 unit=("eta <Q_W>_doc" if x == "p" else "tau_eta^-3 per eta"))
                den2_pt = Sf_pt / nn_pt; den2_dr = Sf_dr / nn_dr; rms2 = math.sqrt(SSf.sum() / nn_pt); ci2 = iv(den2_dr, den2_dr)
                wc2 = bool(ci2[0] is not None and (ci2[0] > 0 or ci2[1] < 0) and abs(den2_pt) >= 0.1 * rms2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    f2p = Sin_pt / Sf_pt; f2d = Sin_dr / Sf_dr[:, None]
                l2p, h2p = largest_crossing(f2p, req, True); l2d, h2d = largest_crossing(f2d, req, True)
                X["vw_full"] = dict(denominator_mean=den2_pt, denominator_ci95=ci2, denominator_rms=rms2, well_conditioned=wc2, r07_eta=ptb(l2p, h2p), r07_ci95=iv(l2d, h2d),
                                    right_censored_fraction=float(np.mean(np.isposinf(h2d))), beyond_range_fraction=float(1 - Sin_pt[-1] / Sf_pt), f_at_53=float(f2p[-1]))
                # statistics 1 and 3 per R_t, both grids
                for gname, gidx in grids.items():
                    st = {}
                    for t, Rt in enumerate(RT):
                        idx = [k for k in gidx if rad[k] <= Rt]; it = rad.index(Rt); rr = req[idx]
                        den1_pt = Sin_pt[it] / nn_pt; den1_dr = Sin_dr[:, it] / nn_dr; rms1 = math.sqrt(SSr[:, t].sum() / nn_pt); ci1 = iv(den1_dr, den1_dr)
                        wc1 = bool(ci1[0] is not None and (ci1[0] > 0 or ci1[1] < 0) and abs(den1_pt) >= 0.1 * rms1)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            f1p = Sin_pt[idx] / Sin_pt[it]; f1d = Sin_dr[:, idx] / Sin_dr[:, it:it + 1]
                        l1p, h1p = largest_crossing(f1p, rr, False); l1d, h1d = largest_crossing(f1d, rr, False)
                        H = np.stack([z[f"hist_Et_{x}_{bs}"][t, c][idx] for z in Z]).astype(float)                           # (nc, nR, bins)
                        mp = 10 ** hq(H.sum(0)[None], LE, .5); l3p, h3p = radius_curves(rr, mp, .5); l3p, h3p = l3p[0], h3p[0]
                        L3, H3 = [], []
                        for s in range(0, ND, 100):
                            md = 10 ** hq(np.tensordot(mult[s:s + 100], H, axes=(1, 0)), LE, .5); lo_, hi_ = radius_curves(rr, md, .5); L3.append(lo_); H3.append(hi_)
                        l3d = np.concatenate(L3); h3d = np.concatenate(H3); l3d[empty] = np.nan; h3d[empty] = np.nan; l1d[empty] = np.nan; h1d[empty] = np.nan
                        st[f"t{Rt}"] = dict(vw_boxfair=dict(denominator_mean=den1_pt, denominator_ci95=ci1, denominator_rms=rms1, well_conditioned=wc1, r07=(l1p, h1p), r07_d=(l1d, h1d)),
                                            eventwise=dict(median_curve=mp[0].tolist(), R_med=(l3p, h3p), R_med_d=(l3d, h3d)))
                    X[gname] = st
                B[x] = X
            # paired ratios and elasticities (statistics 1, 3), per grid
            for gname in grids:
                cmp_ = {}
                for stat, key, dkey in (("eventwise", "R_med", "R_med_d"), ("vw_boxfair", "r07", "r07_d")):
                    for x in ("p", "B"):
                        s96 = B[x][gname]["t96"][stat]; s48 = B[x][gname]["t48"][stat]
                        el_pt = elas_b(np.array(s96[key][0]), np.array(s96[key][1]), np.array(s48[key][0]), np.array(s48[key][1]))
                        el_d = elas_b(s96[dkey][0], s96[dkey][1], s48[dkey][0], s48[dkey][1])
                        cmp_[f"{stat}_eps_{x}"] = dict(point=ptb(el_pt[0], el_pt[1]), ci95=iv(*el_d), label=eps_label(iv(*el_d)))
                        cmp_[f"_{stat}_eps_{x}_d"] = el_d
                        for t in RT:
                            s = B[x][gname][f"t{t}"][stat]; cmp_[f"{stat}_R_{x}_t{t}"] = dict(point=ptb(*s[key]), ci95=iv(*s[dkey]),
                                                                                           undefined_fraction=float(np.mean(np.isnan(s[dkey][0]))), censored_fraction=float(np.mean(s[dkey][0] != s[dkey][1])))
                    sB = B["B"][gname]["t96"][stat]; sp = B["p"][gname]["t96"][stat]
                    rp = ratio_b(np.array(sB[key][0]), np.array(sB[key][1]), np.array(sp[key][0]), np.array(sp[key][1])); rd = ratio_b(sB[dkey][0], sB[dkey][1], sp[dkey][0], sp[dkey][1])
                    cmp_[f"{stat}_rho"] = dict(point=ptb(*rp), ci95=iv(*rd))
                    dlo = cmp_[f"_{stat}_eps_p_d"][0] - cmp_[f"_{stat}_eps_B_d"][1]; dhi = cmp_[f"_{stat}_eps_p_d"][1] - cmp_[f"_{stat}_eps_B_d"][0]
                    cmp_[f"{stat}_eps_diff_p_minus_B"] = dict(ci95=iv(dlo, dhi))
                for k in [k for k in cmp_ if k.startswith("_")]: del cmp_[k]
                cond = bool(B["p"][gname]["t96"]["vw_boxfair"]["well_conditioned"] and B["B"][gname]["t96"]["vw_boxfair"]["well_conditioned"])
                cmp_["eventwise_rho"]["label"] = rho_label(cmp_["eventwise_rho"]["ci95"]); cmp_["vw_boxfair_rho"]["label"] = rho_label(cmp_["vw_boxfair_rho"]["ci95"], cond)
                cmp_["vw_boxfair_both_well_conditioned"] = cond
                B[f"compare_{gname}"] = cmp_
            for x in ("p", "B"):                                                  # drop per-draw arrays, keep point/ci
                for gname in grids:
                    for t in RT:
                        s = B[x][gname][f"t{t}"]
                        s["vw_boxfair"] = dict({k: v for k, v in s["vw_boxfair"].items() if k not in ("r07", "r07_d")}, r07_eta=ptb(*s["vw_boxfair"]["r07"]), r07_ci95=iv(*s["vw_boxfair"]["r07_d"]),
                                               ill_conditioned=not s["vw_boxfair"]["well_conditioned"])
                        s["eventwise"] = dict(median_curve=s["eventwise"]["median_curve"], R_med_eta=ptb(*s["eventwise"]["R_med"]), R_med_ci95=iv(*s["eventwise"]["R_med_d"]))
            res["bins"].append(B)
        R[bs] = res
    # labels
    kb = [b for b in R["K"]["bins"] if b["adequate"]]; na = len(kb); need = math.ceil(2 * na / 3)
    lab = [b["compare_full"]["eventwise_rho"]["label"] for b in kb]
    dpos = [bool(b["compare_full"]["eventwise_eps_diff_p_minus_B"]["ci95"][0] is not None and b["compare_full"]["eventwise_eps_diff_p_minus_B"]["ci95"][0] > 0) for b in kb]
    summary = "DISTINCT" if ((lab.count("SHORTER") >= na - 1 or lab.count("LONGER") >= na - 1) and sum(dpos) >= need) else ("SIMILAR" if lab.count("SIMILAR") >= need else "MIXED")
    R["V_B"] = dict(adequate_bins=[b["bin"] for b in kb], per_bin_label=dict(zip([b["bin"] for b in kb], lab)), eps_diff_lower_positive=dict(zip([b["bin"] for b in kb], dpos)),
                    eps_label_p={b["bin"]: b["compare_full"]["eventwise_eps_p"]["label"] for b in kb}, eps_label_B={b["bin"]: b["compare_full"]["eventwise_eps_B"]["label"] for b in kb},
                    n_adequate=na, count_needed=dict(shorter_or_longer=na - 1, eps_diff=need, similar=need), summary_label=summary)
    eb = [R["QA"]["bins"][i] for i in ENS if R["QA"]["bins"][i].get("adequate")]
    R["V_A"] = dict(adequate_enstrophy_bins=[b["bin"] for b in eb], per_bin_label={b["bin"]: b["compare_full"]["vw_boxfair_rho"]["label"] for b in eb},
                    rho=dict((b["bin"], b["compare_full"]["vw_boxfair_rho"]) for b in eb))
    rc = {}
    for i in (5, 6):
        b = R["QA"]["bins"][i]
        if b.get("n", 0) > 0 and "p" in b:
            v = b["p"]["vw_full"]["r07_eta"]; rc[b["bin"]] = dict(r07_eta=v, ci95=b["p"]["vw_full"]["r07_ci95"], well_conditioned=b["p"]["vw_full"]["well_conditioned"],
                                                                   inside_1p5_15=bool(isinstance(v, float) and 1.5 <= v <= 15))
    R["reproduction_check"] = rc; R["runtime_s"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(jsonable(R), indent=1) + "\n")
    print(json.dumps(jsonable(dict(V_B=R["V_B"], V_A=R["V_A"]["per_bin_label"], reproduction=rc)), default=str)[:3000])


if __name__ == "__main__":
    main()
