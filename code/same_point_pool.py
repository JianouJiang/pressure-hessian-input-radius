#!/usr/bin/env python3
"""Pool the same-point exports of same_point_export.py over the 40 C613 cubes (between-cube bootstrap, 2000 draws, seed 26092404).
R_Q, R_T   the unconditional cancellation statistic of Encinar: rho_Q(R|c) = <(T_R Q)^2|c>/<Q^2|c> against rho_H(R|c) =
           <|T_R Hd|^2|c>/<|Hd|^2|c>; radii where 1 - rho reaches 0.7 (equal without conditioning on a periodic field, lap p = 2Q)
Rc_S, Rc_H equal-mean-square radii of the Biot-Savart strain Sd and of Hd (criterion of Buaria & Pumir 2021): first downward crossing
           of 1/2 by <|T_R X|^2>/(<|X - T_R X|^2> + <|T_R X|^2>)
RN_S, RN_H eventwise radii: the median of |T_R X|/|X| crosses 1/2
by enstrophy band (strain pooled), strain bin (enstrophy pooled), 56 joint cells and without conditioning; slopes of ln R against the
band-median Z and bin-median K; ratios R^H/R^S at the same points; skewness and flatness of the longitudinal and transverse velocity
gradients (turbulence, 40 cubes; turbulence and the regenerated Lagrangian-map surrogate, cubes 00-09).
Decision labels: R1b (R_Q against R_T on the strain bins: SEPARATES / NEAR-EQUIVALENT / UNRESOLVED) and R1c (ratios and slope
differences of H and S: PRESSURE-DISTINCT / STRUCTURE-SHARED / MIXED/UNRESOLVED), with the settings R1C and SUP below.
Inputs: the same-point exports cube_00..39.{npz,json} and mlm_regen_cube_00..09.json (--ladder) and the analyse_cube.py DNS exports
(--exports, the layout of the release archive per_cube_exports/C613/cube_XX/dns.npz) for the band and bin medians and a consistency
check of all 40 cubes.  Output: the pooled comparison (data/comparisons/same_point_C613.json).
Usage: OMP_NUM_THREADS=1 python3 code/same_point_pool.py --ladder work/same_point --exports per_cube_exports --out work/same_point_C613.json"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from comparison_stats import (hq, ci, fit, radius_curves, interval, jsonable, multiplicities, INF,
                              NFK, NZ, NCELL, LAB, ZL, SEL_BIN, cname)
from analyse_cube import LE

R1C = dict(seed=26092404, draws=2000, ratio_band=[0.9, 1.1], exponent_margin=0.05, volume_fraction_for_ratio=0.5)   # bootstrap and decision settings
SUP = dict(min_pooled_count=20000, min_cubes=3, min_points_per_cube=2000)                                       # support of a condition
NCUBE = 40
GAMMA4 = (0.17, 0.19)                                     # Buaria & Pumir (2021): R_c ~ Z^(-gamma/4), R_lambda 390-1300


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(ladder="work/same_point", exports="per_cube_exports"):
    """ladder: directory of the same_point_export.py outputs cube_XX.{npz,json}; exports: the analyse_cube.py exports in the layout
    of the release archive (C613/cube_XX/dns.npz)."""
    L = [np.load(Path(ladder) / f"cube_{i:02d}.npz", allow_pickle=False) for i in range(NCUBE)]
    M = [json.loads((Path(ladder) / f"cube_{i:02d}.json").read_text()) for i in range(NCUBE)]
    REF = [np.load(Path(exports) / f"C613/cube_{i:02d}/dns.npz", allow_pickle=False) for i in range(NCUBE)]
    A = {k: np.stack([z[k] for z in L]).astype(np.float64) for k in
         ("n_cell", "sum_nS2", "sum_nH2", "sum_nH2_ref", "sum_Q2", "sum_TS2", "sum_LS2", "sum_TH2", "sum_LH2", "sum_TQ2")}
    A["hist_NS"] = np.stack([z["hist_NS"] for z in L]); A["hist_NH"] = np.stack([z["hist_NH"] for z in L])
    A["hist_Z"] = np.stack([z["hist_Z"] for z in REF]).astype(np.float64); A["hist_K"] = np.stack([z["hist_K"] for z in REF]).astype(np.float64)
    rc = L[0]["common_radii"]; LK = REF[0]["edges_K"]
    # consistency with the analyse_cube.py exports on all 40 cubes
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    rep = dict(n_cell_exact_all=bool(all(np.array_equal(z["n_cell"], r["n_cell"]) for z, r in zip(L, REF))),
               sum_nH2_max_rel=max(rel(z["sum_nH2_ref"], r["sum_nH2"]) for z, r in zip(L, REF)),
               sum_nT2_max_rel=max(rel(z["sum_TH2"], r["sum_nT2"]) for z, r in zip(L, REF)),
               hist_N_abs_diff_total=int(sum(np.abs(z["hist_NH"].astype(np.int64) - r["hist_N"].astype(np.int64)).sum() for z, r in zip(L, REF))),
               deviatoric_norm_same_as_reference_max_rel=max(rel(z["sum_nH2"], z["sum_nH2_ref"]) for z in L))
    rep["passed"] = bool(rep["n_cell_exact_all"] and rep["sum_nH2_max_rel"] <= 1e-6 and rep["sum_nT2_max_rel"] <= 1e-6 and rep["hist_N_abs_diff_total"] == 0)
    return A, M, rc, LK, rep


def supported(n):
    """n (cubes,): counts of one condition, supported with >= 20000 points in all and >= 2000 points in at least 3 cubes."""
    return bool(n.sum() >= SUP["min_pooled_count"] and (n >= SUP["min_points_per_cube"]).sum() >= SUP["min_cubes"])


def radii(A, cells, md, rc, chunk=250):
    """Admissible (lo, hi) bounds of the radii R_Q, R_T, Rc_S, Rc_H, RN_S and RN_H for multiplicity rows md (draws, cubes)."""
    out = {k: ([], []) for k in ("R_Q", "R_T", "Rc_S", "Rc_H", "RN_S", "RN_H")}
    sums = {k: A[k][:, cells].sum(1) for k in ("sum_nS2", "sum_nH2", "sum_Q2", "sum_TS2", "sum_LS2", "sum_TH2", "sum_LH2", "sum_TQ2")}
    hS = A["hist_NS"][:, cells].sum(1).astype(np.float64); hH = A["hist_NH"][:, cells].sum(1).astype(np.float64)
    for s in range(0, len(md), chunk):
        m = md[s:s + chunk]; g = {k: m @ v for k, v in sums.items()}
        with np.errstate(invalid="ignore", divide="ignore"):
            curves = dict(R_Q=(1 - g["sum_TQ2"] / g["sum_Q2"][:, None], .7, True), R_T=(1 - g["sum_TH2"] / g["sum_nH2"][:, None], .7, True),
                          Rc_S=(g["sum_TS2"] / (g["sum_TS2"] + g["sum_LS2"]), .5, False), Rc_H=(g["sum_TH2"] / (g["sum_TH2"] + g["sum_LH2"]), .5, False),
                          RN_S=(10 ** hq(np.tensordot(m, hS, axes=(1, 0)), LE, .5), .5, False), RN_H=(10 ** hq(np.tensordot(m, hH, axes=(1, 0)), LE, .5), .5, False))
        for k, (y, thr, up) in curves.items():
            lo, hi = radius_curves(rc, y, thr, up); out[k][0].append(lo); out[k][1].append(hi)
    return {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in out.items()}


def point(b):
    lo, hi = float(b[0][0]), float(b[1][0]); return lo if lo == hi else [lo, hi]


def excl(iv, lo_edge, hi_edge):
    """+1 if the interval lies entirely above hi_edge, -1 if entirely below lo_edge, 0 otherwise."""
    if iv[0] is None: return 0
    if iv[0] > hi_edge: return 1
    if iv[1] is not None and iv[1] != INF and iv[1] < lo_edge: return -1
    return 0


def moments(raw):
    """raw [n, s1, s2, s3, s4] -> (skewness, flatness) from central moments."""
    n, s1, s2, s3, s4 = raw; mu = s1 / n; e2, e3, e4 = s2 / n, s3 / n, s4 / n
    m2 = e2 - mu ** 2; m3 = e3 - 3 * mu * e2 + 2 * mu ** 3; m4 = e4 - 4 * mu * e3 + 6 * mu ** 2 * e2 - 3 * mu ** 4
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def pooled_moments(raws, md):
    """raws (cubes, 5); md (draws, cubes) -> point (skew, flat) and draw arrays."""
    pt = moments(raws.sum(0)); dr = md @ raws; sk, fl = moments(dr.T); return pt, sk, fl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ladder", default="work/same_point"); ap.add_argument("--exports", default="per_cube_exports")
    ap.add_argument("--out", default="work/same_point_C613.json"); a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); A, META, rc, LK, rep = load(a.ladder, a.exports)
    R = dict(replay_all_40=rep, common_radii_eta=rc)
    print("consistency with the analyse_cube.py exports (40 cubes)", rep, flush=True)
    if not rep["passed"]:
        Path(a.out).write_text(json.dumps(jsonable(R), indent=1) + "\n"); raise SystemExit("consistency check failed")
    mult = multiplicities(R1C["seed"], NCUBE, R1C["draws"]); one = np.ones((1, NCUBE))
    ntot = A["n_cell"].sum()
    conds = {"Z_bands": {ZL[z]: [k * NZ + z for k in range(NFK)] for z in range(NZ)},
             "strain_bins": {LAB[b]: SEL_BIN[b].tolist() for b in range(6)},
             "cells": {cname(c): [c] for c in range(NCELL)},
             "unconditional": {"all": list(range(NCELL))}}
    res = {}; draws = {}
    for grp, dct in conds.items():
        res[grp] = {}; draws[grp] = {}
        for name, cells in dct.items():
            n = A["n_cell"][:, cells].sum(1)
            if not supported(n): continue
            pt = radii(A, cells, one, rc); dr = radii(A, cells, mult, rc)
            ent = dict(n=float(n.sum()), volume_fraction=float(n.sum() / ntot),
                       Z_median=float(10 ** hq(A["hist_Z"][:, cells].sum((0, 1)), LK, .5)), K_median=float(10 ** hq(A["hist_K"][:, cells].sum((0, 1)), LK, .5)))
            for k in dr: ent[k] = dict(point=point(pt[k]), ci95=interval(*dr[k]), censored_draw_fraction=float(np.mean(dr[k][0] != dr[k][1])))
            # R1b: paired R_Q - R_T and relative difference
            (lq, hq_), (lt, ht) = dr["R_Q"], dr["R_T"]
            with np.errstate(invalid="ignore", divide="ignore"):
                ent["R_Q_minus_R_T"] = dict(point=(ent["R_Q"]["point"] - ent["R_T"]["point"]) if isinstance(ent["R_Q"]["point"], float) and isinstance(ent["R_T"]["point"], float) else None,
                                            ci95=interval(lq - ht, hq_ - lt))
                ent["R_Q_minus_R_T_relative"] = dict(ci95=interval(lq / ht - 1, np.where(lt > 0, hq_ / lt - 1, INF)))
                # R1c: ratios H/S under both criteria
                for crit, (s_, h_) in (("BP", ("Rc_S", "Rc_H")), ("eventwise", ("RN_S", "RN_H"))):
                    (ls, hs), (lh, hh) = dr[s_], dr[h_]
                    pS, pH = ent[s_]["point"], ent[h_]["point"]
                    ent[f"ratio_H_over_S_{crit}"] = dict(point=(pH / pS) if isinstance(pS, float) and isinstance(pH, float) else None,
                                                         ci95=interval(lh / hs, np.where(ls > 0, hh / ls, INF)))
            res[grp][name] = ent; draws[grp][name] = dr
    # ---------------- R1b decision (strain bins)
    sb = res["strain_bins"]; vol_sep = {+1: 0.0, -1: 0.0}; near = True
    for name, e in sb.items():
        d = excl(e["R_Q_minus_R_T"]["ci95"], 0.0, 0.0)
        if d: vol_sep[d] += e["volume_fraction"]
        iv = e["R_Q_minus_R_T_relative"]["ci95"]; near &= bool(iv[0] is not None and iv[0] >= -0.10 and iv[1] is not None and iv[1] != INF and iv[1] <= 0.10)
    frac_supported = sum(e["volume_fraction"] for e in sb.values())
    if max(vol_sep[+1], vol_sep[-1]) >= 0.5:
        lab = "SEPARATES"; direction = "R_Q > R_T" if vol_sep[+1] >= vol_sep[-1] else "R_Q < R_T"
    elif near: lab, direction = "NEAR-EQUIVALENT", None
    else: lab, direction = "UNRESOLVED", None
    un = res["unconditional"]["all"]
    idq = A["sum_TQ2"].sum((0, 1)) / A["sum_Q2"].sum(); idh = A["sum_TH2"].sum((0, 1)) / A["sum_nH2"].sum()
    R["R1b"] = dict(label=lab, direction=direction, volume_excluding_zero=dict(positive=vol_sep[+1], negative=vol_sep[-1]), supported_volume=frac_supported,
                    unconditional_identity=dict(rho_Q=idq, rho_H=idh, max_abs_diff=float(np.max(np.abs(idq - idh))), max_rel_diff=float(np.max(np.abs(idq - idh) / idh)),
                                                note="exact only on a full periodic field with lap p = 2Q; here the central 120^3 of non-periodic 192^3 crops, eighth-order differences"),
                    unconditional_radii=dict(R_Q=un["R_Q"], R_T=un["R_T"]))
    print("R1b", lab, direction, vol_sep, {k: (round(v["R_Q"]["point"], 2) if isinstance(v["R_Q"]["point"], float) else v["R_Q"]["point"], round(v["R_T"]["point"], 2) if isinstance(v["R_T"]["point"], float) else v["R_T"]["point"], [round(x, 3) if isinstance(x, float) else x for x in v["R_Q_minus_R_T_relative"]["ci95"]]) for k, v in sb.items()}, flush=True)
    # ---------------- R1c: replication gate, slopes, ratios, decision
    def slopes(grp, var, s_key, h_key):
        names = [k for k in res[grp] if isinstance(res[grp][k][s_key]["point"], float) and isinstance(res[grp][k][h_key]["point"], float)]
        x = np.array([res[grp][k][var] for k in names])
        if len(names) < 3: return dict(conditions=names, undefined=True)
        def per(key):
            lo = np.stack([draws[grp][k][key][0] for k in names], 1); hi = np.stack([draws[grp][k][key][1] for k in names], 1)
            ok = np.all(lo == hi, 1) & np.all(np.isfinite(lo), 1)
            return np.array([fit(x, lo[i]) if ok[i] else np.nan for i in range(len(lo))], float), ok
        sS, okS = per(s_key); sH, okH = per(h_key); both = okS & okH
        pS = fit(x, [res[grp][k][s_key]["point"] for k in names]); pH = fit(x, [res[grp][k][h_key]["point"] for k in names])
        dd = np.where(both, sH - sS, np.nan)
        return dict(conditions=names, medians=x.tolist(), slope_S=dict(point=pS, ci95=ci(np.where(both, sS, np.nan))), slope_H=dict(point=pH, ci95=ci(np.where(both, sH, np.nan))),
                    delta=dict(point=pH - pS, ci95=ci(dd)), undefined_draw_fraction=float(1 - both.mean()))
    sl = {}
    for crit, (s_, h_) in (("BP", ("Rc_S", "Rc_H")), ("eventwise", ("RN_S", "RN_H"))):
        sl[crit] = dict(Z=slopes("Z_bands", "Z_median", s_, h_), K=slopes("strain_bins", "K_median", s_, h_))
    gate = sl["BP"]["Z"]; g_hi = gate.get("slope_S", {}).get("ci95", [None, None])[1]
    R1c = dict(replication_gate=dict(slope_ln_Rc_S_vs_ln_Z=gate.get("slope_S"), passed=bool(g_hi is not None and g_hi < 0), minus_gamma_over_4=[-GAMMA4[1], -GAMMA4[0]],
                                     difference_from_minus_gamma_over_4=None if gate.get("slope_S") is None else [gate["slope_S"]["point"] + GAMMA4[0], gate["slope_S"]["point"] + GAMMA4[1]],
                                     eventwise_slope_S=sl["eventwise"]["Z"].get("slope_S")), slopes=sl)
    zb = res["Z_bands"]; dirs = {}; within = True
    for crit in ("BP", "eventwise"):
        v = {+1: 0.0, -1: 0.0}
        for name, e in zb.items():
            d = excl(e[f"ratio_H_over_S_{crit}"]["ci95"], R1C["ratio_band"][0], R1C["ratio_band"][1])
            if d: v[d] += e["volume_fraction"]
            iv = e[f"ratio_H_over_S_{crit}"]["ci95"]; within &= bool(iv[0] is not None and iv[0] >= R1C["ratio_band"][0] and iv[1] is not None and iv[1] != INF and iv[1] <= R1C["ratio_band"][1])
        ratio_dir = +1 if v[+1] >= R1C["volume_fraction_for_ratio"] else (-1 if v[-1] >= R1C["volume_fraction_for_ratio"] else 0)
        dsig = {}
        for ax in ("Z", "K"):
            dl = sl[crit][ax].get("delta"); dsig[ax] = 0 if dl is None else excl(dl["ci95"], 0.0, 0.0)
            iv = dl["ci95"] if dl else [None, None]; within &= bool(iv[0] is not None and iv[0] >= -R1C["exponent_margin"] and iv[1] is not None and iv[1] <= R1C["exponent_margin"])
        dirs[crit] = dict(ratio_volume=v, ratio_direction=ratio_dir, delta_sign=dsig)
    distinct_ratio = dirs["BP"]["ratio_direction"] != 0 and dirs["BP"]["ratio_direction"] == dirs["eventwise"]["ratio_direction"]
    distinct_delta = [ax for ax in ("Z", "K") if dirs["BP"]["delta_sign"][ax] != 0 and dirs["BP"]["delta_sign"][ax] == dirs["eventwise"]["delta_sign"][ax]]
    if not R1c["replication_gate"]["passed"]: lab = "COMPARATOR NOT VALIDATED"
    elif distinct_ratio or distinct_delta: lab = "PRESSURE-DISTINCT"
    elif within: lab = "STRUCTURE-SHARED"
    else: lab = "MIXED/UNRESOLVED"
    R1c.update(label=lab, criteria_directions=dirs, distinct_by_ratio=bool(distinct_ratio), distinct_by_exponent=distinct_delta,
               ratio_direction_meaning="+1: R^H/R^S interval above 1.1 (pressure Hessian sourced over a longer distance); -1: below 0.9")
    R["R1c"] = R1c; R["conditions"] = res
    print("R1c gate", R1c["replication_gate"]["passed"], gate.get("slope_S"), "label", lab, dirs, flush=True)
    for name, e in zb.items():
        print(f"  Z{name:8s} vol={e['volume_fraction']:.3f} Zmed={e['Z_median']:.2f} RcS={e['Rc_S']['point']} RcH={e['Rc_H']['point']} RNS={e['RN_S']['point']} RNH={e['RN_H']['point']} ratioBP={e['ratio_H_over_S_BP']['ci95']} ratioEv={e['ratio_H_over_S_eventwise']['ci95']}", flush=True)
    # ---------------- O2 / O2b: gradient moments
    lon = np.array([m["moments"]["longitudinal"] for m in META]); tra = np.array([m["moments"]["transverse_dUy_dx"] for m in META])
    o2 = {}
    for nm_, raw in (("longitudinal", lon), ("transverse_dUy_dx", tra)):
        (psk, pfl), sk, fl = pooled_moments(raw, mult); per = np.array([moments(r) for r in raw])
        o2[nm_] = dict(pooled=dict(skewness=psk, flatness=pfl, skewness_ci95=ci(sk), flatness_ci95=ci(fl)),
                       per_cube_range=dict(skewness=[float(per[:, 0].min()), float(per[:, 0].max())], flatness=[float(per[:, 1].min()), float(per[:, 1].max())]))
    reg = [json.loads((Path(a.ladder) / f"mlm_regen_cube_{i:02d}.json").read_text()) for i in range(10)]
    m10 = multiplicities(R1C["seed"], 10, R1C["draws"]); o2b = dict(
        regenerated=dict(n_cell_exact=[r["n_cell_exact"] for r in reg], n_cell_abs_diff=[r["n_cell_abs_diff"] for r in reg]))
    o2b["gate_passed"] = bool(all(r["n_cell_exact"] for r in reg))
    for nm_ in ("longitudinal", "transverse_dUy_dx"):
        rd = lon[:10] if nm_ == "longitudinal" else tra[:10]; rm = np.array([r["moments"][nm_] for r in reg])
        (dsk, dfl), dsk_d, dfl_d = pooled_moments(rd, m10); (msk, mfl), msk_d, mfl_d = pooled_moments(rm, m10)
        o2b[nm_] = dict(dns_10=dict(skewness=dsk, flatness=dfl, skewness_ci95=ci(dsk_d), flatness_ci95=ci(dfl_d)),
                        mlm_10=dict(skewness=msk, flatness=mfl, skewness_ci95=ci(msk_d), flatness_ci95=ci(mfl_d)),
                        mlm_per_cube=[list(moments(r)) for r in rm], dns_per_cube=[list(moments(r)) for r in rd],
                        difference_mlm_minus_dns=dict(skewness=msk - dsk, skewness_ci95=ci(msk_d - dsk_d), flatness=mfl - dfl, flatness_ci95=ci(mfl_d - dfl_d)))
    R["O2"] = o2; R["O2b"] = o2b
    print("O2", {k: {kk: round(vv, 3) for kk, vv in v["pooled"].items() if not isinstance(vv, list)} for k, v in o2.items()}, flush=True)
    print("O2b gate", o2b["gate_passed"], {k: (round(o2b[k]["dns_10"]["skewness"], 3), round(o2b[k]["mlm_10"]["skewness"], 3), round(o2b[k]["dns_10"]["flatness"], 2), round(o2b[k]["mlm_10"]["flatness"], 2)) for k in ("longitudinal", "transverse_dUy_dx")}, flush=True)
    R["runtime_s"] = time.time() - t0
    out = Path(a.out); out.write_text(json.dumps(jsonable(R), indent=1) + "\n"); print("wrote", out, f"{R['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
