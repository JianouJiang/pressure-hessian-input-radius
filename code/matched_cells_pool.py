#!/usr/bin/env python3
"""Matched weak-strain comparison on the 10 x 10 strain x enstrophy grid: pools the exports of matched_cells_export.py
(40 C613 cubes, turbulence and the adopted surrogate; the construction variants on cubes 00-09) with the estimators of
matched_comparison.py (std_contrast, summarise, decide, ...).  Support: the K < 1 cells supported in both fields (>= 20000 points in all
and >= 2000 points in at least 3 cubes).  Primary contrast with its leave-one-cube-out range and its paired change against the 56-cell
primary; D4_B within-cell balance; D1_B construction variants; D2_B intensity-mismatch regression; D5_B Hessian-norm share; D6_B
mean-square radius; S1_B reverse standardisation; S2_B unstandardised contrast; S3_B cellwise contrasts with a sup-t band; S5_B thresholds.
Settings from data/comparisons/matched_cells_parameters.json and matched_parameters.json; the |B_p|-band contrast is carried from the
56-cell comparison (--first-grid).
Usage: OMP_NUM_THREADS=1 python3 code/matched_cells_pool.py --cells work/matched_cells --exports per_cube_exports --out work/matched_cells_C613.json
(the shipped result is data/comparisons/matched_cells_C613.json)"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from matched_comparison import (P as P1, Arm, multiplicities, std_contrast, summarise, decide, interval, radius_curves, hq, ci, jsonable, INF, export_files)

PB_PATH = ROOT / "data/comparisons/matched_cells_parameters.json"
PB = json.loads(PB_PATH.read_text())
E = ["0", "1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "inf"]
NB = 10; WEAK = [ik * NB + iz for ik in range(5) for iz in range(NB)]           # K < 1 candidates (50)
V1_WEAK = np.arange(21)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class LeanArm(Arm):
    """Arm whose per-cell arrays keep only the first `ncells` cells (the weak-strain cells, contiguous from 0), so every cell
    index used here (< ncells) is unchanged; other keys are stacked whole."""
    CELL_KEYS = {"n_cell", "hist_E", "hist_N", "hist_K", "hist_Z", "sum_x2", "sum_x", "sum_b2", "sum_b1", "sum_nT2", "sum_nH2"}

    def __init__(self, files, ncells):
        super().__init__(files); self.ncells = ncells

    def a(self, key):
        if key not in self._c:
            cut = (lambda v: v[:self.ncells]) if key in self.CELL_KEYS else (lambda v: v)
            self._c[key] = np.stack([cut(z[key]) for z in self.z]).astype(np.float64)
        return self._c[key]


def cname(c): return f"K[{E[c // NB]},{E[c // NB + 1]}) x Z[{E[c % NB]},{E[c % NB + 1]})"


def cell_ok(n):
    r = PB["support"]["rule"]; return (n.sum(0) >= r["min_pooled_count"]) & ((n >= r["min_points_per_cube"]).sum(0) >= r["min_cubes"])


def load_arm(cells, arm, cubes):
    files = [Path(cells) / arm / f"cube_{i:02d}.npz" for i in cubes]; recs = []
    for i, f in zip(cubes, files):
        m = json.loads(f.with_suffix(".json").read_text()); rp = m["replay"]
        recs.append(dict(cube=i, passed=rp["passed"], wall_s=m["wall_s"], maxrss_GB=m["maxrss_GB"], worst=dict((k, v) for k, v in rp.items() if k.endswith(("fraction", "max_rel")))))
    return LeanArm(files, len(WEAK)), recs


def contrast_bounds(res):
    return res["loD"] - res["hiM"], res["hiD"] - res["loM"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", default="work/matched_cells", help="exports of matched_cells_export.py: <cells>/<arm>/cube_XX.npz")
    ap.add_argument("--exports", default="per_cube_exports"); ap.add_argument("--first-grid", default=str(ROOT / "data/comparisons/matched_C613.json"))
    ap.add_argument("--out", default="work/matched_cells_C613.json"); args = ap.parse_args(); Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, recD = load_arm(args.cells, "dns", range(40)); M, recM = load_arm(args.cells, "mlm", range(40))
    V = {"mlm": LeanArm(M.files[:10], len(WEAK))}; recV = {}
    for v in ("mlm_gen4", "mlm_tau0p3", "mlm_tau1p2"): V[v], recV[v] = load_arm(args.cells, v, range(10))
    recs = recD + recM + sum(recV.values(), [])
    gate = dict(tasks=len(recs), all_passed=all(r["passed"] for r in recs),
                worst=dict((k, max(r["worst"][k] for r in recs)) for k in recs[0]["worst"]), max_wall_s=max(r["wall_s"] for r in recs), max_rss_GB=max(r["maxrss_GB"] for r in recs))
    R = dict(replay_gate=gate, common_radii_eta=D.rc)
    print("gate", gate, flush=True)
    if not gate["all_passed"]:
        Path(args.out).write_text(json.dumps(jsonable(R), indent=1) + "\n"); raise SystemExit("the exports are not consistent with the analyse_cube.py exports; not pooled")
    pr = PB["primary"]; mult = multiplicities(pr["seed"], D.nc, pr["draws"])
    okD = cell_ok(D.a("n_cell")); okM = cell_ok(M.a("n_cell")); S = [c for c in WEAK if okD[c] and okM[c]]
    nWD = D.a("n_cell")[:, WEAK].sum(); nWM = M.a("n_cell")[:, WEAK].sum()
    cov = float(D.a("n_cell")[:, S].sum() / nWD)
    R["support"] = dict(cells=[cname(c) for c in S], n_cells=len(S), dns_volume_fraction=cov, mlm_volume_fraction=float(M.a("n_cell")[:, S].sum() / nWM),
                        partial_support=bool(cov < PB["support"]["partial_support_below"]),
                        excluded=[dict(cell=cname(c), n_dns=float(D.a("n_cell")[:, c].sum()), n_mlm=float(M.a("n_cell")[:, c].sum())) for c in WEAK if c not in S and (D.a("n_cell")[:, c].sum() + M.a("n_cell")[:, c].sum()) > 0],
                        dns_composition=dict(zip([cname(c) for c in S], (D.a("n_cell")[:, S].sum(0) / D.a("n_cell")[:, S].sum()).tolist())),
                        mlm_composition=dict(zip([cname(c) for c in S], (M.a("n_cell")[:, S].sum(0) / M.a("n_cell")[:, S].sum()).tolist())))
    print("support", len(S), "cells, DNS K<1 coverage", round(cov, 4), flush=True)
    # ---- primary
    PRIM = std_contrast(D, M, S, mult, chunk=25); prim = summarise(PRIM); prim["decision"] = decide(prim["delta"], prim["delta_ci95"], pr["threshold_eta"])
    loo = []
    for i in range(D.nc):
        m1 = np.ones((1, D.nc)); m1[0, i] = 0; rr = std_contrast(D, M, S, m1, chunk=1)
        loo.append(rr["loD"][0] - rr["hiM"][0] if rr["loD"][0] == rr["hiD"][0] and rr["loM"][0] == rr["hiM"][0] else None)
    lv = [x for x in loo if x is not None]; prim["loo_range"] = [float(min(lv)), float(max(lv))] if lv else None; prim["loo"] = loo
    prim["sign_depends_on_single_cube"] = bool(lv and (min(lv) <= 0 < max(lv)) and isinstance(prim["delta"], float) and prim["delta"] > 0)
    # paired change against the 56-cell primary of matched_comparison.py (same multiplicities)
    D1 = LeanArm(export_files(args.exports, "dns", range(40)), len(V1_WEAK)); M1 = LeanArm(export_files(args.exports, "mlm", range(40)), len(V1_WEAK))
    S1 = np.array(P1["cells"]["support_weak_cells_from_counts"]); PV1 = std_contrast(D1, M1, S1, mult, chunk=25); v1 = summarise(PV1)
    bl, bh = contrast_bounds(PRIM); vl, vh = contrast_bounds(PV1)
    prim["change_vs_v1"] = dict(v1_delta=v1["delta"], v1_delta_ci95=v1["delta_ci95"],
                                point=(prim["delta"] - v1["delta"]) if isinstance(prim["delta"], float) and isinstance(v1["delta"], float) else None, ci95=interval(bl - vh, bh - vl))
    R["primary"] = prim; print("PRIMARY_B", prim["decision"], prim["delta"], prim["delta_ci95"], prim["R_D"], prim["R_Mstar"], "change", prim["change_vs_v1"]["point"], prim["change_vs_v1"]["ci95"], flush=True)
    # ---- D4_B within-cell balance
    p4 = PB["diagnostics"]["D4_B"]; LK = D.LK
    def balance(Da, Ma, cells):
        wD = Da.a("n_cell")[:, cells].sum(0) / Da.a("n_cell")[:, cells].sum()
        mk = (hq(Da.a("hist_K")[:, cells].sum(0), LK, .5), hq(Ma.a("hist_K")[:, cells].sum(0), LK, .5)); mz = (hq(Da.a("hist_Z")[:, cells].sum(0), LK, .5), hq(Ma.a("hist_Z")[:, cells].sum(0), LK, .5))
        return wD, mk, mz
    wD, (muKD, muKM), (muZD, muZM) = balance(D, M, S)
    flags = [cname(c) for k, c in enumerate(S) if wD[k] >= p4["flag_weight"] and (abs(muKD[k] - muKM[k]) > p4["flag_decades"] or abs(muZD[k] - muZM[k]) > p4["flag_decades"])]
    fac = float(np.exp(np.sum(wD * np.log(10) * (p4["beta_K"] * (muKD - muKM) + p4["beta_Z"] * (muZD - muZM)))))
    w1, (k1D, k1M), (z1D, z1M) = balance(D1, M1, S1)
    d4 = dict(cells={cname(c): dict(weight_dns=float(wD[k]), mu_log10K=[float(muKD[k]), float(muKM[k])], mu_log10Z=[float(muZD[k]), float(muZM[k])]) for k, c in enumerate(S)},
              flagged_cells=flags, flagged=bool(flags), adjustment_factor_on_Rmstar=fac,
              imbalance=dict(stageB=dict(log10K=float(np.sum(wD * np.abs(muKD - muKM))), log10Z=float(np.sum(wD * np.abs(muZD - muZM)))),
                             v1=dict(log10K=float(np.sum(w1 * np.abs(k1D - k1M))), log10Z=float(np.sum(w1 * np.abs(z1D - z1M))))))
    if isinstance(prim["R_D"], float) and isinstance(prim["R_Mstar"], float):
        d4["delta_adj"] = prim["R_D"] - prim["R_Mstar"] * fac
        hKD = D.a("hist_K")[:, S]; hKM = M.a("hist_K")[:, S]; hZD = D.a("hist_Z")[:, S]; hZM = M.a("hist_Z")[:, S]; nD_ = D.a("n_cell")[:, S]; adj = []
        for s0 in range(0, len(mult), 200):
            md = mult[s0:s0 + 200]; w_ = md @ nD_; w_ = w_ / w_.sum(1, keepdims=True)
            adj.append(np.exp(np.sum(w_ * np.log(10) * (p4["beta_K"] * (hq(np.tensordot(md, hKD, axes=(1, 0)), LK, .5) - hq(np.tensordot(md, hKM, axes=(1, 0)), LK, .5))
                                                         + p4["beta_Z"] * (hq(np.tensordot(md, hZD, axes=(1, 0)), LK, .5) - hq(np.tensordot(md, hZM, axes=(1, 0)), LK, .5))), axis=1)))
        adj = np.concatenate(adj); d4["delta_adj_ci95"] = ci(PRIM["loD"] - PRIM["hiM"] * adj)
    R["D4_B"] = d4; print("D4_B flagged", flags, "imbalance", d4["imbalance"], "adj", d4.get("delta_adj"), d4.get("delta_adj_ci95"), flush=True)
    # ---- D1_B constructions (cubes 00-09)
    p1 = PB["diagnostics"]["D1_B"]; mult10 = multiplicities(p1["seed"], 10, p1["draws"]); D10 = LeanArm(D.files[:10], len(WEAK)); d1 = dict(constructions={})
    for tag, Mv in V.items():
        oD = cell_ok(D10.a("n_cell")); oM = cell_ok(Mv.a("n_cell")); S10 = [c for c in WEAK if oD[c] and oM[c]]
        s = summarise(std_contrast(D10, Mv, S10, mult10, chunk=25)); s.pop("median_curve_D"); s.pop("median_curve_Mstar"); s["support"] = [cname(c) for c in S10]
        s["dns_volume_fraction"] = float(D10.a("n_cell")[:, S10].sum() / D10.a("n_cell")[:, WEAK].sum()); d1["constructions"][tag] = s
    pts = {k: v["delta"] for k, v in d1["constructions"].items()}
    d1["passed"] = bool(all(isinstance(x, float) and x > 0 for x in pts.values()) and all(x >= 0.5 * pts["mlm"] for x in pts.values()))
    R["D1_B"] = d1; print("D1_B", {k: round(v, 3) if isinstance(v, float) else v for k, v in pts.items()}, d1["passed"], flush=True)
    # ---- D2_B intensity mismatch
    p2 = PB["diagnostics"]["D2_B"]; rows = []
    for i in range(D.nc):
        nD = D.a("n_cell")[i]; nM = M.a("n_cell")[i]; Si = [c for c in S if nD[c] >= p2["min_points_per_cell_per_cube"] and nM[c] >= p2["min_points_per_cell_per_cube"]]
        cv = nD[Si].sum() / max(nD[WEAK].sum(), 1)
        row = dict(cube=i, cells=len(Si), coverage=float(cv), g=M.meta[i]["gradvar_over_parent"], r=M.meta[i]["mean_K_over_documented"] / D.meta[i]["mean_K_over_documented"])
        if cv < p2["min_cube_coverage_of_dns_weak_volume"] or not Si: row["excluded"] = "coverage"; rows.append(row); continue
        m1 = np.zeros((1, D.nc)); m1[0, i] = 1; rr = std_contrast(D, M, Si, m1, chunk=1)
        if rr["loD"][0] != rr["hiD"][0] or rr["loM"][0] != rr["hiM"][0] or np.isnan(rr["loD"][0]) or np.isnan(rr["loM"][0]): row["excluded"] = "censored"; rows.append(row); continue
        row.update(R_D=float(rr["loD"][0]), R_Mstar=float(rr["loM"][0]), delta=float(rr["loD"][0] - rr["loM"][0])); rows.append(row)
    inc = [r_ for r_ in rows if "delta" in r_]; y = np.array([r_["delta"] for r_ in inc]); d2 = dict(per_cube=rows, n_included=len(inc), n_excluded=len(rows) - len(inc))
    rng2 = np.random.default_rng(p2["seed"])
    if len(inc) >= 3:
        for cov_name, xs in (("ln_gradvar_over_parent", np.log([r_["g"] for r_ in inc])), ("ln_meanK_ratio", np.log([r_["r"] for r_ in inc]))):
            X = np.c_[np.ones(len(xs)), xs]; coef = np.linalg.lstsq(X, y, rcond=None)[0]; bs = []
            for _ in range(p2["draws"]):
                ix = rng2.integers(0, len(y), len(y))
                if np.ptp(xs[ix]) == 0: continue
                bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
            bs = np.array(bs); d2[cov_name] = dict(intercept=float(coef[0]), intercept_ci95=ci(bs[:, 0]), slope=float(coef[1]), slope_ci95=ci(bs[:, 1]), draws=len(bs))
        ia = [d2[k]["intercept_ci95"] for k in ("ln_gradvar_over_parent", "ln_meanK_ratio")]; sl_ = [d2[k]["slope_ci95"] for k in ("ln_gradvar_over_parent", "ln_meanK_ratio")]
        d2["passed"] = bool(all(c[0] > 0 for c in ia)); d2["explained_by_mismatch"] = bool(any((c[0] <= 0 <= c[1]) and not (s[0] <= 0 <= s[1]) for c, s in zip(ia, sl_)))
        d2["label"] = "passes" if d2["passed"] else ("explained by the intensity mismatch" if d2["explained_by_mismatch"] else "inconclusive")
    else: d2["label"] = "not estimable (fewer than 3 included cubes)"
    d2["mean_per_cube_delta"] = float(y.mean()) if len(y) else None; R["D2_B"] = d2; print("D2_B", d2["label"], d2["n_included"], {k: (d2[k]["intercept"], d2[k]["intercept_ci95"]) for k in ("ln_gradvar_over_parent", "ln_meanK_ratio") if k in d2}, flush=True)
    # ---- D5_B norm versus orientation
    rpN = std_contrast(D, M, S, mult, key="hist_N", chunk=25); d5 = dict(R_N_med=summarise(rpN))
    dE = PRIM["loD"] - PRIM["loM"]; dN = rpN["loD"] - rpN["loM"]; obs = (PRIM["loD"] == PRIM["hiD"]) & (PRIM["loM"] == PRIM["hiM"]) & (rpN["loD"] == rpN["hiD"]) & (rpN["loM"] == rpN["hiM"])
    with np.errstate(divide="ignore", invalid="ignore"): ratio = np.where(obs & (dE != 0), dN / dE, np.nan)
    d5["ratio_point"] = (d5["R_N_med"]["delta"] / prim["delta"]) if isinstance(prim["delta"], float) and isinstance(d5["R_N_med"]["delta"], float) and prim["delta"] != 0 else None
    d5["ratio_ci95"] = ci(ratio); d5["ratio_defined_fraction"] = float(np.mean(np.isfinite(ratio))); rb = PB["diagnostics"]["D5_B"]["ratio_band"]; c5 = d5["ratio_ci95"]
    d5["label"] = ("carried by persistence of the Hessian norm" if c5[0] is not None and rb[0] <= c5[0] and c5[1] <= rb[1] else ("strain-Hessian alignment contributes" if c5[1] is not None and c5[1] < rb[0] else "unresolved"))
    d5["read"] = prim["decision"] in ("PERSISTS", "REDUCED"); D._c.pop("hist_N", None); M._c.pop("hist_N", None); R["D5_B"] = d5; print("D5_B", d5["R_N_med"]["delta"], d5["R_N_med"]["delta_ci95"], d5["ratio_ci95"], d5["label"], flush=True)
    # ---- D6_B mean-square radius
    def rs_curves(md):
        x2 = np.tensordot(md, D.a("sum_x2")[:, S], axes=(1, 0)); b2 = md @ D.a("sum_b2")[:, S]; n_ = md @ D.a("n_cell")[:, S]
        x2m = np.tensordot(md, M.a("sum_x2")[:, S], axes=(1, 0)); b2m = md @ M.a("sum_b2")[:, S]; nm = md @ M.a("n_cell")[:, S]; w_ = n_ / n_.sum(1, keepdims=True)
        FD = 1 - x2.sum(1) / b2.sum(1)[:, None]; FM = 1 - (w_[:, :, None] * x2m / nm[:, :, None]).sum(1) / (w_ * b2m / nm).sum(1)[:, None]; return FD, FM
    thr6 = PB["diagnostics"]["D6_B"]["threshold"]; FD1, FM1 = rs_curves(np.ones((1, D.nc))); FDd, FMd = rs_curves(mult)
    pD_ = radius_curves(D.rc, FD1, thr6, True); pM_ = radius_curves(D.rc, FM1, thr6, True); lD, hD_ = radius_curves(D.rc, FDd, thr6, True); lM, hM_ = radius_curves(D.rc, FMd, thr6, True)
    rs = summarise(dict(pD=(float(pD_[0][0]), float(pD_[1][0])), pM=(float(pM_[0][0]), float(pM_[1][0])), loD=lD, hiD=hD_, loM=lM, hiM=hM_, median_curve_D=FD1[0], median_curve_M=FM1[0]))
    with np.errstate(divide="ignore", invalid="ignore"): rel = (lD - lM) / lD
    rs["relative_delta"] = (rs["delta"] / rs["R_D"]) if isinstance(rs["delta"], float) and isinstance(rs["R_D"], float) else None; rs["relative_delta_ci95"] = ci(rel)
    b6 = json.loads(Path(args.first_grid).read_text())["D6"]["band_standardised"]; bst = [b6["delta"], b6["delta_ci95"]]
    both0 = (rs["relative_delta_ci95"][0] is not None and rs["relative_delta_ci95"][0] <= 0 <= rs["relative_delta_ci95"][1]) and (bst[1][0] <= 0 <= bst[1][1])
    R["D6_B"] = dict(R_s=rs, band_standardised_from_v1=bst, label=(P1["diagnostics"]["D6"]["label_if_both_include_zero"] if (both0 and prim["decision"] in ("PERSISTS", "REDUCED")) else None))
    print("D6_B", rs["delta"], rs["delta_ci95"], rs["relative_delta_ci95"], flush=True)
    # ---- secondary
    sec = {}; s1 = summarise(std_contrast(D, M, S, mult, reverse=True, chunk=25)); s1.pop("median_curve_D"); s1.pop("median_curve_Mstar"); sec["S1_B_reverse"] = s1
    def raw_contrast(cells, md):
        hD = D.a("hist_E")[:, cells].sum(1); hM = M.a("hist_E")[:, cells].sum(1)
        return 10 ** hq(np.tensordot(md, hD, axes=(1, 0)), D.LE, .5), 10 ** hq(np.tensordot(md, hM, axes=(1, 0)), D.LE, .5)
    def raw_summary(cells):
        x1, y1 = raw_contrast(cells, np.ones((1, D.nc))); p1_ = radius_curves(D.rc, x1, .5); q1 = radius_curves(D.rc, y1, .5); pdd, qdd = [], []
        for s0 in range(0, len(mult), 250):
            xd, yd = raw_contrast(cells, mult[s0:s0 + 250]); pdd.append(radius_curves(D.rc, xd, .5)); qdd.append(radius_curves(D.rc, yd, .5))
        pdd = (np.concatenate([a for a, _ in pdd]), np.concatenate([b for _, b in pdd])); qdd = (np.concatenate([a for a, _ in qdd]), np.concatenate([b for _, b in qdd]))
        s = summarise(dict(pD=(float(p1_[0][0]), float(p1_[1][0])), pM=(float(q1[0][0]), float(q1[1][0])), loD=pdd[0], hiD=pdd[1], loM=qdd[0], hiM=qdd[1], median_curve_D=x1[0], median_curve_M=y1[0]))
        s.pop("median_curve_D"); s.pop("median_curve_Mstar"); return s, pdd, qdd
    raw, ad_, cd_ = raw_summary(S)
    share_d = ((ad_[0] - cd_[0]) - (PRIM["loD"] - PRIM["loM"])) / (ad_[0] - cd_[0])
    raw["composition_share"] = ((raw["delta"] - prim["delta"]) / raw["delta"]) if isinstance(raw["delta"], float) and isinstance(prim["delta"], float) else None
    raw["composition_share_ci95"] = ci(share_d); sec["S2_B_unstandardised"] = raw
    cellres = {}; dmat = []
    for c in S:
        s, pdd, qdd = raw_summary([c]); cellres[cname(c)] = s
        dmat.append(None if (s["censored_draw_fraction"] > 0 or isinstance(s["delta"], list)) else pdd[0] - qdd[0])
    okc = [k for k, v in enumerate(dmat) if v is not None]
    if okc:
        Dm = np.stack([dmat[k] for k in okc], 1); mu = np.nanmean(Dm, 0); sd = np.nanstd(Dm, 0); crit = float(np.nanpercentile(np.nanmax(np.abs(Dm - mu) / sd, 1), 95))
        for j, k in enumerate(okc): nm_ = cname(S[k]); cellres[nm_]["supt_band"] = [cellres[nm_]["delta"] - crit * sd[j], cellres[nm_]["delta"] + crit * sd[j]]
        sec["S3_B_supt_critical"] = crit
    sec["S3_B_cells"] = cellres
    sec["S3_B_sign_count"] = dict(positive=sum(1 for v in cellres.values() if isinstance(v["delta"], float) and v["delta"] > 0), total=len(cellres),
                                  resolved_positive=sum(1 for v in cellres.values() if v["delta_ci95"][0] is not None and v["delta_ci95"][0] > 0),
                                  resolved_negative=sum(1 for v in cellres.values() if v["delta_ci95"][1] not in (None, INF) and v["delta_ci95"][1] < 0))
    sec["S5_B_lambda"] = {}
    for l in P1["secondary"]["S5"]["lambda"]:
        s = summarise(std_contrast(D, M, S, mult, lam=l, chunk=25)); s.pop("median_curve_D"); s.pop("median_curve_Mstar"); sec["S5_B_lambda"][str(l)] = s
    R["secondary"] = sec; print("S2_B raw", raw["delta"], raw["delta_ci95"], "share", raw["composition_share"], "S1_B", s1["delta"], s1["delta_ci95"], "S3_B signs", sec["S3_B_sign_count"], flush=True)
    R["runtime_s"] = time.time() - t0
    out = Path(args.out); out.write_text(json.dumps(jsonable(R), indent=1) + "\n"); print("wrote", out, f"{R['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
