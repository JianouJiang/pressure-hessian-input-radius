#!/usr/bin/env python3
r"""Matched comparison of turbulence (DNS) and the minimal-Lagrangian-map surrogate (MLM) at weak strain, on the 56 strain x
enstrophy cells of analyse_cube.py, from the per-cube exports of analyse_cube.py (layout of the release archive per_cube_exports/).
Primary contrast Delta_std = R_med^DNS(S) - R_med^MLM*(S) on the weak-strain support S (cells with K < 1 supported in both fields, listed in
the parameters): the surrogate's cell mixture is reweighted to the turbulence's (K, Z) composition in every bootstrap draw, R_med is the
first 1/2-crossing of the median relative remainder, censored radii keep admissible bounds (0, r_1) or (r_max, inf), and intervals are 95 %
percentiles of admissible bounds over 2000 between-cube draws (seed 26092401).  Decision: REVERSED / PERSISTS / REDUCED / EXPLAINED /
UNRESOLVED against the threshold 0.95 eta.  Then:
  D1 construction variants of the surrogate (ten cubes); D2 per-cube regression on the surrogate's intensity mismatch; D3 unconditional
  spectral match of the Hessian-norm localisation; D4 within-cell balance of K and Z and the first-order adjusted contrast; D5 norm
  against orientation (median Hessian-norm radius) and the interference of the ball interiors; D6 mean-square radius and |B_p|-band
  standardisation; S1 reverse standardisation; S2 unstandardised contrast and composition share; S3 cellwise contrasts with a sup-t band;
  S4 other strain bins; S5 thresholds 1/4 and 3/4; S6 conditional RMS of B_p; A/A calibration on random halves of the turbulence cubes;
  R1a the four radii R_med, R_N,med, R_s(0.7), R_T(0.7) and their exponents for both fields; O1 signed budget <B_ext(R)|c>/RMS(B_p|c).
A replay check first reproduces the published weak-bin radii of data/pooled/ensemble_C613.json and the ten-cube contrasts of
data/pooled/surrogate_*.json.  Settings, seeds and thresholds are read from data/comparisons/matched_parameters.json.
Histogram quantiles of reweighted mixtures use fractional weights (comparison_stats.hq).
Usage: OMP_NUM_THREADS=1 python3 code/matched_comparison.py --exports per_cube_exports [--skip-aa] --out work/matched_C613.json
(the shipped result is data/comparisons/matched_C613.json)"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from cube_base import crossing, cval, fit
from analyse_cube import NFK, NZ, NCELL, COARSE_K, COARSE_Z
from comparison_stats import (hq, ci, s_cross, multiplicities, bounds, radius_curves, interval, jsonable, cname, INF, LAB, FINE, ZL, BAND,
                              cellK, cellZ, SEL_BIN, TAU3)

PARAMS = ROOT / "data/comparisons/matched_parameters.json"
P = json.loads(PARAMS.read_text())
EXPORT = {"dns": "dns", "mlm": "mlm", "mlm_gen4": "mlm_generations4", "mlm_tau0p3": "mlm_displacement0p3", "mlm_tau1p2": "mlm_displacement1p2"}
SURROGATE = {"mlm": "adopted", "mlm_gen4": "generations4", "mlm_tau0p3": "displacement0p3", "mlm_tau1p2": "displacement1p2"}


def export_files(exports, arm, cubes):
    """analyse_cube.py exports in the layout of the release archive: <exports>/C613/cube_XX/<field>.npz (with the .json record beside)."""
    return [Path(exports) / f"C613/cube_{i:02d}/{EXPORT[arm]}.npz" for i in cubes]


class Arm:
    """Per-cube arrays of one export family (lazy, float64)."""
    def __init__(self, files):
        self.files = [str(f) for f in files]; self.z = [np.load(f, allow_pickle=False) for f in files]
        self.meta = [json.loads(Path(f).with_suffix(".json").read_text()) for f in files]; self.nc = len(files); self._c = {}
        self.rc = self.z[0]["common_radii"]; self.LE = self.z[0]["edges_E"]; self.LK = self.z[0]["edges_K"]; self.LEC = self.z[0]["edges_Ec"]; self.SG = self.z[0]["s_grid"]

    def a(self, key):
        if key not in self._c: self._c[key] = np.stack([z[key] for z in self.z]).astype(np.float64)
        return self._c[key]


def std_contrast(D, M, cells, mult, key="hist_E", lam=0.5, chunk=100, reverse=False, extra=None):
    """Delta = R^D - R^{M*} (DNS own composition on `cells`; MLM mixture reweighted to the DNS composition in each draw).
    reverse=True: DNS reweighted to the MLM composition (S1).  Returns point bounds and per-draw bounds of both radii."""
    hD = D.a(key)[:, cells]; hM = M.a(key)[:, cells]; nD = D.a("n_cell")[:, cells]; nM = M.a("n_cell")[:, cells]; r = D.rc; LE = D.LE
    def curves(md):
        HD = np.tensordot(md, hD, axes=(1, 0)); HM = np.tensordot(md, hM, axes=(1, 0)); ND = md @ nD; NM = md @ nM
        with np.errstate(invalid="ignore", divide="ignore"):
            if not reverse:
                w = ND / ND.sum(1, keepdims=True); cD = HD.sum(1); cM = (w[:, :, None, None] * HM / NM[:, :, None, None]).sum(1); bad = (NM == 0).any(1)
            else:
                w = NM / NM.sum(1, keepdims=True); cM = HM.sum(1); cD = (w[:, :, None, None] * HD / ND[:, :, None, None]).sum(1); bad = (ND == 0).any(1)
        mD = 10 ** hq(cD, LE, .5); mM = 10 ** hq(cM, LE, .5)                                    # median curves; lam is the crossing threshold
        mD[bad] = np.nan; mM[bad] = np.nan
        return mD, mM
    one = np.ones((1, D.nc)); mD1, mM1 = curves(one)
    pD = radius_curves(r, mD1, lam); pM = radius_curves(r, mM1, lam)
    loD, hiD, loM, hiM = [], [], [], []
    for s in range(0, len(mult), chunk):
        mD, mM = curves(mult[s:s + chunk]); a, b = radius_curves(r, mD, lam); c, d = radius_curves(r, mM, lam)
        loD.append(a); hiD.append(b); loM.append(c); hiM.append(d)
    loD, hiD, loM, hiM = map(np.concatenate, (loD, hiD, loM, hiM))
    return dict(pD=(float(pD[0][0]), float(pD[1][0])), pM=(float(pM[0][0]), float(pM[1][0])), loD=loD, hiD=hiD, loM=loM, hiM=hiM,
                median_curve_D=mD1[0], median_curve_M=mM1[0])


def summarise(res, label=""):
    """Point, interval (admissible bounds), fraction positive, undefined fraction, for R^D, R^M* and Delta."""
    pD, pM = res["pD"], res["pM"]; loD, hiD, loM, hiM = res["loD"], res["hiD"], res["loM"], res["hiM"]
    dlo = loD - hiM; dhi = hiD - loM; undefined = np.isnan(loD) | np.isnan(loM)
    point = (pD[0] - pM[1], pD[1] - pM[0])
    out = dict(R_D=pD[0] if pD[0] == pD[1] else list(pD), R_D_ci95=interval(loD, hiD), R_Mstar=pM[0] if pM[0] == pM[1] else list(pM), R_Mstar_ci95=interval(loM, hiM),
               delta=(point[0] if point[0] == point[1] else list(point)), delta_ci95=interval(dlo, dhi),
               frac_positive=float(np.mean(dlo[~undefined] > 0)) if (~undefined).any() else None, frac_negative=float(np.mean(dhi[~undefined] < 0)) if (~undefined).any() else None,
               undefined_draw_fraction=float(undefined.mean()), censored_draw_fraction=float(np.mean((loD != hiD) | (loM != hiM))),
               median_curve_D=res["median_curve_D"], median_curve_Mstar=res["median_curve_M"])
    return out


def decide(point, lo_hi, thr):
    lo, hi = lo_hi
    if isinstance(point, list): return "CENSORED_POINT"
    if hi is not None and hi < 0: return "REVERSED"
    if lo is not None and lo > 0: return "PERSISTS" if point >= thr else "REDUCED"
    if hi is not None and hi != INF and hi < thr: return "EXPLAINED"
    return "UNRESOLVED"


def cell_ok(n):
    r = P["cells"]["support_rule"]; return (n.sum(0) >= r["min_pooled_count"]) & ((n >= r["min_points_per_cube"]).sum(0) >= r["min_cubes"])


def replay_gate(D, M, variants):
    rp = P["replay_gate"]; out = dict(seed=rp["seed"], draws=rp["draws"], checks=[])
    def weakbin(Dx, Mx, nc):
        mult = multiplicities(rp["seed"], nc, rp["draws"]); sel = SEL_BIN[0]; r = Dx.rc; LE = Dx.LE
        res = {}
        for name, A in (("dns", Dx), ("mlm", Mx)):
            h = A.a("hist_E")[:, sel].sum(1); n = A.a("n_cell")[:, sel].sum(1)
            pt = cval(crossing(r, 10 ** hq(h.sum(0), LE, .5), .5))
            dr = np.tensordot(mult, h, axes=(1, 0)); md = 10 ** hq(dr, LE, .5)
            dd = np.array([cval(crossing(r, m_, .5)) for m_ in md]); dd = np.where((mult @ n) == 0, np.nan, dd)
            res[name] = (pt, dd)
        return res["dns"][0], ci(res["dns"][1]), res["mlm"][0], ci(res["mlm"][1]), res["dns"][0] - res["mlm"][0], ci(res["dns"][1] - res["mlm"][1])
    dpt, dci, mpt, mci, cpt, cci = weakbin(D, M, D.nc)
    pub = rp["published"]
    for name, got, want in (("dns_weak", [dpt] + dci, pub["dns_weak"]), ("mlm_weak", [mpt] + mci, pub["mlm_weak"]), ("contrast", [cpt] + cci, pub["contrast"])):
        out["checks"].append(dict(name=name, got=got, published=want, max_abs_diff=float(np.max(np.abs(np.array(got) - np.array(want)))), passed=bool(np.max(np.abs(np.array(got) - np.array(want))) <= rp["tolerance_eta"])))
    D10 = Arm(D.files[:10])
    for tag, Mv in variants.items():
        _, _, _, _, cpt, cci = weakbin(D10, Mv, 10)
        rep = json.loads((ROOT / f"data/pooled/surrogate_{SURROGATE[tag]}.json").read_text())["mlm"]["bins"][0]["dns_minus_gauss"]
        want = [rep["point"]] + rep["ci95"]; diffs = [abs(cpt - want[0]), abs(cci[0] - want[1]), abs(cci[1] - want[2])]
        out["checks"].append(dict(name=f"ten_cube_{tag}", got=[cpt] + cci, published=want, published_rounded=pub["ten_cube_contrasts"][tag], max_abs_diff=float(max(diffs)), passed=bool(max(diffs) <= rp["tolerance_eta"])))
    out["passed"] = all(c["passed"] for c in out["checks"]); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exports", default="per_cube_exports"); ap.add_argument("--skip-aa", action="store_true")
    ap.add_argument("--out", default="work/matched_C613.json"); a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = Arm(export_files(a.exports, "dns", range(40)))
    M = Arm(export_files(a.exports, "mlm", range(40)))
    V = {"mlm": Arm(export_files(a.exports, "mlm", range(10)))}
    for v in ("mlm_gen4", "mlm_tau0p3", "mlm_tau1p2"): V[v] = Arm(export_files(a.exports, v, range(10)))
    R = dict(common_radii_eta=D.rc)
    # ---- replay gate
    R["replay_gate"] = replay_gate(D, M, V); print("replay gate", R["replay_gate"]["passed"], [(c["name"], round(c["max_abs_diff"], 8)) for c in R["replay_gate"]["checks"]], flush=True)
    if not R["replay_gate"]["passed"]:
        Path(a.out).write_text(json.dumps(jsonable(R), indent=1)); raise SystemExit("replay gate failed; stop")
    pr = P["primary"]; mult = multiplicities(pr["seed"], D.nc, pr["draws"]); S = np.array(P["cells"]["support_weak_cells_from_counts"])
    # support check (must equal the list of the parameters)
    weak = np.arange(21); okD = cell_ok(D.a("n_cell")); okM = cell_ok(M.a("n_cell")); S_now = [int(c) for c in weak if okD[c] and okM[c]]
    assert S_now == S.tolist(), (S_now, S.tolist())
    nDk = D.a("n_cell")[:, weak].sum(); R["support"] = dict(cells=[cname(c) for c in S], dns_volume_fraction=float(D.a("n_cell")[:, S].sum() / nDk),
        mlm_volume_fraction=float(M.a("n_cell")[:, S].sum() / M.a("n_cell")[:, weak].sum()),
        dns_composition=dict(zip([cname(c) for c in S], (D.a("n_cell")[:, S].sum(0) / D.a("n_cell")[:, S].sum()).tolist())),
        mlm_composition=dict(zip([cname(c) for c in S], (M.a("n_cell")[:, S].sum(0) / M.a("n_cell")[:, S].sum()).tolist())))
    # ---- primary
    PRIM = std_contrast(D, M, S, mult); prim = summarise(PRIM); prim["decision"] = decide(prim["delta"], prim["delta_ci95"], pr["threshold_eta"])
    loo = []
    for i in range(D.nc):
        m1 = np.ones((1, D.nc)); m1[0, i] = 0; rr = std_contrast(D, M, S, m1, chunk=1)
        loo.append(rr["loD"][0] - rr["hiM"][0] if rr["loD"][0] == rr["hiD"][0] and rr["loM"][0] == rr["hiM"][0] else None)
    lv = [x for x in loo if x is not None]
    prim["loo_range"] = [float(min(lv)), float(max(lv))] if lv else None; prim["loo"] = loo
    prim["sign_depends_on_single_cube"] = bool(lv and (min(lv) <= 0 < max(lv)) and isinstance(prim["delta"], float) and prim["delta"] > 0)
    R["primary"] = prim; print("PRIMARY", prim["decision"], prim["delta"], prim["delta_ci95"], prim["R_D"], prim["R_Mstar"], flush=True)
    # ---- D1 construction
    d1 = dict(constructions={})
    mult10 = multiplicities(P["diagnostics"]["D1"]["seed"], 10, P["diagnostics"]["D1"]["draws"]); D10 = Arm(D.files[:10])
    for tag, Mv in V.items():
        okD10 = cell_ok(D10.a("n_cell")); okM10 = cell_ok(Mv.a("n_cell")); S10 = [int(c) for c in weak if okD10[c] and okM10[c]]
        s = summarise(std_contrast(D10, Mv, S10, mult10)); s["support"] = [cname(c) for c in S10]; d1["constructions"][tag] = s
    pts = {k: v["delta"] for k, v in d1["constructions"].items()}
    d1["passed"] = bool(all(isinstance(x, float) and x > 0 for x in pts.values()) and all(x >= 0.5 * pts["mlm"] for x in pts.values()))
    R["D1"] = d1; print("D1", {k: round(v, 3) if isinstance(v, float) else v for k, v in pts.items()}, d1["passed"], flush=True)
    # ---- D2 intensity mismatch
    pd2 = P["diagnostics"]["D2"]; rows = []
    for i in range(D.nc):
        nD = D.a("n_cell")[i]; nM = M.a("n_cell")[i]; Si = [c for c in S if nD[c] >= pd2["min_points_per_cell_per_cube"] and nM[c] >= pd2["min_points_per_cell_per_cube"]]
        cov = nD[Si].sum() / max(nD[weak].sum(), 1)
        row = dict(cube=i, cells=len(Si), coverage=float(cov), g=M.meta[i]["gradvar_over_parent"], r=M.meta[i]["mean_K_over_documented"] / D.meta[i]["mean_K_over_documented"])
        if cov < pd2["min_cube_coverage_of_dns_weak_volume"] or not Si: row["excluded"] = "coverage"; rows.append(row); continue
        m1 = np.zeros((1, D.nc)); m1[0, i] = 1; rr = std_contrast(D, M, Si, m1, chunk=1)
        if rr["loD"][0] != rr["hiD"][0] or rr["loM"][0] != rr["hiM"][0] or np.isnan(rr["loD"][0]) or np.isnan(rr["loM"][0]): row["excluded"] = "censored"; rows.append(row); continue
        row.update(R_D=float(rr["loD"][0]), R_Mstar=float(rr["loM"][0]), delta=float(rr["loD"][0] - rr["loM"][0])); rows.append(row)
    inc = [r_ for r_ in rows if "delta" in r_]; y = np.array([r_["delta"] for r_ in inc]); d2 = dict(per_cube=rows, n_included=len(inc), n_excluded=len(rows) - len(inc))
    rng2 = np.random.default_rng(pd2["seed"])
    for cov_name, xs in (("ln_gradvar_over_parent", np.log([r_["g"] for r_ in inc])), ("ln_meanK_ratio", np.log([r_["r"] for r_ in inc]))):
        X = np.c_[np.ones(len(xs)), xs]; coef = np.linalg.lstsq(X, y, rcond=None)[0]; bs = []
        for _ in range(pd2["draws"]):
            ix = rng2.integers(0, len(y), len(y))
            if np.ptp(xs[ix]) == 0: continue
            bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
        bs = np.array(bs); d2[cov_name] = dict(intercept=float(coef[0]), intercept_ci95=ci(bs[:, 0]), slope=float(coef[1]), slope_ci95=ci(bs[:, 1]), draws=len(bs))
    ia = [d2[k]["intercept_ci95"] for k in ("ln_gradvar_over_parent", "ln_meanK_ratio")]; sl_ = [d2[k]["slope_ci95"] for k in ("ln_gradvar_over_parent", "ln_meanK_ratio")]
    d2["passed"] = bool(all(c[0] > 0 for c in ia))
    d2["explained_by_mismatch"] = bool(any((c[0] <= 0 <= c[1]) and not (s[0] <= 0 <= s[1]) for c, s in zip(ia, sl_)))
    d2["label"] = "passes" if d2["passed"] else ("explained by the intensity mismatch" if d2["explained_by_mismatch"] else "inconclusive")
    d2["mean_per_cube_delta"] = float(y.mean()) if len(y) else None; R["D2"] = d2; print("D2", d2["label"], d2["ln_gradvar_over_parent"]["intercept"], d2["ln_gradvar_over_parent"]["intercept_ci95"], d2["ln_meanK_ratio"]["intercept"], d2["ln_meanK_ratio"]["intercept_ci95"], flush=True)
    # ---- D3 unconditional spectral match
    pd3 = P["diagnostics"]["D3"]; T2D = D.a("sum_nT2").sum(1); H2D = D.a("sum_nH2").sum(1); T2M = M.a("sum_nT2").sum(1); H2M = M.a("sum_nH2").sum(1)
    rhoD = T2D.sum(0) / H2D.sum(); rhoM = T2M.sum(0) / H2M.sum(); rDd = (mult @ T2D) / (mult @ H2D)[:, None]; rMd = (mult @ T2M) / (mult @ H2M)[:, None]
    d3 = dict(rho_D=rhoD, rho_M=rhoM, diff=rhoD - rhoM, diff_ci95=[ci(rDd[:, j] - rMd[:, j]) for j in range(len(D.rc))], checks=[])
    for j in pd3["radius_indices"]:
        lo, hi = d3["diff_ci95"][j]; ok = (lo <= 0 <= hi) or (lo >= -pd3["tolerance"] and hi <= pd3["tolerance"])
        d3["checks"].append(dict(radius=float(D.rc[j]), ci95=[lo, hi], passed=bool(ok)))
    d3["passed"] = all(c["passed"] for c in d3["checks"])
    RTD = cval(crossing(D.rc, 1 - rhoD, .7, up=True)); RTM = cval(crossing(D.rc, 1 - rhoM, .7, up=True)); d3["R_T_uncond"] = dict(dns=RTD, mlm=RTM)
    if not d3["passed"] and isinstance(prim["R_D"], float) and isinstance(prim["R_Mstar"], float):
        d3["D3b"] = dict(point=prim["R_D"] / RTD - prim["R_Mstar"] / RTM)
    R["D3"] = d3; print("D3", d3["passed"], [c["ci95"] for c in d3["checks"]], flush=True)
    # ---- D4 within-cell balance
    pd4 = P["diagnostics"]["D4"]; LK = D.LK
    wD = D.a("n_cell")[:, S].sum(0) / D.a("n_cell")[:, S].sum()
    muKD = hq(D.a("hist_K")[:, S].sum(0), LK, .5); muKM = hq(M.a("hist_K")[:, S].sum(0), LK, .5)
    muZD = hq(D.a("hist_Z")[:, S].sum(0), LK, .5); muZM = hq(M.a("hist_Z")[:, S].sum(0), LK, .5)
    flags = [cname(c) for k, c in enumerate(S) if wD[k] >= pd4["flag_weight"] and (abs(muKD[k] - muKM[k]) > pd4["flag_decades"] or abs(muZD[k] - muZM[k]) > pd4["flag_decades"])]
    fac = np.exp(np.sum(wD * np.log(10) * (pd4["beta_K"] * (muKD - muKM) + pd4["beta_Z"] * (muZD - muZM))))
    d4 = dict(cells={cname(c): dict(weight_dns=float(wD[k]), mu_log10K=[float(muKD[k]), float(muKM[k])], mu_log10Z=[float(muZD[k]), float(muZM[k])]) for k, c in enumerate(S)},
              flagged_cells=flags, flagged=bool(flags), adjustment_factor_on_Rmstar=float(fac))
    if isinstance(prim["R_D"], float) and isinstance(prim["R_Mstar"], float):
        d4["delta_adj"] = prim["R_D"] - prim["R_Mstar"] * fac
        # per-draw adjusted contrast (within-cell medians recomputed in every draw)
        hKD = D.a("hist_K")[:, S]; hKM = M.a("hist_K")[:, S]; hZD = D.a("hist_Z")[:, S]; hZM = M.a("hist_Z")[:, S]; nD_ = D.a("n_cell")[:, S]; adj = []
        for s0 in range(0, len(mult), 200):
            md = mult[s0:s0 + 200]; w_ = (md @ nD_); w_ = w_ / w_.sum(1, keepdims=True)
            f_ = np.exp(np.sum(w_ * np.log(10) * (pd4["beta_K"] * (hq(np.tensordot(md, hKD, axes=(1, 0)), LK, .5) - hq(np.tensordot(md, hKM, axes=(1, 0)), LK, .5))
                                                     + pd4["beta_Z"] * (hq(np.tensordot(md, hZD, axes=(1, 0)), LK, .5) - hq(np.tensordot(md, hZM, axes=(1, 0)), LK, .5))), axis=1))
            adj.append(f_)
        adj = np.concatenate(adj)                                                                           # same draws as the primary
        d4["delta_adj_ci95"] = ci(PRIM["loD"] - PRIM["hiM"] * adj)
    # s*_AA per support cell, DNS - MLM
    iv = 1; sst = {}
    for k, c in enumerate(S):
        vals = {}
        for name, A in (("dns", D), ("mlm", M)):
            h = np.stack([z["collapse_hist"][iv, c] for z in A.z]).astype(float); nn = np.stack([z["collapse_n"][iv, c] for z in A.z]).astype(float); nt = A.a("n_cell")[:, c]
            pt_ = s_cross(10 ** hq(h.sum(0), A.LEC, .5), nn.sum(0) / max(nt.sum(), 1), A.SG)
            dd = []
            for s0 in range(0, len(mult), 250):
                md = mult[s0:s0 + 250]; med = 10 ** hq(np.tensordot(md, h, axes=(1, 0)), A.LEC, .5); cov = (md @ nn) / np.maximum((md @ nt)[:, None], 1)
                dd += [s_cross(med[q], cov[q], A.SG) for q in range(len(md))]
            vals[name] = (pt_, np.array(dd))
        sst[cname(c)] = dict(dns=vals["dns"][0], mlm=vals["mlm"][0], diff=vals["dns"][0] - vals["mlm"][0], diff_ci95=ci(vals["dns"][1] - vals["mlm"][1]))
    d4["s_star_AA"] = sst; R["D4"] = d4; print("D4 flagged", flags, "adj", d4.get("delta_adj"), d4.get("delta_adj_ci95"), flush=True)
    # ---- D5 norm vs orientation, interference
    rpE = PRIM; rpN = std_contrast(D, M, S, mult, key="hist_N"); d5 = dict(R_N_med=summarise(rpN))
    dE = rpE["loD"] - rpE["loM"]; dN = rpN["loD"] - rpN["loM"]; obs = (rpE["loD"] == rpE["hiD"]) & (rpE["loM"] == rpE["hiM"]) & (rpN["loD"] == rpN["hiD"]) & (rpN["loM"] == rpN["hiM"])
    with np.errstate(divide="ignore", invalid="ignore"): ratio = np.where(obs & (dE != 0), dN / dE, np.nan)
    pr_ratio = (d5["R_N_med"]["delta"] / prim["delta"]) if isinstance(prim["delta"], float) and isinstance(d5["R_N_med"]["delta"], float) and prim["delta"] != 0 else None
    d5["ratio_point"] = pr_ratio; d5["ratio_ci95"] = ci(ratio); d5["ratio_defined_fraction"] = float(np.mean(np.isfinite(ratio)))
    rb = P["diagnostics"]["D5"]["ratio_band"]; c5 = d5["ratio_ci95"]
    d5["label"] = ("carried by persistence of the Hessian norm" if c5[0] is not None and rb[0] <= c5[0] and c5[1] <= rb[1] else ("strain-Hessian alignment contributes" if c5[1] is not None and c5[1] < rb[0] else "unresolved"))
    d5["read"] = prim["decision"] in ("PERSISTS", "REDUCED")
    inter = {}
    for iq, q in enumerate(("ball_2p22", "ball_4p44")):
        def interf(md):
            BX = md @ D.a("sum_BX")[:, S, iq]; X2 = md @ D.a("sum_X2")[:, S, iq]; b2 = md @ D.a("sum_b2")[:, S]; n_ = md @ D.a("n_cell")[:, S]
            BXm = md @ M.a("sum_BX")[:, S, iq]; X2m = md @ M.a("sum_X2")[:, S, iq]; b2m = md @ M.a("sum_b2")[:, S]; nm = md @ M.a("n_cell")[:, S]; w_ = n_ / n_.sum(1, keepdims=True)
            cD = (BX - X2).sum(1) / b2.sum(1); cM = (w_ * (BXm - X2m) / nm).sum(1) / (w_ * b2m / nm).sum(1); return cD, cM
        cD1, cM1 = interf(np.ones((1, D.nc))); cDd, cMd = interf(mult)
        inter[q] = dict(dns=float(cD1[0]), mlm_std=float(cM1[0]), diff=float(cD1[0] - cM1[0]), diff_ci95=ci(cDd - cMd))
    d5["interference_half_c"] = inter; R["D5"] = d5; print("D5", d5["R_N_med"]["delta"], d5["R_N_med"]["delta_ci95"], d5["ratio_ci95"], d5["label"], flush=True)
    # ---- D6 statistic robustness
    def rs_curves(md):
        x2 = np.tensordot(md, D.a("sum_x2")[:, S], axes=(1, 0)); b2 = md @ D.a("sum_b2")[:, S]; n_ = md @ D.a("n_cell")[:, S]
        x2m = np.tensordot(md, M.a("sum_x2")[:, S], axes=(1, 0)); b2m = md @ M.a("sum_b2")[:, S]; nm = md @ M.a("n_cell")[:, S]; w_ = n_ / n_.sum(1, keepdims=True)
        FD = 1 - x2.sum(1) / b2.sum(1)[:, None]; FM = 1 - (w_[:, :, None] * x2m / nm[:, :, None]).sum(1) / (w_ * b2m / nm).sum(1)[:, None]; return FD, FM
    FD1, FM1 = rs_curves(np.ones((1, D.nc))); FDd, FMd = rs_curves(mult)
    pD_ = radius_curves(D.rc, FD1, .7, True); pM_ = radius_curves(D.rc, FM1, .7, True); lD, hD_ = radius_curves(D.rc, FDd, .7, True); lM, hM_ = radius_curves(D.rc, FMd, .7, True)
    rs = summarise(dict(pD=(float(pD_[0][0]), float(pD_[1][0])), pM=(float(pM_[0][0]), float(pM_[1][0])), loD=lD, hiD=hD_, loM=lM, hiM=hM_, median_curve_D=FD1[0], median_curve_M=FM1[0]))
    with np.errstate(divide="ignore", invalid="ignore"): rel = (lD - lM) / lD
    rs["relative_delta"] = (rs["delta"] / rs["R_D"]) if isinstance(rs["delta"], float) and isinstance(rs["R_D"], float) else None; rs["relative_delta_ci95"] = ci(rel)
    d6 = dict(R_s=rs)
    # |B_p| bands in the weak strain bin (cells 0..3 of the 24 bp cells), band-standardised contrast
    hbD = D.a("hist_E_bp")[:, 0:4]; hbM = M.a("hist_E_bp")[:, 0:4]; nbD = D.a("n_cell_bp")[:, 0:4]; nbM = M.a("n_cell_bp")[:, 0:4]
    bands = {}
    for j in range(4):
        rD_ = cval(crossing(D.rc, 10 ** hq(hbD[:, j].sum(0), D.LE, .5), .5)); rM_ = cval(crossing(D.rc, 10 ** hq(hbM[:, j].sum(0), D.LE, .5), .5))
        bands[["[0,.5)", "[.5,1)", "[1,2)", ">=2"][j]] = dict(dns=bounds(D.rc, 10 ** hq(hbD[:, j].sum(0), D.LE, .5), .5), mlm=bounds(D.rc, 10 ** hq(hbM[:, j].sum(0), D.LE, .5), .5),
                                                              n_dns=float(nbD[:, j].sum()), n_mlm=float(nbM[:, j].sum()))
    def band_curves(md):
        HD = np.tensordot(md, hbD, axes=(1, 0)); HM = np.tensordot(md, hbM, axes=(1, 0)); ND = md @ nbD; NM = md @ nbM; w_ = ND / ND.sum(1, keepdims=True)
        return 10 ** hq(HD.sum(1), D.LE, .5), 10 ** hq((w_[:, :, None, None] * HM / NM[:, :, None, None]).sum(1), D.LE, .5)
    bD1, bM1 = band_curves(np.ones((1, D.nc))); pbD = radius_curves(D.rc, bD1, .5); pbM = radius_curves(D.rc, bM1, .5); lo_ = []; hi_ = []; lo2 = []; hi2 = []
    for s0 in range(0, len(mult), 100):
        a_, b_ = band_curves(mult[s0:s0 + 100]); x, y_ = radius_curves(D.rc, a_, .5); u_, v_ = radius_curves(D.rc, b_, .5); lo_.append(x); hi_.append(y_); lo2.append(u_); hi2.append(v_)
    bst = summarise(dict(pD=(float(pbD[0][0]), float(pbD[1][0])), pM=(float(pbM[0][0]), float(pbM[1][0])), loD=np.concatenate(lo_), hiD=np.concatenate(hi_), loM=np.concatenate(lo2), hiM=np.concatenate(hi2), median_curve_D=bD1[0], median_curve_M=bM1[0]))
    d6["bp_bands_weak_bin"] = bands; d6["band_standardised"] = bst
    both0 = (rs["relative_delta_ci95"][0] is not None and rs["relative_delta_ci95"][0] <= 0 <= rs["relative_delta_ci95"][1]) and (bst["delta_ci95"][0] is not None and bst["delta_ci95"][0] <= 0 <= bst["delta_ci95"][1])
    d6["label"] = P["diagnostics"]["D6"]["label_if_both_include_zero"] if (both0 and prim["decision"] in ("PERSISTS", "REDUCED")) else None
    R["D6"] = d6; print("D6 R_s", rs["delta"], rs["delta_ci95"], rs["relative_delta_ci95"], "band-std", bst["delta"], bst["delta_ci95"], flush=True)
    # ---- secondary
    sec = {}
    sec["S1_reverse"] = summarise(std_contrast(D, M, S, mult, reverse=True))
    # S2 unstandardised on S (MLM own composition)
    def raw_contrast(cells, md):
        hD = D.a("hist_E")[:, cells].sum(1); hM = M.a("hist_E")[:, cells].sum(1)
        return 10 ** hq(np.tensordot(md, hD, axes=(1, 0)), D.LE, .5), 10 ** hq(np.tensordot(md, hM, axes=(1, 0)), D.LE, .5)
    rD1, rM1 = raw_contrast(S, np.ones((1, D.nc))); rDd, rMd = raw_contrast(S, mult)
    a1, b1 = radius_curves(D.rc, rD1, .5); c1, d1_ = radius_curves(D.rc, rM1, .5); ad, bd = radius_curves(D.rc, rDd, .5); cd, dd_ = radius_curves(D.rc, rMd, .5)
    raw = summarise(dict(pD=(float(a1[0]), float(b1[0])), pM=(float(c1[0]), float(d1_[0])), loD=ad, hiD=bd, loM=cd, hiM=dd_, median_curve_D=rD1[0], median_curve_M=rM1[0]))
    share_d = ((ad - cd) - (PRIM["loD"] - PRIM["loM"])) / (ad - cd)
    raw["composition_share"] = ((raw["delta"] - prim["delta"]) / raw["delta"]) if isinstance(raw["delta"], float) and isinstance(prim["delta"], float) else None
    raw["composition_share_ci95"] = ci(share_d); sec["S2_unstandardised_on_S"] = raw
    s2b = {}
    for f in range(3):
        cells = [f * NZ + z for z in range(NZ)]; x1, y1 = raw_contrast(cells, np.ones((1, D.nc))); xd, yd = raw_contrast(cells, mult)
        p1 = radius_curves(D.rc, x1, .5); q1 = radius_curves(D.rc, y1, .5); pdd = radius_curves(D.rc, xd, .5); qdd = radius_curves(D.rc, yd, .5)
        s2b[FINE[f]] = summarise(dict(pD=(float(p1[0][0]), float(p1[1][0])), pM=(float(q1[0][0]), float(q1[1][0])), loD=pdd[0], hiD=pdd[1], loM=qdd[0], hiM=qdd[1], median_curve_D=x1[0], median_curve_M=y1[0]))
        s2b[FINE[f]]["K_median"] = [float(10 ** hq(D.a("hist_K")[:, cells].sum((0, 1)), D.LK, .5)), float(10 ** hq(M.a("hist_K")[:, cells].sum((0, 1)), D.LK, .5))]
    sec["S2b_fine_bins"] = s2b
    # S3 cellwise contrasts with sup-t band
    cellres = {}; dmat = []
    for c in S:
        x1, y1 = raw_contrast([c], np.ones((1, D.nc))); xd, yd = raw_contrast([c], mult)
        p1 = radius_curves(D.rc, x1, .5); q1 = radius_curves(D.rc, y1, .5); pdd = radius_curves(D.rc, xd, .5); qdd = radius_curves(D.rc, yd, .5)
        s = summarise(dict(pD=(float(p1[0][0]), float(p1[1][0])), pM=(float(q1[0][0]), float(q1[1][0])), loD=pdd[0], hiD=pdd[1], loM=qdd[0], hiM=qdd[1], median_curve_D=x1[0], median_curve_M=y1[0]))
        s.pop("median_curve_D"); s.pop("median_curve_Mstar"); cellres[cname(c)] = s
        censored = s["censored_draw_fraction"] > 0 or isinstance(s["delta"], list)
        dmat.append(None if censored else pdd[0] - qdd[0])
    okc = [k for k, v in enumerate(dmat) if v is not None]
    if okc:
        Dm = np.stack([dmat[k] for k in okc], 1); mu = np.nanmean(Dm, 0); sd = np.nanstd(Dm, 0); tmax = np.nanmax(np.abs(Dm - mu) / sd, 1); crit = float(np.nanpercentile(tmax, 95))
        for j, k in enumerate(okc):
            nm_ = cname(S[k]); pt_ = cellres[nm_]["delta"]; cellres[nm_]["supt_band"] = [pt_ - crit * sd[j], pt_ + crit * sd[j]]
        sec["S3_supt_critical"] = crit
    sec["S3_cells"] = cellres; sec["S3_sign_count"] = dict(positive=sum(1 for v in cellres.values() if isinstance(v["delta"], float) and v["delta"] > 0), total=len(cellres),
                                                         resolved_positive=sum(1 for v in cellres.values() if v["delta_ci95"][0] is not None and v["delta_ci95"][0] > 0),
                                                         resolved_negative=sum(1 for v in cellres.values() if v["delta_ci95"][1] not in (None, INF) and v["delta_ci95"][1] < 0))
    # S4 other strain bins
    s4 = {}
    for b in range(1, 6):
        cells = [c for c in SEL_BIN[b] if cell_ok(D.a("n_cell"))[c] and cell_ok(M.a("n_cell"))[c]]
        if not cells: s4[LAB[b]] = None; continue
        s = summarise(std_contrast(D, M, cells, mult)); s.pop("median_curve_D"); s.pop("median_curve_Mstar"); s["support"] = [cname(c) for c in cells]
        s["dns_volume_fraction"] = float(D.a("n_cell")[:, cells].sum() / D.a("n_cell")[:, SEL_BIN[b]].sum()); s4[LAB[b]] = s
    sec["S4_other_bins"] = s4
    # S5 thresholds
    sec["S5_lambda"] = {str(l): summarise(std_contrast(D, M, S, mult, lam=l)) for l in P["secondary"]["S5"]["lambda"]}
    # S6 conditional RMS of B_p per support cell
    sec["S6_rms_Bp_tau3"] = {cname(c): dict(dns=float(np.sqrt(D.a("sum_b2")[:, c].sum() / D.a("n_cell")[:, c].sum()) * TAU3), mlm=float(np.sqrt(M.a("sum_b2")[:, c].sum() / M.a("n_cell")[:, c].sum()) * TAU3)) for c in S}
    R["secondary"] = sec; print("S2 raw", raw["delta"], raw["delta_ci95"], "share", raw["composition_share"], "S1", sec["S1_reverse"]["delta"], sec["S1_reverse"]["delta_ci95"], flush=True)
    # ---- A/A calibration (optional)
    if not a.skip_aa:
        pa = P["secondary"]["AA_calibration"]; rng3 = np.random.default_rng(pa["seed"]); t1 = time.time(); excl = 0; done = 0
        for _ in range(pa["splits"]):
            if time.time() - t1 > 60 * pa["cap_minutes"]: break
            perm = rng3.permutation(D.nc); hA = D.a("hist_E")[perm[:20]][:, S]; nA = D.a("n_cell")[perm[:20]][:, S]; hB = D.a("hist_E")[perm[20:]][:, S]; nB = D.a("n_cell")[perm[20:]][:, S]
            mA = multiplicities(int(rng3.integers(1 << 31)), 20, pa["draws"]); mB = multiplicities(int(rng3.integers(1 << 31)), 20, pa["draws"])
            def aa_curves(ma, mb):
                HD = np.tensordot(ma, hA, axes=(1, 0)); ND = ma @ nA; HM = np.tensordot(mb, hB, axes=(1, 0)); NM = mb @ nB; w_ = ND / ND.sum(1, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"): cM = (w_[:, :, None, None] * HM / NM[:, :, None, None]).sum(1)
                return 10 ** hq(HD.sum(1), D.LE, .5), 10 ** hq(cM, D.LE, .5)
            x_, y_ = aa_curves(mA, mB); lx, hx = radius_curves(D.rc, x_, .5); ly, hy = radius_curves(D.rc, y_, .5); iv_ = interval(lx - hy, hx - ly)
            excl += int(iv_[0] is not None and (iv_[0] > 0 or (iv_[1] != INF and iv_[1] < 0))); done += 1
        R["AA_calibration"] = dict(splits_done=done, fraction_excluding_zero=excl / max(done, 1), minutes=(time.time() - t1) / 60)
        print("A/A", R["AA_calibration"], flush=True)
    # ---- R1a observable ladder (DNS and MLM), O1 signed budget
    def ladder(A, cells, md):
        hE = np.tensordot(md, A.a("hist_E")[:, cells].sum(1), axes=(1, 0)); hN = np.tensordot(md, A.a("hist_N")[:, cells].sum(1), axes=(1, 0))
        x2 = np.tensordot(md, A.a("sum_x2")[:, cells].sum(1), axes=(1, 0)); b2 = md @ A.a("sum_b2")[:, cells].sum(1)
        T2 = np.tensordot(md, A.a("sum_nT2")[:, cells].sum(1), axes=(1, 0)); H2 = md @ A.a("sum_nH2")[:, cells].sum(1)
        out = {}
        for nm_, curves, thr, up in (("R_med", 10 ** hq(hE, A.LE, .5), .5, False), ("R_N_med", 10 ** hq(hN, A.LE, .5), .5, False), ("R_s", 1 - x2 / b2[:, None], .7, True), ("R_T", 1 - T2 / H2[:, None], .7, True)):
            out[nm_] = radius_curves(A.rc, curves, thr, up)
        return out
    conds = {"strain_bins": {LAB[b]: SEL_BIN[b].tolist() for b in range(6)}, "Z_bands": {ZL[z]: [k * NZ + z for k in range(NFK)] for z in range(NZ)}, "unconditional": {"all": list(range(NCELL))}}
    coarse = {}
    for b in range(6):
        for t in range(4):
            cells = [c for c in range(NCELL) if COARSE_K[cellK[c]] == b and COARSE_Z[cellZ[c]] == t]
            n_ = D.a("n_cell")[:, cells].sum(1)
            if n_.sum() >= 20000 and (n_ >= 2000).sum() >= 3: coarse[f"K{LAB[b]} x Z{BAND[t]}"] = cells
    conds["cells"] = coarse; lad = {}
    for arm_name, A in (("dns", D), ("mlm", M)):
        lad[arm_name] = {}
        for grp, dct in conds.items():
            lad[arm_name][grp] = {}
            for nm_, cells in dct.items():
                if A.a("n_cell")[:, cells].sum() < 20000: continue
                pt_ = ladder(A, cells, np.ones((1, A.nc))); dr_ = ladder(A, cells, mult); ent = {}
                for k in pt_: ent[k] = dict(point=(float(pt_[k][0][0]) if pt_[k][0][0] == pt_[k][1][0] else [float(pt_[k][0][0]), float(pt_[k][1][0])]), ci95=interval(*dr_[k]))
                ent["R_med_minus_R_T"] = dict(ci95=interval(dr_["R_med"][0] - dr_["R_T"][1], dr_["R_med"][1] - dr_["R_T"][0]))
                ent["K_median"] = float(10 ** hq(A.a("hist_K")[:, cells].sum((0, 1)), A.LK, .5)); ent["Z_median"] = float(10 ** hq(A.a("hist_Z")[:, cells].sum((0, 1)), A.LK, .5))
                ent["_draws"] = {k: dr_[k][0].tolist() for k in dr_} if grp in ("strain_bins", "Z_bands") else None
                ent["n"] = float(A.a("n_cell")[:, cells].sum()); lad[arm_name][grp][nm_] = ent
        # exponents along K (six bins) and along Z (bands with >= 20000 points)
        for grp, var in (("strain_bins", "K_median"), ("Z_bands", "Z_median")):
            names = [k for k in lad[arm_name][grp]]; xv = np.array([lad[arm_name][grp][k][var] for k in names]); ex = {}
            for rad in ("R_med", "R_N_med", "R_s", "R_T"):
                pts = np.array([lad[arm_name][grp][k][rad]["point"] if isinstance(lad[arm_name][grp][k][rad]["point"], float) else np.nan for k in names])
                DR = np.stack([np.array(lad[arm_name][grp][k]["_draws"][rad]) for k in names], 1); DR = np.where(np.isfinite(DR) & (DR > 0), DR, np.nan)
                sl = np.array([fit(xv, DR[i]) or np.nan for i in range(len(DR))]); ex[rad] = dict(point=fit(xv, pts), ci95=ci(sl), n_conditions=int(np.isfinite(pts).sum()))
            lad[arm_name][grp + "_exponents"] = ex
        for grp in ("strain_bins", "Z_bands"):
            for k in lad[arm_name][grp]: lad[arm_name][grp][k].pop("_draws", None)
    R["R1a_ladder"] = lad; print("R1a exps dns K", {k: round(v["point"] or 0, 3) for k, v in lad["dns"]["strain_bins_exponents"].items()}, "Z", {k: round(v["point"] or 0, 3) for k, v in lad["dns"]["Z_bands_exponents"].items()}, flush=True)
    o1 = {}
    for arm_name, A in (("dns", D), ("mlm", M)):
        o1[arm_name] = {}
        for grp, dct in (("strain_bins", {LAB[b]: SEL_BIN[b].tolist() for b in range(6)}), ("support_cells", {cname(c): [int(c)] for c in S})):
            o1[arm_name][grp] = {}
            for nm_, cells in dct.items():
                def sig(md):
                    sx = np.tensordot(md, A.a("sum_x")[:, cells].sum(1), axes=(1, 0)); b1 = md @ A.a("sum_b1")[:, cells].sum(1); b2 = md @ A.a("sum_b2")[:, cells].sum(1); n_ = md @ A.a("n_cell")[:, cells].sum(1)
                    rms = np.sqrt(b2 / n_); return (sx / n_[:, None]) / rms[:, None], (b1 / n_) / rms, sx / b1[:, None]
                m1, mu1, rr1 = sig(np.ones((1, A.nc))); md_, mud, rrd = sig(mult)
                ent = dict(mean_over_rms=float(mu1[0]), mean_over_rms_ci95=ci(mud), m_of_R=m1[0], m_of_R_ci95=[ci(md_[:, j]) for j in range(len(A.rc))])
                lo_mu = ent["mean_over_rms_ci95"]
                if lo_mu[0] is not None and (lo_mu[0] > P["O1"]["half_reach_only_if_lower_bound_abs_mean_over_rms_exceeds"] or lo_mu[1] < -P["O1"]["half_reach_only_if_lower_bound_abs_mean_over_rms_exceeds"]):
                    lo, hi = radius_curves(A.rc, rrd, .5); p0 = bounds(A.rc, rr1[0], .5)
                    ent["signed_half_reach"] = p0[0] if p0[0] == p0[1] else list(p0); ent["signed_half_reach_ci95"] = interval(lo, hi)
                o1[arm_name][grp][nm_] = ent
    R["O1_signed_budget"] = o1
    R["runtime_s"] = time.time() - t0
    Path(a.out).write_text(json.dumps(jsonable(R), indent=1) + "\n"); print("wrote", a.out, f"{R['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
