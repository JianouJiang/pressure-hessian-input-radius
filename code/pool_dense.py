#!/usr/bin/env python3
"""Pool the per-cube exports of dense_analysis.py exactly (histograms and sums added over cubes) and bootstrap them between cubes,
or hierarchically with --hier: groups (snapshots) are resampled first, then cubes within each drawn group.
Estimators as in pool_ensemble.py: histogram quantiles linear within the bin (hq); first downward crossing with linear interpolation and
no extrapolation (cube_base.crossing); exponents by least squares of ln R on ln K over the populated bins with the pooled bin-median K
fixed across draws (cube_base.fit); collapse crossings restricted to values of s covered for at least 80 % of the bin (s_cross); spread =
standard deviation of ln s*.  With --seed 26092121 and the 40 C613 cubes the bootstrap multiplicities are those of pool_ensemble.py, so
the values on the eight radii 2.22, ..., 17.76 eta reproduce data/pooled/ensemble_C613.json (checked with --check-ensemble).

Statistics per standard strain bin [0,1), [1,2), [2,4), [4,8), [8,16), >=16:
  Rd_<lam> / Rp_<lam>   R_med(lam) on the dense ladder / on the eight radii 2.22, 4.44, ..., 17.76 eta, lam = .25/.5/.75
  Rsym                  crossing of the median of E_sym = 2|B_ext|/(|B_p|+|B_in|) at 2/3 (equal to E = 1/2 when B_in and B_ext share sign)
  Rabs                  radius at which median|B_ext| / RMS(B_p|K) falls to half of its value at the smallest radius (single-dataset pools)
  Rbp_<t>               R_med(1/2) after excluding |B_p| < t RMS(B_p|K) (C613 pools; the band RMS is the pooled C613 value)
  exponents             populated bins and the four bins K < 8, for every radius above, and dense-minus-eight-radius differences
  sstar_<V>, spreads    collapse crossings for V = K, (K+Z)/2, max(K,Z), Z on strain bins and on strain x enstrophy cells
  closure               unit-gain score F, best gain g, best-gain score rho^2 per bin; one global gain over the four bins K < 8
                        (--gains-from applies the global gains of another pool, out of sample)
Files are taken in the order of the sorted glob of each NAME=glob group; the bootstrap multiplicities refer to that order.
Usage: python3 code/pool_dense.py --out pooled.json [--hier] [--draws 1000] [--seed 26092121] [--procs 1] NAME=glob [NAME=glob ...]"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_base import crossing, cval, fit

LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
C613_H = 2 * np.pi / 8192 / 1.3819e-3
PROD = np.arange(1, 9) * 4 * C613_H
LAMS = (0.25, 0.5, 0.75)
SYM_THR = 2 / 3
BP_T = (0.1, 0.25, 0.5)
VARS = ("K", "AA", "maxKZ", "Z")
PRED = ("ball_2p22", "ball_4p44", "curv", "curv_loc")
LK = np.linspace(-3, 2.5, 551)
G = {}                                                    # shared state (fork)


def hq(counts, edges, q):
    """histogram quantile, linear within the bin (as in pool_ensemble.py)"""
    c = np.cumsum(counts, axis=-1); tot = c[..., -1:]; target = q * tot
    k = np.argmax(c >= target, axis=-1)
    cprev = np.take_along_axis(c, np.maximum(k - 1, 0)[..., None], -1)[..., 0] * (k > 0)
    ck = np.take_along_axis(counts, k[..., None], -1)[..., 0]
    frac = np.where(ck > 0, (target[..., 0] - cprev) / np.maximum(ck, 1), 0.5)
    out = edges[k] + frac * (edges[1] - edges[0]); out = np.where(tot[..., 0] > 0, out, np.nan)
    return out


def xr(r, y, thr): return cval(crossing(r, y, thr))


def s_cross(curve, cover, s):
    okc = np.isfinite(curve) & (cover >= .8)
    if okc.sum() < 2: return np.nan
    return cval(crossing(s[okc], curve[okc], .5))


def spread(vals):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    return float(np.std(np.log(v))) if v.size >= 2 else np.nan


def fitn(K, R):
    s = fit(K, R); return np.nan if s is None else s


def stats(P):
    """every statistic from one pooled set of sums/histograms P (the point pool or one bootstrap draw)"""
    m = G["meta"]; r = m["r"]; ip = m["iprod"]; Km = m["Km"]; good = m["good"]; adq = m["adq"]; okc = m["okcells"]; SG = m["SG"]
    o = {}; empty = P["n_bin"] == 0
    medE = 10 ** hq(P["hist_E"], m["LE"], .5)                                          # (6, nR)
    o["medE"] = medE
    for lam in LAMS:
        o[f"Rd_{lam}"] = np.array([np.nan if empty[b] else xr(r, medE[b], lam) for b in range(6)])
        o[f"Rp_{lam}"] = np.array([np.nan if empty[b] else xr(r[ip], medE[b, ip], lam) for b in range(6)])
    medS = 10 ** hq(P["hist_Esym"], m["LE"], .5)
    o["Rsym"] = np.array([np.nan if empty[b] else xr(r, medS[b], SYM_THR) for b in range(6)])
    if m["single"]:
        with np.errstate(invalid="ignore", divide="ignore"):
            rms = np.sqrt(P["sum_b2"] / P["n_bin"]) * m["tau3"]
        A = 10 ** hq(P["hist_absext"], m["LA"], .5) / rms[:, None]; o["medA"] = A
        o["Rabs"] = np.array([np.nan if empty[b] else xr(r, A[b] / A[b, 0], .5) for b in range(6)])
    if m["bp"]:
        H = P["hist_E_bp"].reshape(6, m["nbp"], len(r), -1)
        for it, t in enumerate(BP_T):
            k0 = int(np.flatnonzero(np.isclose(m["bp_edges"], t))[0])
            med = 10 ** hq(H[:, k0:].sum(1), m["LE"], .5)
            o[f"Rbp_{t}"] = np.array([np.nan if (empty[b] or P["n_bp"].reshape(6, -1)[b, k0:].sum() == 0) else xr(r, med[b], .5) for b in range(6)])
    for key in [k for k in list(o) if k.startswith("R")]:
        R = o[key][good]
        o["exp_" + key] = fitn(Km[good], R)
        s4 = [i for i, b in enumerate(good) if b < 4]; o["exp4_" + key] = fitn(Km[good][s4], R[s4])
    for lam in LAMS:
        o[f"dR_{lam}"] = o[f"Rd_{lam}"] - o[f"Rp_{lam}"]
        o[f"dexp_{lam}"] = o[f"exp_Rd_{lam}"] - o[f"exp_Rp_{lam}"]
    # collapse
    for iv, V in enumerate(VARS):
        cov = P["collapse_bin_n"][iv] / np.maximum(P["n_bin"][:, None], 1)                   # (6, nS)
        mc = 10 ** hq(P["collapse_bin"][iv], m["LEC"], .5)
        ss = np.array([np.nan if empty[b] else s_cross(mc[b], cov[b], SG) for b in range(6)])
        o[f"sstar_{V}"] = ss; o[f"spread_{V}"] = spread(ss[adq])
        if V in ("K", "AA"): o[f"medC_{V}"] = np.where(cov >= .8, mc, np.nan)                  # collapse curves (covered s only)
        o[f"cov_at_sstar_{V}"] = np.array([np.interp(ss[b], SG, cov[b]) if np.isfinite(ss[b]) else np.nan for b in range(6)])
        covc = P["collapse_cell_n"][iv] / np.maximum(P["n_cell"][:, None], 1)
        mcc = 10 ** hq(P["collapse_cell"][iv], m["LEC"], .5)
        sc = np.array([s_cross(mcc[c], covc[c], SG) if P["n_cell"][c] > 0 else np.nan for c in range(24)])
        o[f"sstarc_{V}"] = sc; o[f"spreadc_{V}"] = spread(sc[okc]); o[f"ncrossc_{V}"] = float(np.isfinite(sc[okc]).sum())
    for V in VARS[1:]:
        o[f"spread_{V}_minus_K"] = o[f"spread_{V}"] - o["spread_K"]; o[f"spreadc_{V}_minus_K"] = o[f"spreadc_{V}"] - o["spreadc_K"]
    # closure
    B2 = P["sum_b2"]; X2 = P["sum_X2"]; BX = P["sum_BX"]
    with np.errstate(invalid="ignore", divide="ignore"):
        o["F"] = (2 * BX - X2) / B2[:, None]; o["g"] = BX / X2; o["rho2"] = BX ** 2 / (B2[:, None] * X2)
        s4 = [b for b in good if b < 4]; gg = BX[s4].sum(0) / X2[s4].sum(0); o["g_global4"] = gg
        o["F_at_global4"] = 1 - (B2[:, None] - 2 * gg[None] * BX + gg[None] ** 2 * X2) / B2[:, None]
        if G.get("ext_g") is not None:                                   # gains fitted on another pool (out-of-sample test)
            ge = G["ext_g"]; o["F_at_ext_global4"] = 1 - (B2[:, None] - 2 * ge[None] * BX + ge[None] ** 2 * X2) / B2[:, None]
    return o


def draw_worker(rows):
    A = G["A"]; out = []
    for w in rows:
        P = {k: np.tensordot(w, v, axes=(0, 0)) for k, v in A.items()}
        out.append(stats(P))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=26092121); ap.add_argument("--hier", action="store_true"); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--check-ensemble", default="", help="pooled ensemble of pool_ensemble.py (data/pooled/ensemble_C613.json) to compare the values on the eight radii with")
    ap.add_argument("--gains-from", default="", help="pooled json whose global gains (four bins K < 8) are applied to this pool")
    a = ap.parse_args()
    files, gid, gname = [], [], []
    for gi, g in enumerate(a.groups):
        name, pat = g.split("=", 1); fs = sorted(glob.glob(pat)); assert fs, pat; files += fs; gid += [gi] * len(fs); gname.append(name)
    gid = np.array(gid); nc = len(files)
    Z = [np.load(f) for f in files]; z0 = Z[0]; r = z0["radii_eta"]
    assert all(np.allclose(z["radii_eta"], r) for z in Z), "radius ladders differ"
    ip = [int(np.argmin(np.abs(r - x))) for x in PROD]; assert np.allclose(r[ip], PROD), "the eight radii 2.22, ..., 17.76 eta are not on the ladder"
    dss = sorted({json.loads(str(z["meta_json"]))["dataset"] for z in Z}); single = len(dss) == 1
    keys = ["hist_E", "hist_Esym", "hist_K", "n_bin", "n_cell", "sum_b2", "sum_X2", "sum_BX", "collapse_bin", "collapse_bin_n", "collapse_cell", "collapse_cell_n"]
    if single: keys += ["hist_absext"]
    bp = single and dss[0] == "c613" and all("hist_E_bp" in z.files for z in Z)
    if bp: keys += ["hist_E_bp", "n_bp"]
    G["A"] = A = {k: np.stack([z[k].astype(np.float64) for z in Z]) for k in keys}
    tau3 = None
    if single:
        from dense_analysis import DATASETS
        c = DATASETS[dss[0]]; tau3 = np.sqrt(c["NU"] / c["EPS"]) ** 3
    Pt = {k: v.sum(0) for k, v in A.items()}
    n_bin = Pt["n_bin"]; good = [b for b in range(6) if n_bin[b] > 0]
    Km = 10 ** hq(Pt["hist_K"], LK, .5)
    ncb = (A["n_bin"] >= 2000).sum(0); adq = [b for b in good if n_bin[b] >= 20000 and ncb[b] >= 3]
    ncc = (A["n_cell"] >= 2000).sum(0); okcells = [c for c in range(24) if Pt["n_cell"][c] >= 20000 and ncc[c] >= 3]
    G["meta"] = dict(r=r, iprod=ip, Km=Km, good=good, adq=adq, okcells=okcells, SG=z0["s_grid"], LE=z0["edges_E"], LA=z0["edges_A"], LEC=z0["edges_Ec"],
                     single=single, tau3=tau3, bp=bp, bp_edges=z0["bp_edges"], nbp=len(z0["bp_edges"]) - 1)
    if a.gains_from:
        G["ext_g"] = np.asarray(json.loads(Path(a.gains_from).read_text())["stats"]["g_global4"]["point"], float)
    point = stats(Pt)
    # multiplicities
    rng = np.random.default_rng(a.seed); W = []
    for _ in range(a.draws):
        if a.hier:
            idx = []
            for g in rng.integers(0, len(gname), len(gname)):
                mem = np.flatnonzero(gid == g); idx += list(mem[rng.integers(0, len(mem), len(mem))])
            W.append(np.bincount(idx, minlength=nc).astype(float))
        else:
            W.append(np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(float))
    if a.procs > 1:
        import multiprocessing as mp
        chunks = [W[i::a.procs] for i in range(a.procs)]
        with mp.get_context("fork").Pool(a.procs) as pool: parts = pool.map(draw_worker, chunks)
        D = [None] * a.draws
        for i, part in enumerate(parts):
            for j, s in enumerate(part): D[i + j * a.procs] = s
    else:
        D = draw_worker(W)
    res = dict(files=files, groups=gname, group_of_file=gid.tolist(), n_cubes=nc, datasets=dss, radii_eta=r.tolist(), production_idx=ip,
               labels=LAB, n_bin=n_bin.tolist(), n_cubes_ge2000=ncb.tolist(), K_median=Km.tolist(), populated_bins=good, adequate_bins=adq,
               adequate_cells=okcells, n_cell=Pt["n_cell"].tolist(), draws=a.draws, seed=a.seed, hierarchical=a.hier,
               closure_sums=dict(b2=Pt["sum_b2"].tolist(), BX=Pt["sum_BX"].tolist(), X2=Pt["sum_X2"].tolist(), predictors=list(PRED)),
               s_grid=z0["s_grid"].tolist(), gains_from=a.gains_from, ext_gains=(G["ext_g"].tolist() if G.get("ext_g") is not None else None), stats={})
    for k, v in point.items():
        arr = np.array([d[k] for d in D], float)
        ok = np.isfinite(arr)
        with np.errstate(invalid="ignore"):
            lo = np.nanpercentile(np.where(ok, arr, np.nan), 2.5, axis=0); hi = np.nanpercentile(np.where(ok, arr, np.nan), 97.5, axis=0)
        res["stats"][k] = dict(point=np.asarray(v, float).tolist(), lo=np.asarray(lo, float).tolist(), hi=np.asarray(hi, float).tolist(),
                               undefined=np.asarray(1 - ok.mean(0), float).tolist())
    # recrossing of 1/2 after the first crossing (point curves, dense ladder)
    rc = []
    for b in good:
        y = point["medE"][b]; k = np.flatnonzero(y <= .5)
        rc.append(dict(bin=b, first_idx=(int(k[0]) if len(k) else None), recross=(bool(np.any(y[k[0]:] > .5)) if len(k) else None)))
    res["recrossing_half"] = rc
    clean = lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else o
    txt = json.dumps(res, indent=1, default=str).replace("NaN", "null").replace("-Infinity", "null").replace("Infinity", "null")
    Path(a.out).write_text(txt)
    print(f"pooled {nc} cubes ({', '.join(dss)}), groups {gname}; wrote {a.out}")
    if a.check_ensemble:
        REF = json.load(open(a.check_ensemble)); bad = 0
        for b in good:
            e = REF["bins"][b]; pt = res["stats"]["Rp_0.5"]["point"][b]; lo = res["stats"]["Rp_0.5"]["lo"][b]; hi = res["stats"]["Rp_0.5"]["hi"][b]
            d = [abs(pt - e["R_med"]), abs(lo - e["R_med_ci95_between_cubes"][0]), abs(hi - e["R_med_ci95_between_cubes"][1]), abs(Km[b] - e["K_median"])]
            print(f"  ensemble check bin {LAB[b]:7s} R {pt:.6f} vs {e['R_med']:.6f}  CI [{lo:.4f},{hi:.4f}] vs {e['R_med_ci95_between_cubes']}  K {Km[b]:.6f} vs {e['K_median']:.6f}  max|d| {max(d):.2e}")
            bad += max(d) > 1e-5
        s = REF["slopes"]["R_med"]; print(f"  exponent {res['stats']['exp_Rp_0.5']['point']:.6f} vs {s['point_populated']:.6f}; CI {res['stats']['exp_Rp_0.5']['lo']:.4f},{res['stats']['exp_Rp_0.5']['hi']:.4f} vs {s['populated_ci95']}")
        print("  ENSEMBLE REPRODUCED" if bad == 0 else f"  ENSEMBLE MISMATCH in {bad} bins")


if __name__ == "__main__":
    main()
