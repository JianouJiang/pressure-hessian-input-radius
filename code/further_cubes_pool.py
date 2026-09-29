#!/usr/bin/env python3
r"""Tests of the comparison results on the 20 further C613 cubes (data/design/cubes/C613_further_XX.json with "used": true), placed
after the comparisons on the 40 original cubes had been specified.  Claims, with 98.75 % intervals (seed 26092541, 2000 between-cube draws):
  C0  four-bin (K < 8) slope of ln R_med on ln K (pooled bin medians), from the analyse_cube.py DNS exports: interval inside (-0.40, -0.10)
  C1  unconditional R_c^H / R_c^S (equal-mean-square criterion of Buaria & Pumir; same_point_pool.radii on same-point exports): upper
      bound below 0.9
  C2  matched weak-strain contrast Delta_std on the support cells of the 10 x 10 comparison (data/comparisons/matched_cells_C613.json):
      lower bound above 0
  C3  the same on the support cells with Z < 1/2: lower bound above 0;  C3' (97.5 %) the same with Z >= 1/2: upper bound below 0
Outcome labels CONFIRMED / CONTRADICTED / NOT CONFIRMED.  Cells with fewer than 2000 pooled points in either field are dropped; coverage
below 90 % of the reference volume is flagged as partial support.  Histogram quantiles of the reweighted surrogate use fractional weights
(comparison_stats.hq).
Inputs: --dir with one sub-directory per cube holding dns.npz (analyse_cube.py --tag dns), ladder.npz (same_point_export.py),
cells_dns.npz and cells_mlm.npz (matched_cells_export.py; surrogate seed 26092611 + j for further cube j).
Usage: OMP_NUM_THREADS=1 python3 code/further_cubes_pool.py --dir work/further_cubes --out work/further_cubes_C613.json
(the shipped result is data/comparisons/further_cubes_C613.json)"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from cube_base import crossing, cval, fit
from comparison_stats import hq, radius_curves, multiplicities, jsonable, INF, SEL_BIN
import same_point_pool as NLP

E = ["0", "1/16", "1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "inf"]; NB = 10
SEED, DRAWS, LEVEL, MIN_POINTS, PARTIAL_BELOW, MIN_CUBES = 26092541, 2000, 0.9875, 2000, 0.9, 12
ZLT = [c for c in range(50) if c % NB <= 3]                 # K < 1 and Z < 1/2: reference volume of C3
ZGE = [c for c in range(50) if c % NB >= 4]                 # K < 1 and Z >= 1/2: reference volume of C3'
C3P_LEVEL = 0.975
SBC = SBC3 = SBC3P = None                                   # support cells, set from --support


def cname(c): return f"K[{E[c // NB]},{E[c // NB + 1]}) x Z[{E[c % NB]},{E[c % NB + 1]})"


def support_cells(path):
    """support cells of the 10 x 10 comparison (K < 1), all and split at Z = 1/2"""
    cells = json.loads(Path(path).read_text())["support"]["cells"]
    sbc = [c for c in range(50) if cname(c) in cells]
    return sbc, [c for c in sbc if c % NB <= 3], [c for c in sbc if c % NB >= 4]


def files(root, ids):
    b = Path(root)
    return dict(dns=[b / f"{c}/dns.npz" for c in ids], ladder=[b / f"{c}/ladder.npz" for c in ids], sbd=[b / f"{c}/cells_dns.npz" for c in ids],
                sbm=[b / f"{c}/cells_mlm.npz" for c in ids])


def pct(level): a = (100 - 100 * level) / 2; return a, 100 - a


def civ(x, level):
    x = np.asarray(x, float); ok = np.isfinite(x); lo, hi = pct(level)
    return [float(np.percentile(x[ok], lo)), float(np.percentile(x[ok], hi))] if ok.sum() >= 2 else [None, None]


def iv(lo_b, hi_b, level):
    ok = np.isfinite(lo_b) & ~np.isnan(hi_b); lo, hi = pct(level)
    if ok.sum() < 2: return [None, None]
    return [float(np.percentile(lo_b[ok], lo)), float(np.percentile(hi_b[ok], hi)) if np.all(np.isfinite(hi_b[ok])) else INF]


def c0(files, mult, level):
    Z = [np.load(f, allow_pickle=False) for f in files]; LE = Z[0]["edges_E"]; LK = Z[0]["edges_K"]; rc = Z[0]["common_radii"]
    pts, dr, Km = [], [], []
    for b in range(4):
        sel = SEL_BIN[b]; hE = np.stack([z["hist_E"][sel].sum(0) for z in Z]).astype(float); n = np.stack([z["n_cell"][sel].sum() for z in Z]).astype(float)
        hK = np.stack([z["hist_K"][sel].sum(0) for z in Z]).astype(float)
        pts.append(cval(crossing(rc, 10 ** hq(hE.sum(0), LE, .5), .5))); Km.append(float(10 ** hq(hK.sum(0), LK, .5)))
        D = np.tensordot(mult, hE, axes=(1, 0)); md = 10 ** hq(D, LE, .5); r_ = np.array([cval(crossing(rc, m, .5)) for m in md]); r_[(mult @ n) == 0] = np.nan; dr.append(r_)
    Km = np.array(Km); DR = np.stack(dr, 1); sl = np.array([fit(Km, DR[i]) or np.nan for i in range(len(mult))])
    return dict(point=fit(Km, np.array(pts)), ci=civ(sl, level), undefined_fraction=float(np.mean(~np.isfinite(sl))), R_med_bins=[float(x) for x in pts], K_medians=Km.tolist())


def c1(files, mult, level):
    L = [np.load(f, allow_pickle=False) for f in files]; rc = L[0]["common_radii"]
    A = {k: np.stack([z[k] for z in L]).astype(np.float64) for k in ("n_cell", "sum_nS2", "sum_nH2", "sum_Q2", "sum_TS2", "sum_LS2", "sum_TH2", "sum_LH2", "sum_TQ2")}
    A["hist_NS"] = np.stack([z["hist_NS"] for z in L]); A["hist_NH"] = np.stack([z["hist_NH"] for z in L]); cells = list(range(A["n_cell"].shape[1]))
    one = np.ones((1, len(L))); pt = NLP.radii(A, cells, one, rc); d = NLP.radii(A, cells, mult, rc)
    (ls, hs), (lh, hh) = d["Rc_S"], d["Rc_H"]; pS, pH = NLP.point(pt["Rc_S"]), NLP.point(pt["Rc_H"])
    with np.errstate(invalid="ignore", divide="ignore"): ci = iv(lh / hs, np.where(ls > 0, hh / ls, INF), level)
    return dict(point=(pH / pS) if isinstance(pS, float) and isinstance(pH, float) else None, ci=ci, Rc_S=pS, Rc_H=pH, Rc_S_ci=iv(ls, hs, level), Rc_H_ci=iv(lh, hh, level))


def contrast(fd, fm, cells, mult, level, min_points=None, universe=None):
    ZD = [np.load(f, allow_pickle=False) for f in fd]; ZM = [np.load(f, allow_pickle=False) for f in fm]; LE = ZD[0]["edges_E"]; rc = ZD[0]["common_radii"]
    nD = np.stack([z["n_cell"][:50] for z in ZD]).astype(float); nM = np.stack([z["n_cell"][:50] for z in ZM]).astype(float)
    kept = list(cells); dropped = []
    if min_points is not None:
        kept = [c for c in cells if nD[:, c].sum() >= min_points and nM[:, c].sum() >= min_points]; dropped = [dict(cell=cname(c), n_dns=int(nD[:, c].sum()), n_mlm=int(nM[:, c].sum())) for c in cells if c not in kept]
    cov = float(nD[:, kept].sum() / nD.sum()); uni = list(range(50)) if universe is None else universe; cov_u = float(nD[:, kept].sum() / nD[:, uni].sum())
    hD = np.stack([z["hist_E"][kept] for z in ZD]).astype(float); hM = np.stack([z["hist_E"][kept] for z in ZM]).astype(float); nDk = nD[:, kept]; nMk = nM[:, kept]
    def curves(md):
        HD = np.tensordot(md, hD, axes=(1, 0)); HM = np.tensordot(md, hM, axes=(1, 0)); ND = md @ nDk; NM = md @ nMk
        with np.errstate(invalid="ignore", divide="ignore"):
            w = ND / ND.sum(1, keepdims=True); cD = HD.sum(1); cM = (w[:, :, None, None] * HM / NM[:, :, None, None]).sum(1); bad = (NM == 0).any(1)
        mD = 10 ** hq(cD, LE, .5); mM = 10 ** hq(cM, LE, .5); mD[bad] = np.nan; mM[bad] = np.nan; return mD, mM
    mD1, mM1 = curves(np.ones((1, len(ZD)))); pD = radius_curves(rc, mD1, .5); pM = radius_curves(rc, mM1, .5)
    lo = [[], [], [], []]
    for s in range(0, len(mult), 25):
        mD, mM = curves(mult[s:s + 25]); a, b = radius_curves(rc, mD, .5); c, d = radius_curves(rc, mM, .5)
        for L_, v in zip(lo, (a, b, c, d)): L_.append(v)
    loD, hiD, loM, hiM = map(np.concatenate, lo); pt = (pD[0][0] - pM[1][0], pD[1][0] - pM[0][0])
    return dict(delta=float(pt[0]) if pt[0] == pt[1] else [float(pt[0]), float(pt[1])], ci=iv(loD - hiM, hiD - loM, level), R_D=float(pD[0][0]) if pD[0][0] == pD[1][0] else [float(pD[0][0]), float(pD[1][0])],
                R_Mstar=float(pM[0][0]) if pM[0][0] == pM[1][0] else [float(pM[0][0]), float(pM[1][0])], R_D_ci=iv(loD, hiD, level), R_Mstar_ci=iv(loM, hiM, level),
                cells_used=len(kept), cells_dropped=dropped, coverage_of_dns_K_lt_1=cov, coverage_of_reference_volume=cov_u, undefined_draw_fraction=float(np.mean(np.isnan(loD) | np.isnan(loM))),
                censored_draw_fraction=float(np.mean((loD != hiD) | (loM != hiM))))


def outcome(claim, ci):
    lo, hi = ci
    if lo is None: return "NOT CONFIRMED"
    if claim == "C0":
        if -0.40 < lo and hi < -0.10: return "CONFIRMED"
        if hi <= -0.40 or lo >= -0.10: return "CONTRADICTED"
        return "NOT CONFIRMED"
    if claim == "C1":
        if hi is not None and hi != INF and hi < 0.9: return "CONFIRMED"
        return "CONTRADICTED" if lo > 0.9 else "NOT CONFIRMED"
    if lo > 0: return "CONFIRMED"
    return "CONTRADICTED" if (hi is not None and hi != INF and hi < 0) else "NOT CONFIRMED"


def claims(F, n, seed, draws, level, min_points=None):
    mult = multiplicities(seed, n, draws); out = {}
    out["C0"] = c0(F["dns"], mult, level); out["C1"] = c1(F["ladder"], mult, level)
    out["C2"] = contrast(F["sbd"], F["sbm"], SBC, mult, level, min_points); out["C3"] = contrast(F["sbd"], F["sbm"], SBC3, mult, level, min_points, universe=ZLT)
    return out

def main():
    global SBC, SBC3, SBC3P
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="work/further_cubes", help="one sub-directory per cube with dns.npz, ladder.npz, cells_dns.npz, cells_mlm.npz")
    ap.add_argument("--cubes", nargs="+", default=[f"further_{i:02d}" for i in (*range(9), *range(10, 21))])
    ap.add_argument("--support", default=str(ROOT / "data/comparisons/matched_cells_C613.json")); ap.add_argument("--out", default="work/further_cubes_C613.json")
    a = ap.parse_args(); t0 = time.time()
    SBC, SBC3, SBC3P = support_cells(a.support); ids = a.cubes; n = len(ids)
    if n < MIN_CUBES: sys.exit(f"only {n} cubes; at least {MIN_CUBES} are needed")
    F = files(a.dir, ids); R = dict(cube_set=ids, n_cubes=n, seed=SEED, draws=DRAWS, level=LEVEL)
    R["claims"] = claims(F, n, SEED, DRAWS, LEVEL, min_points=MIN_POINTS)
    c3p = contrast(F["sbd"], F["sbm"], SBC3P, multiplicities(SEED, n, DRAWS), C3P_LEVEL, MIN_POINTS, universe=ZGE)
    lo, hi = c3p["ci"]; c3p["outcome"] = "CONFIRMED" if (hi is not None and hi != INF and hi < 0) else ("CONTRADICTED" if (lo is not None and lo > 0) else "NOT CONFIRMED")
    c3p["partial_support"] = bool(c3p["coverage_of_reference_volume"] < PARTIAL_BELOW); c3p["level"] = C3P_LEVEL; R["secondary"] = dict(C3prime=c3p)
    print("C3prime", c3p["outcome"], c3p["delta"], c3p["ci"], flush=True)
    for k in ("C2", "C3"): R["claims"][k]["partial_support"] = bool(R["claims"][k]["coverage_of_reference_volume"] < PARTIAL_BELOW)
    for k, v in R["claims"].items(): v["outcome"] = outcome(k, v["ci"]); print(k, v["outcome"], v.get("point", v.get("delta")), v["ci"], flush=True)
    R["claim_family"] = dict(claims=["C0", "C1", "C2", "C3"], level=LEVEL, outcomes={k: v["outcome"] for k, v in R["claims"].items()})
    R["runtime_s"] = time.time() - t0
    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(jsonable(R), indent=1) + "\n"); print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
