#!/usr/bin/env python3
r"""Pool the exports of neighbourhood_export.py with the analyse_cube.py DNS exports of the same cubes: the collapse spreads on the
(strain bin, enstrophy band) cells of pool_ensemble.py (cells with pooled n >= 20000 and >= 3 cubes with >= 2000 points; s* per cell and
variable = first 1/2-crossing of the median of E against s with coverage >= 0.8; spread = standard deviation of ln s* over the cells),
for K, AA and max(K, Z) (from the analyse_cube.py exports) and every neighbourhood variable, with the between-cube bootstrap of
pool_ensemble.py (default_rng(26092121), 1000 draws).  With --replay the spreads of K, AA and max(K, Z) and the paired AA - K difference
must reproduce the values of data/pooled/ensemble_C613.json to 1e-9 relative.
Primary Delta* = spread(AA_b4) - spread(AA): EQUIVALENT if the 95 % interval lies inside [-0.03, 0.03], else NEIGHBOURHOOD-TIGHTER if its
upper bound < 0, POINTWISE if its lower bound > 0, else UNRESOLVED.  Displacement rho = [spread(ONE) - spread(V_dx4)] / [spread(ONE) -
spread(V)] for V in {AA, K}: RETAINED if lower >= 0.5, LOST if upper < 0.5.  Coarse-grained bins: radius and exponent of R_med against the
bin median of K_b8, K_b16, AA_b8, AA_b16.
Usage: python3 code/neighbourhood_pool.py --dns per_cube_exports/C613/cube_*/dns.npz --neighbourhood work/neighbourhood/cube_*.npz --replay \
       --out work/neighbourhood_C613.json    (the two lists in the same cube order; the shipped result is data/comparisons/neighbourhood_C613.json)"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
from comparison_stats import hq, ci, s_cross, multiplicities, jsonable
from cube_base import crossing, cval, fit
from analyse_cube import NZ, NCELL, COARSE_K, COARSE_Z

LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]; BAND = ["[0,1)", "[1,4)", "[4,16)", ">=16"]
PUB = dict(                      # cell spreads of data/pooled/ensemble_C613.json (checked by --replay)
           K=0.20549592838243214, AA=0.08013100505875834, maxKZ=0.08264277098289503, AA_minus_K=-0.1253649233236738, AA_minus_K_ci95=[-0.1402120701394225, -0.0707235172807099])


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def spread(vals):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    return float(np.std(np.log(v))) if v.size >= 2 else np.nan


def label_delta(c):
    lo, hi = c
    if lo is None: return "UNRESOLVED"
    if lo >= -0.03 and hi <= 0.03: return "EQUIVALENT"
    if hi < 0: return "NEIGHBOURHOOD-TIGHTER"
    if lo > 0: return "POINTWISE"
    return "UNRESOLVED"


def label_rho(c):
    lo, hi = c
    if lo is None: return "UNRESOLVED"
    if lo >= 0.5: return "RETAINED"
    if hi < 0.5: return "LOST"
    return "UNRESOLVED"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dns", nargs="+", required=True); ap.add_argument("--neighbourhood", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=26092121); ap.add_argument("--draws", type=int, default=1000); ap.add_argument("--replay", action="store_true"); a = ap.parse_args(); t0 = time.time()
    assert len(a.dns) == len(a.neighbourhood); nc = len(a.dns)
    D = [np.load(f, allow_pickle=False) for f in a.dns]; T = [np.load(f, allow_pickle=False) for f in a.neighbourhood]
    TM = [json.loads(Path(f).with_suffix(".json").read_text()) for f in a.neighbourhood]; assert all(m["passed"] for m in TM)
    for d, t in zip(D, T): assert np.array_equal(d["n_cell"], t["n_cell"]), "cell counts of the neighbourhood export differ from its analyse_cube.py export"
    LEC = D[0]["edges_Ec"]; SG = D[0]["s_grid"]; LE = D[0]["edges_E"]; LK = D[0]["edges_K"]; rc = D[0]["common_radii"]
    mult = multiplicities(a.seed, nc, a.draws); ND = len(mult)
    cellK = np.arange(NCELL) // NZ; cellZ = np.arange(NCELL) % NZ
    SEL_CELL = {(b, t): np.flatnonzero((COARSE_K[cellK] == b) & (COARSE_Z[cellZ] == t)) for b in range(6) for t in range(4)}
    SEL_BIN = [np.flatnonzero(COARSE_K[cellK] == b) for b in range(6)]
    ncell = np.stack([d["n_cell"] for d in D]).astype(float)
    cells = []
    for b in range(6):
        for t in range(4):
            nn = ncell[:, SEL_CELL[(b, t)]].sum(1)
            if nn.sum() < 2000: continue
            cells.append(dict(cell=(b, t), label=f"K {LAB[b]} x Z {BAND[t]}", n=int(nn.sum()), n_cubes_ge2000=int((nn >= 2000).sum())))
    okcells = [c["cell"] for c in cells if c["n"] >= 20000 and c["n_cubes_ge2000"] >= 3]
    nb_ = [ncell[:, SEL_BIN[b]].sum(1) for b in range(6)]
    ADQ = [b for b in range(6) if nb_[b].sum() >= 20000 and (nb_[b] >= 2000).sum() >= 3]
    old = ["K", "AA", "maxKZ"]; new = [str(v) for v in T[0]["variables"]]; VARS = old + new
    SELS = [(("c",) + c, SEL_CELL[c]) for c in okcells] + [(("b", b), SEL_BIN[b]) for b in ADQ]
    nS, nE = len(SG), len(LEC) - 1
    SST = {v: {} for v in VARS}; SSTD = {v: {} for v in VARS}; SBT = {v: {} for v in VARS}; SBTD = {v: {} for v in VARS}
    for g0 in range(0, len(VARS), 4):                      # 4 variables per pass keeps the local footprint below ~0.6 GB
        grp = VARS[g0:g0 + 4]
        acc = {v: {k: np.zeros((nc, nS, nE), np.float32) for k, _ in SELS} for v in grp}; accn = {v: {k: np.zeros((nc, nS)) for k, _ in SELS} for v in grp}
        for i in range(nc):
            chD = cnD = chT = cnT = None
            if any(v in old for v in grp): chD = D[i]["collapse_hist"]; cnD = D[i]["collapse_n"]
            if any(v in new for v in grp): chT = T[i]["collapse_hist"]; cnT = T[i]["collapse_n"]
            for v in grp:
                ch, cn = (chD[old.index(v)], cnD[old.index(v)]) if v in old else (chT[new.index(v)], cnT[new.index(v)])
                for k, sel in SELS: acc[v][k][i] = ch[sel].sum(0); accn[v][k][i] = cn[sel].sum(0)
            del chD, cnD, chT, cnT
        for v in grp:
            for k, sel in SELS:
                h = acc[v][k].astype(np.float64); nn = accn[v][k]; ntot = ncell[:, sel].sum(1)
                pt = s_cross(10 ** hq(h.sum(0), LEC, .5), nn.sum(0) / max(ntot.sum(), 1), SG); dr = np.empty(ND)
                covd = (mult @ nn) / np.maximum((mult @ ntot)[:, None], 1)
                for s0 in range(0, ND, 250):
                    medd = 10 ** hq(np.tensordot(mult[s0:s0 + 250], h, axes=(1, 0)), LEC, .5)
                    dr[s0:s0 + 250] = [s_cross(medd[i], covd[s0 + i], SG) for i in range(len(medd))]
                if k[0] == "c": SST[v][k[1:]] = pt; SSTD[v][k[1:]] = dr
                else: SBT[v][k[1]] = pt; SBTD[v][k[1]] = dr
            del acc[v], accn[v]
    def sp_draws(v, cl): return np.array([spread([SSTD[v][k][i] for k in cl]) for i in range(ND)])
    R = dict(n_cubes=nc, seed=a.seed, draws=ND, cells=cells, adequate_cells=[f"{c[0]},{c[1]}" for c in okcells], n_adequate_cells=len(okcells),
             adequate_strain_bins=ADQ, variables=VARS)
    # spreads over all adequately sampled cells for every variable; K, AA and max(K, Z) are checked against the ensemble with --replay
    per = {}
    for v in VARS:
        pv = spread([SST[v][k] for k in okcells]); dv = sp_draws(v, okcells)
        per[v] = dict(spread=pv, spread_ci95=ci(dv), n_crossed=int(np.isfinite([SST[v][k] for k in okcells]).sum()), s_star={f"{k[0]},{k[1]}": (float(SST[v][k]) if np.isfinite(SST[v][k]) else None) for k in okcells},
                      strain_bin_spread=spread([SBT[v][b] for b in ADQ]), strain_bin_s_star={str(b): (float(SBT[v][b]) if np.isfinite(SBT[v][b]) else None) for b in ADQ})
        per[v]["_d"] = dv
    dK = per["K"]["_d"]; dA = per["AA"]["_d"]
    rep = dict(K=per["K"]["spread"], AA=per["AA"]["spread"], maxKZ=per["maxKZ"]["spread"], AA_minus_K=per["AA"]["spread"] - per["K"]["spread"], AA_minus_K_ci95=ci(dA - dK))
    if a.replay:
        def rel(x, y): return abs(x - y) / max(abs(y), 1e-300)
        dev = dict(K=rel(rep["K"], PUB["K"]), AA=rel(rep["AA"], PUB["AA"]), maxKZ=rel(rep["maxKZ"], PUB["maxKZ"]), AA_minus_K=rel(rep["AA_minus_K"], PUB["AA_minus_K"]),
                   ci_lo=rel(rep["AA_minus_K_ci95"][0], PUB["AA_minus_K_ci95"][0]), ci_hi=rel(rep["AA_minus_K_ci95"][1], PUB["AA_minus_K_ci95"][1]))
        R["pooling_replay"] = dict(values=rep, published=PUB, relative_deviation=dev, passed=bool(all(x <= 1e-9 for x in dev.values())))
    else:
        R["reference_variables"] = rep
    # comparisons on common crossed cells
    def common(vs): return [k for k in okcells if all(np.isfinite(SST[v][k]) for v in vs)]
    def diff(v1, v2):
        cl = common([v1, v2]); d1 = sp_draws(v1, cl); d2 = sp_draws(v2, cl)
        return dict(point=spread([SST[v1][k] for k in cl]) - spread([SST[v2][k] for k in cl]), ci95=ci(d1 - d2), n_cells=len(cl),
                    spreads=[spread([SST[v1][k] for k in cl]), spread([SST[v2][k] for k in cl])])
    def rho(vd, v):
        cl = common(["ONE", vd, v]); o = sp_draws("ONE", cl); x = sp_draws(vd, cl); y = sp_draws(v, cl)
        pt = (spread([SST["ONE"][k] for k in cl]) - spread([SST[vd][k] for k in cl])) / (spread([SST["ONE"][k] for k in cl]) - spread([SST[v][k] for k in cl]))
        with np.errstate(divide="ignore", invalid="ignore"): rd = (o - x) / (o - y)
        return dict(point=pt, ci95=ci(rd), n_cells=len(cl), spread_ONE=spread([SST["ONE"][k] for k in cl]))
    prim = diff("AA_b4", "AA"); prim["label"] = label_delta(prim["ci95"]); R["primary_Delta_star"] = prim
    R["displacement"] = dict(AA=dict(rho(("AA_dx4"), "AA")), K=dict(rho("K_dx4", "K")))
    for k in R["displacement"]: R["displacement"][k]["label"] = label_rho(R["displacement"][k]["ci95"])
    R["descriptive"] = dict(
        vs_AA={v: diff(v, "AA") for v in new if v != "AA_b4"}, vs_K={v: diff(v, "K") for v in new},
        displacement_curves=dict(AA={d: rho(f"AA_dx{d}", "AA") for d in (2, 4, 8)}, K={d: rho(f"K_dx{d}", "K") for d in (2, 4, 8)}, AA_dz4=rho("AA_dz4", "AA"), K_dz4=rho("K_dz4", "K")),
        r_loss_AA=next((rb for rb in (2, 4, 8, 16) if per[f"AA_b{rb}"]["spread"] >= per["K"]["spread"]), None),
        r_loss_K_b=next((rb for rb in (2, 4, 8, 16) if per[f"K_b{rb}"]["spread"] >= per["K"]["spread"]), None))
    # K62 secondary: radius per coarse-grained bin
    k62 = {}
    kv = [str(v) for v in T[0]["k62_variables"]]
    for iv, v in enumerate(kv):
        H = np.stack([z["k62_hist_E"][iv] for z in T]).astype(float); N6 = np.stack([z["k62_n"][iv] for z in T]).astype(float); HV = np.stack([z["k62_hist_V"][iv] for z in T]).astype(float)
        rows = []; Vm = []; Rm = []; Rd = []
        for b in range(6):
            n = N6[:, b]; adq = bool(n.sum() >= 20000 and (n >= 2000).sum() >= 3)
            if n.sum() == 0: rows.append(dict(bin=LAB[b], n=0)); continue
            med = 10 ** hq(H[:, b].sum(0), LE, .5); Rb = cval(crossing(rc, med, .5)); vmed = float(10 ** hq(HV[:, b].sum(0), LK, .5))
            md = 10 ** hq(np.tensordot(mult, H[:, b], axes=(1, 0)), LE, .5); rd = np.array([cval(crossing(rc, m, .5)) for m in md]); rd[(mult @ n) == 0] = np.nan
            rows.append(dict(bin=LAB[b], n=int(n.sum()), adequate=adq, V_median=vmed, R_med_eta=(float(Rb) if np.isfinite(Rb) else None), R_med_ci95=ci(rd),
                             s_star=(float(Rb / vmed ** -0.25) if np.isfinite(Rb) else None)))
            if adq: Vm.append(vmed); Rm.append(Rb); Rd.append(rd)
        ex = fit(Vm, Rm) if len(Vm) >= 3 else None
        exd = np.array([fit(Vm, [r_[i] for r_ in Rd]) or np.nan for i in range(ND)]) if len(Vm) >= 3 else np.array([np.nan])
        k62[v] = dict(bins=rows, exponent=ex, exponent_ci95=ci(exd))
    R["k62_secondary"] = k62
    for v in VARS: del per[v]["_d"]
    R["per_variable"] = per; R["runtime_s"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(jsonable(R), indent=1) + "\n")
    print(json.dumps(jsonable(dict(replay=R.get("pooling_replay", {}).get("passed"), primary=prim, displacement=R["displacement"])), default=str)[:2500])


if __name__ == "__main__":
    main()
