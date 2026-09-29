#!/usr/bin/env python3
r"""Exact decomposition of the difference between the cancellation radii R_Q and R_T of same_point_pool.py.
For a (K, Z) cell c:  rho_Q|c(R) = sum_TQ2/sum_Q2,  rho_H|c(R) = sum_TH2/sum_nH2 (deviatoric),
  D_c = sum_Q2 / ((3/8) sum_nH2),  N_c(R) = sum_TQ2 / ((3/8) sum_TH2),  cell identity rho_Q|c / rho_H|c = N_c / D_c.
Pooling identity over a set C (all non-empty cells of C):  rho_Q^C - rho_H^C = W_C + G_C,
  W_C = sum_c w^H_c (rho_Q|c - rho_H|c),  G_C = sum_c (w^Q_c - w^H_c) rho_Q|c = sum_c w^H_c (D_c/Dbar_C - 1) rho_Q|c,
  w^H_c = sum_nH2_c / sum_C sum_nH2, w^Q_c = sum_Q2_c / sum_C sum_Q2, Dbar_C = sum_c w^H_c D_c.
Radius form: R_Q^(H) = 0.7-crossing of 1 - sum_c w^H_c rho_Q|c; dR_pool = R_Q - R_Q^(H), dR_within = R_Q^(H) - R_T.
D_c < 1 marks cells where the local (isotropic) part of the Hessian is small against its non-local (deviatoric) part; the share of the
weakly strained volume in such cells is reported with its bootstrap interval (2000 draws, seed 26092404).
Inputs: the same-point exports (--ladder, --exports as for same_point_pool.py) and the pooled same-point comparison (--reference), whose
radii are recomputed first as a check.  Output: data/comparisons/same_point_decomposition_C613.json.
Usage: OMP_NUM_THREADS=1 python3 code/same_point_decomposition.py --ladder work/same_point --exports per_cube_exports \
       --reference data/comparisons/same_point_C613.json --out work/same_point_decomposition_C613.json"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import same_point_pool as NLP
from comparison_stats import radius_curves, interval, jsonable, multiplicities, INF, NFK, NZ, NCELL, LAB, ZL, SEL_BIN, cname

T3 = dict(seed=26092404, draws=2000, level=0.95, primary_radii_eta=[6.66, 8.88], cell_reading_radius_eta=8.88,
          replay=dict(radii_tolerance_eta=1e-9, cell_identity_rel=1e-12, pooling_identity_abs=1e-12),
          labels=dict(cell_rule=dict(volume_share_min=0.5, draw_fraction_min=0.975)),
          reference_D={"planar source": 1, "axisymmetric vortex axis": 4, "spherical source centre": "inf", "source-free point": 0})


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ci95(x):
    x = np.asarray(x, float); ok = np.isfinite(x)
    return [float(np.percentile(x[ok], 2.5)), float(np.percentile(x[ok], 97.5))] if ok.sum() >= 2 else [None, None]


def same(a, b, tol):
    """compare published and replayed values (floats, [lo, hi] lists, None/'inf')."""
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)): return False
        return all(same(x, y, tol) for x, y in zip(a, b))
    fa = INF if a in ("inf", INF) else a; fb = INF if b in ("inf", INF) else b
    if fa is None or fb is None: return fa is None and fb is None
    if fa == INF or fb == INF: return fa == fb
    return abs(float(fa) - float(fb)) <= tol


def terms(sums, cells):
    """sums: dict of arrays with a leading draw axis (d, cubes-summed) -> per-draw pooled quantities over `cells`.
    Returns rhoQ, rhoH, W, G, rhoQH (Hessian-weighted Q curve) with shape (d, nR), and per-cell arrays."""
    Q2 = sums["sum_Q2"][:, cells]; H2 = sums["sum_nH2"][:, cells]; TQ = sums["sum_TQ2"][:, cells]; TH = sums["sum_TH2"][:, cells]
    ok = (Q2 > 0) & (H2 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rq = np.where(ok[..., None], TQ / Q2[..., None], 0.0); rh = np.where(ok[..., None], TH / H2[..., None], 0.0)
        wH = H2 / H2.sum(1, keepdims=True); wQ = Q2 / Q2.sum(1, keepdims=True)
        rhoQ = TQ.sum(1) / Q2.sum(1)[:, None]; rhoH = TH.sum(1) / H2.sum(1)[:, None]
        W = (wH[..., None] * (rq - rh)).sum(1); G = ((wQ - wH)[..., None] * rq).sum(1); rhoQH = (wH[..., None] * rq).sum(1)
    return dict(rhoQ=rhoQ, rhoH=rhoH, W=W, G=G, rhoQH=rhoQH)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ladder", default="work/same_point"); ap.add_argument("--exports", default="per_cube_exports")
    ap.add_argument("--reference", default=str(ROOT / "data/comparisons/same_point_C613.json")); ap.add_argument("--out", default="work/same_point_decomposition_C613.json")
    args = ap.parse_args(); Path(args.out).parent.mkdir(parents=True, exist_ok=True); REF = json.loads(Path(args.reference).read_text())
    t0 = time.time(); A, META, rc, LK, rep = NLP.load(args.ladder, args.exports)
    assert rep["passed"], rep
    nR = len(rc); ip = [int(np.argmin(np.abs(rc - r))) for r in T3["primary_radii_eta"]]; icr = int(np.argmin(np.abs(rc - T3["cell_reading_radius_eta"])))
    mult = multiplicities(T3["seed"], NLP.NCUBE, T3["draws"]); one = np.ones((1, NLP.NCUBE))
    R = dict(common_radii_eta=rc, primary_radii_eta=[float(rc[i]) for i in ip])
    conds = {"strain_bins": {LAB[b]: SEL_BIN[b].tolist() for b in range(6)}, "Z_bands": {ZL[z]: [k * NZ + z for k in range(NFK)] for z in range(NZ)},
             "unconditional": {"all": list(range(NCELL))}, "cells": {cname(c): [c] for c in range(NCELL)}}
    # ---------------- check 1: pooled R_Q and R_T against the same-point report (same code path, same draws)
    tol = T3["replay"]["radii_tolerance_eta"]; checks = []; RQT = {}
    for grp, dct in conds.items():
        for name, cells in dct.items():
            if name not in REF["conditions"].get(grp, {}): continue
            pt = NLP.radii(A, cells, one, rc); dr = NLP.radii(A, cells, mult, rc); RQT[(grp, name)] = (pt, dr)
            for k in ("R_Q", "R_T"):
                got_p = NLP.point(pt[k]); got_ci = interval(*dr[k]); pub = REF["conditions"][grp][name][k]
                checks.append(dict(cond=f"{grp}/{name}", radius=k, ok=bool(same(got_p, pub["point"], tol) and same(got_ci, pub["ci95"], tol))))
    n_pub = sum(len(v) for g, v in REF["conditions"].items()); gate1 = dict(n_conditions_published=n_pub, n_checked=len(checks) // 2, all_ok=all(c["ok"] for c in checks), failures=[c for c in checks if not c["ok"]][:10])
    print("replay gate 1", {k: v for k, v in gate1.items() if k != "failures"}, flush=True)
    # ---------------- per-draw pooled sums (draw axis first)
    keys = ("n_cell", "sum_Q2", "sum_nH2", "sum_TQ2", "sum_TH2")
    S1 = {k: np.tensordot(one, A[k], axes=(1, 0)) for k in keys}; SD = {k: np.tensordot(mult, A[k], axes=(1, 0)) for k in keys}
    # ---------------- check 2: the cell and pooling identities
    occ = np.flatnonzero(S1["n_cell"][0] > 0); Q2, H2, TQ, TH = (S1[k][0] for k in ("sum_Q2", "sum_nH2", "sum_TQ2", "sum_TH2"))
    Dc = Q2 / (0.375 * H2); Nc = TQ / (0.375 * TH); lhs = (TQ / Q2[:, None]) / (TH / H2[:, None])
    cell_id = float(np.nanmax(np.abs(lhs[occ] / (Nc[occ] / Dc[occ, None]) - 1)))
    pool_id = 0.0
    for grp in ("strain_bins", "Z_bands", "unconditional"):
        for name, cells in conds[grp].items():
            t = terms(SD, cells); pool_id = max(pool_id, float(np.nanmax(np.abs((t["rhoQ"] - t["rhoH"]) - (t["W"] + t["G"])))))
    gate2 = dict(cell_identity_max_rel=cell_id, pooling_identity_max_abs=pool_id, cell_ok=cell_id <= T3["replay"]["cell_identity_rel"], pooling_ok=pool_id <= T3["replay"]["pooling_identity_abs"])
    R["replay_gate"] = dict(radii=gate1, identities=gate2, passed=bool(gate1["all_ok"] and gate2["cell_ok"] and gate2["pooling_ok"]))
    print("replay gate 2", gate2, flush=True)
    if not R["replay_gate"]["passed"]:
        Path(args.out).write_text(json.dumps(jsonable(R), indent=1) + "\n"); raise SystemExit("consistency checks failed; not executed")
    # ---------------- supported cells (those of the same-point report)
    sup = [c for c in range(NCELL) if cname(c) in REF["conditions"]["cells"]]
    ntot = S1["n_cell"][0].sum(); Dunc = Q2.sum() / (0.375 * H2.sum())
    Dd = SD["sum_Q2"] / (0.375 * SD["sum_nH2"]); Ndd = SD["sum_TQ2"] / (0.375 * SD["sum_TH2"])
    cells_out = {}
    for c in sup:
        cells_out[cname(c)] = dict(volume_fraction=float(S1["n_cell"][0, c] / ntot), D=float(Dc[c]), D_ci95=ci95(Dd[:, c]), D_over_pooled=float(Dc[c] / Dunc),
                                   N_R=[float(x) for x in Nc[c]], N_ci95_at_primary={f"{rc[i]:.2f}": ci95(Ndd[:, c, i]) for i in ip},
                                   a_c=float(abs(np.log(Nc[c, icr]))), b_c=float(abs(np.log(Dc[c]))),
                                   rhoQ_over_rhoH_at_cell_radius=float(lhs[c, icr]))
    weak = [c for c in sup if c in SEL_BIN[0]]
    vol_w = SD["n_cell"][:, weak]; share_dlt1 = (vol_w * (Dd[:, weak] < 1)).sum(1) / SD["n_cell"][:, SEL_BIN[0]].sum(1)
    R["D_cells"] = dict(pooled_valid_region_D=float(Dunc), cells=cells_out,
                        K_lt_1=dict(share_of_K_lt_1_volume_in_supported_cells_with_D_lt_1=dict(point=float((S1["n_cell"][0, weak] * (Dc[weak] < 1)).sum() / S1["n_cell"][0, SEL_BIN[0]].sum()), ci95=ci95(share_dlt1)),
                                    supported_share_of_K_lt_1_volume=float(S1["n_cell"][0, weak].sum() / S1["n_cell"][0, SEL_BIN[0]].sum())))
    # ---------------- W, G and the radius form per pooled set
    def lab_one(Wd, Gd, Wp, Gp, s):
        ciW, ciG = ci95(Wd), ci95(Gd)
        resW = ciW[0] is not None and ((s > 0 and ciW[0] > 0) or (s < 0 and ciW[1] < 0)); resG = ciG[0] is not None and ((s > 0 and ciG[0] > 0) or (s < 0 and ciG[1] < 0))
        incW = ciW[0] is not None and ciW[0] <= 0 <= ciW[1]; incG = ciG[0] is not None and ciG[0] <= 0 <= ciG[1]
        if resG and not resW: return "POOLING-DRIVEN"
        if resW and incG: return "WITHIN-CELL"
        if resW and resG: return "MIXED"
        return "UNRESOLVED"
    pooled = {}
    for grp in ("strain_bins", "Z_bands", "unconditional"):
        pooled[grp] = {}
        for name, cells in conds[grp].items():
            if S1["n_cell"][0, cells].sum() == 0: continue
            tp = terms(S1, cells); td = terms(SD, cells)
            ent = dict(volume_fraction=float(S1["n_cell"][0, cells].sum() / ntot), rhoQ_minus_rhoH=[float(x) for x in (tp["rhoQ"] - tp["rhoH"])[0]], W=[float(x) for x in tp["W"][0]], G=[float(x) for x in tp["G"][0]],
                       Dbar=float(S1["sum_Q2"][0, cells].sum() / (0.375 * S1["sum_nH2"][0, cells].sum())))
            labs = []
            for i in ip:
                s = float(np.sign((tp["rhoQ"] - tp["rhoH"])[0, i]))
                ent[f"at_{rc[i]:.2f}"] = dict(sign=s, diff=float((tp["rhoQ"] - tp["rhoH"])[0, i]), diff_ci95=ci95((td["rhoQ"] - td["rhoH"])[:, i]),
                                              W=float(tp["W"][0, i]), W_ci95=ci95(td["W"][:, i]), G=float(tp["G"][0, i]), G_ci95=ci95(td["G"][:, i]),
                                              label=lab_one(td["W"][:, i], td["G"][:, i], tp["W"][0, i], tp["G"][0, i], s))
                labs.append(ent[f"at_{rc[i]:.2f}"]["label"])
            ent["pooling_label"] = labs[0] if all(l == labs[0] for l in labs) else "UNRESOLVED"
            # radius form
            def rad(curve, md_rows):
                return radius_curves(rc, 1 - curve, 0.7, True)
            (qlo, qhi) = rad(tp["rhoQ"], 1); (hlo, hhi) = rad(tp["rhoQH"], 1); (tlo, thi) = rad(tp["rhoH"], 1)
            (Qlo, Qhi) = rad(td["rhoQ"], 1); (Hlo, Hhi) = rad(td["rhoQH"], 1); (Tlo, Thi) = rad(td["rhoH"], 1)
            pt = lambda lo, hi: float(lo[0]) if lo[0] == hi[0] else [float(lo[0]), float(hi[0])]
            ent["radius_form"] = dict(R_Q=pt(qlo, qhi), R_Q_H_weighted=pt(hlo, hhi), R_T=pt(tlo, thi),
                                      dR_pool=dict(point=(float(qlo[0] - hhi[0]) if qlo[0] == qhi[0] and hlo[0] == hhi[0] else [float(qlo[0] - hhi[0]), float(qhi[0] - hlo[0])]), ci95=interval(Qlo - Hhi, Qhi - Hlo)),
                                      dR_within=dict(point=(float(hlo[0] - thi[0]) if hlo[0] == hhi[0] and tlo[0] == thi[0] else [float(hlo[0] - thi[0]), float(hhi[0] - tlo[0])]), ci95=interval(Hlo - Thi, Hhi - Tlo)))
            # cell reading (supported cells of C) at the cell-reading radius
            sc = [c for c in cells if c in sup]
            if sc:
                a = np.abs(np.log(Ndd[:, sc, icr])); b = np.abs(np.log(Dd[:, sc])); v = SD["n_cell"][:, sc] / SD["n_cell"][:, sc].sum(1, keepdims=True)
                vn = (v * (a < 0.5 * b)).sum(1); vu = (v * (a > b)).sum(1); frac = T3["labels"]["cell_rule"]["draw_fraction_min"]; vm = T3["labels"]["cell_rule"]["volume_share_min"]
                a1 = np.abs(np.log(Nc[sc, icr])); b1 = np.abs(np.log(Dc[sc])); v1 = S1["n_cell"][0, sc] / S1["n_cell"][0, sc].sum()
                lab = "NORMALISATION-DOMINATED" if np.mean(vn >= vm) >= frac else ("NUMERATOR-DOMINATED" if np.mean(vu >= vm) >= frac else "MIXED")
                ent["cell_reading"] = dict(radius_eta=float(rc[icr]), supported_cells=len(sc), V_norm=float((v1 * (a1 < 0.5 * b1)).sum()), V_norm_ci95=ci95(vn), V_num=float((v1 * (a1 > b1)).sum()), V_num_ci95=ci95(vu),
                                           fraction_draws_V_norm_ge_half=float(np.mean(vn >= vm)), fraction_draws_V_num_ge_half=float(np.mean(vu >= vm)), label=lab)
            pooled[grp][name] = ent
    R["pooled"] = pooled
    w = pooled["strain_bins"][LAB[0]]
    R["headline_weak_bin"] = dict(pooling_label=w["pooling_label"], cell_label=w.get("cell_reading", {}).get("label"), at=[w[f"at_{rc[i]:.2f}"] for i in ip], radius_form=w["radius_form"])
    R["reference_D"] = T3["reference_D"]; R["runtime_s"] = time.time() - t0
    out = Path(args.out); out.write_text(json.dumps(jsonable(R), indent=1) + "\n")
    print("weak bin:", R["headline_weak_bin"]["pooling_label"], R["headline_weak_bin"]["cell_label"], flush=True)
    for grp in ("strain_bins", "Z_bands", "unconditional"):
        for name, e in pooled[grp].items():
            a = e[f"at_{rc[ip[1]]:.2f}"]
            print(f"  {grp:13s} {name:8s} vol={e['volume_fraction']:.3f} Dbar={e['Dbar']:.3f} diff={a['diff']:+.4f} W={a['W']:+.4f} {a['W_ci95']} G={a['G']:+.4f} {a['G_ci95']} pool={e['pooling_label']} cell={e.get('cell_reading', {}).get('label')} RQ={e['radius_form']['R_Q']} RQH={e['radius_form']['R_Q_H_weighted']} RT={e['radius_form']['R_T']}", flush=True)
    print("wrote", out, f"{R['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
