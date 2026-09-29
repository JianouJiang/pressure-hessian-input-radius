#!/usr/bin/env python3
"""Fitting-range check of the Biot-Savart comparator.
The equal-mean-square radius of the vorticity-induced strain, R_c^S (criterion of Buaria & Pumir 2021), and that of the pressure Hessian,
R_c^H, are fitted against the band-median enstrophy Z over (i) all seven enstrophy bands and (ii) the six bands with Z >= 1/2, the
intense-vorticity range over which Buaria & Pumir quote gamma/4 = 0.17-0.19.  Same exports, radii, bootstrap multiplicities
(2000 between-cube draws, seed 26092404) and support rule as same_point_pool.py.
Usage: python3 code/comparator_fitting_range.py --ladder work/same_point --exports per_cube_exports --out work/comparator_fitting_range.json
(the shipped result is data/pooled_dense/comparator_fitting_range.json)"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "code"))
import same_point_pool as nl
from comparison_stats import fit, ci, multiplicities, NFK, NZ, ZL, hq

ap = argparse.ArgumentParser(); ap.add_argument("--ladder", default="work/same_point"); ap.add_argument("--exports", default="per_cube_exports")
ap.add_argument("--out", default="work/comparator_fitting_range.json"); a = ap.parse_args()
A, M, rc, LK, rep = nl.load(a.ladder, a.exports)
assert rep["passed"], "the same-point exports are not consistent with the analyse_cube.py exports"
mult = multiplicities(nl.R1C["seed"], nl.NCUBE, nl.R1C["draws"]); one = np.ones((1, nl.NCUBE))
bands = {}
for z in range(NZ):
    cells = [k * NZ + z for k in range(NFK)]; n = A["n_cell"][:, cells].sum(1)
    if not nl.supported(n): continue
    pt = nl.radii(A, cells, one, rc); dr = nl.radii(A, cells, mult, rc)
    bands[ZL[z]] = dict(Z=float(10 ** hq(A["hist_Z"][:, cells].sum((0, 1)), LK, .5)), pt=pt, dr=dr)
out = {}
for name, keep in (("all_bands", lambda b: True), ("Z_ge_half", lambda b: bands[b]["Z"] >= 0.5)):
    names = [b for b in bands if keep(b)]; x = np.array([bands[b]["Z"] for b in names])
    res = dict(bands=names, Z_medians=x.tolist())
    for key in ("Rc_S", "Rc_H"):
        p = [float(bands[b]["pt"][key][0][0]) for b in names]
        lo = np.stack([bands[b]["dr"][key][0] for b in names], 1); hi = np.stack([bands[b]["dr"][key][1] for b in names], 1)
        ok = np.all(lo == hi, 1) & np.all(np.isfinite(lo), 1)
        sl = np.array([fit(x, lo[i]) if ok[i] else np.nan for i in range(len(lo))], float)
        res[key] = dict(radii=p, slope=fit(x, p), ci95=ci(sl), undefined_draw_fraction=float(1 - ok.mean()))
    out[name] = res
    print(name, {k: (round(v["slope"], 4), [round(c, 4) for c in v["ci95"]]) for k, v in res.items() if isinstance(v, dict)})
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
