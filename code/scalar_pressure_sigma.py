#!/usr/bin/env python3
"""Pool the gradient pass of scalar_pressure_export.py (--mode sigma; no radius, no pressure evaluation) over the ten extended C613 cubes
into sigma_A, the pooled standard deviation of Q over all evaluation points (equal weight per point): the normalisation of the Q/sigma_A
bins of the scalar-pressure comparison.
Usage: python3 code/scalar_pressure_sigma.py --dir work/scalar_pressure/sigma --out work/scalar_pressure_sigma.json
(the shipped result is data/comparisons/scalar_pressure_sigma.json)"""
import argparse, json
from pathlib import Path
import numpy as np
CUBES = ["ext_00", "ext_01", "ext_02", "ext_03", "ext_04", "ext_06", "ext_07", "ext_08", "ext_10", "ext_11"]
NU, EPS = 1.732e-4, 1.4245; KSM = EPS / (4 * NU)                                   # documented <K_S>; <Q_W>_doc = <W:W>_doc / 2 = K_SM
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="work/scalar_pressure/sigma"); ap.add_argument("--out", default="work/scalar_pressure_sigma.json"); a = ap.parse_args()
rows = [json.loads((Path(a.dir) / f"{c}.json").read_text()) for c in CUBES]
assert all(r["passed"] and r["n"] == 1728000 for r in rows)
n = sum(r["n"] for r in rows); sQ = sum(r["sum_Q"] for r in rows); sQ2 = sum(r["sum_Q2"] for r in rows); sWW = sum(r["sum_WW"] for r in rows)
sigma = float(np.sqrt(sQ2 / n - (sQ / n) ** 2)); QW = sWW / (2 * n)
out = dict(rule="pooled standard deviation of Q_A = Q over all evaluation points of the ten cubes, equal weight per point",
           cubes=CUBES, n=n, mean_Q=sQ / n, sigma_A=sigma, mean_Q_W=QW, sigma_A_over_mean_Q_W=sigma / QW, mean_Q_W_over_documented=QW / KSM,
           per_cube=[dict(cube=c, sigma=float(np.sqrt(r["sum_Q2"] / r["n"] - (r["sum_Q"] / r["n"]) ** 2)), mean_Q_W=r["sum_WW"] / (2 * r["n"]),
                          poisson=r["poisson_residual_rms_over_rms_2Q"]) for c, r in zip(CUBES, rows)])
p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("n", "mean_Q", "sigma_A", "mean_Q_W", "sigma_A_over_mean_Q_W", "mean_Q_W_over_documented")}))
