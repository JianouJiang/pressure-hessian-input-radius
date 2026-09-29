#!/usr/bin/env python3
r"""Range of the Poisson residual RMS(tr H - 2Q)/RMS(2Q) over the analysed C1301 cubes of the five snapshots, for Table I.
Each NAME=glob group lists the JSON records of one snapshot: the .json records of analyse_cube.py exports (key
poisson_residual_rms_over_rms_2Q) or the outputs of snapshot_qc.py saved as JSON (key poisson_ratio).  Records of cubes that failed the
integrity check ("qc": "fail", or a finite fraction below 1) are skipped.
Usage: python3 code/poisson_range.py --out work/poisson_C1301.json s4="per_cube_exports/C1301/cube_*/dns.json" \
       s1="work/qc/C1301_s1_cube_*.json" s0="work/qc/C1301_s0_cube_*.json" s2="work/qc/C1301_s2_cube_*.json" s3="work/qc/C1301_s3_cube_*.json"
(the shipped result is data/pooled_dense/poisson_C1301.json)"""
import argparse, glob, json
from pathlib import Path


def ratio(rec):
    return rec.get("poisson_residual_rms_over_rms_2Q", rec.get("poisson_ratio"))


ap = argparse.ArgumentParser(); ap.add_argument("groups", nargs="+"); ap.add_argument("--out", default="work/poisson_C1301.json"); a = ap.parse_args()
v = {}
for g in a.groups:
    name, pat = g.split("=", 1); recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(pat))]
    x = [ratio(r) for r in recs if r.get("qc", "pass") == "pass" and r.get("finite_fraction", 1.0) == 1.0 and ratio(r) is not None]
    if x: v[name] = x
allv = [x for xs in v.values() for x in xs]
res = dict(per_snapshot={k: dict(n=len(x), min=min(x), max=max(x)) for k, x in v.items() if x}, n=len(allv),
           range=f"{100 * min(allv):.1f}--{100 * max(allv):.1f}")
p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(res, indent=1) + "\n"); print(res)
