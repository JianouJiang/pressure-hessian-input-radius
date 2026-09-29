#!/usr/bin/env python3
"""Integrity check of one assembled 192^3 cube (acquire_cube.py + assemble_cube.py): the finite fraction and the Poisson-residual
RMS / RMS(2Q) on the central 160^3 region (eighth-order differences).  The ratio is dimensionless, so no dataset constants enter.
A snapshot cube is accepted if the fraction is 1 and the ratio lies inside poisson_gate_range of data/design/snapshots_c1301.json;
a cube that fails is replaced by the next spare of its snapshot.
Usage: python3 code/snapshot_qc.py cubes/C1301_s0_cube_00/cube.npz"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
z = np.load(sys.argv[1]); u, p = z["u"], z["p"]
fin = float(np.isfinite(u).all(axis=-1).mean() * 0 + np.isfinite(p).mean()) if np.isfinite(u).all() else float(np.isfinite(u).all(axis=-1).mean())
if fin < 1.0:
    print(json.dumps(dict(finite_fraction=fin, poisson_ratio=None))); sys.exit(0)
base.H = 2 * np.pi / 8192
G = base.gradients(u, p, 8); m = 16; s = slice(m, 192 - m)
ratio = float(np.sqrt(np.mean(G["poisson"][s, s, s] ** 2)) / np.sqrt(np.mean((2 * G["Q"][s, s, s]) ** 2)))
print(json.dumps(dict(finite_fraction=1.0, poisson_ratio=ratio)))
