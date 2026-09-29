#!/usr/bin/env python3
r"""Spectral-resolution test of the intense strain bins: one C613 cube low-passed at k eta = kcut and analysed by dense_analysis.py.
The velocity and pressure of the 192^3 cube are mirror-padded to 384^3 and cut sharply at k eta = kcut (cube_base.lowpass), and the cut
cube is analysed on the same grid with the same discrete ball, radius ladder, margins and documented C613 normalisation as the original.
kcut = 1.93 and 1.35 are the resolutions of C1301 and of the 1024^3 simulation.  The grid spacing stays 0.555 eta, so the test isolates
spectral resolution; the grid-spacing error of the coarse simulations is measured by manufactured_solution.py.  With 40 cubes the two
strongest bins keep about 5e5 points.
Usage: python3 code/dense_lowpass.py --cube cubes/C613_cube_00/cube.npz --kcut 1.93 --rms-json data/pooled_dense/rms_Bp_C613.json \
       --out work/dense/lp193/cube_00.npz        (--rmax is passed on to dense_analysis.py)"""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
from analyse_cube import configure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True); ap.add_argument("--kcut", type=float, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rms-json", default=""); ap.add_argument("--rmax", default="17.77")
    a = ap.parse_args()
    configure("c613")                                             # C613 constants for the cut (ETA, NG, H)
    z = np.load(a.cube); u, p = z["u"], z["p"]
    uf, pf = base.lowpass(u, p, a.kcut)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as td:
        f = Path(td) / "cut.npz"; np.savez(f, u=uf, p=pf); del uf, pf, u, p
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "dense_analysis.py"), "--cube", str(f), "--dataset", "c613", "--rmax", a.rmax, "--out", a.out]
        if a.rms_json: cmd += ["--rms-json", a.rms_json]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
