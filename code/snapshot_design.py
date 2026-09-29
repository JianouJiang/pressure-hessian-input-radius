#!/usr/bin/env python3
"""Cube designs of the stored R_lambda ~ 1300 snapshots of the JHTDB dataset isotropic8192 other than snapshot 4 (whose ten cubes are
data/design/cubes/C1301_cube_XX.json): README snapshots 0, 1, 2 and 3 (service time indices 1, 2, 3 and 4).
Rule (that of the snapshot-4 cubes, one seed per snapshot): cube origins rng.integers(0, 501, size=3) * 16 per draw (numpy
default_rng(seed)), i.e. uniform on the 16-point block lattice with coordinates in [0, 8000]; a draw is rejected if its cube overlaps an
accepted one (Chebyshev distance < 192 on all three axes); the first 10 accepted draws are the cubes, the next 2 ordered spares replace
only a cube that fails the integrity check (all blocks present and finite; Poisson-residual RMS / RMS(2Q) on the central 160^3 region
inside poisson_gate_range = [min/2, 2 max] of the ratios of the ten snapshot-4 cubes; code/snapshot_qc.py).
Writes data/design/snapshots_c1301.json and one design file per cube, data/design/cubes/C1301_s<k>_cube_XX.json and
C1301_s<k>_spare_XX.json, the input of code/acquire_cube.py and code/assemble_cube.py.  Existing files are overwritten; rerunning
reproduces them exactly (--check compares without writing).
Usage: python3 code/snapshot_design.py [--root <repository root>] [--check]"""
import argparse, json, sys
from pathlib import Path
import numpy as np

# snapshot table of the JHTDB isotropic8192 README (nu = 4.385e-05 for snapshots 0-4)
README = {
    "s0": dict(readme_snapshot=0, time_index=1, run_label="7N.apr03", time=3.7952, R_lambda=1256.8, eps=1.3668, eta=4.9837e-4, kmax_eta=1.92, L1=1.2438, seed=26092931),
    "s1": dict(readme_snapshot=1, time_index=2, run_label="6A.dec22", time=2.3938, R_lambda=1285.3, eps=1.2683, eta=5.0778e-4, kmax_eta=1.96, L1=1.1862, seed=26092711),
    "s2": dict(readme_snapshot=2, time_index=3, run_label="q6.lag", time=4.2912, R_lambda=1271.5, eps=1.3536, eta=4.9958e-4, kmax_eta=1.93, L1=1.2792, seed=26092932),
    "s3": dict(readme_snapshot=3, time_index=4, run_label="F6.lag", time=4.9124, R_lambda=1284.6, eps=1.3612, eta=4.9888e-4, kmax_eta=1.93, L1=1.3192, seed=26092933),
}
NU = 4.385e-05; SIDE = 192; BLOCK = 16; POISSON = [0.01063521951523612, 0.1264316245841411]


def draw(seed, n=12):
    rng = np.random.default_rng(seed); acc = []
    while len(acc) < n:
        o = rng.integers(0, 501, size=3) * 16
        if all(np.max(np.abs(o - q)) >= SIDE for q in acc):
            acc.append(o)
    return [list(map(int, o)) for o in acc]


def build():
    files, design = {}, {}
    for key, c in README.items():
        o = draw(c["seed"]); names = [f"cube_{i:02d}" for i in range(10)] + ["spare_10", "spare_11"]
        for nm, lo in zip(names, o):
            files[f"data/design/cubes/C1301_{key}_{nm}.json"] = dict(simulation="C1301", snapshot=c["readme_snapshot"], dataset="isotropic8192",
                time_index=c["time_index"], origin_native_0based=lo, side_points=SIDE, block_points=BLOCK, origin_seed=c["seed"],
                role="cube" if nm.startswith("cube") else "spare")
        design[key] = dict(c, nu=NU, tau_eta=float(np.sqrt(NU / c["eps"])), h_over_eta=float(2 * np.pi / 8192 / c["eta"]),
                           targets=dict(zip(names[:10], o[:10])), spares=dict(zip(names[10:], o[10:])))
    files["data/design/snapshots_c1301.json"] = dict(
        dataset="isotropic8192", snapshots=design, side_points=SIDE, block_points=BLOCK, valid_side_points=160, poisson_gate_range=POISSON,
        poisson_gate_basis="[min/2, 2 max] of the Poisson-residual ratios of the ten snapshot-4 cubes (0.0213 to 0.0632)",
        rule="rng.integers(0, 501, size=3) * 16 per draw with numpy default_rng(seed); reject Chebyshev overlap < 192; first 10 accepted = "
             "cubes, next 2 = ordered spares used only to replace a cube that fails the integrity check",
        integrity_check=["all blocks present and finite", "Poisson residual RMS / RMS(2Q) on the central 160^3 (eighth-order differences) inside "
                         "poisson_gate_range (code/snapshot_qc.py)"],
        acquisition="code/acquire_cube.py and code/assemble_cube.py with the per-cube design files",
        analysis="code/dense_analysis.py --dataset c1301_s<k> --analytic with the snapshot's documented constants; pooled with code/pool_dense.py")
    return {k: json.dumps(v, indent=1, sort_keys=True) + "\n" for k, v in files.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1])); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); root = Path(a.root); changed = []
    for rel, text in build().items():
        p = root / rel; old = p.read_text() if p.exists() else None
        if old != text:
            changed.append(rel)
            if not a.check: p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    for key, c in README.items(): print(key, "seed", c["seed"], "first cubes", draw(c["seed"], 3))
    if a.check:
        print("all design files reproduced" if not changed else f"{len(changed)} files differ: {changed[:4]}"); sys.exit(1 if changed else 0)
    print(f"{len(changed)} files written or updated under {root / 'data/design'}")


if __name__ == "__main__":
    main()
