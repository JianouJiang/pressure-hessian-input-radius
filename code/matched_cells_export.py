#!/usr/bin/env python3
"""Per-cube export on the finer 10 x 10 strain x enstrophy grid (edges 0, 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16, inf for both
K and Z; cell index ik*10 + iz) for the matched weak-strain comparison of matched_cells_pool.py.  Runs analyse_cube.run unchanged with the
cell constants replaced (the exponent-scan and collapse grids are reduced to p = -1/4, s = 8, which the comparison does not use).
Fields: the stored DNS cube, or the minimal-Lagrangian-map surrogate regenerated exactly as by analyse_cube.py --tag mlm (parent
gradient variance, Hann spectrum of the crop, the construction's generations and displacement factor, seed 26092211 + i for C613 cube i).
Consistency check (every task, before its export is written): the 100 cells aggregated to the 56 cells of analyse_cube.py must reproduce
the analyse_cube.py export of the same field: n_cell and n_cell_bp exact; hist_E, hist_N, hist_K and hist_Z within 1e-5 of the
histogrammed points; sum_x2, sum_b2, sum_nT2 and sum_nH2 within 1e-6 relative in every occupied cell.
Modes: --task '<json>'  or  --batch MANIFEST.json --procs N  (tasks {"cube", "tag": "dns"|"mlm", "seed", "generations", "tau", "ref", "out"};
tasks marked "pilot": true run first and must pass).  Run with SUBCUBE_WORKERS=1.
Usage: SUBCUBE_WORKERS=1 python3 code/matched_cells_export.py --task '{"cube": "cubes/C613_cube_00/cube.npz", "tag": "mlm", "seed": 26092211,
       "generations": 6, "tau": 0.6, "ref": "per_cube_exports/C613/cube_00/mlm.npz", "out": "work/matched_cells/mlm/cube_00.npz"}'"""
import os
os.environ.setdefault("SUBCUBE_WORKERS", "1")                          # single-threaded FFTs per process (before the imports)
import argparse, hashlib, json, resource, sys, time, types
from pathlib import Path
import numpy as np
import scipy
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
import analyse_cube as ac
from cube_base import gradients, spectrum

EDGES = np.array([0, 1 / 16, 1 / 8, .25, .5, 1, 2, 4, 8, 16, np.inf])
MAPK = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7])                        # 10-band strain bin -> fine strain bin of analyse_cube.py
MAPZ = np.array([0, 0, 0, 0, 1, 2, 3, 4, 5, 6])                        # 10-band enstrophy band -> enstrophy band of analyse_cube.py
OLD = (MAPK[:, None] * 7 + MAPZ[None, :]).ravel()                      # 10 x 10 cell -> cell of analyse_cube.py


def patch():
    ac.FK = EDGES.copy(); ac.ZE = EDGES.copy(); ac.NFK = ac.NZ = 10; ac.NCELL = 100
    ac.COARSE_K = np.array([0, 0, 0, 0, 0, 1, 2, 3, 4, 5]); ac.COARSE_Z = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 3])
    ac.PEXP = np.array([-0.25]); ac.SG = np.array([8.0])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()


def aggregate(a):
    """(100, ...) array on the 10 x 10 cells -> (56, ...) array on the cells of analyse_cube.py."""
    res = np.zeros((56,) + a.shape[1:], np.int64 if a.dtype.kind in "iu" else np.float64)
    np.add.at(res, OLD, a.astype(res.dtype)); return res


def replay(out, ref_path):
    z = np.load(ref_path, allow_pickle=False); res = {}
    n = int(z["n_cell"].sum()); nR = z["hist_E"].shape[1]
    res["n_cell_exact"] = bool(np.array_equal(aggregate(out["n_cell"]), z["n_cell"]))
    res["n_cell_bp_exact"] = bool(np.array_equal(out["n_cell_bp"], z["n_cell_bp"]))
    for k, denom in (("hist_E", n * nR), ("hist_N", n * nR), ("hist_K", n), ("hist_Z", n)):
        res[f"{k}_abs_diff_fraction"] = float(np.abs(aggregate(out[k]) - z[k].astype(np.int64)).sum() / max(denom, 1))
    occ = z["n_cell"] > 0
    for k in ("sum_x2", "sum_b2", "sum_nT2", "sum_nH2"):
        a, b = aggregate(out[k])[occ], z[k][occ]
        res[f"{k}_max_rel"] = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    res["passed"] = bool(res["n_cell_exact"] and res["n_cell_bp_exact"]
                         and all(res[f"{k}_abs_diff_fraction"] <= 1e-5 for k in ("hist_E", "hist_N", "hist_K", "hist_Z"))
                         and all(res[f"{k}_max_rel"] <= 1e-6 for k in ("sum_x2", "sum_b2", "sum_nT2", "sum_nH2")))
    res["ref"] = str(ref_path); res["ref_sha256"] = sha256(ref_path)
    return res


def task(t):
    """t: cube, tag ('dns' | 'mlm'), seed, generations, tau, ref, out."""
    t0 = time.time(); patch(); ac.configure("c613", 1.0)
    with np.load(t["cube"], allow_pickle=False) as z: u, p, lo = z["u"], z["p"], z["lo"]
    assert p.shape == (192, 192, 192) and np.isfinite(p).all() and np.isfinite(u).all()
    args = types.SimpleNamespace(tag=t["tag"], dataset="c613", analytic=False, kmean_scale=1.0, spec="hann", seed=int(t["seed"]),
                                 mlm_generations=int(t.get("generations", 6)), mlm_tau=float(t.get("tau", 0.6)))
    if t["tag"] == "mlm":                                                   # as analyse_cube.py --tag mlm (Hann spectrum)
        Nn = p.shape[0]; kmax_n = int(base.KMAX_DNS * Nn / base.NG)
        Gp = gradients(u, p, 8); args._parent_gradvar = float((Gp["nS2"] + Gp["Om"])[4:-4, 4:-4, 4:-4].mean()); del Gp
        e = spectrum(u, Nn)
        from mlm_surrogate import mlm_field
        u, p = mlm_field(Nn, e, args.seed, kmax_n, generations=args.mlm_generations, tau_factor=args.mlm_tau)
    out, meta = ac.run(u, p, lo, args)
    meta.update(cube=t["cube"], cube_sha256=sha256(t["cube"]), construction=dict(generations=args.mlm_generations, tau=args.mlm_tau) if t["tag"] == "mlm" else None,
                interpreter=sys.executable, numpy=np.__version__, scipy=scipy.__version__, fft_workers=base.W, cell_edges=EDGES.tolist())
    meta["replay"] = replay(out, t["ref"]); meta["wall_s"] = time.time() - t0; meta["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    op = Path(t["out"]); op.parent.mkdir(parents=True, exist_ok=True)
    if meta["replay"]["passed"]: np.savez_compressed(op, **out)
    op.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    return dict(out=t["out"], passed=meta["replay"]["passed"], wall_s=meta["wall_s"], maxrss_GB=meta["maxrss_GB"])


def run_task(t):
    try: return task(t)
    except Exception as exc: return dict(out=t["out"], passed=False, error=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task"); ap.add_argument("--batch"); ap.add_argument("--procs", type=int, default=1); a = ap.parse_args()
    if a.task: print(json.dumps(run_task(json.loads(a.task)), indent=1)); raise SystemExit(0)
    tasks = json.loads(Path(a.batch).read_text())["tasks"]
    pilot = [t for t in tasks if t.get("pilot")]; rest = [t for t in tasks if not t.get("pilot")]
    results = [run_task(t) for t in pilot]; print(json.dumps(results, indent=1), flush=True)
    if not all(r["passed"] for r in results): raise SystemExit("consistency check of the pilot tasks failed; nothing else run")
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.procs, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(run_task, rest): results.append(res); print(json.dumps(res), flush=True)
    Path(a.batch).with_suffix(".results.json").write_text(json.dumps(results, indent=1) + "\n")
    bad = [r for r in results if not r["passed"]]; print(f"done: {len(results)} tasks, {len(bad)} failed", flush=True)
    raise SystemExit(1 if bad else 0)
