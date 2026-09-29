#!/usr/bin/env python3
r"""Same-point comparison of the pressure Hessian with the vorticity-induced (Biot-Savart) strain and with Q, per cube.
For each valid point of a 192^3 C613 cube (eighth-order differences and the discrete normalised ball indicator of cube_base.py, the
central 120^3 points, the documented normalisation and the 56 strain x enstrophy cells of analyse_cube.py), per cell and at each of the
eight radii 2.22, ..., 17.76 eta:
  sums of |Sd|^2, |T_R Sd|^2, |Sd - T_R Sd|^2, |Hd|^2, |T_R Hd|^2, |Hd - T_R Hd|^2, Q^2 and (T_R Q)^2 (Sd, Hd deviatoric; Frobenius norms),
  and 1200-bin histograms of log10 |T_R Sd|/|Sd| and log10 |T_R Hd|/|Hd|;
and per cube the raw moments (orders 1-4) of the longitudinal gradients dU_i/dx_i (pooled over i) and of dU_y/dx on the valid region.
T_R Sd is the non-local strain S^NL(R) of Buaria & Pumir (2021): their transfer function 3[sin kR - kR cos kR]/(kR)^3 is the Fourier
multiplier of the normalised ball average.
Modes
  --cube PATH --out PATH [--replay DNS_EXPORT]     analyse one cube; with --replay, check the cell counts, the Hessian sums and hist_N
                                                   against the analyse_cube.py export of the same cube and stop on a mismatch
  --mlm-regen PATH --seed S --ref MLM_EXPORT --out  regenerate the minimal-Lagrangian-map surrogate of the cube (6 generations,
                                                   displacement factor 0.6, Hann spectrum), require its cell counts to equal the stored
                                                   export, and record its gradient moments
  --batch MANIFEST.json --procs N                  a list of such tasks in a process pool ({"tasks": [{"kind": "dns", "cube", "out",
                                                   "replay"} or {"kind": "mlm", "cube", "seed", "ref", "out"}, ...]})
Exact regeneration of the surrogate needs the NumPy/SciPy versions of the stored exports (NumPy 2.4, SciPy 1.18).
Usage: python3 code/same_point_export.py --cube cubes/C613_cube_00/cube.npz --replay per_cube_exports/C613/cube_00/dns.npz --out work/same_point/cube_00.npz
       python3 code/same_point_export.py --mlm-regen cubes/C613_cube_00/cube.npz --seed 26092211 --ref per_cube_exports/C613/cube_00/mlm.npz \
               --out work/same_point/mlm_regen_cube_00.json"""
import argparse, json, os, sys, time, resource, hashlib
from pathlib import Path
os.environ.setdefault("SUBCUBE_WORKERS", "1")                          # single-threaded FFTs per process (set before import)
import numpy as np
from scipy import fft as sfft
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
from cube_base import gradients, ball_kernel_hat, RADII, COMMON, spectrum
from analyse_cube import configure, FK, ZE, NZ, NCELL, LE, hist1, l10

W = base.W
PAIRS = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
WT = {(0, 0): 1.0, (1, 1): 1.0, (2, 2): 1.0, (0, 1): 2.0, (0, 2): 2.0, (1, 2): 2.0}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()


def dev(d):
    tr = d[(0, 0)] + d[(1, 1)] + d[(2, 2)]
    return {k: (v - tr / 3 if k[0] == k[1] else v) for k, v in d.items()}


def fro2(d):
    return sum(WT[k] * d[k] ** 2 for k in PAIRS)


def moments(x):
    x = x.astype(np.float64).ravel(); return [float(x.size), float(x.sum()), float((x ** 2).sum()), float((x ** 3).sum()), float((x ** 4).sum())]


def cells_of(KS, Om):
    K = KS / base.KSM; Z = Om / base.OMM
    ik = np.digitize(K, FK[1:-1]); iz = np.digitize(Z, ZE[1:-1]); return ik * NZ + iz


def analyse(u, p):
    """Return exports for one field (arrays over the 56 cells) and gradient moments."""
    N = p.shape[0]; t0 = time.time(); H_ETA = base.H_ETA
    G = gradients(u, p, 8)
    R_pts = RADII / H_ETA; R_sel = COMMON; r = RADII[R_sel]
    margin = int(np.ceil(R_pts[R_sel].max())) + 4; sl = slice(margin, N - margin)
    S = {k: G["S"][k] for k in PAIRS}; H = {k: G["H"][k] for k in PAIRS}; Q = G["Q"]
    cell = cells_of(G["KS"][sl, sl, sl].ravel(), G["Om"][sl, sl, sl].ravel())
    nH2_ref = G["nH2"][sl, sl, sl].ravel()                                 # normalisation of hist_N of the analyse_cube.py export
    w = G["w"]; Ayx = (S[(0, 1)] + 0.5 * w[2])[sl, sl, sl]                   # dU_y/dx = S_xy + w_z/2
    mom = dict(longitudinal=moments(np.concatenate([S[(i, i)][sl, sl, sl].ravel() for i in range(3)])), transverse_dUy_dx=moments(Ayx))
    del G, w, Ayx
    Sh = {k: sfft.rfftn(v, workers=W) for k, v in S.items()}; Hh = {k: sfft.rfftn(v, workers=W) for k, v in H.items()}; Qh = sfft.rfftn(Q, workers=W)
    Sd = dev({k: v[sl, sl, sl].ravel() for k, v in S.items()}); Hd = dev({k: v[sl, sl, sl].ravel() for k, v in H.items()}); Qv = Q[sl, sl, sl].ravel()
    del S, H, Q
    nS2 = fro2(Sd); nH2 = fro2(Hd); n = cell.size; nR = len(R_sel)
    out = dict(common_radii=r, n_cell=np.bincount(cell, minlength=NCELL).astype(np.int64),
               sum_nS2=np.bincount(cell, weights=nS2, minlength=NCELL), sum_nH2=np.bincount(cell, weights=nH2, minlength=NCELL),
               sum_nH2_ref=np.bincount(cell, weights=nH2_ref, minlength=NCELL), sum_Q2=np.bincount(cell, weights=Qv ** 2, minlength=NCELL))
    for key in ("sum_TS2", "sum_LS2", "sum_TH2", "sum_LH2", "sum_TQ2"): out[key] = np.zeros((NCELL, nR))
    hNS = np.zeros((NCELL, nR, len(LE) - 1), np.uint32); hNH = np.zeros_like(hNS)
    for a, ri in enumerate(R_sel):
        kh = ball_kernel_hat(N, R_pts[ri])
        TS = dev({k: sfft.irfftn(Sh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in PAIRS})
        TH = dev({k: sfft.irfftn(Hh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in PAIRS})
        TQ = sfft.irfftn(Qh * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel()
        TS2 = fro2(TS); TH2 = fro2(TH)
        LS2 = sum(WT[k] * (Sd[k] - TS[k]) ** 2 for k in PAIRS); LH2 = sum(WT[k] * (Hd[k] - TH[k]) ** 2 for k in PAIRS)
        out["sum_TS2"][:, a] = np.bincount(cell, weights=TS2, minlength=NCELL); out["sum_LS2"][:, a] = np.bincount(cell, weights=LS2, minlength=NCELL)
        out["sum_TH2"][:, a] = np.bincount(cell, weights=TH2, minlength=NCELL); out["sum_LH2"][:, a] = np.bincount(cell, weights=LH2, minlength=NCELL)
        out["sum_TQ2"][:, a] = np.bincount(cell, weights=TQ ** 2, minlength=NCELL)
        hNS[:, a] = hist1(l10(np.sqrt(TS2 / nS2)), LE, cell, NCELL)
        hNH[:, a] = hist1(l10(np.sqrt(TH2 / nH2_ref)), LE, cell, NCELL)      # identical to hist_N of the analyse_cube.py export
        del TS, TH, TQ, TS2, TH2, LS2, LH2
    out["hist_NS"] = hNS; out["hist_NH"] = hNH
    meta = dict(n_valid=int(n), margin=margin, grid_spacing_over_eta=float(H_ETA), timing_s=time.time() - t0,
                maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, moments=mom, fft_workers=W)
    return out, meta


def replay(out, ref_path):
    """Consistency check against the analyse_cube.py DNS export of the same cube (cell counts exact, sums and histograms to rounding)."""
    z = np.load(ref_path, allow_pickle=False); res = {}
    res["n_cell_exact"] = bool(np.array_equal(out["n_cell"], z["n_cell"]))
    rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    res["sum_nH2_max_rel"] = rel(out["sum_nH2_ref"], z["sum_nH2"]); res["sum_nT2_max_rel"] = rel(out["sum_TH2"], z["sum_nT2"])
    res["hist_N_abs_diff_fraction"] = float(np.abs(out["hist_NH"].astype(np.int64) - z["hist_N"].astype(np.int64)).sum() / max(int(z["n_cell"].sum()) * out["hist_NH"].shape[1], 1))
    res["passed"] = bool(res["n_cell_exact"] and res["sum_nH2_max_rel"] <= 1e-6 and res["sum_nT2_max_rel"] <= 1e-6 and res["hist_N_abs_diff_fraction"] <= 1e-5)
    return res


def task_dns(t):
    configure("c613"); t0 = time.time()
    with np.load(t["cube"], allow_pickle=False) as z: u, p = z["u"], z["p"]
    assert p.shape == (192, 192, 192) and np.isfinite(p).all() and np.isfinite(u).all()
    out, meta = analyse(u, p); meta.update(cube=t["cube"], cube_sha256=sha256(t["cube"]), tag="dns")
    if t.get("replay"):
        meta["replay"] = replay(out, t["replay"])
        if not meta["replay"]["passed"]:
            Path(t["out"]).with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n"); raise SystemExit(f"CONSISTENCY CHECK FAILED {t['cube']}: {meta['replay']}")
    Path(t["out"]).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(t["out"], **out)
    meta["wall_s"] = time.time() - t0; Path(t["out"]).with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    return dict(out=t["out"], wall_s=meta["wall_s"], maxrss_GB=meta["maxrss_GB"], replay=meta.get("replay"))


def task_mlm(t):
    """Regenerate the minimal-Lagrangian-map surrogate of one cube (6 generations, displacement factor 0.6, Hann spectrum, the seed of its
    analyse_cube.py export); its cell counts must equal that export; records its gradient moments."""
    from mlm_surrogate import mlm_field
    configure("c613"); t0 = time.time()
    with np.load(t["cube"], allow_pickle=False) as z: u, p = z["u"], z["p"]
    N = p.shape[0]; kmax_n = int(base.KMAX_DNS * N / base.NG)
    e = spectrum(u, N); um, pm = mlm_field(N, e, int(t["seed"]), kmax_n, generations=6, tau_factor=0.6)
    G = gradients(um, pm, 8); R_pts = RADII / base.H_ETA; margin = int(np.ceil(R_pts[COMMON].max())) + 4; sl = slice(margin, N - margin)
    cell = cells_of(G["KS"][sl, sl, sl].ravel(), G["Om"][sl, sl, sl].ravel()); n_cell = np.bincount(cell, minlength=NCELL).astype(np.int64)
    ref = np.load(t["ref"], allow_pickle=False)["n_cell"]
    Ayx = (G["S"][(0, 1)] + 0.5 * G["w"][2])[sl, sl, sl]
    meta = dict(tag="mlm_regen", cube=t["cube"], seed=int(t["seed"]), n_cell_exact=bool(np.array_equal(n_cell, ref)), n_cell_abs_diff=int(np.abs(n_cell - ref).sum()),
                moments=dict(longitudinal=moments(np.concatenate([G["S"][(i, i)][sl, sl, sl].ravel() for i in range(3)])), transverse_dUy_dx=moments(Ayx)),
                wall_s=time.time() - t0, maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    Path(t["out"]).parent.mkdir(parents=True, exist_ok=True); Path(t["out"]).write_text(json.dumps(meta, indent=1) + "\n")
    return dict(out=t["out"], n_cell_exact=meta["n_cell_exact"], wall_s=meta["wall_s"], maxrss_GB=meta["maxrss_GB"])


def run_task(t):
    try:
        return task_dns(t) if t["kind"] == "dns" else task_mlm(t)
    except SystemExit as exc:
        return dict(out=t["out"], error=str(exc))
    except Exception as exc:                                                   # record, never silently drop
        return dict(out=t["out"], error=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch"); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--cube"); ap.add_argument("--out"); ap.add_argument("--replay")
    ap.add_argument("--mlm-regen"); ap.add_argument("--seed", type=int); ap.add_argument("--ref")
    a = ap.parse_args()
    if a.batch:
        tasks = json.loads(Path(a.batch).read_text())["tasks"]
        gate = [t for t in tasks if t.get("replay")]; rest = [t for t in tasks if not t.get("replay")]
        results = [run_task(t) for t in gate]                                   # consistency checks first, serially
        print(json.dumps(results, indent=1), flush=True)
        if any("error" in r or not (r.get("replay") or {}).get("passed", True) for r in results):
            raise SystemExit("consistency check failed; nothing else run")
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.procs, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(run_task, rest):
                results.append(res); print(json.dumps(res), flush=True)
        Path(a.batch).with_suffix(".results.json").write_text(json.dumps(results, indent=1) + "\n")
        bad = [r for r in results if "error" in r or r.get("n_cell_exact") is False]
        print(f"done: {len(results)} tasks, {len(bad)} problems", flush=True)
        raise SystemExit(1 if bad else 0)
    if a.mlm_regen:
        print(json.dumps(run_task(dict(kind="mlm", cube=a.mlm_regen, seed=a.seed, ref=a.ref, out=a.out)), indent=1))
    else:
        print(json.dumps(run_task(dict(kind="dns", cube=a.cube, out=a.out, replay=a.replay)), indent=1))
