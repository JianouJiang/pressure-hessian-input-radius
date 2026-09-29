#!/usr/bin/env python3
r"""Collapse histograms of the eventwise remainder E = |B_ext|/|B_p| at R = s eta V^(-1/4) for scaling variables V read in a
neighbourhood of the point, per 192^3 C613 cube, on the same points, cells, s grid and interpolation as analyse_cube.py.  The collapse
histograms of V in {K, AA, max(K, Z)} are recomputed with the code path of analyse_cube.py (gradients of cube_base.py, the discrete ball
indicator at the eight radii) and, with --ref, must equal the cube's analyse_cube.py export exactly.  Variables (evaluation points
[36,156)^3):
  ball       K_b{2,4,8,16}, AA_b{2,4,8,16}: normalised discrete-indicator ball averages of K = K_S/<K_S>_doc and AA = A:A/<A:A>_doc over
             r = 2, 4, 8, 16 points (1.11-8.88 eta), by FFT on the full array (every ball stays inside [4,188))
  displaced  K_dx{2,4,8}, AA_dx{2,4,8}: the value at x + d along array axis 0; K_dz4, AA_dz4 along axis 2
  none       ONE (V = 1, s = R/eta)
Coarse-grained bins: for V in {K_b8, K_b16, AA_b8, AA_b16}, histograms of log10 E at the eight radii in the six standard bins of V (edges
1, 2, 4, 8, 16), with n and the histogram of log10 V per bin.
Usage: SUBCUBE_WORKERS=4 python3 code/neighbourhood_export.py --cube cubes/C613_cube_00/cube.npz --ref per_cube_exports/C613/cube_00/dns.npz \
       --out work/neighbourhood/cube_00.npz"""
import os
os.environ.setdefault("SUBCUBE_WORKERS", "4")
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy import fft as sfft
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
import analyse_cube as ac
from cube_base import gradients, ball_kernel_hat, RADII, COMMON, W

NEWV = ["K_b2", "K_b4", "K_b8", "K_b16", "AA_b2", "AA_b4", "AA_b8", "AA_b16", "K_dx2", "K_dx4", "K_dx8", "AA_dx2", "AA_dx4", "AA_dx8", "K_dz4", "AA_dz4", "ONE"]
K62V = ["K_b8", "K_b16", "AA_b8", "AA_b16"]; B6 = np.array([1, 2, 4, 8, 16], float)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()


def run(u, p):
    t0 = time.time(); N = p.shape[0]; G = gradients(u, p, 8)
    H_ETA, KSM, OMM = base.H_ETA, base.KSM, base.OMM
    R_pts = RADII / H_ETA; r = RADII[COMMON]; margin = int(np.ceil(R_pts[COMMON].max())) + 4; e0, e1 = margin, N - margin; sl = slice(e0, e1)
    Hh = {k: sfft.rfftn(v, workers=W) for k, v in G["H"].items()}
    Sv = {k: v[sl, sl, sl].ravel() for k, v in G["S"].items()}
    Bp = G["Bp"][sl, sl, sl].ravel(); KS = G["KS"][sl, sl, sl].ravel(); Om = G["Om"][sl, sl, sl].ravel(); nS2 = G["nS2"][sl, sl, sl].ravel()
    Kf = G["KS"] / KSM; AAf = (G["nS2"] + G["Om"]) / (4 * KSM); del G
    n = Bp.size; nR = len(COMMON); Bext = np.empty((n, nR), np.float64)
    for a, ri in enumerate(COMMON):
        kh = ball_kernel_hat(N, R_pts[ri], analytic=False)
        T = {k: sfft.irfftn(Hh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in Hh}
        Bext[:, a] = -sum((1 if i == j else 2) * Sv[(i, j)] * T[(i, j)] for (i, j) in Sv)
    del Hh, Sv, T
    K = KS / KSM; Z = Om / OMM; AA = (nS2 + Om) / (4 * KSM); MX = np.maximum(K, Z)
    E = np.abs(Bext) / np.abs(Bp)[:, None]
    ik = np.digitize(K, ac.FK[1:-1]); iz = np.digitize(Z, ac.ZE[1:-1]); cell = ik * ac.NZ + iz
    idx = np.arange(n)
    def interp(Rq):
        inside = (Rq >= r[0]) & (Rq <= r[-1]); kq = np.clip(np.searchsorted(r, Rq), 1, nR - 1)
        t_ = (Rq - r[kq - 1]) / (r[kq] - r[kq - 1]); Eq = E[idx, kq - 1] * (1 - t_) + E[idx, kq] * t_
        return Eq, inside
    def collapse(V):
        h = np.zeros((ac.NCELL, len(ac.SG), len(ac.LEC) - 1), np.uint32); hn = np.zeros((ac.NCELL, len(ac.SG)), np.int64)
        with np.errstate(divide="ignore"): sc = V ** -0.25
        for js, s_ in enumerate(ac.SG):
            Eq, inside = interp(s_ * sc)
            h[:, js] = ac.hist1(ac.l10(Eq[inside]), ac.LEC, cell[inside], ac.NCELL); hn[:, js] = np.bincount(cell[inside], minlength=ac.NCELL)
        return h, hn
    out = dict(n_cell=np.bincount(cell, minlength=ac.NCELL).astype(np.int64), s_grid=ac.SG, edges_Ec=ac.LEC, edges_E=ac.LE, edges_K=ac.LK, common_radii=r,
               variables=np.array(NEWV), k62_variables=np.array(K62V))
    old = [collapse(V) for V in (K, AA, MX)]; out["old_collapse_hist"] = np.stack([o[0] for o in old]); out["old_collapse_n"] = np.stack([o[1] for o in old]); del old
    t_old = time.time() - t0
    fields = {}
    for nm, F in (("K", Kf), ("AA", AAf)):
        Fh = sfft.rfftn(F, workers=W)
        for rb in (2, 4, 8, 16): fields[f"{nm}_b{rb}"] = sfft.irfftn(Fh * ball_kernel_hat(N, rb), s=(N, N, N), workers=W)[sl, sl, sl].ravel()
        for d in (2, 4, 8): fields[f"{nm}_dx{d}"] = F[e0 + d:e1 + d, e0:e1, e0:e1].ravel().copy()
        fields[f"{nm}_dz4"] = F[e0:e1, e0:e1, e0 + 4:e1 + 4].ravel().copy()
        del Fh
    del Kf, AAf
    fields["ONE"] = np.ones(n)
    ch = np.zeros((len(NEWV), ac.NCELL, len(ac.SG), len(ac.LEC) - 1), np.uint32); cn = np.zeros((len(NEWV), ac.NCELL, len(ac.SG)), np.int64)
    for iv, nm in enumerate(NEWV): ch[iv], cn[iv] = collapse(fields[nm])
    out["collapse_hist"] = ch; out["collapse_n"] = cn
    k6 = np.zeros((len(K62V), 6, nR, len(ac.LE) - 1), np.uint32); k6n = np.zeros((len(K62V), 6), np.int64); k6v = np.zeros((len(K62V), 6, len(ac.LK) - 1), np.uint32)
    for iv, nm in enumerate(K62V):
        b = np.digitize(fields[nm], B6); k6n[iv] = np.bincount(b, minlength=6)
        for a in range(nR): k6[iv, :, a] = ac.hist1(ac.l10(E[:, a]), ac.LE, b, 6)
        k6v[iv] = ac.hist1(ac.l10(fields[nm]), ac.LK, b, 6)
    out["k62_hist_E"] = k6; out["k62_n"] = k6n; out["k62_hist_V"] = k6v
    summ = {nm: dict(mean=float(fields[nm].mean()), min=float(fields[nm].min()), corr_with_point=float(np.corrcoef(fields[nm], (K if nm.startswith("K") else AA))[0, 1]) if nm != "ONE" else None)
            for nm in NEWV}
    meta = dict(n_valid=int(n), margin_points=margin, side=N, t_old_s=t_old, t_total_s=time.time() - t0, variable_summary=summ,
                mean_K_over_documented=float(K.mean()))
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", required=True); ap.add_argument("--ref", default=""); ap.add_argument("--out", required=True); ap.add_argument("--crop", action="store_true"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); t0 = time.time(); ac.configure("c613", 1.0)
    meta = dict(tag=a.tag, cube=a.cube, numpy=np.__version__, scipy=scipy.__version__, fft_workers=W)
    with np.load(a.cube, allow_pickle=False) as z: u, p, lo = z["u"], z["p"], z["lo"]
    if a.crop and p.shape[0] > 192:
        o = (p.shape[0] - 192) // 2; s_ = slice(o, o + 192); u, p, lo = u[s_, s_, s_], p[s_, s_, s_], lo + o
    assert p.shape == (192, 192, 192) and np.isfinite(p).all() and np.isfinite(u).all(); meta["lo"] = np.asarray(lo).tolist()
    out, m = run(u, p); meta.update(m)
    if a.ref:
        z = np.load(a.ref, allow_pickle=False); meta["ref"] = a.ref; meta["ref_sha256"] = sha(a.ref)
        rep = dict(n_cell_exact=bool(np.array_equal(out["n_cell"], z["n_cell"])), collapse_hist_bitwise=bool(np.array_equal(out["old_collapse_hist"], z["collapse_hist"])),
                   collapse_n_bitwise=bool(np.array_equal(out["old_collapse_n"], z["collapse_n"])),
                   collapse_hist_abs_diff=int(np.abs(out["old_collapse_hist"].astype(np.int64) - z["collapse_hist"].astype(np.int64)).sum()),
                   collapse_hist_total=int(z["collapse_hist"].astype(np.int64).sum()))
        rep["passed"] = bool(rep["n_cell_exact"] and rep["collapse_hist_bitwise"] and rep["collapse_n_bitwise"]); meta["replay"] = rep
    passed = bool(meta.get("replay", {}).get("passed", True)); meta["passed"] = passed
    del out["old_collapse_hist"], out["old_collapse_n"]
    op = Path(a.out); op.parent.mkdir(parents=True, exist_ok=True)
    if passed: np.savez_compressed(op, **out)
    meta["wall_s"] = time.time() - t0; meta["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    op.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(dict(tag=a.tag, passed=passed, replay=meta.get("replay"), wall_s=round(meta["wall_s"]), maxrss_GB=meta["maxrss_GB"])), flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    sys.exit(main())
