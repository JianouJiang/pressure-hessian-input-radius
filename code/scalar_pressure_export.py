#!/usr/bin/env python3
r"""Same-point comparison of the scalar pressure p and of B_p = -S:H, per 320^3 C613 cube (evaluation points [100,220)^3, h = 0.555 eta),
under the conditional-mean threshold statistic of Vlaykov & Wilczek and the eventwise median statistic.  Everything is exported as per-bin
sums and histograms, so that pooling over cubes is exact and a paired between-cube bootstrap is possible (scalar_pressure_pool.py).
  B side  B_ext(r) = -S : T_r H by the discrete ball indicator (ladder of 1-32 grid points, then every 2 up to 96); B_in(r) = B_p - B_ext(r);
          E_B,t(r) = |B_ext(r) - B_ext(R_t)| / |B_p - B_ext(R_t)| for the truncation radii R_t = 48, 64, 96 grid points
  p side  p_in(r)(x) = sum_{y in D_r} g(y) Q(x+y), g(y) = -h^2/(2 pi |y|) (|y| in grid points), g(0) = -(h^2/2 pi) 2.3800774: the free-space
          Green's function of lap p = 2Q summed over the same ball D_r; one FFT convolution per radius; p_full = p - its mean over the region;
          E_p,t(r) = |p_in(R_t) - p_in(r)| / |p_in(R_t)|
Bins: K = K_S/<K_S>_doc (six standard bins) and Q/sigma_A (nine bins with edges -10, -3, -1, 1, 2, 5, 10, 20; sigma_A from --mode sigma and
scalar_pressure_sigma.py).  Per observable and bin: n, sums of X_in(r) at every radius, of X_full and X_full^2, of X_in(R_t)^2, and
histograms of log10 E_X,t (zero where r > R_t); also sums of Q, Q^2 and W:W over the region.
Modes
  --mode sigma   --arr <cube npz> --out <json>      gradients only (n, sums of Q, Q^2, W:W): the input of scalar_pressure_sigma.py
  --mode gate_a  --out <json>                       check of the p_in code on an analytic Gaussian source (no flow data)
  --mode export  --arr <cube npz> --sigmaA <float> --out <npz> [--gate-b]
                 --gate-b: the mean-value route for every radius r >= 4 points must agree with p_in (RMS difference <= 2 % of RMS p_in)
Usage: SUBCUBE_WORKERS=4 python3 code/scalar_pressure_export.py --mode export --arr cubes/C613_320_ext_00/cube.npz --sigmaA <sigma_A> \
       --gate-b --out work/scalar_pressure/ext_00.npz"""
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
from cube_base import gradients, ball_kernel_hat, RADII, LOGE_EDGES, W

EDGES = np.array([0, 1 / 16, 1 / 8, .25, .5, 1, 2, 4, 8, 16, np.inf]); NC = 100          # strain and enstrophy edges of the 10 x 10 cells
LADDER = list(range(1, 33)) + list(range(34, 97, 2)); RT = [48, 64, 96]                   # radii and truncation radii R_t, in grid points
SELF = 2.3800774                                   # integral of 1/|y| over the unit cube centred on the origin
QA_EDGES = np.array([-10, -3, -1, 1, 2, 5, 10, 20], float); QA_LAB = ["<-10", "[-10,-3)", "[-3,-1)", "[-1,1)", "[1,2)", "[2,5)", "[5,10)", "[10,20)", ">=20"]
K_EDGES = np.array([1, 2, 4, 8, 16], float); K_LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
E0, NE = 100, 120


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
    return h.hexdigest()


def rpts(R):
    """Radius in grid points: the float of the 32-shell ladder cube_base.RADII (bitwise the same kernel as analyse_cube.py), an exact integer beyond it."""
    return float((RADII / base.H_ETA)[R - 1]) if R <= 32 else float(R)


def ladder(u, p, e0, ne, radii, rts, blocks=None, blk_cells=None):
    """Fields (N^3, float32), evaluation region [e0, e0+ne)^3.  Returns the per-cell exports and meta."""
    t0 = time.time(); N = p.shape[0]; KSM, OMM = base.KSM, base.OMM
    assert e0 - max(radii) - 4 >= 0 and e0 + ne + max(radii) + 4 <= N, "ball or stencil leaves the array"
    G = gradients(u, p, 8); sl = slice(e0, e0 + ne)
    Hh = {k: sfft.rfftn(v, workers=W) for k, v in G["H"].items()}
    Sv = {k: v[sl, sl, sl].ravel() for k, v in G["S"].items()}
    Bp = G["Bp"][sl, sl, sl].ravel(); KS = G["KS"][sl, sl, sl].ravel(); Om = G["Om"][sl, sl, sl].ravel()
    pois = float(np.sqrt(np.mean(G["poisson"][sl, sl, sl] ** 2)) / np.sqrt(np.mean((2 * G["Q"][sl, sl, sl]) ** 2)))
    del G
    K = KS / KSM; Z = Om / OMM; cell = np.digitize(K, EDGES[1:-1]) * 10 + np.digitize(Z, EDGES[1:-1])
    if callable(blk_cells): blk_cells = blk_cells(np.bincount(cell, minlength=NC))
    n = Bp.size; nR = len(radii); Bext = np.empty((n, nR), np.float64)
    for a, R in enumerate(radii):
        kh = ball_kernel_hat(N, rpts(R))
        T = {k: sfft.irfftn(Hh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in Hh}
        Bext[:, a] = -sum((1 if i == j else 2) * Sv[(i, j)] * T[(i, j)] for (i, j) in Sv)
    del Hh, Sv, T
    out = dict(radii_pts=np.array(radii), radii_eta=np.array([R * base.H_ETA for R in radii]), rt_pts=np.array(rts), edges_E=ac.LE, edges_K=ac.LK,
               n_cell=np.bincount(cell, minlength=NC).astype(np.int64))
    E_ = np.abs(Bext) / np.abs(Bp)[:, None]
    out["hist_E"] = np.stack([ac.hist1(ac.l10(E_[:, a]), ac.LE, cell, NC) for a in range(nR)], 1)
    out["hist_K"] = ac.hist1(ac.l10(K), ac.LK, cell, NC); out["hist_Z"] = ac.hist1(ac.l10(Z), ac.LK, cell, NC)
    out["sum_x2"] = np.stack([np.bincount(cell, weights=Bext[:, a] ** 2, minlength=NC) for a in range(nR)], 1)
    out["sum_b2"] = np.bincount(cell, weights=Bp ** 2, minlength=NC)
    del E_
    ht = np.zeros((len(rts), NC, nR, len(ac.LE) - 1), np.uint32); ok_t = np.zeros((len(rts), nR), bool)
    if blocks is not None:
        sel = np.isin(cell, blk_cells); bsel = blocks[sel]; NBk = int(blocks.max()) + 1; nb = len(LOGE_EDGES) - 1
        def bh(x):
            bi = np.clip(((ac.l10(x) - ac.LE[0]) / (ac.LE[1] - ac.LE[0])).astype(np.int64), 0, len(ac.LE) - 2)
            return np.bincount(bsel * (len(ac.LE) - 1) + bi, minlength=NBk * (len(ac.LE) - 1)).reshape(NBk, -1).astype(np.uint32)
        out["blk_hist_E"] = np.stack([bh((np.abs(Bext[:, a]) / np.abs(Bp))[sel]) for a in range(nR)], 1)          # (NB, nR, 1200)
        out["blk_hist_Et"] = np.zeros((len(rts), NBk, nR, len(ac.LE) - 1), np.uint32); out["blk_cells"] = np.array(blk_cells); out["blk_n"] = np.bincount(bsel, minlength=NBk)
    for t, Rt in enumerate(rts):
        it = radii.index(Rt); den = np.abs(Bp - Bext[:, it])
        for a, R in enumerate(radii):
            if R > Rt: continue
            Et = np.abs(Bext[:, a] - Bext[:, it]) / den; ht[t, :, a] = ac.hist1(ac.l10(Et), ac.LE, cell, NC); ok_t[t, a] = True
            if blocks is not None: out["blk_hist_Et"][t, :, a] = bh(Et[sel])
    out["hist_Et"] = ht; out["Et_defined"] = ok_t
    meta = dict(n_valid=int(n), side=N, eval_lo=e0, eval_side=ne, poisson_residual_rms_over_rms_2Q_eval=pois, mean_K_over_documented=float(K.mean()),
                mean_Omega_over_documented=float(Om.mean() / OMM), timing_s=time.time() - t0)
    return out, meta, dict(Bext=Bext, Bp=Bp, cell=cell, K=K)


class PKernel:
    """Truncated free-space Green's function of lap p = 2Q on the periodic N^3 grid (offsets in grid points)."""
    def __init__(self, N, h):
        n = np.fft.fftfreq(N, 1 / N); self.N, self.h = N, h
        self.r2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2
        with np.errstate(divide="ignore"):
            self.g = np.where(self.r2 > 0, -h * h / (2 * np.pi * np.sqrt(np.maximum(self.r2, 1e-300))), -(h * h / (2 * np.pi)) * SELF)

    def support(self, R): return self.r2 <= R * R + 1e-9

    def r_eff(self, R): return float((3 * np.count_nonzero(self.support(R)) / (4 * np.pi)) ** (1 / 3))

    def green_hat(self, R): return sfft.rfftn(np.where(self.support(R), self.g, 0.0), workers=W)

    def mv_hat(self, R):
        """Weights of <p_in>_{D_r}(x) = -(h^2/(4 pi r_eff^3)) sum_{y in D_r} Q(x+y)(3 r_eff^2 - |y|^2)."""
        re = self.r_eff(R)
        return sfft.rfftn(np.where(self.support(R), -(self.h ** 2 / (4 * np.pi * re ** 3)) * (3 * re ** 2 - self.r2), 0.0), workers=W)


def gate_a(N=320):
    h = base.H; pk = PKernel(N, h); c = N // 2; s = 4.0; n = np.arange(N) - c
    Q = np.exp(-(n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2) / (2 * s * s)); Qh = sfft.rfftn(Q, workers=W); del Q
    rows = []
    for R in LADDER:
        pin = float(sfft.irfftn(Qh * pk.green_hat(R), s=(N, N, N), workers=W)[c, c, c]); re = pk.r_eff(R)
        ref_e = -2 * s * s * h * h * (1 - np.exp(-re ** 2 / (2 * s * s))); ref_n = -2 * s * s * h * h * (1 - np.exp(-R ** 2 / (2 * s * s)))
        rows.append(dict(R_pts=R, r_eff_pts=re, p_in=pin, ref_r_eff=ref_e, ref_nominal=ref_n, rel_err_r_eff=pin / ref_e - 1, rel_err_nominal=pin / ref_n - 1))
    passed = bool(all(abs(r["rel_err_r_eff"]) <= 0.02 for r in rows if r["R_pts"] >= 4) and all(abs(r["rel_err_nominal"]) <= 0.02 for r in rows if r["R_pts"] >= 5))
    return dict(gate="a", passed=passed, sigma_pts=s, N=N, max_abs_rel_err_r_eff_R_ge_4=max(abs(r["rel_err_r_eff"]) for r in rows if r["R_pts"] >= 4),
                max_abs_rel_err_nominal_R_ge_5=max(abs(r["rel_err_nominal"]) for r in rows if r["R_pts"] >= 5), rows=rows)


def sigma_pass(u, p):
    G = gradients(u, p, 8); sl = slice(E0, E0 + NE); Q = G["Q"][sl, sl, sl].ravel(); Om = G["Om"][sl, sl, sl].ravel()
    return dict(n=int(Q.size), sum_Q=float(Q.sum()), sum_Q2=float((Q ** 2).sum()), sum_WW=float(Om.sum()),
                poisson_residual_rms_over_rms_2Q=float(np.sqrt(np.mean(G["poisson"][sl, sl, sl] ** 2)) / np.sqrt(np.mean((2 * G["Q"][sl, sl, sl]) ** 2))))


def export(u, p, sigmaA, do_gate_b):
    t0 = time.time(); N = p.shape[0]; sl = slice(E0, E0 + NE); meta = {}
    out_tc, meta_tc, keep = ladder(u, p, E0, NE, LADDER, RT); meta["ladder_meta"] = meta_tc; meta["t_ladder_s"] = time.time() - t0
    n_cell_tc = out_tc["n_cell"]; del out_tc
    Bext, Bp, K = keep["Bext"], keep["Bp"], keep["K"]; del keep
    G = gradients(u, p, 8); Qf = G["Q"]; Qe = Qf[sl, sl, sl].ravel().copy(); WWe = G["Om"][sl, sl, sl].ravel().copy(); del G
    p64 = p.astype(np.float64); pe = p64[sl, sl, sl].ravel().copy(); pbar = float(pe.mean())
    pk = PKernel(N, base.H); Qh = sfft.rfftn(Qf, workers=W); del Qf
    n = pe.size; nR = len(LADDER); Pin = np.empty((n, nR), np.float64); gb = []
    ph = sfft.rfftn(p64, workers=W) if do_gate_b else None
    for a, R in enumerate(LADDER):
        Pin[:, a] = sfft.irfftn(Qh * pk.green_hat(R), s=(N, N, N), workers=W)[sl, sl, sl].ravel()
        if do_gate_b and R >= 4:
            pav = sfft.irfftn(ph * ball_kernel_hat(N, R), s=(N, N, N), workers=W)[sl, sl, sl].ravel()
            piav = sfft.irfftn(Qh * pk.mv_hat(R), s=(N, N, N), workers=W)[sl, sl, sl].ravel()
            d = Pin[:, a] - (pe - pav + piav); rms_in = float(np.sqrt(np.mean(Pin[:, a] ** 2)))
            gb.append(dict(R_pts=R, r_eff_pts=pk.r_eff(R), rms_diff_over_rms_p_in=float(np.sqrt(np.mean(d ** 2)) / rms_in), rms_p_in=rms_in,
                           corr=float(np.corrcoef(Pin[:, a], pe - pav + piav)[0, 1])))
    del Qh, ph, p64
    meta["t_p_in_s"] = time.time() - t0
    if do_gate_b:
        meta["gate_b"] = dict(rows=gb, max_rel=max(r["rms_diff_over_rms_p_in"] for r in gb), passed=bool(all(r["rms_diff_over_rms_p_in"] <= 0.02 for r in gb)))
    catK = np.digitize(K, K_EDGES); catQ = np.digitize(Qe / sigmaA, QA_EDGES); cats = dict(K=(catK, 6), QA=(catQ, 9))
    out = dict(radii_pts=np.array(LADDER), radii_eta=np.array([R * base.H_ETA for R in LADDER]), rt_pts=np.array(RT), edges_E=ac.LE,
               sigmaA=np.array(sigmaA), p_mean_region=np.array(pbar), n_cell_tc=n_cell_tc)
    X = dict(p=dict(full=pe - pbar), B=dict(full=Bp))
    Bin = Bp[:, None] - Bext
    for bs, (cat, nc) in cats.items():
        out[f"n_{bs}"] = np.bincount(cat, minlength=nc).astype(np.int64)
        out[f"sum_Q_{bs}"] = np.bincount(cat, weights=Qe, minlength=nc); out[f"sum_Q2_{bs}"] = np.bincount(cat, weights=Qe ** 2, minlength=nc)
        out[f"sum_K_{bs}"] = np.bincount(cat, weights=K, minlength=nc)
        for x, Xin in (("p", Pin), ("B", Bin)):
            out[f"S_in_{x}_{bs}"] = np.stack([np.bincount(cat, weights=Xin[:, a], minlength=nc) for a in range(nR)], 1)
            out[f"S_full_{x}_{bs}"] = np.bincount(cat, weights=X[x]["full"], minlength=nc); out[f"SS_full_{x}_{bs}"] = np.bincount(cat, weights=X[x]["full"] ** 2, minlength=nc)
            out[f"SS_inRt_{x}_{bs}"] = np.stack([np.bincount(cat, weights=Xin[:, LADDER.index(Rt)] ** 2, minlength=nc) for Rt in RT], 1)
            out[f"hist_Et_{x}_{bs}"] = np.zeros((len(RT), nc, nR, len(ac.LE) - 1), np.uint32)
    del Bin
    for t, Rt in enumerate(RT):
        it = LADDER.index(Rt); denB = np.abs(Bp - Bext[:, it]); denP = np.abs(Pin[:, it])
        for a, R in enumerate(LADDER):
            if R > Rt: continue
            lEB = ac.l10(np.abs(Bext[:, a] - Bext[:, it]) / denB); lEP = ac.l10(np.abs(Pin[:, it] - Pin[:, a]) / denP)
            for bs, (cat, nc) in cats.items():
                out[f"hist_Et_B_{bs}"][t, :, a] = ac.hist1(lEB, ac.LE, cat, nc); out[f"hist_Et_p_{bs}"][t, :, a] = ac.hist1(lEP, ac.LE, cat, nc)
    meta.update(n=int(n), sum_Q=float(Qe.sum()), sum_Q2=float((Qe ** 2).sum()), sum_WW=float(WWe.sum()), p_mean_region=pbar, sigmaA=sigmaA,
                QA_labels=QA_LAB, K_labels=K_LAB, mean_K_over_documented=float(K.mean()), t_total_s=time.time() - t0)
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["sigma", "gate_a", "export"], required=True); ap.add_argument("--arr"); ap.add_argument("--sigmaA", type=float)
    ap.add_argument("--gate-b", action="store_true"); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="")
    a = ap.parse_args(); t0 = time.time(); ac.configure("c613", 1.0)
    meta = dict(mode=a.mode, tag=a.tag, numpy=np.__version__, scipy=scipy.__version__, fft_workers=W)
    op = Path(a.out); op.parent.mkdir(parents=True, exist_ok=True); passed = True
    if a.mode == "gate_a":
        meta.update(gate_a(320)); passed = meta["passed"]
    else:
        with np.load(a.arr, allow_pickle=False) as z: u, p, lo = z["u"], z["p"], z["lo"]
        assert p.shape == (320, 320, 320) and np.isfinite(p).all() and np.isfinite(u).all()
        meta.update(arr=a.arr, arr_sha256=sha(a.arr), lo=lo.tolist())
        if a.mode == "sigma":
            meta.update(sigma_pass(u, p))
        else:
            out, m = export(u, p, a.sigmaA, a.gate_b); meta.update(m)
            passed = bool(not a.gate_b or meta["gate_b"]["passed"])
            if passed: np.savez_compressed(op, **out)
    meta["wall_s"] = time.time() - t0; meta["maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; meta["passed"] = passed
    op.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps({k: meta[k] for k in ("mode", "tag", "passed", "wall_s", "maxrss_GB") if k in meta}), flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    sys.exit(main())
