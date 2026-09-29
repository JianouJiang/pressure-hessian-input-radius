#!/usr/bin/env python3
"""Dense-radius analysis of one native-grid cube: evaluates the exterior remainder B_ext(R) = -S : T_R H at every valid grid
point on a dense radius ladder and exports histograms and sums that pool_dense.py adds exactly over cubes.
Ladder: 0.555 eta apart from 1.11 to 17.76 eta (31 radii; the eight radii 2.22, 4.44, ..., 17.76 eta of analyse_cube.py are a
subset), then every 2.22 eta up to --rmax.  Per standard strain bin K = K_S/<K_S>_doc ([0,1), [1,2), [2,4), [4,8), [8,16), >=16):
  * histograms of log10 E, E = |B_ext|/|B_p|, at every radius (the thresholds 1/4, 1/2 and 3/4 are read from the same histograms);
  * the symmetric error E_sym = 2|B_ext| / (|B_p| + |B_in|), B_in = B_p - B_ext, and the absolute remainder |B_ext| tau_eta^3;
  * with --rms-json, E in bands of |B_p| / RMS(B_p | bin) with the RMS fixed in advance (data/pooled_dense/rms_Bp_C613.json), so that
    the bands are identical in every cube;
  * collapse histograms of E at R = s eta V^(-1/4) for V = K, (K+Z)/2 (gradient magnitude), max(K, Z) and Z, per strain bin and per
    strain x enstrophy cell (Z = Omega/<Omega>_doc, bands with edges 0, 1, 4, 16), with the number of points inside the computed radii;
  * closure sums (ball interiors at 2.22 and 4.44 eta, the curvature predictor X_C and X_loc = X_C K^(-1/2)) per strain bin.
Derivatives, ball kernels and documented constants are those of cube_base.py and analyse_cube.py; the constants of the R_lambda ~ 1300
snapshots 0-3 are added here (dataset keys c1301_s0 ... c1301_s3; c1301 is snapshot 4).
Usage: python3 code/dense_analysis.py --cube <npz with u, p> --dataset c613|c1301|c1301_s0..c1301_s3|iso1024 [--analytic] [--rmax 17.77]
       [--crop N] [--rms-json data/pooled_dense/rms_Bp_C613.json] --out <npz>"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
from cube_base import gradients, ball_kernel_hat, W, log
from analyse_cube import configure, hist1, l10, DATASETS
# README-isotropic8192 constants of the other Re~1300 snapshots (nu = 4.385e-05); snapshot 4 is DATASETS['c1301']
for _k, _e, _h in (("c1301_s0", 1.3668, 4.9837e-4), ("c1301_s1", 1.2683, 5.0778e-4), ("c1301_s2", 1.3536, 4.9958e-4),
                   ("c1301_s3", 1.3612, 4.9888e-4)):
    DATASETS[_k] = dict(NU=4.385e-5, EPS=_e, ETA=_h, NG=8192, KMAX_N=3862, DS="isotropic8192")

KE = np.array([0, 1, 2, 4, 8, 16, np.inf]); ZE4 = np.array([0, 1, 4, 16, np.inf])      # standard strain bins, enstrophy bands
LE = np.linspace(-4, 2, 1201)                   # log10 E (0.005 decades)
LA = np.linspace(-8, 4, 1201)                   # log10 |B_ext| tau_eta^3 (0.01 decades)
LEC = np.linspace(-4, 2, 601)                   # collapse histograms (0.01 decades)
SG = np.round(np.arange(2.0, 30.01, 0.5), 3)    # s = R / (eta V^-1/4)
BP_EDGES = np.array([0, .1, .25, .5, 1, 2, np.inf])   # |B_p| / pooled RMS(B_p | bin)


def radius_ladder(h_eta, rmax, analytic):
    """Dense ladder in eta: the C613 lattice spacing 0.555 eta from 1.11 eta to 17.76 eta (this contains the eight radii
    2.22, 4.44, ..., 17.76 eta of analyse_cube.py), then every 2.22 eta up to rmax."""
    c613 = 2 * np.pi / 8192 / 1.3819e-3
    lad = list(np.arange(2, 33) * c613)                      # 1.11 .. 17.76 eta
    x = 32 * c613
    while x + 4 * c613 <= rmax + 1e-9:
        x += 4 * c613; lad.append(x)
    lad = np.array(lad)
    if not analytic:                                          # discrete ball: radii must be >= one grid step
        lad = lad[lad >= h_eta * 0.999]
    return lad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True); ap.add_argument("--dataset", default="c613", choices=list(DATASETS))
    ap.add_argument("--rmax", type=float, default=17.77); ap.add_argument("--analytic", action="store_true")
    ap.add_argument("--rms-json", default=""); ap.add_argument("--out", required=True); ap.add_argument("--crop", type=int, default=0,
                    help="analyse the central crop of this side instead of the whole array (0 = whole)")
    a = ap.parse_args(); t0 = time.time()
    c = configure(a.dataset)
    z = np.load(a.cube); u, p = z["u"], z["p"]
    if a.crop:
        N0 = p.shape[0]; o = (N0 - a.crop) // 2; sl0 = slice(o, o + a.crop); u, p = u[sl0, sl0, sl0], p[sl0, sl0, sl0]
    N = p.shape[0]; H_ETA, KSM, OMM, TAU = base.H_ETA, base.KSM, base.OMM, base.TAU
    r = radius_ladder(H_ETA, a.rmax, a.analytic); R_pts = r / H_ETA; nR = len(r)
    margin = int(np.ceil(R_pts.max())) + 4; sl = slice(margin, N - margin); nv = N - 2 * margin
    assert nv > 16, (N, margin)
    G = gradients(u, p, 8); del u, p; log(f"{a.cube}: gradients {time.time()-t0:.0f}s, N={N}, nR={nR}, rmax={r[-1]:.2f}, valid={nv}^3")
    Hh = {k: sfft.rfftn(v, workers=W) for k, v in G["H"].items()}
    Sv = {k: v[sl, sl, sl].ravel() for k, v in G["S"].items()}
    Bp = G["Bp"][sl, sl, sl].ravel(); KS = G["KS"][sl, sl, sl].ravel(); Om = G["Om"][sl, sl, sl].ravel()
    nS2 = G["nS2"][sl, sl, sl].ravel(); XC = G["XC"][sl, sl, sl].ravel()
    del G
    n = Bp.size
    Bext = np.empty((n, nR), np.float32)
    for j in range(nR):
        kh = ball_kernel_hat(N, R_pts[j], analytic=a.analytic)
        T = {k: sfft.irfftn(Hh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in Hh}
        Bext[:, j] = -sum((1 if i == jj else 2) * Sv[(i, jj)] * T[(i, jj)] for (i, jj) in Sv)
    del Hh, T, Sv; log(f"{nR} radii done {time.time()-t0:.0f}s")
    K = KS / KSM; Z = Om / OMM; AA = (K + Z) / 2; MX = np.maximum(K, Z)
    ib = np.digitize(K, KE[1:-1]); iz = np.digitize(Z, ZE4[1:-1]); cell = ib * 4 + iz
    absBp = np.abs(Bp).astype(np.float64)
    out = dict(radii_eta=r, h_eta=H_ETA, analytic=a.analytic, dataset=a.dataset, edges_E=LE, edges_A=LA, edges_Ec=LEC, s_grid=SG,
               bp_edges=BP_EDGES, n_bin=np.bincount(ib, minlength=6).astype(np.int64), n_cell=np.bincount(cell, minlength=24).astype(np.int64),
               sum_b2=np.bincount(ib, weights=Bp.astype(np.float64) ** 2, minlength=6), sum_K=np.bincount(ib, weights=K, minlength=6),
               hist_K=hist1(l10(K), np.linspace(-3, 2.5, 551), ib, 6))
    # per-radius histograms by strain bin
    hE = np.zeros((6, nR, len(LE) - 1), np.uint32); hS = np.zeros_like(hE); hA = np.zeros((6, nR, len(LA) - 1), np.uint32)
    for j in range(nR):
        be = Bext[:, j].astype(np.float64)
        hE[:, j] = hist1(l10(be / absBp), LE, ib, 6)
        hS[:, j] = hist1(l10(2 * np.abs(be) / (absBp + np.abs(Bp - be))), LE, ib, 6)
        hA[:, j] = hist1(l10(np.abs(be) * TAU ** 3), LA, ib, 6)
    out.update(hist_E=hE, hist_Esym=hS, hist_absext=hA)
    # |B_p| bands relative to fixed pooled RMS per strain bin
    if a.rms_json:
        rms = np.asarray(json.loads(Path(a.rms_json).read_text())["rms_Bp_by_strain_bin_DNSunits"], float)
        ibp = np.digitize(absBp / rms[ib], BP_EDGES[1:-1]); nb = len(BP_EDGES) - 1; cbp = ib * nb + ibp
        out["n_bp"] = np.bincount(cbp, minlength=6 * nb).astype(np.int64); out["rms_used"] = rms
        out["hist_E_bp"] = np.stack([hist1(l10(Bext[:, j].astype(np.float64) / absBp), LE, cbp, 6 * nb) for j in range(nR)], 1)
    log(f"radius histograms done {time.time()-t0:.0f}s")
    # collapse in s for four scaling variables, per strain bin and per strain x enstrophy cell
    idx = np.arange(n)
    def interp(Rq):
        inside = (Rq >= r[0]) & (Rq <= r[-1]); kq = np.clip(np.searchsorted(r, Rq), 1, nR - 1)
        t_ = (Rq - r[kq - 1]) / (r[kq] - r[kq - 1])
        Eq = (np.abs(Bext[idx, kq - 1]) * (1 - t_) + np.abs(Bext[idx, kq]) * t_).astype(np.float64) / absBp   # |B_ext| interpolated linearly in R, as in analyse_cube.py
        return Eq, inside
    VARS = (("K", K), ("AA", AA), ("maxKZ", MX), ("Z", Z))
    cb = np.zeros((len(VARS), 6, len(SG), len(LEC) - 1), np.uint32); cbn = np.zeros((len(VARS), 6, len(SG)), np.int64)
    cc = np.zeros((len(VARS), 24, len(SG), len(LEC) - 1), np.uint32); ccn = np.zeros((len(VARS), 24, len(SG)), np.int64)
    for iv, (nm, V) in enumerate(VARS):
        sc = np.maximum(V, 1e-12) ** -0.25
        for js, s_ in enumerate(SG):
            Eq, inside = interp(s_ * sc)
            cb[iv, :, js] = hist1(l10(Eq[inside]), LEC, ib[inside], 6); cbn[iv, :, js] = np.bincount(ib[inside], minlength=6)
            cc[iv, :, js] = hist1(l10(Eq[inside]), LEC, cell[inside], 24); ccn[iv, :, js] = np.bincount(cell[inside], minlength=24)
    out.update(collapse_bin=cb, collapse_bin_n=cbn, collapse_cell=cc, collapse_cell_n=ccn, collapse_vars=np.array([v[0] for v in VARS]))
    log(f"collapse done {time.time()-t0:.0f}s")
    # closure sums per strain bin (ball interiors use the nearest ladder radii to 2.22 and 4.44 eta)
    i22 = int(np.argmin(np.abs(r - 2.2204))); i44 = int(np.argmin(np.abs(r - 4.4408)))
    preds = (("ball_2p22", Bp - Bext[:, i22]), ("ball_4p44", Bp - Bext[:, i44]), ("curv", XC), ("curv_loc", XC * np.maximum(K, 1e-12) ** -0.5))
    out["closure_names"] = np.array([q[0] for q in preds]); out["closure_radii"] = np.array([r[i22], r[i44]])
    out["sum_X2"] = np.stack([np.bincount(ib, weights=x.astype(np.float64) ** 2, minlength=6) for _, x in preds], 1)
    out["sum_BX"] = np.stack([np.bincount(ib, weights=x.astype(np.float64) * Bp, minlength=6) for _, x in preds], 1)
    meta = dict(cube=str(a.cube), dataset=a.dataset, side=N, valid_side=nv, margin=margin, n_valid=int(n), radii_eta=r.tolist(),
                analytic=bool(a.analytic), mean_K_over_documented=float(K.mean()), h_eta=float(H_ETA), seconds=time.time() - t0)
    out["meta_json"] = np.array(json.dumps(meta))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    log(f"wrote {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
