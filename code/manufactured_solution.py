#!/usr/bin/env python3
"""Manufactured-solution test of the full-field evaluation of B_ext(R) = -S : T_R H.
A periodic, solenoidal Gaussian velocity field with a model spectrum (Pope 2000, eq. 6.246) is generated on an N^3 box with a prescribed
grid spacing h/eta; its pressure is the exact spectral solution of lap p = 2Q.  For this band-limited periodic field the continuum ball
average is exact with the multiplier 3 j1(kR)/(kR), so three evaluations can be compared:
    truth:     spectral S and H, analytic multiplier, full periodic box;
    lattice:   the same with the normalised discrete ball indicator (isolates the lattice-ball error);
    pipeline:  eighth-order differences of u and p on a non-periodic central crop, with the discrete indicator (h/eta = 0.555) or the
               analytic multiplier (coarse grids) applied to the crop, and the valid region of the cube analysis (total error).
Errors are reported per radius as RMS(B_ext_x - B_ext_true)/RMS(B_p) and, per strain bin, as the change of the median relative error
curve and of the half-crossing R_med(1/2) on the eight radii 2.22, ..., 17.76 eta and on the dense ladder.
Usage: python3 code/manufactured_solution.py --heta 0.555 [--analytic] [--N 256] [--crop 192] [--seed 20260929] --out <json>
The files in data/manufactured_solution/ are h0555_disc (--heta 0.555), h0555_ana (--heta 0.555 --analytic), h153_ana (--heta 1.53
--analytic), h153_disc (--heta 1.53) and h219_ana (--heta 2.19 --analytic)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft
from scipy.special import spherical_jn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
from cube_base import crossing, W

KE = np.array([0, 1, 2, 4, 8, 16, np.inf])


def model_spectrum(k, L, eta):
    cL, p0, beta, ceta = 6.78, 2.0, 5.2, 0.40
    fL = (k * L / np.sqrt((k * L) ** 2 + cL)) ** (5 / 3 + p0)
    feta = np.exp(-beta * (((k * eta) ** 4 + ceta ** 4) ** 0.25 - ceta))
    with np.errstate(divide="ignore"):
        e = np.where(k > 0, k ** (-5 / 3) * fL * feta, 0.0)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heta", type=float, required=True); ap.add_argument("--N", type=int, default=256); ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--analytic", action="store_true"); ap.add_argument("--seed", type=int, default=20260929); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time()
    N = a.N; h = 2 * np.pi / N; eta = h / a.heta; L = 1.0
    n = np.fft.fftfreq(N, 1 / N); nz = np.fft.rfftfreq(N, 1 / N)
    kx, ky, kz = np.meshgrid(n, n, nz, indexing="ij"); k2 = kx ** 2 + ky ** 2 + kz ** 2; kk = np.sqrt(k2)
    amp = np.sqrt(model_spectrum(kk, L, eta) / (4 * np.pi * np.maximum(k2, 1))); amp[0, 0, 0] = 0
    amp[kk >= N / 2 - 1] = 0                                                          # spherical truncation below Nyquist
    rng = np.random.default_rng(a.seed)
    uh = [sfft.rfftn(rng.standard_normal((N, N, N)), workers=W) * amp for _ in range(3)]
    kv = (kx, ky, kz); k2s = np.where(k2 > 0, k2, 1.0)
    div = sum(kv[i] * uh[i] for i in range(3)) / k2s
    uh = [uh[i] - kv[i] * div for i in range(3)]                                        # solenoidal projection
    ir = lambda f: sfft.irfftn(f, s=(N, N, N), workers=W)
    A = [[ir(1j * kv[j] * uh[i]) for j in range(3)] for i in range(3)]                  # A[i][j] = d_j u_i (spectral)
    Q = -0.5 * sum(A[i][j] * A[j][i] for i in range(3) for j in range(3))
    ph = -2 * sfft.rfftn(Q, workers=W) / k2s; ph[0, 0, 0] = 0                            # lap p = 2Q
    u = np.stack([ir(uh[i]) for i in range(3)], -1); p = ir(ph)
    S = {(i, j): 0.5 * (A[i][j] + A[j][i]) for i in range(3) for j in range(i, 3)}
    Hh = {(i, j): -kv[i] * kv[j] * ph for i in range(3) for j in range(i, 3)}
    Hs = {key: ir(v) for key, v in Hh.items()}
    wsum = lambda X, Y: sum((1 if i == j else 2) * X[(i, j)] * Y[(i, j)] for (i, j) in X)
    Bp = -wsum(S, Hs); KS = 0.5 * wsum(S, S); KSM = KS.mean(); del A
    # crop geometry (central crop), valid region as in the cube analysis
    o = (N - a.crop) // 2; cs = slice(o, o + a.crop)
    c613 = 2 * np.pi / 8192 / 1.3819e-3
    lad = np.array(list(np.arange(2, 33) * c613))                                       # 1.11 .. 17.76 eta
    if not a.analytic: lad = lad[lad >= a.heta * 0.999]
    prod = np.arange(1, 9) * 4 * c613                                                    # 2.22, 4.44, ..., 17.76 eta
    Rpts = lad / a.heta; margin = int(np.ceil(Rpts.max())) + 4
    vs = slice(o + margin, o + a.crop - margin); vc = slice(margin, a.crop - margin)
    Sv = {key: v[vs, vs, vs].ravel() for key, v in S.items()}; Bpv = Bp[vs, vs, vs].ravel(); K = (KS[vs, vs, vs] / KSM).ravel()
    ib = np.digitize(K, KE[1:-1])
    # pipeline fields on the crop: eighth-order differences of cube_base.gradients
    base.H = h
    G = base.gradients(u[cs, cs, cs].astype(np.float32), p[cs, cs, cs].astype(np.float32), 8)
    Sp = {key: v[vc, vc, vc].ravel() for key, v in G["S"].items()}; Bpp = G["Bp"][vc, vc, vc].ravel()
    Hp = {key: sfft.rfftn(v, workers=W) for key, v in G["H"].items()}; del G
    Nc = a.crop; ncz = np.fft.rfftfreq(Nc, 1 / Nc); nc = np.fft.fftfreq(Nc, 1 / Nc)
    res = dict(h_over_eta=a.heta, N=N, crop=a.crop, valid_side=a.crop - 2 * margin, analytic=bool(a.analytic), radii_eta=lad.tolist(),
               n_by_bin=np.bincount(ib, minlength=6).tolist(), K_rms_Bp=float(np.sqrt(np.mean(Bpv ** 2))),
               pipeline_Bp_rel_rms_error=float(np.sqrt(np.mean((Bpp - Bpv) ** 2)) / np.sqrt(np.mean(Bpv ** 2))))
    rows = []; Et = np.empty((Bpv.size, len(lad))); El = np.empty_like(Et); Ep = np.empty_like(Et)
    for jr, R in enumerate(lad):
        Rp = R / a.heta
        z = kk * Rp * 2 * np.pi / N; m = np.ones_like(z); nzm = z > 0; m[nzm] = 3 * spherical_jn(1, z[nzm]) / z[nzm]
        kb = base.ball_kernel_hat(N, Rp, analytic=False)
        Tt = {key: ir(v * m)[vs, vs, vs].ravel() for key, v in Hh.items()}
        Tl = {key: ir(v * kb)[vs, vs, vs].ravel() for key, v in Hh.items()}
        kp = base.ball_kernel_hat(Nc, Rp, analytic=a.analytic)
        Tp = {key: sfft.irfftn(v * kp, s=(Nc, Nc, Nc), workers=W)[vc, vc, vc].ravel() for key, v in Hp.items()}
        bt, bl, bp_ = -wsum(Sv, Tt), -wsum(Sv, Tl), -wsum(Sp, Tp)
        rb = np.sqrt(np.mean(Bpv ** 2))
        rows.append(dict(R_eta=float(R), R_over_h=float(Rp), lattice_rel_rms=float(np.sqrt(np.mean((bl - bt) ** 2)) / rb),
                         pipeline_rel_rms=float(np.sqrt(np.mean((bp_ - bt) ** 2)) / rb)))
        Et[:, jr] = np.abs(bt) / np.abs(Bpv); El[:, jr] = np.abs(bl) / np.abs(Bpv); Ep[:, jr] = np.abs(bp_) / np.abs(Bpp)
    res["by_radius"] = rows
    # per strain bin: median curves and half-crossings (dense ladder and the eight radii 2.22, ..., 17.76 eta)
    iprod = [int(np.argmin(np.abs(lad - x))) for x in prod if x >= lad[0] - 1e-9]
    bins = []
    for b in range(6):
        sel = ib == b
        if sel.sum() < 2000: bins.append(dict(bin=b, n=int(sel.sum()))); continue
        mt, ml, mp = np.median(Et[sel], 0), np.median(El[sel], 0), np.median(Ep[sel], 0)
        d = dict(bin=b, n=int(sel.sum()), max_abs_dmedian_pipeline=float(np.max(np.abs(mp - mt))), max_abs_dmedian_lattice=float(np.max(np.abs(ml - mt))))
        for nm, mm in (("true", mt), ("lattice", ml), ("pipeline", mp)):
            d[f"Rmed_dense_{nm}"] = crossing(lad, mm, .5)
            d[f"Rmed_prod_{nm}"] = crossing(lad[iprod], mm[iprod], .5)
        bins.append(d)
    res["bins"] = bins; res["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "by_radius"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
