"""Per-cube analysis of one native-grid cube: evaluates the exterior remainder B_ext(R) = -S:T_R H at every valid grid
point and exports HISTOGRAMS and SUMS, so that pooling over cubes (pool_ensemble.py) is exact and every statistic can be
resampled between cubes.
  * fine strain bins  K = K_S/<K_S>_doc  with edges 0, .25, .5, 1, 2, 4, 8, 16, inf   (the six standard bins are unions)
  * enstrophy bands   Z = Omega/<Omega>_doc with edges 0, .5, 1, 2, 4, 8, 16, inf     (56 strain x enstrophy cells)
  * per cell: histograms of log10 E (E = |B_ext|/|B_p|) and of the tensor-norm ratio at the eight common radii, the sums behind
    F_src and F_T, closure sums for four local predictors, and histograms of the conditioning variables
  * collapse histograms of log10 E at R = s * eta * V^p (exponent scan for V = K; V in {K, A:A, max(K, Z)} at p = -1/4)
  * |B_p| bands relative to the bin RMS within each strain bin
Field types (--tag): dns (the stored cube), gauss (solenoidal Gaussian field with the cube's spectrum, analysed with the same
documented normalisation), mlm (intermittent surrogate, mlm_surrogate.py).  No database access.
Example:
  python3 code/analyse_cube.py --root <cube dir> --cube cube.npz --side 192 --dataset c613 --tag dns --seed 26092211 --out dns.npz
  (C1301 and the 1024^3 simulation: --dataset c1301 --analytic, --dataset iso1024 --analytic)"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cube_base as base
from cube_base import gradients, ball_kernel_hat, spectrum, gaussian_field, crossing, cval, fit, hist_median, RADII, COMMON, W, log
# RADII is the C613 32-shell ladder in eta (0.555 .. 17.76); the eight common radii are the same eta values for every dataset.
DATASETS = {"c613": dict(NU=1.732e-4, EPS=1.4245, ETA=1.3819e-3, NG=8192, KMAX_N=3862, DS="isotropic8192"),
            "c1301": dict(NU=4.385e-5, EPS=1.3462, ETA=0.00050026, NG=8192, KMAX_N=3862, DS="isotropic8192"),
            "iso1024": dict(NU=0.000185, EPS=0.103, ETA=0.00280, NG=1024, KMAX_N=483, DS="isotropic1024coarse")}


def configure(dataset, kmean_scale=1.0):
    """Set the base module's documented constants for the dataset (functions read them at call time); kmean_scale rescales the
    strain/enstrophy/gradient-norm normalisation (e.g. 0.8209 = measured screen mean of C613 over the documented one)."""
    c = DATASETS[dataset]; base.NU, base.EPS, base.ETA, base.NG, base.KMAX_DNS = c["NU"], c["EPS"], c["ETA"], c["NG"], c["KMAX_N"]
    base.H = 2 * np.pi / base.NG; base.TAU = np.sqrt(base.NU / base.EPS); base.KSM = base.EPS / (4 * base.NU) * kmean_scale; base.OMM = 2 * base.KSM
    base.H_ETA = base.H / base.ETA
    return c


def pps_spectrum(u, N):
    """Leakage-free shell spectrum of a non-periodic crop: Moisan's periodic-plus-smooth decomposition of each component (the smooth
    part carries the boundary discontinuities), then the plain periodogram of the periodic part (no window)."""
    n = np.fft.fftfreq(N, 1 / N); kn = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2)
    kx, ky, kz = np.meshgrid(n, n, n, indexing="ij"); den = 2 * np.cos(2 * np.pi * kx / N) + 2 * np.cos(2 * np.pi * ky / N) + 2 * np.cos(2 * np.pi * kz / N) - 6; den[0, 0, 0] = 1
    e = np.zeros(N)
    for c in range(3):
        f = u[..., c].astype(np.float64); v = np.zeros_like(f)
        for ax in range(3):
            d = np.take(f, 0, axis=ax) - np.take(f, -1, axis=ax)
            sl0 = [slice(None)] * 3; sl0[ax] = 0; sl1 = [slice(None)] * 3; sl1[ax] = -1
            v[tuple(sl0)] += d; v[tuple(sl1)] -= d
        sh = sfft.fftn(v, workers=W) / den; sh[0, 0, 0] = 0; sm = sfft.ifftn(sh, workers=W).real
        ph = sfft.fftn(f - sm - (f - sm).mean(), workers=W)
        e += np.bincount(np.rint(kn).ravel().astype(int), weights=(np.abs(ph) ** 2).ravel(), minlength=N)[:N]
    return e * 0.5 / N ** 6

def tailfit_spectrum(u, N, target_gradvar, kmax_n, seed, tag="gauss", mlm_kwargs=None, iters=4):
    """Windowed (Hann) shell spectrum of the crop with its dissipative tail (k eta > 1) replaced by an exponential
    e[n] = e[k1] exp(-beta (n - k1)/k1), beta fitted by secant iteration so that the surrogate field built from the spectrum has the
    parent crop's gradient variance <A:A> (measured by the same eighth-order differences).  The windowed estimate itself smears the
    steep tail and inflates the gradient variance by about a quarter (tested 21 Sep 2026; a Blackman-Harris window is worse, and a
    periodic-plus-smooth estimate has a kink-leakage tail).  Returns (e, beta, achieved ratio, iterations)."""
    eh = spectrum(u, N); n = np.arange(N); k1 = int(round(N * base.H_ETA / (2 * np.pi)))          # shell where k eta = 1
    def build(beta):
        e = eh.copy(); tail = n > k1; e[tail] = eh[k1] * np.exp(-beta * (n[tail] - k1) / k1); e[n > kmax_n] = 0; return e
    def measure(beta):
        e = build(beta)
        if tag == "gauss": uu, pp = gaussian_field(N, e, seed, kmax_n)
        else:
            from mlm_surrogate import mlm_field
            uu, pp = mlm_field(N, e, seed, kmax_n, **(mlm_kwargs or {}))
        Gs = gradients(uu, pp, 8); return float((Gs["nS2"] + Gs["Om"])[4:-4, 4:-4, 4:-4].mean() / target_gradvar), e
    b0, b1 = 2.0, 4.0; r0, _ = measure(b0); r1, e1 = measure(b1); hist = [(b0, r0), (b1, r1)]
    for _ in range(iters - 2):
        if abs(np.log(r1)) < 0.015: break
        b2 = b1 - np.log(r1) * (b1 - b0) / max(np.log(r1) - np.log(r0), 1e-6); b2 = float(np.clip(b2, 0.2, 40))
        b0, r0 = b1, r1; b1 = b2; r1, e1 = measure(b1); hist.append((b1, r1))
    return e1, b1, r1, hist


def model_spectrum(N, energy, gradvar, kmax_n, seed, tag="gauss", mlm_kwargs=None):
    """Pope (2000) model spectrum E(k) = A k^(-5/3) f_L(kL) f_eta(k eta), f_L = (kL/sqrt((kL)^2 + c_L))^(5/3+p0), f_eta = exp(-beta[((k eta)^4 + c_eta^4)^(1/4) - c_eta]),
    with p0 = 2, c_L = 6.78, c_eta = 0.40, beta = 5.2, on the crop's discrete shells; its two free scales are fixed by the crop's measured
    energy (1/2 <|u - <u>|^2>) and gradient variance <A:A> (eighth-order differences): L from the ratio of the two moments (bisection), A from
    the energy.  The surrogate field is then generated, its gradient variance measured, and A corrected once so that the field itself
    reproduces <A:A> (the shell-binned moment and the finite-difference operator differ by a few per cent).  No windowed estimate of the
    crop's spectrum enters.  Returns (e, L_over_eta, achieved ratio, energy ratio)."""
    n = np.arange(N); kph = n * 2 * np.pi / (N * base.H); keta = kph * base.ETA
    def shape(L):
        kL = kph * L; fL = np.where(n > 0, (kL / np.sqrt(kL ** 2 + 6.78)) ** (5 / 3 + 2), 0.0)
        feta = np.exp(-5.2 * (((keta) ** 4 + 0.4 ** 4) ** 0.25 - 0.4)); e = np.where(n > 0, kph ** (-5 / 3 + 0) , 0.0) * fL * feta; e[n > kmax_n] = 0; e[0] = 0; return e
    target = gradvar / energy
    lo, hi = 0.05 * base.ETA, 2000 * base.ETA
    for _ in range(80):
        L = np.sqrt(lo * hi); e = shape(L); r = 2 * np.sum(kph ** 2 * e) / np.sum(e)
        if r > target: lo = L                       # more small-scale weight than needed -> larger L
        else: hi = L
    e = shape(L); e *= energy / e.sum()
    gen = (lambda ee, sd: gaussian_field(N, ee, sd, kmax_n)) if tag == "gauss" else None
    if tag != "gauss":
        from mlm_surrogate import mlm_field
        gen = lambda ee, sd: mlm_field(N, ee, sd, kmax_n, **(mlm_kwargs or {}))
    uu, pp = gen(e, seed); Gs = gradients(uu, pp, 8); r1 = float((Gs["nS2"] + Gs["Om"])[4:-4, 4:-4, 4:-4].mean() / gradvar)
    e2 = e / r1; uu, pp = gen(e2, seed); Gs = gradients(uu, pp, 8); r2 = float((Gs["nS2"] + Gs["Om"])[4:-4, 4:-4, 4:-4].mean() / gradvar)
    return e2, float(L / base.ETA), r2, float(e2.sum() / energy), (uu, pp)


FK = np.array([0, .25, .5, 1, 2, 4, 8, 16, np.inf])       # fine strain edges (8 bins)
ZE = np.array([0, .5, 1, 2, 4, 8, 16, np.inf])            # enstrophy bands (7)
NFK, NZ = len(FK) - 1, len(ZE) - 1; NCELL = NFK * NZ
LE = np.linspace(-4, 2, 1201)                              # log10 E edges for the radius histograms (0.005 decades)
LEC = np.linspace(-4, 2, 601)                              # log10 E edges for the collapse histograms (0.01 decades)
LEP = np.linspace(-4, 2, 301)                              # log10 E edges for the exponent scan (0.02 decades)
LK = np.linspace(-3, 2.5, 551)                             # log10 of K, Z, A:A edges (0.01 decades)
SG = np.linspace(2, 24, 45)                                # collapse coordinate s = R / (eta V^p)
PEXP = np.round(np.arange(-0.10, -0.351, -0.025), 3)      # exponent scan (11 values)
PRED = ("ball_2p22", "ball_4p44", "curv", "curv_loc")
COARSE_K = np.array([0, 0, 0, 1, 2, 3, 4, 5])              # fine strain bin -> standard bin
COARSE_Z = np.array([0, 0, 1, 1, 2, 2, 3])                 # enstrophy band -> standard band [0,1),[1,4),[4,16),>=16


def hist1(x, edges, idx, ncat):
    """(ncat, nbins) histogram of x by category idx (vectorised bincount)."""
    nb = len(edges) - 1; bi = np.clip(((x - edges[0]) / (edges[1] - edges[0])).astype(np.int64), 0, nb - 1)
    return np.bincount(idx.astype(np.int64) * nb + bi, minlength=ncat * nb).reshape(ncat, nb).astype(np.uint32)


def l10(x): return np.log10(np.maximum(np.abs(x), 1e-30))


def run(u, p, lo, args):
    N = p.shape[0]; t0 = time.time()
    G = gradients(u, p, 8); log(f"gradients done {time.time()-t0:.0f}s")
    H_ETA, KSM, OMM, TAU = base.H_ETA, base.KSM, base.OMM, base.TAU
    AAf = G["nS2"] + G["Om"]; gradvar_full = float(AAf[4:-4, 4:-4, 4:-4].mean()); gradvar_parent = getattr(args, "_parent_gradvar", None); del AAf   # <A:A> over the crop minus the stencil margin
    R_pts = RADII / H_ETA; R_sel = COMMON; r = RADII[R_sel]                       # 8 common radii in eta
    margin = int(np.ceil(R_pts[R_sel].max())) + 4; sl = slice(margin, N - margin); nv = N - 2 * margin
    Hh = {k: sfft.rfftn(v, workers=W) for k, v in G["H"].items()}; log(f"Hessian FFTs done {time.time()-t0:.0f}s")
    Sv = {k: v[sl, sl, sl].ravel() for k, v in G["S"].items()}
    Bp = G["Bp"][sl, sl, sl].ravel(); KS = G["KS"][sl, sl, sl].ravel(); Om = G["Om"][sl, sl, sl].ravel()
    nS2 = G["nS2"][sl, sl, sl].ravel(); nH2 = G["nH2"][sl, sl, sl].ravel(); XC = G["XC"][sl, sl, sl].ravel()
    pois_ratio = float(np.sqrt(np.mean(G["poisson"][sl, sl, sl] ** 2)) / np.sqrt(np.mean((2 * G["Q"][sl, sl, sl]) ** 2)))
    del G
    n = Bp.size; nR = len(R_sel)
    Bext = np.empty((n, nR), np.float64); nT2 = np.empty((n, nR), np.float64)
    for a, ri in enumerate(R_sel):
        kh = ball_kernel_hat(N, R_pts[ri], analytic=args.analytic)
        T = {k: sfft.irfftn(Hh[k] * kh, s=(N, N, N), workers=W)[sl, sl, sl].ravel() for k in Hh}
        trT = T[(0, 0)] + T[(1, 1)] + T[(2, 2)]
        Bext[:, a] = -sum((1 if i == j else 2) * Sv[(i, j)] * T[(i, j)] for (i, j) in Sv)
        nT2[:, a] = sum((1 if i == j else 2) * (T[(i, j)] - (trT / 3 if i == j else 0)) ** 2 for (i, j) in T)
        log(f"radius {r[a]:.2f} eta done {time.time()-t0:.0f}s")
    del Hh, Sv, T
    K = KS / KSM; Z = Om / OMM; AA = (nS2 + Om) / (4 * KSM); MX = np.maximum(K, Z)      # all over the DOCUMENTED means
    E = np.abs(Bext) / np.abs(Bp)[:, None]; normr = np.sqrt(nT2 / nH2[:, None])
    ik = np.digitize(K, FK[1:-1]); iz = np.digitize(Z, ZE[1:-1]); cell = ik * NZ + iz
    out = dict(edges_E=LE, edges_Ec=LEC, edges_Ep=LEP, edges_K=LK, s_grid=SG, p_exp=PEXP, fine_K_edges=FK, Z_edges=ZE, common_radii=r,
               n_cell=np.bincount(cell, minlength=NCELL).astype(np.int64))
    # --- radius histograms and sums per cell
    out["hist_E"] = np.stack([hist1(l10(E[:, a]), LE, cell, NCELL) for a in range(nR)], 1)          # (56, 8, 1200)
    out["hist_N"] = np.stack([hist1(l10(normr[:, a]), LE, cell, NCELL) for a in range(nR)], 1)
    out["hist_K"] = hist1(l10(K), LK, cell, NCELL); out["hist_Z"] = hist1(l10(Z), LK, cell, NCELL); out["hist_AA"] = hist1(l10(AA), LK, cell, NCELL)
    out["sum_x2"] = np.stack([np.bincount(cell, weights=Bext[:, a] ** 2, minlength=NCELL) for a in range(nR)], 1)
    out["sum_x"] = np.stack([np.bincount(cell, weights=Bext[:, a], minlength=NCELL) for a in range(nR)], 1)
    out["sum_b2"] = np.bincount(cell, weights=Bp ** 2, minlength=NCELL); out["sum_b1"] = np.bincount(cell, weights=Bp, minlength=NCELL)
    out["sum_b4"] = np.bincount(cell, weights=Bp ** 4, minlength=NCELL)                              # participation ratio
    out["sum_nT2"] = np.stack([np.bincount(cell, weights=nT2[:, a], minlength=NCELL) for a in range(nR)], 1)
    out["sum_nH2"] = np.bincount(cell, weights=nH2, minlength=NCELL)
    out["sum_K"] = np.bincount(cell, weights=K, minlength=NCELL); out["sum_Z"] = np.bincount(cell, weights=Z, minlength=NCELL)
    # --- closure sums per cell (four local predictors of the same target B_p)
    i22 = int(np.argmin(np.abs(r - 2.22))); i44 = int(np.argmin(np.abs(r - 4.44)))
    preds = {"ball_2p22": Bp - Bext[:, i22], "ball_4p44": Bp - Bext[:, i44], "curv": XC, "curv_loc": XC * K ** -0.5}
    out["closure_names"] = np.array(PRED)
    out["sum_X2"] = np.stack([np.bincount(cell, weights=preds[q] ** 2, minlength=NCELL) for q in PRED], 1)
    out["sum_BX"] = np.stack([np.bincount(cell, weights=preds[q] * Bp, minlength=NCELL) for q in PRED], 1)
    out["sum_sign"] = np.stack([np.bincount(cell, weights=(np.sign(preds[q]) == np.sign(Bp)).astype(float), minlength=NCELL) for q in PRED], 1)
    del preds, XC, nT2, normr
    ib6_ = COARSE_K[ik]; rms_bin = np.sqrt(np.bincount(ib6_, weights=Bp ** 2, minlength=6) / np.maximum(np.bincount(ib6_, minlength=6), 1))
    ibp = np.digitize(np.abs(Bp) / np.maximum(rms_bin[ib6_], 1e-300), [.5, 1, 2]); cell2 = ib6_ * 4 + ibp
    out["bp_band_edges"] = np.array([0, .5, 1, 2, np.inf]); out["n_cell_bp"] = np.bincount(cell2, minlength=24).astype(np.int64); out["rms_bin_bp"] = rms_bin
    out["hist_E_bp"] = np.stack([hist1(l10(E[:, a]), LE, cell2, 24) for a in range(nR)], 1)
    out["sum_b2_bp"] = np.bincount(cell2, weights=Bp ** 2, minlength=24); out["sum_x2_bp"] = np.stack([np.bincount(cell2, weights=Bext[:, a] ** 2, minlength=24) for a in range(nR)], 1)
    log(f"cell exports done {time.time()-t0:.0f}s")
    # --- collapse histograms.  E at R = s * eta_loc, eta_loc/eta = V^p, linear interpolation on the ladder; points whose R falls
    #     outside the acquired range are counted in n_out (coverage) and excluded from the histogram.
    idx = np.arange(n)
    def interp(Rq):
        inside = (Rq >= r[0]) & (Rq <= r[-1]); kq = np.clip(np.searchsorted(r, Rq), 1, nR - 1)
        t_ = (Rq - r[kq - 1]) / (r[kq] - r[kq - 1]); Eq = E[idx, kq - 1] * (1 - t_) + E[idx, kq] * t_
        return Eq, inside
    ib6 = COARSE_K[ik]                                                                                 # standard strain bin per point
    scan = np.zeros((len(PEXP), 6, len(SG), len(LEP) - 1), np.uint32); scan_n = np.zeros((len(PEXP), 6, len(SG)), np.int64)
    for ip, pe in enumerate(PEXP):
        sc = K ** pe
        for js, s_ in enumerate(SG):
            Eq, inside = interp(s_ * sc)
            scan[ip, :, js] = hist1(l10(Eq[inside]), LEP, ib6[inside], 6); scan_n[ip, :, js] = np.bincount(ib6[inside], minlength=6)
        log(f"exponent scan p={pe} done {time.time()-t0:.0f}s")
    out["scan_hist"] = scan; out["scan_n"] = scan_n
    coll = np.zeros((3, NCELL, len(SG), len(LEC) - 1), np.uint32); coll_n = np.zeros((3, NCELL, len(SG)), np.int64)
    for iv, V in enumerate((K, AA, MX)):
        sc = V ** -0.25
        for js, s_ in enumerate(SG):
            Eq, inside = interp(s_ * sc)
            coll[iv, :, js] = hist1(l10(Eq[inside]), LEC, cell[inside], NCELL); coll_n[iv, :, js] = np.bincount(cell[inside], minlength=NCELL)
    out["collapse_hist"] = coll; out["collapse_n"] = coll_n; out["collapse_variables"] = np.array(["K", "AA", "maxKZ"])
    log(f"collapse exports done {time.time()-t0:.0f}s")
    meta = dict(tag=args.tag, dataset=args.dataset, analytic_multiplier=bool(args.analytic), kmean_scale=args.kmean_scale, spectrum_estimator=args.spec, bp_cells=True,
                side=N, valid_side=nv, margin_points=margin, n_valid=int(n), lo=np.asarray(lo).tolist(), common_radii_eta=r.tolist(), grid_spacing_over_eta=float(H_ETA),
                mean_K_over_documented=float(KS.mean() / KSM), mean_Omega_over_documented=float(Om.mean() / OMM),
                homogeneity_ratio_Om_over_2KS=float(Om.mean() / (2 * KS.mean())), poisson_residual_rms_over_rms_2Q=pois_ratio,
                Bp_rms_tau3=float(np.sqrt(np.mean(Bp ** 2)) * TAU ** 3), Bp_mean_tau3=float(Bp.mean() * TAU ** 3),
                mean_Q_over_rmsQ=float(np.mean(Z * OMM / 2 - KS) / np.sqrt(np.mean((Z * OMM / 2 - KS) ** 2))),
                bin_volume_fraction_standard=(np.bincount(ib6, minlength=6) / n).tolist(), seed=(args.seed if args.tag in ("gauss", "mlm") else None),
                gradvar_full_crop=gradvar_full, gradvar_valid=float((nS2 + Om).mean()), gradvar_parent_full_crop=gradvar_parent,
                gradvar_over_parent=(gradvar_full / gradvar_parent if gradvar_parent else None), tailfit=getattr(args, "_tailfit", None),
                normalisation=f"<K_S> = eps/(4 nu) x {args.kmean_scale} for DNS and surrogate fields", timing_s=time.time() - t0)
    # per-cube standard-bin summary with the same crossing code (documentation only; the pooling script is the estimator)
    summ = []
    for b in range(6):
        cells = [c for c in range(NCELL) if COARSE_K[c // NZ] == b]; nb_ = int(out["n_cell"][cells].sum())
        if nb_ < 100: summ.append(dict(bin=b, n=nb_)); continue
        hE = out["hist_E"][cells].sum(0).astype(float); medE = 10 ** hist_median(hE, LE)
        Fs = 1 - out["sum_x2"][cells].sum(0) / out["sum_b2"][cells].sum(); FT = 1 - out["sum_nT2"][cells].sum(0) / out["sum_nH2"][cells].sum()
        summ.append(dict(bin=b, n=nb_, R_med=crossing(r, medE, .5), R_s=crossing(r, Fs, .7, up=True), R_T=crossing(r, FT, .7, up=True),
                         K_median=float(10 ** hist_median(out["hist_K"][cells].sum(0).astype(float), LK))))
    meta["bins"] = summ
    return out, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--cube", default="data/subcube_s5_192.npz"); ap.add_argument("--side", type=int, default=192)
    ap.add_argument("--tag", default="dns", choices=["dns", "gauss", "mlm"]); ap.add_argument("--seed", type=int, default=26092211); ap.add_argument("--out", default="")
    ap.add_argument("--dataset", default="c613", choices=list(DATASETS)); ap.add_argument("--analytic", action="store_true", help="analytic ball multiplier 3j1(kR)/kR instead of the discrete indicator")
    ap.add_argument("--kmean-scale", type=float, default=1.0, help="rescale the documented <K_S> (0.8209 = C613 measured screen mean)")
    ap.add_argument("--spec", default="hann", choices=["hann", "model", "tailfit", "pps"], help="spectrum for the surrogate fields: hann (default; windowed estimate of the crop, conserves its energy, smears the dissipative range so the field carries about 1.3x the parent's gradient variance); model = Pope model spectrum scaled to the crop's energy and gradient variance (cannot satisfy both on a 107 eta crop); tailfit = Hann with a fitted exponential tail; pps = periodic-plus-smooth. All tested 21 Sep 2026; see the supplement.")
    ap.add_argument("--mlm-generations", type=int, default=6); ap.add_argument("--mlm-tau", type=float, default=0.6)
    args = ap.parse_args(); os.chdir(args.root); configure(args.dataset, args.kmean_scale)
    with np.load(args.cube, allow_pickle=False) as z:
        u, p, lo = z["u"], z["p"], z["lo"]
    if args.side < p.shape[0]:
        o = (p.shape[0] - args.side) // 2; s_ = slice(o, o + args.side); u, p, lo = u[s_, s_, s_], p[s_, s_, s_], lo + o
    assert np.isfinite(p).all() and np.isfinite(u).all()
    log(f"cube {p.shape} loaded, tag={args.tag}")
    if args.tag in ("gauss", "mlm"):
        Nn = p.shape[0]; kmax_n = int(base.KMAX_DNS * Nn / base.NG)
        Gp = gradients(u, p, 8); args._parent_gradvar = float((Gp["nS2"] + Gp["Om"])[4:-4, 4:-4, 4:-4].mean()); del Gp     # the parent crop's gradient variance, for the fair ratio
        mk = dict(generations=args.mlm_generations, tau_factor=args.mlm_tau)
        if args.spec == "model":
            energy = float(0.5 * np.mean(np.sum((u.astype(np.float64) - u.reshape(-1, 3).mean(0)) ** 2, -1)))
            e, Lr, ratio, er, (u, p) = model_spectrum(Nn, energy, args._parent_gradvar, kmax_n, args.seed, tag=args.tag, mlm_kwargs=mk)
            args._tailfit = dict(estimator="pope_model", L_over_eta=Lr, gradvar_ratio=ratio, energy_ratio=er); log(f"model-spectrum {args.tag} field: L/eta={Lr:.1f}, gradient-variance ratio {ratio:.3f}, energy ratio {er:.3f}")
        elif args.spec == "tailfit":
            e, beta, ratio, hist = tailfit_spectrum(u, Nn, args._parent_gradvar, kmax_n, args.seed, tag=args.tag, mlm_kwargs=mk); args._tailfit = dict(beta=beta, ratio=ratio, history=hist)
            log(f"tail-fitted spectrum: beta={beta:.3f}, gradient-variance ratio {ratio:.3f} after {len(hist)} evaluations")
        else:
            e = pps_spectrum(u, Nn) if args.spec == "pps" else spectrum(u, Nn)
        if args.spec == "model": pass                    # field already generated above
        elif args.tag == "gauss":
            u, p = gaussian_field(Nn, e, args.seed, kmax_n); log(f"gaussian field generated (seed {args.seed}, spectrum {args.spec})")
        else:
            from mlm_surrogate import mlm_field
            u, p = mlm_field(Nn, e, args.seed, kmax_n, **mk); log(f"MLM surrogate generated (seed {args.seed}, {args.mlm_generations} generations, spectrum {args.spec})")
    out, meta = run(u, p, lo, args)
    hp = Path(args.out or f"{args.tag}.npz"); hp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hp, **out); meta["file"] = str(hp)
    hp.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    log(f"wrote {hp} ({hp.stat().st_size/1e6:.1f} MB) and {hp.with_suffix('.json')}")
