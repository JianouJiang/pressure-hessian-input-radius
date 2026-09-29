"""Shared numerics for the cube analysis: constants of the 8192^3 simulation at R_lambda = 613 (analyse_cube.py
overrides them for the other datasets), eighth- and sixth-order centred differences, the discrete ball kernel and the
analytic ball multiplier 3 j1(kR)/(kR), the shell-averaged energy spectrum, solenoidal Gaussian fields with a prescribed
spectrum and their exact Poisson pressure, and crossing/fit helpers for the median remainder curves.
Units: simulation units internally; radii in Kolmogorov lengths eta."""
import argparse, json, hashlib, os, time, sys
from pathlib import Path
import numpy as np
from scipy import fft as sfft
from scipy.special import spherical_jn

NU, EPS, ETA, NG = 1.732e-4, 1.4245, 1.3819e-3, 8192
H = 2 * np.pi / NG; TAU = np.sqrt(NU / EPS); KSM = EPS / (4 * NU); OMM = 2 * KSM
H_ETA = H / ETA
KEDGES = np.array([0, 1, 2, 4, 8, 16, np.inf])
MS = np.arange(2, 65, 2); RADII = MS * H_ETA / 2          # 32-shell ladder in eta (0.555 .. 17.76)
COMMON = np.arange(3, 32, 4)                              # 2.22, 4.44, ..., 17.76 eta
KMAX_DNS = 3862                                           # k_max eta = 5.34 (phase-shift dealiasing)
W = int(os.environ.get("SUBCUBE_WORKERS", "32"))
S_GRID = np.linspace(2, 24, 23)                           # collapse coordinate s = R / eta_loc
LOGE_EDGES = np.linspace(-4, 2, 2401)                     # histogram of log10 E for the bootstrap

C1 = np.array([4 / 5, -1 / 5, 4 / 105, -1 / 280]); C2 = np.array([8 / 5, -1 / 5, 8 / 315, -1 / 560]); C20 = -205 / 72
C1_6 = np.array([3 / 4, -3 / 20, 1 / 60]); C2_6 = np.array([3 / 2, -3 / 20, 1 / 90]); C20_6 = -49 / 18




def d1(f, ax, order=8):
    c = C1 if order == 8 else C1_6
    return sum(c[k - 1] * (np.roll(f, -k, ax) - np.roll(f, k, ax)) for k in range(1, len(c) + 1)) / H


def d2(f, ax, order=8):
    c, c0 = (C2, C20) if order == 8 else (C2_6, C20_6)
    return (c0 * f + sum(c[k - 1] * (np.roll(f, -k, ax) + np.roll(f, k, ax)) for k in range(1, len(c) + 1))) / H ** 2


def gradients(u, p, order=8):
    """u (N,N,N,3) float32, p (N,N,N).  Returns dict of float64 fields."""
    u = u.astype(np.float64); p = p.astype(np.float64)
    A = [[d1(u[..., i], j, order) for j in range(3)] for i in range(3)]      # A[i][j] = d_j u_i
    S = {}; Sn2 = 0; Om = 0; trA2 = 0
    for i in range(3):
        for j in range(i, 3):
            S[(i, j)] = 0.5 * (A[i][j] + A[j][i]); Sn2 = Sn2 + (1 if i == j else 2) * S[(i, j)] ** 2
    for i in range(3):
        for j in range(3):
            trA2 = trA2 + A[i][j] * A[j][i]
            if i < j: Om = Om + 2 * (0.5 * (A[i][j] - A[j][i])) ** 2     # W:W = |w|^2/2
    w = (A[2][1] - A[1][2], A[0][2] - A[2][0], A[1][0] - A[0][1])      # vorticity components
    del A
    Hs = {}
    for i in range(3):
        Hs[(i, i)] = d2(p, i, order)
    Hs[(0, 1)] = d1(d1(p, 0, order), 1, order); Hs[(0, 2)] = d1(d1(p, 0, order), 2, order); Hs[(1, 2)] = d1(d1(p, 1, order), 2, order)
    trH = Hs[(0, 0)] + Hs[(1, 1)] + Hs[(2, 2)]
    Bp = -sum((1 if i == j else 2) * S[(i, j)] * Hs[(i, j)] for (i, j) in S)
    KS = 0.5 * Sn2; Q = 0.5 * (Om - Sn2)                       # Q = Om/2 - K_S with Om = |w|^2/2
    Hd = {k: (v - (trH / 3 if k[0] == k[1] else 0)) for k, v in Hs.items()}
    nH2 = sum((1 if i == j else 2) * Hd[(i, j)] ** 2 for (i, j) in Hd)
    # curvature predictor X_C = eta_C^2 S:dev(grad grad Q), eta_C = 1.83 eta (Chevillard et al. 2011)
    HQ = {(i, i): d2(Q, i, order) for i in range(3)}
    HQ[(0, 1)] = d1(d1(Q, 0, order), 1, order); HQ[(0, 2)] = d1(d1(Q, 0, order), 2, order); HQ[(1, 2)] = d1(d1(Q, 1, order), 2, order)
    trHQ = HQ[(0, 0)] + HQ[(1, 1)] + HQ[(2, 2)]
    XC = (1.83 * ETA) ** 2 * sum((1 if i == j else 2) * S[(i, j)] * (HQ[(i, j)] - (trHQ / 3 if i == j else 0)) for (i, j) in S)
    del HQ, trHQ
    return dict(S=S, H=Hs, Bp=Bp, KS=KS, Q=Q, Om=Om, nS2=Sn2, nH2=nH2, poisson=trH - 2 * Q, w=w, XC=XC)


def ball_kernel_hat(N, R_pts, analytic=False):
    """FFT (rfftn) of the normalised ball indicator of radius R_pts grid steps on the periodic N^3 grid."""
    n = np.fft.fftfreq(N, 1 / N)
    if analytic:
        k = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + np.fft.rfftfreq(N, 1 / N)[None, None, :] ** 2) * 2 * np.pi / N
        z = k * R_pts; m = np.ones_like(z); nz = z > 0; m[nz] = 3 * spherical_jn(1, z[nz]) / z[nz]
        return m
    r2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2
    ker = (r2 <= R_pts ** 2 + 1e-9).astype(np.float64); ker /= ker.sum()
    return sfft.rfftn(ker, workers=W)


def crossing(r, y, thr, up=False, rule="first"):
    good = (y >= thr) if up else (y <= thr)
    if rule == "stable": good = np.logical_and.accumulate(good[::-1])[::-1]
    if rule == "last":
        ix = np.flatnonzero(good & np.isfinite(y))
        if len(ix) and ix[-1] == len(y) - 1:
            k = ix[-1]
            while k > 0 and good[k - 1]: k -= 1
            good = np.zeros_like(good); good[k:] = True
    ix = np.flatnonzero(good & np.isfinite(y))
    if not len(ix): return dict(value=None, status="right", bound=float(r[-1]))
    k = ix[0]
    if k == 0: return dict(value=None, status="left", bound=float(r[0]))
    return dict(value=float(r[k - 1] + (thr - y[k - 1]) * (r[k] - r[k - 1]) / (y[k] - y[k - 1])), status="observed", bound=None)


def cval(c): return c["value"] if c["status"] == "observed" else np.nan


def fit(K, R):
    K, R = np.asarray(K, float), np.asarray(R, float); ok = np.isfinite(R) & (R > 0) & (K > 0)
    if ok.sum() < 3: return None
    s, a = np.polyfit(np.log(K[ok]), np.log(R[ok]), 1); return float(s)


def hist_median(counts, edges):
    """counts (..., nbins) -> median of the underlying variable (log10 E) by interpolation within the bin."""
    c = np.cumsum(counts, axis=-1); tot = c[..., -1:]; half = 0.5 * tot
    k = np.argmax(c >= half, axis=-1)                       # first bin where cumulative >= half
    cprev = np.take_along_axis(c, np.maximum(k - 1, 0)[..., None], -1)[..., 0] * (k > 0)
    ck = np.take_along_axis(counts, k[..., None], -1)[..., 0]
    frac = np.where(ck > 0, (half[..., 0] - cprev) / np.maximum(ck, 1), 0.5)
    w = edges[1] - edges[0]
    return edges[k] + frac * w


def spectrum(u, N):
    """Shell-integrated energy spectrum of the cube (Hann window in each direction, leakage-normalised).  k in box units."""
    w = np.hanning(N + 2)[1:-1]; w3 = w[:, None, None] * w[None, :, None] * w[None, None, :]; w2 = (w3 ** 2).mean()
    n = np.fft.fftfreq(N, 1 / N); kn = np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2)
    e = np.zeros(N);
    for c in range(3):
        f = sfft.fftn((u[..., c] - u[..., c].mean()) * w3, workers=W)
        e += np.bincount(np.rint(kn).ravel().astype(int), weights=(np.abs(f) ** 2).ravel(), minlength=N)[:N]
    e *= 0.5 / (N ** 6 * w2)                               # sum_k |u_hat|^2/2 with u_hat = FFT/N^3 -> energy per shell of width dn=1
    return e                                               # E_shell[n] : energy in |k|/(2pi/L) in [n-0.5, n+0.5)


def gaussian_field(N, e_target, seed, kmax_n):
    """Solenoidal Gaussian velocity with shell energies e_target[n]; exact Poisson pressure.  Returns u (N,N,N,3), p."""
    rng = np.random.default_rng(seed)
    n = np.fft.fftfreq(N, 1 / N); kx, ky, kz = np.meshgrid(n, n, n, indexing="ij"); kn = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    shell = np.rint(kn).astype(int); k2 = np.maximum(kn ** 2, 1e-30)
    g = [sfft.fftn(rng.standard_normal((N, N, N)), workers=W) for _ in range(3)]
    # solenoidal projection
    kg = (kx * g[0] + ky * g[1] + kz * g[2]) / k2
    g = [g[0] - kx * kg, g[1] - ky * kg, g[2] - kz * kg]
    e_white = np.zeros(N)
    for c in range(3): e_white += np.bincount(shell.ravel(), weights=(np.abs(g[c]) ** 2).ravel(), minlength=N)[:N]
    e_white *= 0.5 / N ** 6
    scale = np.zeros(N); ok = (e_white > 0) & (np.arange(N) <= kmax_n); scale[ok] = np.sqrt(e_target[ok] / e_white[ok])
    amp = scale[np.minimum(shell, N - 1)]; amp[shell == 0] = 0
    u = np.stack([sfft.ifftn(g[c] * amp, workers=W).real for c in range(3)], -1)
    # pressure: p_hat = -(k_i k_j / k^2) FFT(u_i u_j), truncated at kmax_n
    ph = np.zeros((N, N, N), complex); kk = [kx, ky, kz]
    for i in range(3):
        for j in range(3):
            ph -= kk[i] * kk[j] / k2 * sfft.fftn(u[..., i] * u[..., j], workers=W)
    ph[shell > kmax_n] = 0; ph[0, 0, 0] = 0
    p = sfft.ifftn(ph, workers=W).real
    return u.astype(np.float32), p.astype(np.float32)


def lowpass(u, p, kcut_eta, poisson=False):
    """Mirror-pad to (2N)^3, sharp spectral cut at k*eta = kcut_eta, return the original block."""
    N = p.shape[0]; kc = kcut_eta / ETA * (2 * N) / NG                     # cutoff in padded-grid index units
    n = np.fft.fftfreq(2 * N, 1 / (2 * N)); kn2 = n[:, None, None] ** 2 + n[None, :, None] ** 2 + np.fft.rfftfreq(2 * N, 1 / (2 * N))[None, None, :] ** 2
    mask = kn2 <= kc ** 2
    def lp2(f):
        f = f.astype(np.float64); g = np.concatenate([f, f[::-1]], 0); g = np.concatenate([g, g[:, ::-1]], 1); g = np.concatenate([g, g[:, :, ::-1]], 2)
        gh = sfft.rfftn(g, workers=W); gh *= mask; return sfft.irfftn(gh, s=g.shape, workers=W)[:N, :N, :N].astype(np.float32)
    uf = np.stack([lp2(u[..., c]) for c in range(3)], -1)
    if not poisson: return uf, lp2(p)
    # pressure solved from the filtered velocity on the mirror-padded periodic cube: -k^2 p = 2 Q(A_bar), spectral derivatives
    def pad(f):
        g = np.concatenate([f, f[::-1]], 0); g = np.concatenate([g, g[:, ::-1]], 1); return np.concatenate([g, g[:, :, ::-1]], 2)
    M = 2 * N; kk = 2 * np.pi * np.fft.fftfreq(M, 1 / M) / (M * H); kz = 2 * np.pi * np.fft.rfftfreq(M, 1 / M) / (M * H)
    K3 = [kk[:, None, None], kk[None, :, None], kz[None, None, :]]
    uh = [sfft.rfftn(pad(uf[..., c].astype(np.float64)), workers=W) for c in range(3)]
    trA2 = np.zeros((M, M, M))
    A = [[sfft.irfftn(1j * K3[j] * uh[i], s=(M, M, M), workers=W) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3): trA2 += A[i][j] * A[j][i]
    del A, uh
    Qb = -0.5 * trA2; qh = sfft.rfftn(Qb, workers=W); k2 = K3[0] ** 2 + K3[1] ** 2 + K3[2] ** 2; k2[0, 0, 0] = np.inf
    ph = -2 * qh / k2; pb = sfft.irfftn(ph, s=(M, M, M), workers=W)[:N, :N, :N].astype(np.float32)
    return uf, pb


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
