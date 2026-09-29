"""Intermittent surrogate field: a minimal Lagrangian map (Rosales & Meneveau 2006) applied hierarchically to a solenoidal
Gaussian field with a prescribed shell spectrum.
Algorithm (one generation per wavenumber band, large scales first):
  1. start from a solenoidal Gaussian field u with the target shell spectrum e[n] truncated at the band edge k_n;
  2. displace every grid point by tau_n * u_n(x), where u_n is the current field low-passed at k_n and tau_n = tau_factor / (k_n u_n,rms);
  3. deposit the field values at the displaced positions on the periodic grid (cloud-in-cell weights), normalise by the deposited
     weight, fill empty cells by the local mean, project solenoidal, and re-impose the target spectrum up to k_n;
  4. after the last generation re-impose the full target spectrum, project solenoidal, and compute the pressure from the exact
     spectral Poisson equation with the same truncation as the Gaussian field.
The map produces the negative skewness and fat tails of the longitudinal gradient that a Gaussian field lacks (see selftest());
it is a kinematic construction without dynamics, used as an intermittent control field."""
import sys, time
from pathlib import Path
import numpy as np
from scipy import fft as sfft
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_base import W


def _shell_index(N):
    n = np.fft.fftfreq(N, 1 / N); return np.rint(np.sqrt(n[:, None, None] ** 2 + n[None, :, None] ** 2 + n[None, None, :] ** 2)).astype(int), n


def _project_and_impose(uh, e_target, kmax_n, shell, kx, ky, kz, k2):
    """Solenoidal projection then rescale each shell to the target energy (shells > kmax_n set to zero)."""
    kg = (kx * uh[0] + ky * uh[1] + kz * uh[2]) / k2
    uh = [uh[0] - kx * kg, uh[1] - ky * kg, uh[2] - kz * kg]
    N = shell.shape[0]; e_now = np.zeros(N)
    for c in range(3): e_now += np.bincount(shell.ravel(), weights=(np.abs(uh[c]) ** 2).ravel(), minlength=N)[:N]
    e_now *= 0.5 / N ** 6
    scale = np.zeros(N); ok = (e_now > 0) & (np.arange(N) <= kmax_n); scale[ok] = np.sqrt(e_target[ok] / e_now[ok])
    amp = scale[np.minimum(shell, N - 1)]; amp[shell == 0] = 0
    return [uh[c] * amp for c in range(3)]


def _deposit(u, disp, N):
    """Cloud-in-cell deposition of the vector field u (N,N,N,3) from displaced positions x + disp (periodic), then normalisation."""
    idx = np.indices((N, N, N)).reshape(3, -1).T.astype(np.float64)
    pos = (idx + disp.reshape(-1, 3)) % N
    i0 = np.floor(pos).astype(np.int64); f = pos - i0; i1 = (i0 + 1) % N
    acc = np.zeros((N * N * N, 3)); wsum = np.zeros(N * N * N); vals = u.reshape(-1, 3)
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]; ix = i1[:, 0] if dx else i0[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]; iy = i1[:, 1] if dy else i0[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]; iz = i1[:, 2] if dz else i0[:, 2]
                w = wx * wy * wz; flat = (ix * N + iy) * N + iz
                wsum += np.bincount(flat, weights=w, minlength=N ** 3)
                for c in range(3): acc[:, c] += np.bincount(flat, weights=w * vals[:, c], minlength=N ** 3)
    out = np.where(wsum[:, None] > 1e-6, acc / np.maximum(wsum, 1e-6)[:, None], np.nan).reshape(N, N, N, 3)
    empty = ~np.isfinite(out[..., 0])
    if empty.any():                                                     # fill empty cells with the periodic 6-neighbour mean (iterate)
        for _ in range(4):
            for c in range(3):
                g = out[..., c]; nb = sum(np.roll(np.nan_to_num(g), s, ax) for ax in range(3) for s in (1, -1)); cnt = sum(np.roll(np.isfinite(g).astype(float), s, ax) for ax in range(3) for s in (1, -1))
                g[empty & (cnt > 0)] = (nb / np.maximum(cnt, 1))[empty & (cnt > 0)]
            empty = ~np.isfinite(out[..., 0])
            if not empty.any(): break
        out = np.nan_to_num(out)
    return out


def mlm_field(N, e_target, seed, kmax_n, generations=6, tau_factor=0.6):
    """Return (u, p) float32 for the MLM surrogate with the target shell spectrum e_target[n] (energy per unit shell index)."""
    rng = np.random.default_rng(seed); shell, n = _shell_index(N); kx, ky, kz = np.meshgrid(n, n, n, indexing="ij"); k2 = np.maximum(kx ** 2 + ky ** 2 + kz ** 2, 1e-30)
    uh = [sfft.fftn(rng.standard_normal((N, N, N)), workers=W) for _ in range(3)]
    kmax_n = int(min(kmax_n, N // 2 - 1)); bands = np.unique(np.rint(np.geomspace(2, kmax_n, generations)).astype(int))
    for k_n in bands:
        uh = _project_and_impose(uh, e_target, k_n, shell, kx, ky, kz, k2)          # field with modes <= k_n and the target spectrum there
        u = np.stack([sfft.ifftn(uh[c], workers=W).real for c in range(3)], -1)
        urms = float(np.sqrt(np.mean(u ** 2)))                                        # per component ~ band rms
        tau = tau_factor / (2 * np.pi * k_n / N * urms) if urms > 0 else 0.0           # displacement ~ tau_factor / k_n grid units at the rms velocity
        u = _deposit(u, tau * u, N)
        uh = [sfft.fftn(u[..., c], workers=W) for c in range(3)]
    uh = _project_and_impose(uh, e_target, kmax_n, shell, kx, ky, kz, k2)
    u = np.stack([sfft.ifftn(uh[c], workers=W).real for c in range(3)], -1)
    ph = np.zeros((N, N, N), complex); kk = [kx, ky, kz]
    for i in range(3):
        for j in range(3): ph -= kk[i] * kk[j] / k2 * sfft.fftn(u[..., i] * u[..., j], workers=W)
    ph[shell > kmax_n] = 0; ph[0, 0, 0] = 0; p = sfft.ifftn(ph, workers=W).real
    return u.astype(np.float32), p.astype(np.float32)


def selftest(N=96, seed=5, tau_factor=0.6):
    """Gradient skewness and flatness of the MLM field against the Gaussian field with the same spectrum."""
    from cube_base import gaussian_field, d1, H
    n = np.arange(N); e = np.where(n > 0, (n / 6.0) ** 4 / (1 + (n / 6.0) ** (4 + 5 / 3)) * np.exp(-2 * (n / (0.45 * N)) ** 2), 0); e *= 0.5 / e.sum()
    out = {}
    for name, (u, p) in (("gauss", gaussian_field(N, e, seed, int(0.45 * N))), ("mlm", mlm_field(N, e, seed, int(0.45 * N), tau_factor=tau_factor))):
        g = d1(u[..., 0].astype(np.float64), 0); gt = d1(u[..., 0].astype(np.float64), 1)
        s = lambda x: float(np.mean((x - x.mean()) ** 3) / np.mean((x - x.mean()) ** 2) ** 1.5); f = lambda x: float(np.mean((x - x.mean()) ** 4) / np.mean((x - x.mean()) ** 2) ** 2)
        div = d1(u[..., 0].astype(np.float64), 0) + d1(u[..., 1].astype(np.float64), 1) + d1(u[..., 2].astype(np.float64), 2)
        out[name] = dict(skew_dudx=s(g), flat_dudx=f(g), flat_dudy=f(gt), div_rms_over_grad_rms=float(np.sqrt(np.mean(div ** 2)) / np.sqrt(np.mean(g ** 2))), energy=float(0.5 * np.mean(u ** 2) * 3))
    return out


if __name__ == "__main__":
    import json
    tf = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6; t0 = time.time()
    print(json.dumps(selftest(tau_factor=tf), indent=1), f"{time.time()-t0:.0f}s")
