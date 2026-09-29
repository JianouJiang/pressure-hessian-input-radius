#!/usr/bin/env python3
"""Statistics shared by the comparison analyses (same_point_pool.py, same_point_decomposition.py, comparator_fitting_range.py,
matched_comparison.py, matched_cells_pool.py, scalar_pressure_pool.py, neighbourhood_pool.py, further_cubes_pool.py).
  hq              quantile of a histogram, linear within the bin, for integer counts or fractional weights (a mixture reweighted to
                  another composition); a row with a non-finite entry gives NaN.  For integer counts it equals the estimator of
                  pool_ensemble.py.
  ci, iv          95 % percentile intervals over bootstrap draws (iv: of admissible bounds, where an unbounded bound in any draw keeps
                  that end of the interval unbounded)
  multiplicities  between-cube bootstrap: np.bincount(default_rng(seed).integers(0, n, n)) for each draw
  bounds, radius_curves, interval
                  admissible bounds of the first crossing of a radius curve: the crossing itself when it is observed, (0, r_1) when the
                  curve starts beyond the threshold, (r_max, inf) when it does not cross within the computed radii
  cell labels     the 56 strain x enstrophy cells of analyse_cube.py (fine strain bins of K = K_S/<K_S>_doc, enstrophy bands of
                  Z = Omega/<Omega>_doc) and their union into the six standard strain bins"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_base import crossing, cval, fit
from analyse_cube import NFK, NZ, NCELL, COARSE_K, COARSE_Z

INF = float("inf")
LAB = ["[0,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
FINE = ["[0,.25)", "[.25,.5)", "[.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
ZL = ["[0,.5)", "[.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,16)", ">=16"]
BAND = ["[0,1)", "[1,4)", "[4,16)", ">=16"]
cellK = np.arange(NCELL) // NZ; cellZ = np.arange(NCELL) % NZ
SEL_BIN = [np.flatnonzero(COARSE_K[cellK] == b) for b in range(6)]
TAU3 = (1.732e-4 / 1.4245) ** 1.5                                  # tau_eta^3 of the C613 simulation


def hq(counts, edges, q):
    """Quantile q of the variable whose histogram is counts (..., nbins) on uniform edges, linear within the bin; integer counts or
    fractional weights; NaN for an empty row and for a row with a non-finite entry."""
    h = np.asarray(counts, dtype=float); e = np.asarray(edges, dtype=float)
    valid = np.all(np.isfinite(h), axis=-1); h = np.where(valid[..., None], h, 0.0)
    c = np.cumsum(h, axis=-1); total = c[..., -1]; target = q * total
    k = np.argmax(c >= target[..., None], axis=-1)
    previous = np.take_along_axis(c, np.maximum(k - 1, 0)[..., None], -1)[..., 0] * (k > 0)
    mass = np.take_along_axis(h, k[..., None], -1)[..., 0]
    frac = np.full_like(total, 0.5); np.divide(target - previous, mass, out=frac, where=mass > 0)
    out = np.where(total > 0, e[k] + frac * (e[1] - e[0]), np.nan)
    return np.where(valid, out, np.nan)


def cname(c): return f"K{FINE[c // NZ]} x Z{ZL[c % NZ]}"


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float); ok = np.isfinite(x)
    return [float(np.percentile(x[ok], lo)), float(np.percentile(x[ok], hi))] if ok.sum() >= 2 else [None, None]

def s_cross(curve, cover, s):
    okc = np.isfinite(curve) & (cover >= .8)
    if okc.sum() < 2: return np.nan
    return cval(crossing(s[okc], curve[okc], .5))

def multiplicities(seed, nc, nd):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(nd)]).astype(float)

def bounds(r, y, thr, up=False):
    c = crossing(r, y, thr, up=up)
    if c["status"] == "observed": return (c["value"], c["value"])
    return (0.0, float(r[0])) if c["status"] == "left" else (float(r[-1]), INF)

def radius_curves(r, curves, thr, up=False):
    """curves (..., nR) -> lower and upper admissible bounds (...)."""
    flat = curves.reshape(-1, curves.shape[-1]); lo = np.empty(len(flat)); hi = np.empty(len(flat))
    for k, y in enumerate(flat):
        if not np.all(np.isfinite(y)): lo[k] = hi[k] = np.nan; continue
        lo[k], hi[k] = bounds(r, y, thr, up)
    return lo.reshape(curves.shape[:-1]), hi.reshape(curves.shape[:-1])

def interval(lo, hi):
    """95 % interval from admissible bounds over defined draws (numpy percentile, linear)."""
    ok = np.isfinite(lo) & ~np.isnan(hi)
    if ok.sum() < 2: return [None, None]
    l = np.percentile(lo[ok], 2.5); h = np.percentile(hi[ok], 97.5) if np.all(np.isfinite(hi[ok])) else INF
    return [float(l), float(h)]

def iv(lo_b, hi_b, level=0.95):
    """Percentile interval over defined draws (no NaN bound); an unbounded bound in any draw makes that end of the interval unbounded."""
    lo_b = np.asarray(lo_b, float); hi_b = np.asarray(hi_b, float); ok = ~np.isnan(lo_b) & ~np.isnan(hi_b); a = (100 - 100 * level) / 2
    if ok.sum() < 2: return [None, None]
    L, H = lo_b[ok], hi_b[ok]
    return [float(np.percentile(L, a)) if np.all(np.isfinite(L)) else -INF, float(np.percentile(H, 100 - a)) if np.all(np.isfinite(H)) else INF]

def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o); return None if np.isnan(v) else ("inf" if v == INF else ("-inf" if v == -INF else v))
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
