"""Download one native-grid cube (pressure and velocity) from the Johns Hopkins Turbulence Databases in 16^3-point blocks
through the JHTDB cutout web service.  The dataset, time index, origin and side are read from a design file in
data/design/cubes/.  Uses the public testing token by default; set JHTDB_TOKEN to use your own.  Resumable: completed blocks
are kept in <out>/blocks and skipped on a rerun.
Usage: python3 code/acquire_cube.py --design data/design/cubes/C613_cube_00.json --out cubes/C613_cube_00 [--streams 8]"""
import os, json, time, argparse, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests

TOKEN = os.environ.get("JHTDB_TOKEN", "edu.jhu.pha.turbulence.testing-201406")
CUT = "https://web.idies.jhu.edu/turbulence-svc/cutout/api/local"
ap = argparse.ArgumentParser(); ap.add_argument("--design", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--streams", type=int, default=8); args = ap.parse_args()
Dz = json.loads(Path(args.design).read_text()); OUT = Path(args.out); BLK = OUT / "blocks"; BLK.mkdir(parents=True, exist_ok=True)
lo = np.array(Dz["origin_native_0based"]); side = Dz["side_points"]; B = Dz["block_points"]; T = Dz["time_index"]; DS = Dz["dataset"]
nb = side // B; blocks = [(i, j, k) for i in range(nb) for j in range(nb) for k in range(nb)]
lock = threading.Lock(); done = [0]

def path(b): return BLK / f"b_{b[0]:02d}_{b[1]:02d}_{b[2]:02d}.npz"
def complete(b):
    try:
        with np.load(path(b)) as z: return z["p"].shape == (B, B, B) and z["u"].shape == (B, B, B, 3)
    except Exception: return False

def fetch(var, b):
    o = lo + np.array(b) * B
    params = dict(function=var, dataset=DS, xs=int(o[0] + 1), xe=int(o[0] + B), ys=int(o[1] + 1), ye=int(o[1] + B),
                  zs=int(o[2] + 1), ze=int(o[2] + B), ts=T, te=T, stridet=1, stridex=1, stridey=1, stridez=1, filter_width=1)
    for attempt in range(12):
        try:
            r = requests.get(CUT, params={"token": TOKEN, **params}, timeout=(15, 600))
            if r.status_code == 200:
                js = json.loads(r.content); key = list(js["data_vars"])[0]
                a = np.asarray(js["data_vars"][key]["data"], dtype=np.float32)          # (z, y, x, ncomp)
                nc = 1 if var == "pressure" else 3
                if a.shape == (B, B, B, nc) and np.isfinite(a).all(): return a[..., 0] if nc == 1 else a
        except Exception:
            pass
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"block {b} {var}: failed after 12 attempts")

def job(b):
    if complete(b): return
    p = fetch("pressure", b); u = fetch("velocity", b); np.savez(path(b), p=p, u=u)
    with lock:
        done[0] += 1; print(f"{done[0]} blocks written", flush=True)

with ThreadPoolExecutor(args.streams) as ex: list(ex.map(job, blocks))
print("complete:", sum(complete(b) for b in blocks), "of", len(blocks))
