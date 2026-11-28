"""Collective depinning threshold of arrested labyrinths under a weak uniaxial bias.
Operator L(k) + a k_y^2/Q^2 favours k || x; boundary pressure ~ a * A^2/2 = a * 2 eps/3.
For each frozen field, relax 6000 steps at bias a; 'unpinned' if the +-1/2 disclination count changes or the
nematic order along x rises by > 0.05.  Threshold a_c by bisection in log a."""
import numpy as np, json, os, glob, re
from numpy.fft import rfft2, irfft2
from multiprocessing import Pool
from vec import kgrid, ring_op
from anneal import ndisc
from core import orientation_field
P = 16.0; Q = 2 * np.pi / P

def nem_x(f):
    psi, _, _ = orientation_field(f, P); u = psi / np.maximum(np.abs(psi), 1e-12)
    return float(np.real(u.mean()))          # +1: k || x

def relax(f, eps, a, steps=6000, dt=0.4):
    L = f.shape[0]; KX, KY = kgrid(L)
    den = 1 + dt * (ring_op(KX, KY, P, 1.0, 10.0) + a * KY**2 / Q**2 - eps)
    for _ in range(steps):
        f = irfft2(rfft2(f - dt * f**3) / den, s=(L, L))
    return f

def moved(f0, f1):
    return (ndisc(f1) != ndisc(f0)) or (nem_x(f1) - nem_x(f0) > 0.05)

def job(fn):
    eps, seed = re.findall(r"e([\d.]+)_s(\d+)", fn)[0]; eps = float(eps)
    f0 = np.load(fn).astype(float)
    lo, hi = 1e-4, 0.3                                   # log-bisection
    if not moved(f0, relax(f0, eps, hi)): return dict(eps=eps, seed=int(seed), a_c=None, note="pinned at 0.3")
    if moved(f0, relax(f0, eps, lo)): return dict(eps=eps, seed=int(seed), a_c=None, note="moves at 1e-4")
    for _ in range(7):
        mid = np.sqrt(lo * hi)
        if moved(f0, relax(f0, eps, mid)): hi = mid
        else: lo = mid
    return dict(eps=eps, seed=int(seed), a_c=float(np.sqrt(lo * hi)), lo=lo, hi=hi, n_disc=ndisc(f0))

if __name__ == "__main__":
    files = sorted(glob.glob("out/arr_e*_s*.npy"))
    files = [f for f in files if re.findall(r"e([\d.]+)_", f)[0] in ("0.4", "0.5", "0.6", "0.8", "1.0")]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, files):
            res.append(r); print(r, flush=True)
            json.dump(res, open("out/depin.json.tmp", "w")); os.replace("out/depin.json.tmp", "out/depin.json")
