"""Re-run arrested scalar labyrinths (same seeds as run_more.py) and save final fields for curvature analysis."""
import numpy as np, os
from multiprocessing import Pool
from vec import run_scalar
P = 16.0; L = 256

def job(a):
    eps, seed = a
    f = f"out/arr_e{eps}_s{seed}.npy"
    if os.path.exists(f): return f
    rng = np.random.default_rng(seed); phi = 0.01 * rng.standard_normal((1, L, L))
    phi = run_scalar(phi, [0.0] * 32000, period=P, eps=eps, dt=0.4)
    np.save(f, phi[0].astype(np.float32)); return f

if __name__ == "__main__":
    jobs = [(e, s) for e in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0) for s in (2, 3, 4)]
    with Pool(2) as p:
        for f in p.imap_unordered(job, jobs): print(f, flush=True)
