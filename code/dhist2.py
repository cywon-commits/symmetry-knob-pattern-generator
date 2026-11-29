"""History dependence of the nu-fingerprint along D: 3D-random start (from the escaped side) vs in-plane random start (planar side)."""
import numpy as np, json
from multiprocessing import Pool
from ep import run_ep
from fingerprint import fingerprint, wall_mask
P, K, CAP, L = 16.0, 0.19, 10.0, 192
def job(a):
    D, start, seed = a; rng = np.random.default_rng(seed)
    m = rng.standard_normal((3, L, L))
    if start == "planar": m[2] = 1e-3*rng.standard_normal((L, L))
    m /= np.sqrt((m*m).sum(0))
    m = run_ep(m, [0.0]*8000, D=D, period=P, K=K, cap=CAP, dt=0.4)
    f = fingerprint(m, P); W, _ = wall_mask(m)
    return dict(D=D, start=start, seed=seed, n_half=f["n_half"], Rw=float(W.mean()), kappa=f["kappa"], mz2=float((m[2]**2).mean()))
if __name__ == "__main__":
    args = [(D, "planar", 2) for D in (0.03, 0.045, 0.06, 0.08, 0.1, 0.15)] + [(D, "3d", 3) for D in (0.15, 0.2)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/dhist2.json", "w"), indent=1)
    for r in res: print(r, flush=True)
