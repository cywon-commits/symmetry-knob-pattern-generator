"""Activated disclination annihilation in arrested scalar labyrinths: rate vs T -> barrier (Arrhenius)."""
import numpy as np, json, os, sys
from multiprocessing import Pool
from vec import run_scalar, winding
from core import orientation_field, orient_corr_length
P = 16.0

def ndisc(f):
    psi, _, _ = orientation_field(f, P); u = psi / np.maximum(np.abs(psi), 1e-12)
    st = 4; w = np.rint(winding(np.angle(u)[::st, ::st])) / 2
    return int((np.abs(w) == 0.5).sum())

def job(a):
    eps, seed, T, nblk, blk = a
    f0 = np.load(f"out/arr_e{eps}_s{seed}.npy").astype(float)[None]
    rng = np.random.default_rng(1000 * seed + int(T * 1e5))
    phi = f0.copy(); n0 = ndisc(f0[0]); counts = [n0]
    for b in range(nblk):
        phi = run_scalar(phi, [T] * blk, period=P, eps=eps, dt=0.4, rng=rng)
        q = run_scalar(phi.copy(), [0.0] * 300, period=P, eps=eps, dt=0.4)     # quench to read defects
        counts.append(ndisc(q[0]))
    xi = orient_corr_length(q[0], P)[0]
    return dict(eps=eps, seed=seed, T=T, blk=blk, counts=counts, xi_end=float(xi))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cal":
        jobs = [(0.5, 3, T, 3, 1000) for T in (0.002, 0.005, 0.01, 0.02)] + [(0.8, 3, T, 3, 1000) for T in (0.005, 0.01, 0.02, 0.04)]
    else:
        TT = json.loads(sys.argv[2])
        jobs = [(e, s, T, 6, 1000) for e, Ts in TT.items() for T in Ts for s in (2, 3, 4)]
        jobs = [(float(j[0]),) + j[1:] for j in jobs]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r); print(r, flush=True)
            json.dump(res, open(f"out/anneal_{mode}.json.tmp", "w")); os.replace(f"out/anneal_{mode}.json.tmp", f"out/anneal_{mode}.json")
