"""Prediction 2 scan: magnet vs scalar Turing-class coarsening at equal eps and equal time."""
import numpy as np, json, os, sys, time
from multiprocessing import Pool
from tm import *

L = 256
EPS = [0.1, 0.3, 1.0, 2.0, 3.0, 4.0, 6.0]
TT = [20, 40, 80, 160, 320, 640]          # amplitude-equation time  t~ = eps t
SEEDS = [0, 1, 2]


def job(args):
    model, eps, seed = args
    KX, KY, K2 = grid(L)
    rng = np.random.default_rng(1000 + seed)
    noise = 0.01 * np.sqrt(eps) * rng.standard_normal((3, L, L))
    dt = min(0.5, 0.25 / eps)
    out, t_prev = [], 0.0
    f = noise if model == "magnet" else noise[2].copy()
    for tt in TT:
        n = int(round((tt - t_prev) / (eps * dt)))
        if model == "magnet":
            f = run_magnet(f, eps, dt, n, KX, KY, K2)
            m = magnet_metrics(f)
        else:
            f = run_turing(f, eps, dt, n, K2)
            m = sh_metrics(f)
        t_prev += n * eps * dt
        m.update(tt=tt)
        out.append(m)
        if not np.all(np.isfinite(f)):
            break
    if seed == 0:
        np.save(f"out/tm_{model}_e{eps}.npy", f.astype(np.float32))
    return dict(model=model, eps=eps, seed=seed, dt=dt, series=out)


if __name__ == "__main__":
    jobs = [(m, e, s) for e in EPS for s in SEEDS for m in ("turing",)]
    t0 = time.time()
    with Pool(2) as p:
        res = []
        for r in p.imap_unordered(job, jobs):
            res.append(r)
            print(f"{r['model']:7s} eps={r['eps']} seed={r['seed']} xi_end={r['series'][-1]['xi']:.2f} "
                  f"soft={r['series'][-1]['soft']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
            json.dump(res, open("out/tm_turing.json.tmp", "w"))
            os.replace("out/tm_turing.json.tmp", "out/tm_turing.json")
