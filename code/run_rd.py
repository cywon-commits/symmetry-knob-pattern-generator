"""2-species (gamma = 2) vs 3-species (gamma(120) = 13/8) Turing models at equal epshat = eps/(xi0^2 kc^2) and equal time."""
import numpy as np, json, os, time
from multiprocessing import Pool
from rd import *

L = 256
EH = [0.1, 0.3, 1.0]
TT = [20, 40, 80, 160, 320, 640]
SEEDS = [0, 1, 2, 3]
MODELS = {"two": (0.0, 0.0), "three": (1.0, -15.0)}


def job(args):
    model, eh, seed = args
    a, eps = a_for(eh)
    s1, s2 = MODELS[model]
    rng = np.random.default_rng(2000 + seed)
    u = 1e-3 * rng.standard_normal((L, L)); v = np.zeros((L, L)); w = np.zeros((L, L))
    dt = min(0.5, 0.25 / eps)
    out, t_prev = [], 0.0
    for tt in TT:
        n = int(round((tt - t_prev) / (eps * dt)))
        u, v, w = run_rd(u, v, w, a, s1, s2, dt, n, L)
        t_prev += n * eps * dt
        m = rd_metrics(u); m.update(tt=tt, rms=float(u.std())); out.append(m)
    if seed == 0:
        np.save(f"out/rd_{model}_e{eh}.npy", u.astype(np.float32))
    return dict(model=model, epshat=eh, a=a, eps=float(eps), seed=seed, series=out)


if __name__ == "__main__":
    jobs = [(m, e, s) for e in EH for s in SEEDS for m in MODELS]
    t0 = time.time(); res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r)
            print(f"{r['model']:5s} eh={r['epshat']} seed={r['seed']} xi={r['series'][-1]['xi']:.2f} rho={r['series'][-1]['rho_half']:.3f} [{time.time()-t0:.0f}s]", flush=True)
            json.dump(res, open("out/rd.json.tmp", "w")); os.replace("out/rd.json.tmp", "out/rd.json")
