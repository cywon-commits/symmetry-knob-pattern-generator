"""T = 0 arrest of scalar (R-class) labyrinths vs distance from onset eps: is the arrest nonadiabatic pinning?
Model: vec.run_scalar (ring operator K = 1, cap = 10; Q xi0 = 2 so the core/grain-boundary width is Q w = 2/sqrt(eps))."""
import numpy as np, json, os, sys
from multiprocessing import Pool
from vec import run_scalar
from core import orient_corr_length
from tm import disc_density
import tm
P = 16.0; L = 256
STEPS = [500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]

def job(a):
    eps, seed = a
    rng = np.random.default_rng(seed); phi = 0.01 * rng.standard_normal((1, L, L))
    dt = 0.4; out = []; t = 0
    tm.P = 16                                     # disc_density uses tm.P
    for s in STEPS:
        phi = run_scalar(phi, [0.0] * (s - t), period=P, eps=eps, dt=dt); t = s
        xi, S2 = orient_corr_length(phi[0], P)
        out.append(dict(step=s, tau=eps * s * dt, xi=float(xi), rho=disc_density(phi[0])))
    return dict(eps=eps, seed=seed, series=out)

if __name__ == "__main__":
    jobs = [(e, s) for e in (0.1, 0.2, 0.3, 0.5, 0.8, 1.3) for s in (0, 1)]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r); print(r["eps"], r["seed"], [round(o["xi"], 2) for o in r["series"]], flush=True)
            json.dump(res, open("out/arrest.json.tmp", "w")); os.replace("out/arrest.json.tmp", "out/arrest.json")
