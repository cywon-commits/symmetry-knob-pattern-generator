"""Volume (dilation) coupling g u_kk psi^2 of scalar ring stripes to a clamped 2D isotropic medium, fast-strain limit.
For k != 0 the medium answers purely longitudinally: u_kk = -g (psi^2 - <psi^2>)/M,  M = lam + 2 mu.
Integrating it out: F_eff = F_ring - (h/2) int (psi^2 - <psi^2>)^2,  h = g^2/M  (local; stable pointwise for h < 1/2).
Single-mode quartic: self 3/32 - h/16, cross 3/8 - h/2  ->  gamma(h) = (6 - 8h)/(3 - 2h)  (gamma = 2 at h = 0, -> 1 at h = 1/2)."""
import numpy as np, json, sys
from numpy.fft import rfft2, irfft2
from multiprocessing import Pool
from vec import ring_op, kgrid
from core import orient_corr_length
from anneal import ndisc
P = 16.0; L = 256

def gamma(h): return (6 - 8*h) / (3 - 2*h)

def run(eps, h, seed, steps=20000, dt=0.4, out_steps=(1000, 4000, 10000, 20000)):
    KX, KY = kgrid(L); den = 1 + dt * (ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = 0.01 * rng.standard_normal((L, L)); res = []
    for it in range(1, steps + 1):
        p2 = psi * psi; dp2 = p2 - p2.mean()
        psi = irfft2(rfft2(psi + dt * (-p2 * psi + 2 * h * dp2 * psi)) / den, s=(L, L))
        if it in out_steps:
            xi, _ = orient_corr_length(psi, P)
            res.append(dict(step=it, xi=float(xi), ndisc=ndisc(psi), A2=float(2 * p2.mean()), finite=bool(np.isfinite(psi).all())))
    np.save(f"out/vol_e{eps}_h{h}_s{seed}.npy", psi.astype(np.float32))
    return res

def job(a):
    eps, h, seed = a
    return dict(eps=eps, h=h, gamma=gamma(h), seed=seed, series=run(eps, h, seed))

if __name__ == "__main__":
    args = [(0.5, h, s) for h in (0.0, 0.15, 0.3, 0.4, 0.45) for s in (2, 3, 4)]
    with Pool(2) as p: out = p.map(job, args)
    json.dump(out, open("out/volume.json", "w"), indent=1)
    for o in out: print(o["h"], round(o["gamma"], 3), o["seed"], [(r["step"], round(r["xi"], 2), r["ndisc"]) for r in o["series"]])
