"""Coarsening on the C -> R path (torus side): half-disclinations tied by chirality strings of tension sigma(kappa) (2.12).
Overdamped string contraction: d ell/dt = -mu sigma  ->  n_half(t)/n0 = F(sigma t) until sigma < F_pin.  256^2, eps 0.5."""
import numpy as np, json
from numpy.fft import fft2, ifft2, fftfreq
from multiprocessing import Pool
from vec import ring_op
from anneal import ndisc
from core import orient_corr_length
P = 16.0; L = 256; EPS = 0.5
STEPS = (100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600)
def job(a):
    kap, seed = a; dt = 0.4
    k = 2*np.pi*fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - EPS)
    rng = np.random.default_rng(seed); psi = 0.01*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L))); out = []
    for it in range(1, STEPS[-1] + 1):
        psi = ifft2(fft2(psi + dt*(kap*np.conj(psi) - np.abs(psi)**2*psi))/den)
        if it in STEPS:
            xi, _ = orient_corr_length(psi.real, P); out.append(dict(t=it*dt, n_half=ndisc(psi.real), xi=float(xi)))
    return dict(kappa=kap, seed=seed, series=out)
if __name__ == "__main__":
    args = [(k, s) for k in (0.0, 0.05, 0.1, 0.15, 0.2) for s in (2, 3, 4)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/ccoarse.json", "w"), indent=1)
    print("done", flush=True)
