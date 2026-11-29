"""Volume coupling g u_kk psi^2 with SLOW strain (clamped, zero mean strain).  Only the dilation e = div u is sourced:
de_k/dt = -Gamma M k^2 (e_k + g (psi^2)_k / M);  dpsi/dt = ring - psi^3 - 2 g e psi.   h = g^2/M fixed.
Equilibrium e = -g (psi^2 - <psi^2>)/M recovers the fast limit (volume.py).  The 2Q mode relaxes in tau_u = 1/(4 Gamma M Q^2)."""
import numpy as np, json
from numpy.fft import rfft2, irfft2
from multiprocessing import Pool
from vec import ring_op, kgrid
from core import orient_corr_length
from anneal import ndisc
P = 16.0; L = 256; M = 3.0
def job(a):
    eps, h, gam, seed = a; g = np.sqrt(h*M); dt = 0.4
    KX, KY = kgrid(L); K2 = KX**2 + KY**2; den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = 0.01*rng.standard_normal((L, L)); E = np.zeros_like(rfft2(psi)); out = []
    for it in range(1, 20001):
        p2 = psi*psi
        if gam == "fast": e = -g*(p2 - p2.mean())/M
        else:
            S = rfft2(p2); S[0, 0] = 0
            E = (E - dt*gam*K2*g*S)/(1 + dt*gam*M*K2); E[0, 0] = 0; e = irfft2(E, s=(L, L))
        psi = irfft2(rfft2(psi + dt*(-p2*psi - 2*g*e*psi))/den, s=(L, L))
        if it in (250, 1000, 4000, 20000):
            xi, _ = orient_corr_length(psi, P); out.append(dict(step=it, xi=float(xi), nd=ndisc(psi)))
    return dict(eps=eps, h=h, gam=gam, seed=seed, tau_u=(None if gam == "fast" or gam == 0 else 1/(4*gam*M*(2*np.pi/P)**2)), series=out)
if __name__ == "__main__":
    args = [(0.5, 0.3, G, s) for G in ("fast", 1.0, 0.1, 0.01, 0.001) for s in (2, 3, 4)]
    with Pool(1) as p: res = p.map(job, args)
    json.dump(res, open("out/slowvol.json", "w"), indent=1)
    for r in res: print(r["gam"], r["seed"], r["tau_u"], [(o["step"], round(o["xi"], 2), o["nd"]) for o in r["series"]], flush=True)
