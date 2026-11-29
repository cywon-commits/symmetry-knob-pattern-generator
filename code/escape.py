"""Isotropic S^2 -> easy plane: is the b = 2 dislocation protected at scale R?  Burgers quadrupole (+2,-2,-2,+2) with spacing L/2,
easy-plane anisotropy D m_z^2 (ep.run_ep convention, escape thresholds D_c = 0.054 polar wall / 0.29 vortex core).
Prediction: unwinding tilts the spiral plane over the whole quadrupole area (<m_z^2> ~ 0.37 when D = 0), cost ~ 0.37 D L^2;
protected if that exceeds the energy released, Delta E_gain(L) (measured at D = 0):  D_x(L) ~ Delta E_gain / (0.37 L^2)."""
import numpy as np, json, sys
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from multiprocessing import Pool
from ep import run_ep
from vec import ring_op, normalize
P, K, CAP = 16.0, 0.19, 10.0; Q = 2*np.pi/P

def init(L, b, seed=0):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij")
    cores = [(L/4 + .5, L/4 + .5, +1), (3*L/4 + .5, L/4 + .5, -1), (L/4 + .5, 3*L/4 + .5, -1), (3*L/4 + .5, 3*L/4 + .5, +1)]
    th = Q*x
    for (cx, cy, s) in cores:
        for a in range(-3, 4):
            for c in range(-3, 4):
                th += s*b*np.arctan2(y - cy - c*L, x - cx - a*L)
    m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(seed).standard_normal(m.shape)
    return m/np.sqrt((m*m).sum(0))

def energy(m, D):
    L = m.shape[-1]; KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij"); Lk = ring_op(KX, KY, P, K, CAP)
    ex = sum((c*irfft2(Lk*rfft2(c), s=(L, L))).sum() for c in m)/2
    return float(ex), float(D*(m[2]**2).sum())

def job(a):
    L, D, b = a; m = init(L, b); out = []; t = 0
    for s in (2000, 8000, 20000, 40000):
        m = run_ep(m, [0.0]*(s - t), D=D, period=P, K=K, cap=CAP, dt=0.4); t = s
        ex, ea = energy(m, D); out.append(dict(step=s, E_ring=ex, E_aniso=ea, mz2=float((m[2]**2).mean())))
    return dict(L=L, D=D, b=b, series=out)

if __name__ == "__main__":
    args = [(L, D, 2) for L in (64, 96, 128, 192) for D in (0.0, 0.001, 0.003, 0.01, 0.03)]
    args += [(L, 0.0, 0) for L in (64, 96, 128, 192)]   # defect-free reference energy (ring energy of the helix ~ 0)
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/escape.json", "w"), indent=1)
    for r in res: print(r["L"], r["D"], r["b"], [(o["step"], round(o["E_ring"], 2), round(o["mz2"], 3)) for o in r["series"]], flush=True)
