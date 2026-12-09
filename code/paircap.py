"""Capture distance and interaction energy of +- dislocation pairs with Burgers number b (hard-spin S^2 helix, ring operator
P = 16, K = 0.19, cap = 10, easy-plane D).  Rectangular quadrupole (+ - / - +) with core separations dx (along q: glide) and
dy (along the stripes: climb); the other separation is L/2.  T = 0 relaxation; 'annihilated' if E_ring < 1.
Output: out/short3/paircap.json (one row per run: E(t), final E, final <m_z^2>)."""
import json, os, sys, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
P, K, CAP, DT = 16.0, 0.19, 10.0, 0.4; Q = 2*np.pi/P

def init(L, b, dx, dy, seed=0):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij"); c = L/2 + .5
    cores = [(c - dx/2, c - dy/2, +1), (c + dx/2, c - dy/2, -1), (c - dx/2, c + dy/2, -1), (c + dx/2, c + dy/2, +1)]
    th = Q*x
    for cx, cy, s in cores:
        for i in range(-3, 4):
            for j in range(-3, 4): th += s*b*np.arctan2(y - cy - j*L, x - cx - i*L)
    m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(seed).standard_normal(m.shape)
    return m/np.sqrt((m*m).sum(0))

def run(job):
    L, b, D, dx, dy, tmax = job
    kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(L); KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Lk = ring_op(KX, KY, P, K, CAP); den = 1 + DT*Lk; denz = den + DT*2*D
    m = init(L, b, dx, dy); E = []; t = 0
    while t < tmax:
        for _ in range(2000):
            F = np.fft.rfft2(m, axes=(-2, -1))
            m = np.stack([np.fft.irfft2(F[0]/den, s=(L, L)), np.fft.irfft2(F[1]/den, s=(L, L)), np.fft.irfft2(F[2]/denz, s=(L, L))])
            m /= np.sqrt((m*m).sum(0))
        t += 2000; e = sum(float((c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L))).sum())/2 for c in m); E.append(e)
        if e < 1: break
        if len(E) > 10 and abs(E[-1] - E[-11]) < 0.01: break
    return dict(L=L, b=b, D=D, dx=dx, dy=dy, t=t, E=E, E_last=E[-1], mz2=float((m[2]**2).mean()), annihilated=bool(E[-1] < 1))

if __name__ == "__main__":
    L = 128; jobs = []
    for b, D in ((1, 0.002), (2, 0.002), (1, 0.0)):
        jobs.append((L, b, D, 64, 64, 80000))
        for d in (16, 32, 48): jobs += [(L, b, D, d, 64, 80000), (L, b, D, 64, d, 80000)]
    with Pool(2) as p: rows = p.map(run, jobs, chunksize=1)
    json.dump(rows, open("../out/short3/paircap.json", "w"))
    for r in rows: print(r["b"], r["D"], r["dx"], r["dy"], r["t"], round(r["E"][2], 2), round(r["E_last"], 2), round(r["mz2"], 3), r["annihilated"])
