"""Glide (Peierls) barrier of a single stripe dislocation in the scalar ring model, vs eps.
Geometry: N + 1/2 stripes per box on average -> band A (y in (L/4, 3L/4)) has N+1 stripes, band B has N; equal and
opposite strain, so the climb force vanishes. Two dislocations of opposite sign sit on the line x = x0.
Mirror x -> 2 x0 - x with psi -> +psi (phi = 0) or psi -> -psi (phi = pi/2) fixes the glide position at the two
extrema, which differ by P/4; the energy has period P/2 (psi -> -psi), so barrier = |E(pi/2) - E(0)| / 2 per dislocation.
Also mirrors y -> -y and y -> L/2 - y (they map one dislocation to the other)."""
import numpy as np, json, sys, os
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from multiprocessing import Pool
from vec import ring_op

L, N, K, CAP = 256, 16, 1.0, 10.0
P = L / (N + 0.5)
X0 = L // 2


def init(phi):
    x = np.arange(L)[:, None] * np.ones((1, L)); y = np.ones((L, 1)) * np.arange(L)[None, :]
    r = (x - X0) % L
    thB = 2 * np.pi * N * r / L; thA = 2 * np.pi * (N + 1) * r / L
    s = 0.5 * (np.tanh((y - L / 4) / 3) - np.tanh((y - 3 * L / 4) / 3))
    return thB + (thA - thB) * s + phi


def relax(eps, phi, steps=15000, dt=0.4):
    sign = 1.0 if phi == 0 else -1.0
    A = np.sqrt(4 * eps / 3)
    psi = A * np.cos(init(phi))
    KX, KY = np.meshgrid(2 * np.pi * fftfreq(L), 2 * np.pi * rfftfreq(L), indexing="ij")
    Lk = K * ring_op(KX, KY, P, 1.0, CAP); den = 1 + dt * (Lk - eps)
    ix = (2 * X0 - np.arange(L)) % L; iy = (-np.arange(L)) % L; iy2 = (L // 2 - np.arange(L)) % L
    def energy(p):
        F = rfft2(p); w = np.full(F.shape, 2.0); w[:, 0] = 1; w[:, -1] = 1
        return 0.5 * (w * (Lk - eps) * np.abs(F) ** 2).sum() / L**2 + 0.25 * (p**4).sum()
    E = []
    for i in range(steps):
        psi = irfft2(rfft2(psi - dt * psi**3) / den, s=(L, L))
        psi = 0.5 * (psi + sign * psi[ix, :]); psi = 0.5 * (psi + psi[:, iy]); psi = 0.5 * (psi + psi[:, iy2])
        if i in (int(steps * 0.75), steps - 1): E.append(energy(psi))
    # where the stripe number changes along y (dislocation y-positions)
    cnt = ((psi[:-1] * psi[1:]) < 0).sum(0) + (psi[-1] * psi[0] < 0)
    ys = np.where(np.diff(cnt) != 0)[0].tolist()
    return E[-1], abs(E[-1] - E[0]), ys, float(np.abs(psi[X0]).min())


def job(a):
    eps, phi = a
    E, conv, ys, cmin = relax(eps, phi)
    return dict(eps=eps, phi=phi, E=E, conv=conv, ys=ys, core_min=cmin)


if __name__ == "__main__":
    EPS = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3]
    jobs = [(e, p) for e in EPS for p in (0.0, np.pi / 2)]
    res = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); print(r, flush=True)
            json.dump(res, open("out/pindisl.json.tmp", "w")); os.replace("out/pindisl.json.tmp", "out/pindisl.json")
