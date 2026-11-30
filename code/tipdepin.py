"""Direct depinning threshold of an isolated +1/2 disclination (finger tip), two geometries:
 N: Neumann box 192^2, single tip (klein2 geometry);  T: periodic 192^2 'stadium' (central stripe segment, two +1/2 tips,
    two -1/2 at the periodic cusps) -- no boundaries.
A uniform strain is imposed by letting the operator prefer the period P(1 + delta) while the stripe count is fixed.
Force on a tip per unit displacement F = P f'(s) = 2 P A^2 s (field energy A^2 s^2 per area, s = strain).
delta > 0: stripes compressed -> finger retracts;  delta < 0: dilated -> finger grows.
Threshold s_c: first strain at which the tip moves by more than P/2 within the hold.  Hypothesis (2.11): ln s_c ~ -1.2/sqrt(eps)."""
import numpy as np, json, sys
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from scipy.fft import dctn, idctn
from multiprocessing import Pool
from vec import ring_op
P = 16.0; Q = 2*np.pi/P; L = 192; X0, Y0 = 64.0, 96.0
x, y = np.meshgrid(np.arange(L) + .5, np.arange(L) + .5, indexing="ij")

def init(geom):
    if geom == "N":
        d = np.where(x < X0, np.hypot(x - X0, y - Y0), np.abs(y - Y0))
    else:   # distance to the segment [64, 128] x {96}, nearest periodic image
        d = np.full((L, L), 1e9)
        for a in (-L, 0, L):
            for b in (-L, 0, L):
                xs = np.clip(x - a, 64, 128); d = np.minimum(d, np.hypot(x - a - xs, y - b - Y0))
    return np.cos(Q*d)

def tips(psi, geom):
    row = psi[:, int(Y0)]
    if geom == "N":
        i = L - 1
        while i > 0 and row[i] > 0: i -= 1
        return [float(i + 1)]
    c = 96; i = c; j = c
    if row[c] <= 0: return [np.nan, np.nan]
    while i > 0 and row[i] > 0: i -= 1
    while j < L - 1 and row[j] > 0: j += 1
    return [float(i + 1), float(j - 1)]

def stepper(geom, eps, delta, dt=0.4):
    Pop = P*(1 + delta)
    if geom == "N":
        k = np.pi*np.arange(L)/L; KX, KY = np.meshgrid(k, k, indexing="ij")
        den = 1 + dt*(ring_op(KX, KY, Pop, 1.0, 10.0) - eps)
        return lambda f: idctn(dctn(f - dt*f**3, norm="ortho")/den, norm="ortho")
    KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij")
    den = 1 + dt*(ring_op(KX, KY, Pop, 1.0, 10.0) - eps)
    return lambda f: irfft2(rfft2(f - dt*f**3)/den, s=(L, L))

def job(a):
    geom, eps, sign = a
    psi = np.sqrt(4*eps/3)*init(geom); st = stepper(geom, eps, 0.0)
    for _ in range(6000): psi = st(psi)
    t0 = tips(psi, geom); A2 = float(2*(psi**2).mean()); out = []; crit = None
    for n in range(1, 21):
        delta = sign*0.004*n; st = stepper(geom, eps, delta)
        for _ in range(3000): psi = st(psi)
        t = tips(psi, geom); move = max(abs(u - v) for u, v in zip(t, t0)) if not any(np.isnan(t)) else np.inf
        out.append(dict(delta=delta, tips=t, move=float(move)))
        if crit is None and move > P/2: crit = delta
        if move > 2*P: break
    s_c = None if crit is None else abs(crit)/(1 + abs(crit))
    return dict(geom=geom, eps=eps, sign=sign, A2=A2, tips0=t0, delta_c=crit, s_c=s_c,
                F_c=(None if s_c is None else 2*P*A2*s_c), series=out)

if __name__ == "__main__":
    args = [(g, e, s) for e in (0.3, 0.4, 0.5, 0.7, 1.0) for g in ("N", "T") for s in (+1, -1)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/tipdepin.json", "w"), indent=1)
    for r in res: print(r["geom"], r["eps"], r["sign"], "tips0", r["tips0"], "delta_c", r["delta_c"], "F_c", r["F_c"], flush=True)
    print("done", flush=True)
