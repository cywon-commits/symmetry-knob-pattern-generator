"""Disclination density at formation: wide eps range and initial-noise amplitude (scalar ring model, cap 10, 256^2).
Counts at fixed rescaled times t~ = eps t.  Linear-stage estimate: spectrum on the ring narrows as exp(-8 dk^2 t/Q^2), radial width
s = Q/(4 sqrt t); a Gaussian ring field has rho ~ s^2 ~ Q^2/(16 t), frozen near saturation t_s = ln(A/psi0)/eps -> rho ~ eps/ln(A/psi0)."""
import numpy as np, json, sys
from numpy.fft import rfft2, irfft2
from multiprocessing import Pool
from vec import ring_op, kgrid
from anneal import ndisc
from core import orient_corr_length
P = 16.0; L = 256; DT = 0.2; TT = (5, 10, 20, 40, 80, 160)
def job(a):
    eps, amp, seed = a
    KX, KY = kgrid(L); den = 1 + DT*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = amp*rng.standard_normal((L, L))
    marks = {int(round(tt/eps/DT)): tt for tt in TT}; out = []; tsat = None
    for it in range(1, max(marks) + 1):
        psi = irfft2(rfft2(psi - DT*psi**3)/den, s=(L, L))
        if tsat is None and (psi**2).mean() > 0.5*(2*eps/3): tsat = it*DT
        if it in marks:
            xi, _ = orient_corr_length(psi, P)
            out.append(dict(tt=marks[it], nd=ndisc(psi), xi=float(xi)))
    return dict(eps=eps, amp=amp, seed=seed, tsat=tsat, series=out)
if __name__ == "__main__":
    args = [(e, 0.01, s) for e in (0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0) for s in (2, 3, 4)]
    args += [(0.5, a, s) for a in (1e-4, 1e-6) for s in (2, 3, 4)]
    with Pool(1) as p: res = p.map(job, args)
    json.dump(res, open("out/formation.json", "w"), indent=1)
    for r in res: print(r["eps"], r["amp"], r["seed"], r["tsat"], [(o["tt"], o["nd"]) for o in r["series"]], flush=True)
