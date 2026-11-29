"""Control around a +1 disclination (target, q radial), Neumann box: no monodromy in either class,
so a same-sign dislocation pair on opposite sides of the centre should persist in R and in C."""
import numpy as np, json
from scipy.fft import dctn, idctn
from scipy import ndimage as ndi
import klein as k
C0 = 64.0
def run(kind, s1, s2, eps=0.3, rad=1.5*k.P, steps=(0, 500, 2000, 8000, 20000, 40000), dt=0.4):
    r = np.hypot(k.x - C0, k.y - C0)
    th = k.Q*r + s1*np.arctan2(k.y - C0, k.x - (C0 + rad)) + s2*np.arctan2(k.y - C0, k.x - (C0 - rad))
    den = 1 + dt*(k.ring_op(k.KX, k.KY, k.P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    psi = np.sqrt(4*eps/3)*np.cos(th) if kind == "R" else np.sqrt(eps)*np.exp(1j*th)
    out, t = [], 0
    for s in steps:
        for _ in range(s - t):
            if kind == "R": psi = I(D(psi - dt*psi**3)/den)
            else:
                q = psi - dt*np.abs(psi)**2*psi; psi = I(D(q.real)/den) + 1j*I(D(q.imag)/den)
        t = s; out.append(dict(step=s, **cores(psi, kind)))
    return out, psi
def cores(psi, kind, R=44):
    inside = np.hypot(k.x - C0, k.y - C0) < R
    if kind == "C":
        a = np.angle(psi); w = lambda u: (u + np.pi) % (2*np.pi) - np.pi
        W = np.rint((w(a[1:, :-1] - a[:-1, :-1]) + w(a[1:, 1:] - a[1:, :-1]) + w(a[:-1, 1:] - a[1:, 1:]) + w(a[:-1, :-1] - a[:-1, 1:]))/(2*np.pi))
        W = W*inside[:-1, :-1]
        return dict(plus=int((W > 0).sum()), minus=int((W < 0).sum()), wind=int(W.sum()))
    g0, g1 = np.gradient(psi); A2 = psi**2 + (g0**2 + g1**2)/k.Q**2
    lab, n = ndi.label((ndi.gaussian_filter(A2, 1.5) < 0.5*np.median(A2)) & inside)
    return dict(cores=int(n))
if __name__ == "__main__":
    res = {}
    for c in [("R", 1, 1), ("R", 1, -1), ("C", 1, 1), ("C", 1, -1)]:
        o, psi = run(*c); key = f"{c[0]}_target_{'same' if c[1] == c[2] else 'opp'}"; res[key] = o
        np.save(f"out/klein_{key}.npy", psi); print(key, [(r["step"], {kk: v for kk, v in r.items() if kk != "step"}) for r in o], flush=True)
    json.dump(res, open("out/klein_target.json", "w"), indent=1)
