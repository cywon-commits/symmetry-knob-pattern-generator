"""Tests of P10/P11: fate of dislocations of Burgers number b in stripe states of different order-parameter spaces.
Quadrupole of dislocations (+b,-b,-b,+b) at separation L/2 in a helix; T = 0 relaxation with 1e-3 noise in all components.
Topology: n=2 (torus): b conserved; isotropic O(3): b mod 2; O(4): none; S^2 + DMI (Klein bottle): b in Z.
Observables: excess energy, number of defect cores (energy-density blobs), how far cores moved from where they started."""
import numpy as np, json
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from scipy import ndimage as ndi
from vec import run, ring_op, normalize
import spin

L, P, K, CAP = 128, 16.0, 0.19, 10.0
Q = 2 * np.pi / P
CORES = [(L/4 + .5, L/4 + .5, +1), (3*L/4 + .5, L/4 + .5, -1), (L/4 + .5, 3*L/4 + .5, -1), (3*L/4 + .5, 3*L/4 + .5, +1)]


def phase(b, M=4):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij")
    th = Q * x; gx = np.full_like(x, Q); gy = np.zeros_like(x)
    for (cx, cy, s) in CORES:
        for a in range(-M, M + 1):
            for c in range(-M, M + 1):
                dx, dy = x - cx - a * L, y - cy - c * L
                th += s * b * np.arctan2(dy, dx); r2 = dx * dx + dy * dy
                gx += -s * b * dy / r2; gy += s * b * dx / r2
    return th, gx, gy


def blobs(e, thr):
    lab, n = ndi.label(e > thr)
    if n == 0: return 0, 0.0
    pos = np.array(ndi.center_of_mass(e, lab, range(1, n + 1)))
    d = [min(np.hypot((p[0] - c[0] + L/2) % L - L/2, (p[1] - c[1] + L/2) % L - L/2) for c in CORES) for p in pos]
    return n, float(max(d))


def ring_test(n, b, steps=(0, 500, 2000, 8000, 30000), seed=0):
    rng = np.random.default_rng(seed)
    th, _, _ = phase(b)
    m = np.zeros((n, 1, L, L)); m[0, 0] = np.cos(th); m[1, 0] = np.sin(th)
    m = normalize(m + 1e-3 * rng.standard_normal(m.shape))
    KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij"); Lk = ring_op(KX, KY, P, K, CAP)
    out, t = [], 0
    for s in steps:
        if s > t: m = run(m, [0.0] * (s - t), period=P, K=K, cap=CAP); t = s
        e = (m * irfft2(Lk * rfft2(m), s=(L, L))).sum(0)[0]
        nb, dmax = blobs(ndi.gaussian_filter(e, 2, mode="wrap"), 0.03)
        out.append(dict(step=s, E=float(e.sum() / 2), cores=nb, moved=dmax, out_of_plane=float((m[2:] ** 2).sum(0).mean()) if n > 2 else 0.0))
    return out


def dmi_test(b, steps=(0, 2000, 10000, 40000), seed=0):
    rng = np.random.default_rng(seed); J = 1.0; D = spin.d_of_period(P, J)
    def build(bb, sgn):
        th, gx, gy = phase(bb); g = np.hypot(gx, gy)
        S = np.stack([-sgn * gy / g * np.sin(th), sgn * gx / g * np.sin(th), np.cos(th)])   # z cos + s (z x q) sin
        return S
    def edens(S): return -0.5 * (S * spin.eff_field(S, J, D, 0.0)).sum(0)
    sg = min((+1, -1), key=lambda s: edens(build(0, s)).sum())
    S0 = spin.langevin(build(0, sg), [0.0] * 2000, J, D, 0.0, 0.1, rng); e0 = edens(S0).mean()
    S = build(b, sg); S = S + 1e-3 * rng.standard_normal(S.shape); S /= np.sqrt((S * S).sum(0))
    out, t = [], 0
    for s in steps:
        if s > t: S = spin.langevin(S, [0.0] * (s - t), J, D, 0.0, 0.1, rng); t = s
        e = edens(S) - e0
        nb, dmax = blobs(ndi.gaussian_filter(e, 3, mode="wrap"), 0.004)
        q = spin.topo_density(S).sum() if hasattr(spin, "topo_density") else np.nan
        out.append(dict(step=s, E=float(e.sum()), cores=nb, moved=dmax, Qtop=float(np.sum(q))))
    return out


if __name__ == "__main__":
    res = {}
    for n in (2, 3, 4):
        for b in (1, 2):
            r = ring_test(n, b); res[f"ring_n{n}_b{b}"] = r
            print(f"ring n={n} b={b}: " + " | ".join(f"t={o['step']}: E={o['E']:.2f} cores={o['cores']} moved={o['moved']:.1f} oop={o['out_of_plane']:.2f}" for o in r), flush=True)
    for b in (1, 2):
        r = dmi_test(b); res[f"dmi_b{b}"] = r
        print(f"DMI b={b}: " + " | ".join(f"t={o['step']}: E={o['E']:.2f} cores={o['cores']} moved={o['moved']:.1f} Q={o['Qtop']:.2f}" for o in r), flush=True)
    json.dump(res, open("out/burgers.json", "w"))
