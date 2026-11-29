"""Core-escape bifurcation: supercritical or subcritical?  Quasi-static sweep of the easy-plane anisotropy D (energy D m_z^2)
down through D_c and back up, for (1) straight polar walls of the planar helix (q -> -q, D_c ~ 0.054) and (2) b = 1 dislocation
(spin-vortex) cores (D_c ~ 0.29).  Order parameter: a = max|m_z| and <m_z^2>.  Supercritical: a^2 ~ (D_c - D), same on both legs.
Subcritical: jump at D_c on the way down, escaped branch survives above D_c on the way up (hysteresis)."""
import numpy as np, json, sys
from ep import run_ep
from escape import init
P, K, CAP = 16.0, 0.19, 10.0; Q = 2*np.pi/P; L = 128

def walls():
    y = np.arange(L) + 0.5; d = np.minimum(np.abs(y - 32), np.abs(y - 96))
    th = np.broadcast_to(Q*d, (L, L)).copy()
    m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th); return m

def disl():
    m = init(L, 1); m[2] = 0; return m/np.sqrt((m*m).sum(0))

def sweep(m, Ds, steps, seed_amp, rng):
    out = []
    for D in Ds:
        if seed_amp: m[2] += seed_amp*rng.standard_normal(m[2].shape); m /= np.sqrt((m*m).sum(0))
        m = run_ep(m, [0.0]*steps, D=D, period=P, K=K, cap=CAP, dt=0.4)
        out.append(dict(D=float(D), a=float(np.abs(m[2]).max()), mz2=float((m[2]**2).mean())))
        print(f"  D={D:.4f}  max|mz|={out[-1]['a']:.4f}  <mz2>={out[-1]['mz2']:.2e}", flush=True)
    return m, out

if __name__ == "__main__":
    rng = np.random.default_rng(1); res = {}
    for name, m0, Dhi, Dgrid in (("wall", walls(), 0.12, np.r_[np.arange(0.12, 0.07, -0.01), np.arange(0.07, 0.03, -0.0025), np.arange(0.03, 0.0, -0.01)]),
                                 ("disl", disl(), 0.5, np.r_[np.arange(0.5, 0.36, -0.04), np.arange(0.36, 0.22, -0.01), np.arange(0.22, 0.08, -0.04)])):
        print(name, "relax planar"); m = run_ep(m0, [0.0]*4000, D=Dhi, period=P, K=K, cap=CAP, dt=0.4)
        print(name, "down"); m, dn = sweep(m, Dgrid, 3000, 1e-6, rng)
        print(name, "up"); m, up = sweep(m, Dgrid[::-1], 3000, 0.0, rng)
        res[name] = dict(down=dn, up=up)
    json.dump(res, open("out/core_hyst.json", "w"), indent=1)
