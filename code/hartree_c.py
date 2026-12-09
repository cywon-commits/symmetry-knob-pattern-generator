"""Self-consistent Gaussian (Hartree / Brazovskii) closure of the C model (kappa = 0) AS SIMULATED:
psi' = F^-1[(psi + dt N + eta)/(1 + dt (L - eps))],  N = -|psi|^2 psi,  <|eta|^2> = 4 T dt per site  (large_phase.py).
The semi-implicit step with dt = 0.4 leaves mode k with variance T/((L+r)(1 + dt (L - eps - c)/2)) instead of T/(L+r):
stiff modes (L up to 10) are colder than T.  dt -> 0 gives the Boltzmann (equipartition) closure for comparison.
Disordered branch: psi Gaussian, r = -eps + 4 g.   Ordered branch: psi = e^{iQy}(A + chi1 + i chi2), A^2 = eps - 3 g1 - g2,
Sigma1 = 3A^2 + 3g1 + g2, Sigma2 = A^2 + g1 + 3g2; stationary covariance of (chi_k, chi*_-k) from the 2x2 discrete Lyapunov equation.
Output: out/short3/hartree_c.json: branches E(T), A^2(T), limit of the ordered branch, energy gap."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
P = 16.0; Q = 2*np.pi/P; EPS = 0.5

def setup(L):
    k = 2*np.pi*np.fft.fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij")
    return ring_op(KX, KY, P, 1.0, 10.0), ring_op(KX, KY + Q, P, 1.0, 10.0), ring_op(-KX, -KY + Q, P, 1.0, 10.0)

def disordered(T, Lk, dt):
    from scipy.optimize import brentq
    var = lambda r: T/((Lk + r)*(1 + dt*(Lk - r - 2*EPS)/2))      # c = 4 g = r + eps
    r = brentq(lambda r: r + EPS - 4*var(r).mean(), 1e-9, 2.0, xtol=1e-14); v = var(r); g = float(v.mean())
    return dict(g=g, r=float(r), E=float((Lk*v).mean() - EPS*g + 2*g*g), F=(float(T*np.log(Lk + r).mean() + (Lk*v).mean() - EPS*g + 2*g*g - T) if dt == 0 else None))

def cov(T, lp, lm, dt, g1, g2):
    A2 = EPS - 3*g1 - g2
    S1, S2 = 3*A2 + 3*g1 + g2, A2 + g1 + 3*g2; s, d = (S1 + S2)/2, (S1 - S2)/2
    if dt > 0:
        a, b = 1/(1 + dt*(lp - EPS)), 1/(1 + dt*(lm - EPS))
        M = np.empty(lp.shape + (2, 2)); M[..., 0, 0] = a*(1 - dt*s); M[..., 0, 1] = -a*dt*d; M[..., 1, 0] = -b*dt*d; M[..., 1, 1] = b*(1 - dt*s)
        MM = np.einsum("...ij,...kl->...ikjl", M, M).reshape(lp.shape + (4, 4))
        q = np.zeros(lp.shape + (4,)); q[..., 0] = 4*T*dt*a*a; q[..., 3] = 4*T*dt*b*b
        C = np.linalg.solve(np.eye(4) - MM, q[..., None])[..., 0]; C11, C12, C22 = C[..., 0], C[..., 1], C[..., 3]
    else:   # Boltzmann: C = 2T H^-1, H = [[lp - eps + s, d], [d, lm - eps + s]]
        h1, h2 = lp - EPS + s, lm - EPS + s; det = h1*h2 - d*d; C11, C22, C12 = 2*T*h2/det, 2*T*h1/det, -2*T*d/det
    return A2, C11, C12, C22

def ordered(T, lp, lm, dt, g1, g2):
    from scipy.optimize import root
    def f(x):
        if x[1] <= x[0] or EPS - 3*x[0] - x[1] <= 0: return [1.0, 1.0]
        A2, C11, C12, C22 = cov(T, lp, lm, dt, x[0], x[1])
        if C11.min() < 0: return [1.0, 1.0]
        return [float((C11 + C22 + 2*C12).mean()/4) - x[0], float((C11 + C22 - 2*C12).mean()/4) - x[1]]
    sol = root(f, [g1, g2], method="hybr", tol=1e-11)
    g1, g2 = sol.x
    if not sol.success or max(abs(v) for v in f(sol.x)) > 1e-8: return None
    A2, C11, C12, C22 = cov(T, lp, lm, dt, g1, g2)
    E = 0.5*float((lp*C11).mean()) - EPS/2*(A2 + g1 + g2) + 0.25*(A2*A2 + 4*A2*g1 + 2*A2*(g1 + g2) + 3*g1*g1 + 3*g2*g2 + 2*g1*g2)
    F = None
    if dt == 0:
        S1, S2 = 3*A2 + 3*g1 + g2, A2 + g1 + 3*g2; sdiag, d = (S1 + S2)/2, (S1 - S2)/2
        F = float(T/2*np.log((lp - EPS + sdiag)*(lm - EPS + sdiag) - d*d).mean() + E - T)
    return dict(A2=float(A2), g1=float(g1), g2=float(g2), gap=float(2*(g2 - g1)), E=E, F=F)

out = {}
for L, dts in ((128, (0.4, 0.0)), (256, (0.4,))):
    Lk, lp, lm = setup(L)
    for dt in dts:
        Ts = np.round(np.arange(0.02, 1.5001, 0.01), 3); rows = []; g1, g2 = 1e-3, 5e-3; alive = True
        for T in Ts:
            dis = disordered(T, Lk, dt); o = ordered(T, lp, lm, dt, g1, g2) if alive else None
            if o is None: alive = False
            else: g1, g2 = o["g1"], o["g2"]
            rows.append(dict(T=float(T), dis=dis, ord=o))
        last = [r for r in rows if r["ord"]][-1]
        out[f"L{L}_dt{dt}"] = rows
        print(f"L={L} dt={dt}: ordered branch ends at T={last['T']}, A2={last['ord']['A2']:.3f}, E_ord={last['ord']['E']:.4f}, E_dis={last['dis']['E']:.4f}, gap dE={last['dis']['E']-last['ord']['E']:.4f}")
        for T in (0.3, 0.4, 0.44, 0.48, 0.52, 0.56, 0.6, 0.64):
            r = min(rows, key=lambda r: abs(r["T"] - T)); o = r["ord"]
            print(f"   T={r['T']}: E_dis={r['dis']['E']:.4f} r={r['dis']['r']:.5f} | " + (f"E_ord={o['E']:.4f} A2={o['A2']:.3f} gap={o['gap']:.4f} dE={r['dis']['E']-o['E']:.4f}" + (f" F_dis-F_ord={r['dis']['F']-o['F']:.5f}" if dt == 0 else "") if o else "no ordered solution"))
        if dt == 0:
            both = [r for r in rows if r["ord"]]; dF = [r["dis"]["F"] - r["ord"]["F"] for r in both]
            for r0, r1, f0, f1 in zip(both, both[1:], dF, dF[1:]):
                if f0 > 0 >= f1:
                    Ts = r0["T"] + (r1["T"] - r0["T"])*f0/(f0 - f1); print(f"   variational T* = {Ts:.4f}, latent heat = {r0['dis']['E'] - r0['ord']['E']:.4f}, A2 = {r0['ord']['A2']:.3f}")
json.dump(out, open("../out/short3/hartree_c.json", "w"))
print("measured (results_large2): E_low = 0.4885 T - 0.0936, E_high = 0.4429 T - 0.0649 -> at T = 0.477: 0.1394, 0.1464")
