"""Short calculations closing the analytic items.
(1) quasi-static sigma ramp on the C -> R path: is n(sigma) history independent (threshold distribution of F_p)?
(2) transient texture during b = 2 unwinding (D = 0.001, L = 128 / 192): local or cell-wide tilt?
(3) P7 oscillatory Turing: complex amplitude psi of the oscillation, U(1) kept:
      dpsi/dt = (eps - L) psi - |psi|^2 psi - nu psibar (grad psi . grad psi)/Q^2
    two-mode reduction: self 1 - nu, cross 2 + 2 nu  ->  g = (2 + 2 nu)/(1 - nu);  TW (torus) for nu > -1/3, SW (Klein x U(1)) for nu < -1/3.
(4) DMI knob in the ring model: + lambda m.curl m, Bloch helix; tilt cost lambda Q theta^2/2 = easy plane with D_eff = lambda Q."""
import numpy as np, json, sys
from numpy.fft import fft2, ifft2, fftfreq, rfft2, irfft2, rfftfreq
from multiprocessing import Pool
from vec import ring_op
from anneal import ndisc
from core import orient_corr_length
P = 16.0; Q = 2*np.pi/P

# ---------- (1)
def ramp(seed, L=256, eps=0.5):
    dt = 0.4; k = 2*np.pi*fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = 0.01*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L))); out = []
    for kap, n in ((0.2, 10000), (0.15, 4000), (0.1, 4000), (0.05, 4000), (0.0, 4000)):
        for _ in range(n): psi = ifft2(fft2(psi + dt*(kap*np.conj(psi) - np.abs(psi)**2*psi))/den)
        out.append(dict(kappa=kap, n_half=ndisc(psi.real)))
    return dict(seed=seed, ramp=out)

# ---------- (2)
def unwind_texture(L, D=0.001, tmax=60000):
    from ep import run_ep
    from escape import init, energy
    m = init(L, 2); out = []; t = 0
    while t < tmax:
        m = run_ep(m, [0.0]*1000, D=D, period=P, K=0.19, cap=10.0, dt=0.4); t += 1000
        ex, _ = energy(m, D); mz2 = m[2]**2
        out.append(dict(t=t, E=round(ex, 2), mz2_mean=float(mz2.mean()), area_tilt=float((mz2 > 0.1).mean()), mz2_max=float(mz2.max())))
        if ex < 3: break
    return dict(L=L, D=D, series=out)

# ---------- (3)
def p7_1d(nu, eps=0.5, N=256):
    k = 2*np.pi*fftfreq(N); dt = 0.2; den = 1 + dt*(ring_op(k, 0*k, P, 1.0, 10.0) - eps); x = np.arange(N)
    psi = 0.6*np.exp(1j*Q*x) + 0.4*np.exp(-1j*Q*x)                     # mixed start
    for _ in range(20000):
        g = ifft2(1j*k[:, None]*fft2(psi[:, None]))[:, 0] if False else np.fft.ifft(1j*k*np.fft.fft(psi))
        psi = np.fft.ifft(np.fft.fft(psi + dt*(-np.abs(psi)**2*psi - nu*np.conj(psi)*g*g/Q**2))/den)
    F = np.fft.fft(psi)/N; iq = int(round(N/P)); AR, AL = abs(F[iq]), abs(F[-iq])
    return dict(nu=nu, AR=float(AR), AL=float(AL), polarization=float((AR**2 - AL**2)/(AR**2 + AL**2)))

def p7_2d(a, L=256, eps=0.5):
    nu, seed = a; dt = 0.4; k = 2*np.pi*fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = 0.01*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
    for _ in range(20000):
        F = fft2(psi); gx, gy = ifft2(1j*KX*F), ifft2(1j*KY*F)
        psi = ifft2(fft2(psi + dt*(-np.abs(psi)**2*psi - nu*np.conj(psi)*(gx*gx + gy*gy)/Q**2))/den)
    a_, b_ = psi.real, psi.imag; F = fft2(psi); gx, gy = ifft2(1j*KX*F), ifft2(1j*KY*F)
    J = np.hypot(np.imag(np.conj(psi)*gx), np.imag(np.conj(psi)*gy))
    chi = float(J.mean()/(Q*(np.abs(psi)**2).mean()))                       # 1: travelling waves, 0: standing waves
    # stripe director from |psi|^2-independent field: use the field projected on its local oscillation phase -> Re(psi e^{-i <arg>})
    ph = np.angle((psi**2).mean())/2; f = np.real(psi*np.exp(-1j*ph))
    np.save(f"out/p7_nu{nu}_s{seed}.npy", psi.astype(np.complex64))
    xi, _ = orient_corr_length(f, P)
    return dict(nu=nu, seed=seed, chi=chi, n_half_Re=ndisc(f), xi=float(xi))

# ---------- (4)
def dmi_b2(lam, L=128, steps=40000):
    from escape import init, energy
    from vec import normalize
    m0 = init(L, 2)                                   # in-plane helix (m_x, m_y) with b = 2 quadrupole, q ~ x
    m = np.stack([0*m0[0], m0[0], m0[1]])             # rotate to the Bloch plane (yz) for q || x
    m += 1e-3*np.random.default_rng(0).standard_normal(m.shape); m /= np.sqrt((m*m).sum(0))
    KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij"); dt = 0.4
    den = 1 + dt*ring_op(KX, KY, P, 0.19, 10.0)
    d = lambda f, K: irfft2(1j*K*rfft2(f), s=(L, L))
    out = []
    for it in range(1, steps + 1):
        cx = d(m[2], KY); cy = -d(m[2], KX); cz = d(m[1], KX) - d(m[0], KY)       # curl m (2D: d/dz = 0)
        m = m - dt*2*lam*np.stack([cx, cy, cz])
        m = np.stack([irfft2(rfft2(c)/den, s=(L, L)) for c in m]); m /= np.sqrt((m*m).sum(0))
        if it % 5000 == 0:
            ex, _ = energy(m, 0.0); out.append((it, round(ex, 2)))
            if ex < 3: break
    return dict(lam=lam, D_eff=lam*Q, series=out, unwound=bool(out[-1][1] < 3))

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "p7_1d":
        r = [p7_1d(nu) for nu in (0.0, -0.2, -0.3, -0.33, -0.36, -0.4, -0.6, -1.0)]
        for x in r: print(x, flush=True)
        json.dump(r, open("out/p7_1d.json", "w"), indent=1)
    if what == "batch":
        with Pool(2) as p:
            r1 = p.map(ramp, (2, 3, 4)); json.dump(r1, open("out/ramp.json", "w"), indent=1); print("ramp", r1, flush=True)
            r4 = p.map(dmi_b2, (0.0, 0.002, 0.004, 0.006, 0.01, 0.02)); json.dump(r4, open("out/dmi_b2.json", "w"), indent=1); print("dmi", r4, flush=True)
            r3 = p.map(p7_2d, [(nu, s) for nu in (0.0, -0.2, -0.3, -0.4, -0.6, -1.0) for s in (2, 3)]); json.dump(r3, open("out/p7_2d.json", "w"), indent=1); print("p7", r3, flush=True)
            r2 = p.map(unwind_texture, (128, 192)); json.dump(r2, open("out/unwind_texture.json", "w"), indent=1)
        print("done", flush=True)
