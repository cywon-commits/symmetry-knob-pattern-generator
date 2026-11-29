"""Finite-T chirality order in the torus phase near the C -> R boundary.  Start: straight stripes q = Q y_hat, chirality +.
Langevin noise sqrt(2 T dt) on a and b.  Order parameters (averaged over the last 4000 of 16000 steps):
 m_chi = <J_y>/(A0 B0 Q)  (J = a grad b - b grad a; +1 for the initial state),  S_q = stripe peak power fraction,  n_half.
Prediction (2.12):  T_c(kappa) ~ K_Ising (c r/u) = K 2 (eps - 2 kappa)/Q^2,  i.e. linear in (kappa_c - kappa)."""
import numpy as np, json
from numpy.fft import fft2, ifft2, fftfreq
from multiprocessing import Pool
from vec import ring_op
from anneal import ndisc
P = 16.0; L = 128; Q = 2*np.pi/P; EPS = 0.5
def job(a):
    kap, T = a; dt = 0.4; rng = np.random.default_rng(7)
    k = 2*np.pi*fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - EPS)
    y = np.arange(L)[None, :]*np.ones((L, 1)); A0, B0 = np.sqrt(EPS + 2*kap), np.sqrt(max(EPS - 2*kap, 1e-4))
    psi = A0*np.cos(Q*y) + 1j*B0*np.sin(Q*y)
    ms, Ss = [], []
    peak = (np.abs(KX) < 1e-9) & (np.abs(np.abs(KY) - Q) < 1e-9); ring = np.abs(np.sqrt(KX**2 + KY**2) - Q) < 0.25*Q
    for it in range(1, 16001):
        r = psi + dt*(kap*np.conj(psi) - np.abs(psi)**2*psi) + np.sqrt(2*T*dt)*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
        psi = ifft2(fft2(r)/den)
        if it > 12000 and it % 200 == 0:
            a, b = psi.real, psi.imag; Fa, Fb = fft2(a), fft2(b)
            Jy = a*np.real(ifft2(1j*KY*Fb)) - b*np.real(ifft2(1j*KY*Fa))
            ms.append(Jy.mean()/(A0*B0*Q)); pw = np.abs(Fa)**2; Ss.append(pw[peak].sum()/pw[ring].sum())
    return dict(kappa=kap, T=T, m_chi=float(np.mean(ms)), S_q=float(np.mean(Ss)), n_half=ndisc(psi.real))
if __name__ == "__main__":
    args = [(k, T) for k in (0.15, 0.2, 0.22, 0.23) for T in (0.001, 0.003, 0.01, 0.03, 0.1)]
    with Pool(1) as p: res = p.map(job, args)
    json.dump(res, open("out/chiralT.json", "w"), indent=1)
    for r in res: print(r, flush=True)
