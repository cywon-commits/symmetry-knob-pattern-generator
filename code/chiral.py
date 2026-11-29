"""C -> R crossing by a U(1)-breaking mass anisotropy kappa:  dpsi/dt = -(L - eps) psi + kappa psi* - |psi|^2 psi.
Energy F = sum[ 1/2 psi* L psi - eps/2 |psi|^2 - kappa/2 (a^2 - b^2) + 1/4 |psi|^4 ].
Single mode: psi = A cos th + i s B sin th,  A^2 = eps + 2 kappa,  B^2 = eps - 2 kappa  -> kappa_c = eps/2 (B -> 0: R class).
Chirality wall = Ising kink of B; with A slaved:  f = B'^2/Q^2 - (eps-2k)/6 B^2 + B^4/12
  sigma = 0.770 (eps - 2 kappa)^{3/2} / Q,   w = 2 sqrt3 / (Q sqrt(eps - 2 kappa))   (B = B0 tanh(s/w))."""
import numpy as np, json
from numpy.fft import fft, ifft, fftfreq
from vec import ring_op
P = 16.0; Q = 2*np.pi/P

def L1(N):
    k = 2*np.pi*fftfreq(N); return ring_op(k, 0*k, P, 1.0, 10.0)

def energy1(psi, eps, kap, Lk):
    N = len(psi); F = fft(psi)
    return float(0.5*(Lk*np.abs(F)**2).sum()/N + (-eps/2*np.abs(psi)**2 - kap/2*(psi.real**2 - psi.imag**2) + 0.25*np.abs(psi)**4).sum())

def relax1(psi, eps, kap, steps=40000, dt=0.2):
    N = len(psi); Lk = L1(N); den = 1 + dt*(Lk - eps)
    for _ in range(steps):
        psi = ifft(fft(psi + dt*(kap*np.conj(psi) - np.abs(psi)**2*psi))/den)
    return psi, Lk

def wall(eps, kap, nper=24):
    """two chirality walls (normal || q) in a periodic 1D box; sigma = (E_wall - E_uniform)/2."""
    N = int(nper*P); s = np.arange(N); th = Q*s
    A0, B0 = np.sqrt(max(eps + 2*kap, 1e-6)), np.sqrt(max(eps - 2*kap, 0))
    sgn = np.where((s > N/4) & (s < 3*N/4), -1.0, 1.0)
    pu, Lk = relax1(A0*np.cos(th) + 1j*B0*np.sin(th), eps, kap)
    pw, _ = relax1(A0*np.cos(th) + 1j*B0*sgn*np.sin(th), eps, kap)
    Eu, Ew = energy1(pu, eps, kap, Lk), energy1(pw, eps, kap, Lk)
    # bulk amplitudes from Fourier component at Q
    F = fft(pu)/N; iq = int(round(N/P))
    a1 = 2*np.abs(fft(pu.real)/N)[iq]; b1 = 2*np.abs(fft(pu.imag)/N)[iq]
    # wall width: envelope of b in the wall run, fit tanh near s = N/4
    env = np.abs(pw.imag)/np.maximum(np.abs(np.sin(th)), 0.3)   # crude; use demodulation instead
    bz = ifft(np.where(np.abs(fftfreq(N)*N - iq) < iq/2, fft(pw.imag), 0)); B_env = 2*np.abs(bz)
    prof = B_env[int(N/4) - 4*int(P): int(N/4) + 4*int(P)]
    m = prof.max(); half = np.where(prof < 0.76*m)[0]   # tanh(x/w)=0.76 at x = w
    w_meas = (half[-1] - half[0])/2 if len(half) else np.nan
    return dict(eps=eps, kappa=kap, A2=float(a1**2), B2=float(b1**2), sigma=(Ew - Eu)/2, w=float(w_meas),
                sigma_th=0.770*max(eps - 2*kap, 0)**1.5/Q, w_th=(2*np.sqrt(3)/(Q*np.sqrt(eps - 2*kap)) if eps > 2*kap else np.inf))

if __name__ == "__main__":
    out = []
    for eps in (0.3, 0.5):
        for kap in np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95])*eps/2:
            r = wall(eps, float(kap)); out.append(r)
            print(f"eps={eps} kappa={kap:.4f}  A2={r['A2']:.3f} (th {eps+2*kap:.3f})  B2={r['B2']:.3f} (th {max(eps-2*kap,0):.3f})  "
                  f"sigma={r['sigma']:.4f} (th {r['sigma_th']:.4f})  w={r['w']:.1f} (th {r['w_th']:.1f})", flush=True)
    json.dump(out, open("out/chiral_wall.json", "w"), indent=1)
