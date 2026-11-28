"""Barrier for moving a +q/-q wall through the stripes in the complex (C) model, vs amplitude stiffness eps (1D).
psi = A+(x) e^{iqx} + A-(x) e^{-iqx + i phi}:  the energy depends on the relative phase u (position of the nodes of |psi|
relative to the wall).  Extrema: u = 0 (psi even about the wall) and u = pi (psi odd, node at the centre).
Each is fixed by parity, so both are found by parity-preserving relaxation.  Barrier = |E_odd - E_even| per wall.
Soft limit: dE ~ exp(-c/sqrt(eps)) (Q xi0 = 2).  Stiff limit: the odd state needs |psi| = 0 at the centre (phase slip)."""
import numpy as np, json
from numpy.fft import fft, ifft, fftfreq
from pinwall import ring1, Q, P
A2 = 0.19

def relax(eps, odd, N=512, T=16000.0, cap=10.0):
    u = eps / A2; dt = min(0.4, 0.3 / eps); steps = int(T / dt)
    x = np.arange(N); c = N // 4
    s1 = (x - c + N / 2) % N - N / 2; s2 = (x - c - N / 2 + N / 2) % N - N / 2
    w = 2 / Q / np.sqrt(eps) + 1.0
    sgn = -1.0 if odd else 1.0
    a = lambda s: 0.5 * (1 + np.tanh(s / w))
    near = np.abs(s1) <= N / 4
    psi = np.where(near, a(s1) * np.exp(1j * Q * s1) + sgn * a(-s1) * np.exp(-1j * Q * s1),
                   a(-s2) * np.exp(1j * Q * s2) + sgn * a(s2) * np.exp(-1j * Q * s2)) * np.sqrt(A2)
    k = 2 * np.pi * fftfreq(N); Lk = ring1(k, cap); den = 1 + dt * Lk
    idx = (2 * c - x) % N
    def energy(p):
        F = fft(p); a2 = np.abs(p) ** 2
        return 0.5 * (Lk * np.abs(F) ** 2).sum() / N - 0.5 * eps * a2.sum() + 0.25 * u * (a2 ** 2).sum()
    E = []
    for i in range(steps):
        psi = ifft(fft(psi + dt * (eps * psi - u * np.abs(psi) ** 2 * psi)) / den)
        psi = 0.5 * (psi + sgn * psi[idx])
        if i in (steps - 1, int(steps * 0.8)): E.append(energy(psi))
    e0 = -eps * A2 / 4 * N
    return (E[-1] - e0) / 2, abs(E[-1] - E[0]) / 2, float(np.abs(psi).min() ** 2 / A2), float(np.abs(psi[c]) ** 2 / A2)

if __name__ == "__main__":
    out = []
    for eps in [0.06, 0.08, 0.1, 0.13, 0.17, 0.22, 0.3, 0.45, 0.7, 1.0, 1.5, 3.0, 6.0]:
        Ee, ce, mine, ctre = relax(eps, False); Eo, co, mino, ctro = relax(eps, True)
        out.append(dict(eps=eps, sig_even=Ee, sig_odd=Eo, dE=Eo - Ee, conv=max(ce, co), min_even=mine, centre_even=ctre))
        print(f"eps={eps}: sigma_even={Ee:.5f} sigma_odd={Eo:.5f} dE={Eo-Ee:+.3e} conv={max(ce,co):.1e} min|psi|^2(even)={mine:.3f} centre(even)={ctre:.3f}", flush=True)
    d = np.array([[1 / np.sqrt(o["eps"]), np.log(abs(o["dE"]))] for o in out if abs(o["dE"]) > 30 * o["conv"] and o["eps"] <= 0.3])
    if len(d) > 2:
        sl = np.polyfit(d[:, 0], d[:, 1], 1); print("soft-side fit: ln|dE| = %.2f %+.2f / sqrt(eps)" % (sl[1], sl[0])); out.append(dict(fit_slope=sl[0], fit_intercept=sl[1]))
    json.dump(out, open("out/pinwall_c.json", "w"))
