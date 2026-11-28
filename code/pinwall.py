"""Peierls barrier of the tilted polarity wall in the easy-plane S^2 ring model (1D, wall normal || q).
Prediction (first order in the oscillating part of the anisotropy D m_z^2 = D sin^2(Qx) sin^2(beta)):
    E(X) = -A cos(2 Q X),  barrier dE = 2A = (4 pi K / Q) / sinh(pi Q w),   w = sqrt(2K/D)/Q.
The two stationary walls (minimum: centre where sin(Qx)=0; saddle: centre where cos(Qx)=0) are each fixed by a
reflection symmetry, so both are found by symmetric gradient-flow relaxation; barrier = E_saddle - E_min per wall."""
import numpy as np, json
from numpy.fft import rfft, irfft, rfftfreq

K, P, CAP = 0.19, 16.0, 10.0
Q = 2 * np.pi / P


def ring1(k, cap):
    u = k * k / Q**2 - 1
    return K * u * u / (1 + u * u / cap) if cap else K * u * u


def relax(D, phi0, N=1024, steps=60000, dt=1.0, cap=CAP):
    x = np.arange(N); c = N // 4
    w = np.sqrt(2 * K / D) / Q
    s1 = (x - c + N / 2) % N - N / 2; s2 = (x - c - N / 2 + N / 2) % N - N / 2
    beta = 2 * np.arctan(np.exp(s1 / w)) + 2 * np.arctan(np.exp(s2 / w)) * (np.abs(s2) < N / 4) + np.pi * (0)  # 0 -> pi -> 2pi
    beta = np.where(np.abs(s1) <= N / 4, 2 * np.arctan(np.exp(s1 / w)), np.pi + 2 * np.arctan(np.exp(s2 / w)))
    ph = Q * (x - c) + phi0
    m = np.stack([np.cos(ph), np.sin(ph) * np.cos(beta), np.sin(ph) * np.sin(beta)])
    k = 2 * np.pi * rfftfreq(N); Lk = ring1(k, cap); den = 1 + dt * Lk; denz = den + 2 * D * dt
    S = np.array([1, 1, -1.0]) if phi0 == 0 else np.array([-1, -1, 1.0])
    idx = (2 * c - x) % N
    def energy(m):
        F = rfft(m, axis=1); wgt = np.full(len(k), 2.0); wgt[0] = 1; wgt[-1] = 1
        return 0.5 * (wgt * Lk * np.abs(F) ** 2).sum() / N + D * (m[2] ** 2).sum()
    Es = []
    for i in range(steps):
        F = rfft(m, axis=1)
        m = np.stack([irfft(F[0] / den, N), irfft(F[1] / den, N), irfft(F[2] / denz, N)])
        m = 0.5 * (m + S[:, None] * m[:, idx])                       # stay in the symmetric subspace
        m /= np.sqrt((m * m).sum(0))
        if i % 5000 == 4999: Es.append(energy(m))
    env = np.abs(m[2]).reshape(-1, 16).max(1)                         # envelope of m_z ~ sech
    wmeas = env.sum() * 16 / (2 * np.pi)                              # int sech(x/w) dx = pi w, two walls
    return Es[-1] / 2, abs(Es[-1] - Es[-2]) / 2, wmeas, float((m[2] ** 2).max())


if __name__ == "__main__":
    out = []
    for D in [0.008, 0.01, 0.0125, 0.016, 0.02, 0.025, 0.03, 0.04]:
        Emin, d1, w1, z1 = relax(D, 0.0); Esad, d2, w2, z2 = relax(D, np.pi / 2)
        w = np.sqrt(2 * K / D) / Q; pred = 4 * np.pi * K / Q / np.sinh(np.pi * Q * w)
        sig = 2 * np.sqrt(2) / Q * np.sqrt(K * D)
        out.append(dict(D=D, Qw=Q * w, Qw_meas=Q * w1, sigma=Emin, sigma_pred=sig, dE=Esad - Emin, dE_pred=pred, conv=max(d1, d2), mz2max=z1))
        print(f"D={D}: Qw={Q*w:.2f} (meas {Q*w1:.2f})  sigma={Emin:.5f} (pred {sig:.5f})  dE={Esad-Emin:.3e}  pred={pred:.3e}  ratio={(Esad-Emin)/pred:.2f}  conv={max(d1,d2):.1e}", flush=True)
    d = np.array([[o["Qw"], np.log(o["dE"])] for o in out if o["dE"] > 20 * o["conv"] and o["dE"] > 0])
    if len(d) > 2:
        sl = np.polyfit(d[:, 0], d[:, 1], 1); print("fit: log dE = %.2f %+.3f * Qw   (prediction slope -pi = -3.142)" % (sl[1], sl[0]))
        out.append(dict(fit_slope=sl[0], fit_intercept=sl[1]))
    json.dump(out, open("out/pinwall.json", "w"))
