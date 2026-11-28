"""Out-of-plane escape threshold of the planar polarity (Aviles-Giga) wall in the easy-plane S^2 ring model.
Planar wall: theta'(x) = Q tanh(Q x), energy density e(x) = m.Lm = 2K sech^4(Qx) (uncapped ring operator).
Linearised m_z dynamics:  d m_z/dt = -[L + 2D - e(x)] m_z   =>  planar wall stable iff  D > D_c = -E0/2,
E0 = lowest eigenvalue of  L(kx, ky) - e(x)  (minimised over ky).
(1) analytic/uncapped eigenproblem, (2) capped operator with measured e(x), (3) direct simulation growth rates."""
import numpy as np
from numpy.fft import fft, fftfreq, rfft2, irfft2
from vec import ring_op
from ep import run_ep

K, P, CAP = 0.19, 16.0, 10.0
Q = 2 * np.pi / P


def E0_of(e_x, ell, kys):
    """lowest eigenvalue of ell(kx,ky) - e(x) on a periodic 1D grid, for each ky."""
    N = len(e_x); kx = 2 * np.pi * fftfreq(N)
    F = np.exp(1j * np.outer(np.arange(N), kx)) / np.sqrt(N)       # x <- k
    out = []
    for ky in kys:
        H = (F * ell(kx, ky)) @ F.conj().T - np.diag(e_x)
        out.append(np.linalg.eigvalsh((H + H.conj().T).real / 2 if False else (H + H.conj().T) / 2)[0])
    return np.array(out)


if __name__ == "__main__":
    N = 256; x = np.arange(N) - N / 2
    kys = Q * np.linspace(0, 1.6, 33)
    # (1) uncapped, analytic profile
    e_an = 2 * K * np.cosh(Q * x) ** -4.0
    E = E0_of(e_an, lambda kx, ky: K * ((kx**2 + ky**2) / Q**2 - 1) ** 2, kys)
    i = E.argmin(); print(f"uncapped analytic: E0/K = {E[i]/K:.3f} at ky/Q = {kys[i]/Q:.2f}  ->  D_c = {-E[i]/2:.4f} = {-E[i]/2/K:.3f} K")
    # (2)+(3) capped operator: relax a planar wall pair, measure e(x)
    L = 128; X = np.arange(L)[:, None] * np.ones((1, L))
    tri = np.abs(((X + L / 4) % L) - L / 2)                         # walls at x = L/4 and 3L/4
    th = Q * tri
    m = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)])
    m = run_ep(m, [0.0] * 3000, D=5.0, period=P, K=K, cap=CAP)
    k1 = 2 * np.pi * fftfreq(L); k2 = 2 * np.pi * np.fft.rfftfreq(L)
    KX, KY = np.meshgrid(k1, k2, indexing="ij"); Lk = ring_op(KX, KY, P, K, CAP)
    Lm = np.stack([irfft2(Lk * rfft2(c), s=(L, L)) for c in m]); e2 = (m * Lm).sum(0)
    e_x = e2.mean(1); print("capped: wall energy density peak", e_x.max().round(4), "(uncapped analytic 2K =", 2 * K, ") tension", e_x.sum().round(4) / 4, "(4K/3Q/2 =", round(2 * K / (3 * Q), 4), ")")
    ell = lambda kx, ky: ring_op(kx, ky * np.ones_like(kx), P, K, CAP)
    kys2 = 2 * np.pi * np.arange(0, 14) / L
    E = E0_of(e_x, ell, kys2); i = E.argmin(); Dc = -E[i] / 2
    print(f"capped eigenproblem: E0 = {E[i]:.4f} at ky/Q = {kys2[i]/Q:.2f} -> D_c(wall) = {Dc:.4f} = {Dc/K:.3f} K")
    # (3) direct growth-rate test
    rng = np.random.default_rng(0); res = []
    for D in [0.02, 0.04, 0.06, 0.08, 0.10, 0.14]:
        mm = m.copy(); mm[2] = 1e-8 * rng.standard_normal((L, L)); mm /= np.sqrt((mm * mm).sum(0))
        a = []
        for blk in range(6):
            mm = run_ep(mm, [0.0] * 200, D=D, period=P, K=K, cap=CAP, dt=0.4)
            a.append(np.sqrt((mm[2] ** 2).mean()))
        rate = np.log(a[-1] / a[-3]) / (2 * 200 * 0.4)
        res.append((D, rate)); print(f"sim D={D}: m_z growth rate {rate:+.4f}   predicted {-(E[i]) - 2*D:+.4f}")
    import json; json.dump(dict(Dc_uncapped_over_K=float(-E0_of(e_an, lambda kx, ky: K * ((kx**2 + ky**2) / Q**2 - 1) ** 2, kys).min() / 2 / K), Dc_capped=float(Dc), sim=res), open("out/agwall.json", "w"))
