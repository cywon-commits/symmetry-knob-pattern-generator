"""Draft's reaction-diffusion models: 2-species (gamma = 2) and 3-species (gamma(120) = 13/8, gamma(90) = 1.556).
  u_t = lap u + a u - v + s1 u w - u^3
  v_t = d lap v + b u - c v                    b = 2.284, c = 1.5, d = 10
  w_t = dw lap w - rho w + s2 u^2              rho = 1, dw kc^2 = 1, s1 s2 = -15 (3-species); s1 = 0 (2-species)
Both share the same linear dispersion (w is slaved to u^2), so only the cubic cross-coupling differs.
With these b, c, d the onset is a_c = (2 sqrt(d b) - c)/d = 0.8058 at k_c^2 = (d a_c - c)/(2 d)."""
import numpy as np
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from scipy.optimize import brentq
from core import orient_corr_length
from tm import disc_density

B, C, D = 2.284, 1.5, 10.0
AC = (2 * np.sqrt(D * B) - C) / D
KC = np.sqrt((D * AC - C) / (2 * D))
P = 10                                   # grid points per period
DX = 2 * np.pi / (KC * P)


def growth(a, k):
    q = k * k
    L = np.array([[a - q, -1.0], [B, -C - D * q]])
    return np.linalg.eigvals(L).real.max()


def eps_of(a):
    ks = np.linspace(0.8 * KC, 1.2 * KC, 801)
    return max(growth(a, k) for k in ks)


def xi0sq():
    h = 1e-3
    return -(growth(AC, KC + h) - 2 * growth(AC, KC) + growth(AC, KC - h)) / (2 * h * h)


def a_for(epshat):
    """a such that eps / (xi0^2 kc^2) = epshat."""
    target = epshat * xi0sq() * KC**2
    return brentq(lambda a: eps_of(a) - target, AC, AC + 2.0), target


def run_rd(u, v, w, a, s1, s2, dt, nsteps, L, rho=1.0):
    # real FFTs: a growing linear operator would amplify any non-Hermitian round-off in a complex FFT
    KX, KY = np.meshgrid(2 * np.pi * fftfreq(L, d=DX), 2 * np.pi * rfftfreq(L, d=DX), indexing="ij")
    q = KX**2 + KY**2
    dw = 1.0 / KC**2
    m11, m12 = 1 - dt * (a - q), dt * np.ones_like(q)
    m21, m22 = -dt * B * np.ones_like(q), 1 + dt * (C + D * q)
    det = m11 * m22 - m12 * m21
    i11, i12, i21, i22 = m22 / det, -m12 / det, -m21 / det, m11 / det
    denw = 1 + dt * (rho + dw * q)
    U, V, W = rfft2(u), rfft2(v), rfft2(w)
    S = (L, L)
    for it in range(nsteps):
        if it % 20 == 19:   # re-project: anti-Hermitian parts of the ky = 0 column are invisible to irfft2
            V = rfft2(irfft2(V, s=S)); W = rfft2(irfft2(W, s=S)); U = rfft2(irfft2(U, s=S))
        u = irfft2(U, s=S); w = irfft2(W, s=S)
        Ru = U + dt * rfft2(s1 * u * w - u**3)
        U, V = i11 * Ru + i12 * V, i21 * Ru + i22 * V
        W = (W + dt * s2 * rfft2(u * u)) / denw
    return irfft2(U, s=S), irfft2(V, s=S), irfft2(W, s=S)


def rd_metrics(u):
    xi, S2 = orient_corr_length(u, P)
    return dict(xi=float(xi), S2=float(S2), rho_half=disc_density(u))
