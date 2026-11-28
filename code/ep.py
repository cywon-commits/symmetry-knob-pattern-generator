"""Frustrated S^2 (same capped ring operator as vec.py) + easy-plane anisotropy D m_z^2.
D = 0: isotropic S^2 (director class); D -> infinity: S^1 (vector class). With psi = m_x + i m_y,
|psi|^2 = 1 - m_z^2 and the anisotropy reads D (1 - |psi|^2): out-of-plane escape of a vortex core plays the role
of the vanishing amplitude of the complex field, with core size ~ sqrt(K_eff / D)."""
import numpy as np
from numpy.fft import rfft2, irfft2
from vec import kgrid, ring_op


def run_ep(m, Ts, D=0.0, period=16.0, K=0.19, cap=10.0, dt=0.4, rng=None):
    rng = rng or np.random.default_rng(0)
    L = m.shape[-1]
    KX, KY = kgrid(L)
    Lk = ring_op(KX, KY, period, K, cap)
    den = 1.0 + dt * Lk
    denz = den + dt * 2.0 * D
    for T in Ts:
        rhs = m if T <= 0 else m + np.sqrt(2 * T * dt) * rng.standard_normal(m.shape)
        F = rfft2(rhs)
        m = np.empty_like(rhs)
        m[:2] = irfft2(F[:2] / den, s=(L, L))
        m[2] = irfft2(F[2] / denz, s=(L, L))
        m /= np.sqrt((m * m).sum(0))
    return m
