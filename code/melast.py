"""Isotropic frustrated S^2 (no DMI) + an even spin-space locking term of magnetoelastic origin.

E = (K/2) sum_k u_k^2 |m_k|^2  +  (lam/2) int [ |J|^2 - (tr J)^2 ],   J_{i mu} = (m x d_mu m)_i,  tr J = J_xx + J_yy
For a spiral J = n (x) q, so the lock term = (lam/2) Q^2 [1 - (q^.n)^2]: zero for Bloch helices (n || q^) of EITHER
handedness chi = q^.n = +-1, positive otherwise.  Even in m, invariant only under joint spin+space rotations.
Since |J|^2 = |grad m|^2 for unit m, the lock term = (lam/2)|grad m|^2 (convex, implicit) - (lam/2)(tr J)^2 (concave, explicit).
"""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy import ndimage as ndi


def grids(L, period, K, lam):
    k = 2 * np.pi * fftfreq(L)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    Q = 2 * np.pi / period
    u = (KX**2 + KY**2) / Q**2 - 1.0
    return KX, KY, K * u**2 + lam * (KX**2 + KY**2)


def d(f, K):
    return np.real(ifft2(1j * K * fft2(f)))


def trJ(m, KX, KY):
    gx = [d(m[a], KX) for a in range(3)]
    gy = [d(m[a], KY) for a in range(3)]
    Jxx = m[1] * gx[2] - m[2] * gx[1]          # (m x d_x m)_x
    Jyy = m[2] * gy[0] - m[0] * gy[2]          # (m x d_y m)_y
    return Jxx + Jyy, gx, gy


def lock_force(m, lam, KX, KY):
    """Exact discrete gradient of E2 = -(lam/2) sum (trJ)^2 (spectral derivative D is antisymmetric):
    t = sum_terms s m_a D_mu m_b ;  B_c = -dE2/dm_c = lam [ sum_{a=c} s t D_mu m_b  -  sum_{b=c} s D_mu (t m_a) ]."""
    t, gx, gy = trJ(m, KX, KY)
    g = {0: gx, 1: gy}; Kmu = {0: KX, 1: KY}
    terms = [(+1, 1, 2, 0), (-1, 2, 1, 0), (+1, 2, 0, 1), (-1, 0, 2, 1)]   # (s, a, b, mu)
    B = np.zeros_like(m)
    for s_, a, b, mu in terms:
        B[a] += lam * s_ * t * g[mu][b]
        B[b] -= lam * s_ * d(t * m[a], Kmu[mu])
    return B


def energy(m, period, K, lam):
    L = m.shape[-1]
    KX, KY, Lk = grids(L, period, K, lam)
    F = fft2(m)
    e1 = 0.5 * (Lk * np.abs(F) ** 2).sum() / L**2
    t, _, _ = trJ(m, KX, KY)
    return float((e1 - 0.5 * lam * (t**2).sum()) / L**2)


def run(m, Ts, period=16.0, K=0.19, lam=0.0, dt=0.4, rng=None):
    """m: (3, batch, L, L)."""
    rng = rng or np.random.default_rng(0)
    L = m.shape[-1]
    KX, KY, Lk = grids(L, period, K, lam)
    den = 1.0 + dt * Lk
    for T in Ts:
        rhs = m.copy()
        if lam:
            for b in range(m.shape[1]):
                rhs[:, b] += dt * lock_force(m[:, b], lam, KX, KY)
        if T > 0:
            rhs += np.sqrt(2 * T * dt) * rng.standard_normal(m.shape)
        m = np.real(ifft2(fft2(rhs) / den))
        m /= np.sqrt((m * m).sum(0))
    return m


def chirality(m, period, w=None):
    """chi = smoothed tr J / smoothed |J|  (= q^.n for a spiral, sign = handedness)."""
    L = m.shape[-1]
    k = 2 * np.pi * fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij")
    t, gx, gy = trJ(m, KX, KY)
    J2 = sum(g * g for g in gx) + sum(g * g for g in gy)      # |J|^2 = |grad m|^2 for unit m
    w = w or period / 4
    sm = lambda a: ndi.gaussian_filter(a, w, mode="wrap")
    return sm(t) / np.maximum(sm(np.sqrt(J2)), 1e-12)
