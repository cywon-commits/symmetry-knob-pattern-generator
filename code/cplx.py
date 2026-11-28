"""Complex Swift-Hohenberg:  d psi/dt = -[K L(k) - eps] psi - u |psi|^2 psi + noise,  psi in C (U(1)).
Same capped ring operator as vec.py. Uniform-amplitude helix (FF) psi = A e^{iq.x}, A^2 = eps/u, is the
ground state (LO = A cos q.x costs more: -eps^2/3u vs -eps^2/2u).  With A^2 = 0.19 and K = 1 the
eps -> infinity limit is exactly the S^1 model of vec.py (K = 0.19), time rescaled by A^2."""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy import ndimage as ndi
from vec import ring_op, metrics, winding, _grad

A2 = 0.19


def run_c(psi, Ts, eps=0.3, period=16.0, K=1.0, dt=0.4, rng=None, cap=10.0):
    rng = rng or np.random.default_rng(0)
    L = psi.shape[-1]
    k = 2 * np.pi * fftfreq(L)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    den = 1.0 + dt * ring_op(KX, KY, period, K, cap)
    u = eps / A2
    for T in Ts:
        rhs = psi + dt * (eps * psi - u * (psi.real**2 + psi.imag**2) * psi)
        if T > 0:
            rhs = rhs + np.sqrt(T * dt) * (rng.standard_normal(psi.shape) + 1j * rng.standard_normal(psi.shape))
        psi = ifft2(fft2(rhs) / den)
    return psi


def as_m(psi):
    a = np.abs(psi)
    return np.stack([psi.real / np.maximum(a, 1e-12), psi.imag / np.maximum(a, 1e-12)])


def cmetrics(psi, period):
    """Metrics of vec.py on the unit field psi/|psi|, plus amplitude / LO character."""
    out = metrics(as_m(psi), period)
    a2 = np.abs(psi) ** 2
    w = period / 2.0
    sm = lambda f: ndi.gaussian_filter(f, w, mode="wrap")
    p2 = psi * psi
    lo = np.abs(sm(p2.real) + 1j * sm(p2.imag)) / np.maximum(sm(a2), 1e-12)   # 0: FF (helix), 1: LO (cos)
    out.update(amp_mean=float(a2.mean() / A2), amp_min_frac=float((a2 < 0.25 * A2).mean()),
               lo_mean=float(lo.mean()), lo_frac=float((lo > 0.5).mean()))
    return out, lo


def helix_c(L, period):
    x = np.arange(L)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.sqrt(A2) * np.exp(1j * 2 * np.pi / period * X)
