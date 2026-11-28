"""Prediction 2: labyrinth coarsening of the soft-spin chiral magnet (H = 0) vs a Turing-class scalar.

Both models share the linear dispersion near k_c = 1:  lambda(k) = -eps + (k - 1)^2 + O((k-1)^3).
  magnet : dM/dt = -[(r + J k^2) M + 2 D curl M + u |M|^2 M],  J = D = u = 1,  eps = 1 - r
  scalar : dpsi/dt = eps psi - (1/4)(1 + lap)^2 psi - psi^3        (Swift-Hohenberg, Turing class)
Same initial noise, same eps, same time.  Lengths: grid spacing dx = 2 pi / P, so the period is P grid points.
Core softness: fraction of area where the local amplitude drops below half its median
  (magnet: |M|;  scalar: monogenic envelope)."""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from core import orient_corr_length, orientation_field
from vec import winding
from imgfp import monogenic

P = 10
DX = 2 * np.pi / P


def grid(L):
    k = 2 * np.pi * fftfreq(L, d=DX)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    return KX, KY, KX**2 + KY**2


def curl_hat(F, KX, KY):
    """i k x F for k = (kx, ky, 0)."""
    return np.stack([1j * KY * F[2], -1j * KX * F[2], 1j * (KX * F[1] - KY * F[0])])


def run_magnet(M, eps, dt, nsteps, KX, KY, K2, J=1.0, D=1.0, u=1.0):
    # implicit: A = a I + b C,  C = i[k x],  a = 1 + dt (J k^2 + D^2/J) >= 1,  b = 2 D dt
    a = 1 + dt * (J * K2 + D * D / J)
    b = 2 * D * dt
    det = a * a - b * b * K2
    x, y, z = 1 / a, -b / det, b * b / (a * det)
    Mh = np.stack([fft2(c) for c in M])
    for _ in range(nsteps):
        M = np.real(np.stack([ifft2(c) for c in Mh]))
        N = eps * M - u * (M * M).sum(0) * M
        R = Mh + dt * np.stack([fft2(c) for c in N])
        CR = curl_hat(R, KX, KY)
        Mh = x * R + y * CR + z * curl_hat(CR, KX, KY)
    return np.real(np.stack([ifft2(c) for c in Mh]))


def run_sh(psi, eps, dt, nsteps, K2):
    den = 1 + dt * 0.25 * (1 - K2) ** 2
    ph = fft2(psi)
    for _ in range(nsteps):
        psi = np.real(ifft2(ph))
        ph = (ph + dt * fft2(eps * psi - psi**3)) / den
    return np.real(ifft2(ph))


def disc_density(f):
    """+-1/2 disclinations of the stripe director, per period^2."""
    psi, _, _ = orientation_field(f, P)
    step = P // 4
    a2 = np.angle(psi)[::step, ::step]
    w = np.rint(winding(a2)) / 2
    n = int((np.abs(w) == 0.5).sum())
    L = f.shape[-1]
    return n / (L / P) ** 2


def soft_core_fraction(amp):
    return float((amp < 0.5 * np.median(amp)).mean())


def metrics(field, amp):
    xi, S2 = orient_corr_length(field, P)
    return dict(xi=float(xi), S2=float(S2), rho_half=disc_density(field), soft=soft_core_fraction(amp))


def magnet_metrics(M):
    amp = np.sqrt((M * M).sum(0))
    d = metrics(M[2], amp)
    d["amp_cv"] = float(amp.std() / amp.mean())
    return d


def sh_metrics(psi):
    _, env = monogenic(psi, P)
    return metrics(psi, env)


def run_turing(psi, eps, dt, nsteps, K2):
    """Scalar Turing-class model with a stable uniform mode:
    dpsi/dt = eps psi - L_T psi - psi^3,  L_T(k) = (k^2 - 1)^2 / (4 k^2)  ~ (k-1)^2 near k_c = 1,
    i.e. an activator with a fast long-range inhibitor (k = 0 frozen, mean conserved)."""
    LT = np.where(K2 > 0, (K2 - 1) ** 2 / (4 * np.maximum(K2, 1e-12)), 1e6)
    den = 1 + dt * LT
    ph = fft2(psi)
    ph[0, 0] = 0
    for _ in range(nsteps):
        psi = np.real(ifft2(ph))
        ph = (ph + dt * fft2(eps * psi - psi**3)) / den
    return np.real(ifft2(ph))
