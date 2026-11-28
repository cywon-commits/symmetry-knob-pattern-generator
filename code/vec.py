"""Frustrated unit-vector fields with the SAME ring operator as the scalar Swift-Hohenberg model.

E = (K/2) sum_k (k^2/Q^2 - 1)^2 |m_k|^2 ,   |m(x)| = 1,  m in S^{n-1}  (n = 2: S^1, n = 3: S^2)
No spin-orbit coupling: spin rotations and lattice rotations are independent symmetries.
  S^1 : helix m = (cos q.x, sin q.x);  q and -q rotate in opposite senses -> q is a VECTOR.
  S^2 : spiral plane normal n is free; (q, n) ~ (-q, -n)               -> q is a DIRECTOR.
Operator capped at large k (ring_op). Dynamics: semi-implicit Langevin (linear part implicit in k), then renormalise |m| = 1.
"""
import numpy as np
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq, fft2, ifft2
from scipy import ndimage as ndi


def kgrid(L):
    kx = 2 * np.pi * fftfreq(L)
    ky = 2 * np.pi * rfftfreq(L)
    return np.meshgrid(kx, ky, indexing="ij")


def normalize(m):
    return m / np.sqrt((m * m).sum(0))


def ring_op(KX, KY, period, K, cap):
    """K u^2 / (1 + u^2/cap),  u = k^2/Q^2 - 1 : identical to SH near the ring, bounded (K cap) at large k,
    so that lattice-scale singular cores (S^1 vortices) cost a finite energy, as on a real lattice."""
    Q = 2 * np.pi / period
    u = (KX**2 + KY**2) / Q**2 - 1.0
    return K * u**2 / (1.0 + u**2 / cap) if cap else K * u**2


def run(m, Ts, period=16.0, K=0.19, dt=0.4, rng=None, snap=None, cap=10.0):
    """m: (n, batch, L, L). Ts: noise level per step. snap: list of step indices to store."""
    rng = rng or np.random.default_rng(0)
    L = m.shape[-1]
    KX, KY = kgrid(L)
    den = 1.0 + dt * ring_op(KX, KY, period, K, cap)
    out = {}
    snap = set(snap or [])
    for i, T in enumerate(Ts):
        rhs = m
        if T > 0:
            rhs = m + np.sqrt(2 * T * dt) * rng.standard_normal(m.shape)
        m = normalize(irfft2(rfft2(rhs) / den, s=(L, L)))
        if i + 1 in snap:
            out[i + 1] = m.copy()
    return (m, out) if snap else m


def random_field(n, batch, L, rng):
    return normalize(rng.standard_normal((n, batch, L, L)))


def energy(m, period=16.0, K=0.19, cap=10.0):
    L = m.shape[-1]
    kx = 2 * np.pi * fftfreq(L)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    Lk = ring_op(KX, KY, period, K, cap)
    F = fft2(m)
    return float(0.5 * (Lk * np.abs(F) ** 2).sum() / L**2 / (L * L * np.prod(m.shape[1:-2])))


# ---------------------------------------------------------------- metrics (one sample: (n, L, L))
def _grad(f):
    L = f.shape[-1]
    k = 2 * np.pi * fftfreq(L)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    F = fft2(f)
    return np.real(ifft2(1j * KX * F)), np.real(ifft2(1j * KY * F))


def structure(m, period):
    """Generalised structure tensor sum_a grad m_a (x) grad m_a, smoothed over period/2.
    Returns nematic psi2 = (Jxx - Jyy) + 2i Jxy  (orientation of the local wavevector, mod pi)."""
    if m.ndim == 2:
        m = m[None]
    Jxx = Jyy = Jxy = 0.0
    for a in range(m.shape[0]):
        gx, gy = _grad(m[a])
        Jxx = Jxx + gx * gx; Jyy = Jyy + gy * gy; Jxy = Jxy + gx * gy
    w = period / 2.0
    sm = lambda a: ndi.gaussian_filter(a, w, mode="wrap")
    Jxx, Jyy, Jxy = sm(Jxx), sm(Jyy), sm(Jxy)
    return (Jxx - Jyy) + 2j * Jxy, Jxx + Jyy


def polar_q(m, period):
    """S^1 only: local wavevector  j = m_x grad m_y - m_y grad m_x = grad theta, smoothed."""
    gxx, gxy = _grad(m[0]); gyx, gyy = _grad(m[1])
    jx = m[0] * gyx - m[1] * gxx
    jy = m[0] * gyy - m[1] * gxy
    w = period / 2.0
    sm = lambda a: ndi.gaussian_filter(a, w, mode="wrap")
    return sm(jx) + 1j * sm(jy)


def corr_length(u, period):
    """1/e correlation length (in periods) of a unit complex field u; also |<u>|."""
    L = u.shape[-1]
    u = u / np.maximum(np.abs(u), 1e-30)
    c = np.real(ifft2(np.abs(fft2(u)) ** 2)) / L**2
    x = fftfreq(L) * L
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.sqrt(X**2 + Y**2)
    rb = np.arange(0, L // 2)
    idx = np.digitize(r.ravel(), rb) - 1
    ok = idx < len(rb)
    g = np.bincount(idx[ok], weights=c.ravel()[ok], minlength=len(rb)) / np.maximum(
        np.bincount(idx[ok], minlength=len(rb)), 1)
    g = g / g[0]
    below = np.where(g < np.exp(-1))[0]
    if len(below) == 0:
        xi = L / 2
    else:
        j = below[0]
        xi = rb[j - 1] + (g[j - 1] - np.exp(-1)) / (g[j - 1] - g[j]) if j > 0 else 0.0
    return xi / period, float(np.abs(u.mean()))


def winding(angle):
    """Plaquette winding number of an angle field (periodic), in units of 2 pi."""
    d = lambda a, b: np.angle(np.exp(1j * (b - a)))
    a00 = angle; a10 = np.roll(angle, -1, 0); a11 = np.roll(a10, -1, 1); a01 = np.roll(angle, -1, 1)
    return (d(a00, a10) + d(a10, a11) + d(a11, a01) + d(a01, a00)) / (2 * np.pi)


def defects(m, period, step=None):
    """Densities per period^2: half-integer disclinations of the wavevector director,
    integer defects of the director, and (S^1) phase vortices / wavevector-reversal walls."""
    L = m.shape[-1]
    step = step or max(1, int(period // 4))
    psi, amp = structure(m, period)
    ang2 = np.angle(psi)[::step, ::step]                     # 2 * director angle
    w = np.rint(winding(ang2)) / 2                          # director charge (ang2 = 2 x director angle)
    area = (L / period) ** 2
    out = dict(disc_half=float((np.abs(w) == 0.5).sum() / area),
               disc_int=float((np.abs(w) >= 1).sum() / area))
    if m.shape[0] == 2:
        th = np.arctan2(m[1], m[0])
        v = np.rint(winding(th))
        out["vort"] = float((np.abs(v) > 0).sum() / area)
        j = polar_q(m, period)
        gxx, gxy = _grad(m[0]); gyx, gyy = _grad(m[1])
        u = (m[0] * gyx - m[1] * gxx) + 1j * (m[0] * gyy - m[1] * gxy)    # raw grad theta
        u = u / np.maximum(np.abs(u), 1e-12)
        c = np.abs(ndi.gaussian_filter(u.real, 2.0, mode="wrap") + 1j * ndi.gaussian_filter(u.imag, 2.0, mode="wrap"))
        # a sharp q -> -q step smoothed with sigma = 2 has c < 0.5 over a width 2.7 sites
        out["wall_len"] = float((c < 0.5).sum() / 2.7 / period / area)  # wall length (periods) per period^2
        ja = np.angle(j)[::step, ::step]
        wp = np.rint(winding(ja))
        out["q_vort"] = float((np.abs(wp) > 0).sum() / area)               # integer defects of the polar q field
    return out


def metrics(m, period):
    psi, _ = structure(m, period)
    xi_n, S2 = corr_length(psi, period)
    out = dict(xi_nem=xi_n, S2=S2)
    if m.shape[0] == 2:
        xi_p, S1 = corr_length(polar_q(m, period), period)
        out.update(xi_pol=xi_p, S1=S1)
    out.update(defects(m, period))
    return out


# ---------------------------------------------------------------- scalar SH with the same (capped) operator
def run_scalar(phi, Ts, period=16.0, eps=0.3, h=0.0, dt=0.4, rng=None, snap=None, cap=10.0, K=1.0):
    """phi: (batch, L, L). d phi = -[K L(k) - eps] phi - phi^3 + h + noise."""
    rng = rng or np.random.default_rng(0)
    L = phi.shape[-1]
    KX, KY = kgrid(L)
    den = 1.0 + dt * (ring_op(KX, KY, period, K, cap) - eps)
    out = {}
    snap = set(snap or [])
    for i, T in enumerate(Ts):
        rhs = phi + dt * (-phi**3 + h)
        if T > 0:
            rhs = rhs + np.sqrt(2 * T * dt) * rng.standard_normal(phi.shape)
        phi = irfft2(rfft2(rhs) / den, s=(L, L))
        if i + 1 in snap:
            out[i + 1] = phi.copy()
    return (phi, out) if snap else phi


def helix(n, L, period, angle=0.0):
    x = np.arange(L)
    X, Y = np.meshgrid(x, x, indexing="ij")
    ph = 2 * np.pi / period * (np.cos(angle) * X + np.sin(angle) * Y)
    if n == 1:
        return 0.6 * np.cos(ph)[None]
    m = np.zeros((n, L, L)); m[0] = np.cos(ph); m[1] = np.sin(ph)
    return m
