"""Minimal-score generator: Swift-Hohenberg score + temperature (noise) schedule.

score(phi) = -dH/dphi,  H = int [ 1/2 phi (-eps + ((grad^2/Q^2)+1)^2) phi + phi^4/4 - h phi ]
Generation = annealed Langevin:  dphi = score dt + sqrt(2 T(t)) dW,  T: T0 -> 0 over tau.
Lengths enter only through k/Q (dilation knob).
"""
import numpy as np
from numpy.fft import rfft2, irfft2, fft2, ifft2, fftfreq, rfftfreq
from scipy import ndimage as ndi


def kgrid(L, real=True):
    kx = 2 * np.pi * fftfreq(L)
    ky = 2 * np.pi * (rfftfreq(L) if real else fftfreq(L))
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    return KX, KY


def sh_generate(L=256, period=16.0, eps=0.3, h=0.0, T0=0.08, tau=300.0, dt=0.25,
                t_relax=30.0, seed=0, batch=1, aniso=None, return_traj=False):
    """Annealed Langevin with SH score. T(t) = T0 (1 - t/tau), then T=0 for t_relax.

    aniso: optional (lam, N11, N12, N22) -> extra energy (lam/2) d_i phi N_ij d_j phi / Q^2
           (parent-orientation bias for the hierarchical test).
    """
    rng = np.random.default_rng(seed)
    Q = 2 * np.pi / period
    KX, KY = kgrid(L)
    k2 = (KX**2 + KY**2) / Q**2
    Lk = (k2 - 1.0) ** 2 - eps            # linear part of dH/dphi
    denom = 1.0 + dt * Lk
    phi = 0.01 * rng.standard_normal((batch, L, L))
    n_anneal = int(round(tau / dt))
    n_relax = int(round(t_relax / dt))
    traj = []
    for n in range(n_anneal + n_relax):
        T = T0 * (1 - n / n_anneal) if n < n_anneal else 0.0
        N = -phi**3 + h
        if aniso is not None:
            lam, N11, N12, N22 = aniso
            fk = rfft2(phi)
            gx = irfft2(1j * KX * fk, s=(L, L))
            gy = irfft2(1j * KY * fk, s=(L, L))
            jx = N11 * gx + N12 * gy
            jy = N12 * gx + N22 * gy
            div = irfft2(1j * KX * rfft2(jx) + 1j * KY * rfft2(jy), s=(L, L))
            N = N + lam * div / Q**2
        rhs = phi + dt * N
        if T > 0:
            rhs = rhs + np.sqrt(2 * T * dt) * rng.standard_normal(phi.shape)
        phi = irfft2(rfft2(rhs) / denom, s=(L, L))
        if return_traj and n % max(1, (n_anneal + n_relax) // 8) == 0:
            traj.append(phi.copy())
    if return_traj:
        return phi, traj
    return phi


# ---------------------------------------------------------------- metrics
def radial_spectrum(phi, nb=None):
    L = phi.shape[-1]
    f = fft2(phi - phi.mean())
    S = (np.abs(f) ** 2) / L**2
    kx = 2 * np.pi * fftfreq(L)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    k = np.sqrt(KX**2 + KY**2)
    nb = nb or L // 2
    edges = np.linspace(0, np.pi, nb + 1)
    idx = np.digitize(k.ravel(), edges) - 1
    ok = idx < nb
    num = np.bincount(idx[ok], weights=S.ravel()[ok], minlength=nb)
    cnt = np.bincount(idx[ok], minlength=nb)
    kc = 0.5 * (edges[1:] + edges[:-1])
    return kc, num / np.maximum(cnt, 1)


def peak_period(phi):
    kc, S = radial_spectrum(phi)
    w = S * kc                      # weight by ring circumference
    i = np.argmax(S[2:]) + 2
    sl = slice(max(i - 3, 1), i + 4)
    kp = (kc[sl] * S[sl]).sum() / S[sl].sum()
    return 2 * np.pi / kp


def _label_periodic(mask):
    """Connected components with periodic boundaries (4-connectivity)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return 0
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for u, v in zip(a, b):
            if u and v:
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
    roots = {find(i) for i in range(1, n + 1)}
    return len(roots)


def topology(phi, period):
    """Number of up / down components per (period^2) and Euler density."""
    L = phi.shape[-1]
    up = phi > 0
    n_up = _label_periodic(up)
    n_dn = _label_periodic(~up)
    area = (L / period) ** 2
    return dict(n_up=n_up / area, n_dn=n_dn / area, euler=(n_up - n_dn) / area,
                frac_up=up.mean())


def orientation_field(phi, period):
    """Nematic field psi2 = exp(2 i theta) of the local wavevector, from the structure tensor."""
    L = phi.shape[-1]
    KX, KY = kgrid(L)
    fk = rfft2(phi)
    gx = irfft2(1j * KX * fk, s=(L, L))
    gy = irfft2(1j * KY * fk, s=(L, L))
    w = period / 2.0
    sm = lambda a: ndi.gaussian_filter(a, w, mode="wrap")
    Jxx, Jyy, Jxy = sm(gx * gx), sm(gy * gy), sm(gx * gy)
    psi = (Jxx - Jyy) + 2j * Jxy          # |grad|^2 exp(2 i theta)
    amp = Jxx + Jyy
    return psi, amp, (Jxx, Jxy, Jyy)


def orient_corr_length(phi, period):
    """Correlation length of exp(2 i theta) (in units of period) and global nematic order."""
    L = phi.shape[-1]
    psi, amp, _ = orientation_field(phi, period)
    u = psi / np.maximum(np.abs(psi), 1e-12)
    S2 = np.abs(u.mean())
    f = fft2(u)
    c = np.real(ifft2(np.abs(f) ** 2)) / L**2      # <u(x) u*(x+r)>
    x = fftfreq(L) * L
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.sqrt(X**2 + Y**2)
    rb = np.arange(0, L // 2)
    idx = np.digitize(r.ravel(), rb) - 1
    g = np.bincount(idx, weights=c.ravel(), minlength=len(rb))[: len(rb)] / np.maximum(
        np.bincount(idx, minlength=len(rb))[: len(rb)], 1)
    g = g / g[0]
    below = np.where(g < np.exp(-1))[0]
    if len(below) == 0:
        xi = L / 2
    else:
        j = below[0]
        xi = rb[j - 1] + (g[j - 1] - np.exp(-1)) / (g[j - 1] - g[j]) if j > 0 else 0.0
    return xi / period, S2


def hexatic(phi, period):
    """Bond-orientational order of minority-phase blobs: mean local |psi6| and global |<psi6>|."""
    from scipy.spatial import cKDTree
    L = phi.shape[-1]
    up = phi > 0
    minority = up if up.mean() < 0.5 else ~up
    big = np.tile(minority, (3, 3))
    lab, n = ndi.label(big)
    if n < 10:
        return np.nan, np.nan, 0
    com = np.array(ndi.center_of_mass(big, lab, np.arange(1, n + 1)))
    sizes = ndi.sum(big, lab, np.arange(1, n + 1))
    inside = (com[:, 0] >= L) & (com[:, 0] < 2 * L) & (com[:, 1] >= L) & (com[:, 1] < 2 * L)
    tree = cKDTree(com)
    d, nb = tree.query(com[inside], k=7)
    vec = com[nb[:, 1:]] - com[inside][:, None, :]
    ang = np.arctan2(vec[..., 1], vec[..., 0])
    psi6 = np.exp(6j * ang).mean(axis=1)
    elong = sizes[inside].std() / sizes[inside].mean()
    return np.abs(psi6).mean(), np.abs(psi6.mean()), int(inside.sum())
