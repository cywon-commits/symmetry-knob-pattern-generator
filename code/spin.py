"""Minimal-score generator on S^2: square-lattice Heisenberg + (Bloch) DMI + Zeeman.

E = -J sum_<ij> S_i.S_j - D sum_<ij> r_ij.(S_i x S_j) - h sum_i S_i^z ,  |S_i| = 1
score = tangent projection of the effective field B_i = -dE/dS_i
Generation = annealed Langevin on the sphere, T(t) = T0 (1 - t/tau) then T = 0.
Helix pitch: tan(Q) = D/J  ->  period P = 2 pi / arctan(D/J).   Field scale: D^2/J.
"""
import numpy as np
from scipy import ndimage as ndi


def d_of_period(P, J=1.0):
    return J * np.tan(2 * np.pi / P)


def eff_field(S, J, D, h, extra=None):
    """S: (3, ..., L, L). Returns B = -dE/dS."""
    Sx, Sy, Sz = S
    r = lambda a, s, ax: np.roll(a, s, axis=ax)
    xp = lambda a: r(a, -1, -2); xm = lambda a: r(a, 1, -2)
    yp = lambda a: r(a, -1, -1); ym = lambda a: r(a, 1, -1)
    Szxp, Szxm, Szyp, Szym = xp(Sz), xm(Sz), yp(Sz), ym(Sz)
    B = np.empty_like(S)
    B[0] = J * (xp(Sx) + xm(Sx) + yp(Sx) + ym(Sx)) + D * (Szym - Szyp)
    B[1] = J * (xp(Sy) + xm(Sy) + yp(Sy) + ym(Sy)) + D * (Szxp - Szxm)
    B[2] = J * (Szxp + Szxm + Szyp + Szym) + D * (xm(Sy) - xp(Sy) + yp(Sx) - ym(Sx)) + h
    if extra is not None:
        B += extra
    return B


def random_spins(shape, rng):
    S = rng.standard_normal((3,) + shape)
    return S / np.linalg.norm(S, axis=0)


def langevin(S, Ts, J=1.0, D=0.4142, h=0.0, dt=0.1, rng=None, extra=None):
    """Overdamped Langevin on the sphere for a list of noise levels Ts (one per step)."""
    rng = rng or np.random.default_rng(0)
    for T in Ts:
        B = eff_field(S, J, D, h, extra)
        if T > 0:
            B = B * dt + np.sqrt(2 * T * dt) * rng.standard_normal(S.shape)
        else:
            B = B * dt
        B -= S * (S * B).sum(0)            # tangent projection
        S = S + B
        S /= np.sqrt((S * S).sum(0))
    return S


def generate(L=256, period=16.0, htil=0.0, T0=1.2, tau=200.0, dt=0.1, t_relax=20.0,
             seed=0, batch=1, J=1.0):
    """htil = h / (D^2/J)."""
    rng = np.random.default_rng(seed)
    D = d_of_period(period, J)
    h = htil * D * D / J
    S = random_spins((batch, L, L), rng)
    na = int(round(tau / dt))
    Ts = np.concatenate([T0 * (1 - np.arange(na) / na), np.zeros(int(round(t_relax / dt)))])
    return langevin(S, Ts, J, D, h, dt, rng)


# ------------------------------------------------------------------ metrics
def _solid(a, b, c):
    num = (a * np.cross(b, c, axis=0)).sum(0)
    den = 1 + (a * b).sum(0) + (b * c).sum(0) + (c * a).sum(0)
    return 2 * np.arctan2(num, den)


def topo_density(S):
    """Berg-Luscher lattice topological charge density per plaquette (sums to an integer)."""
    S1 = S
    S2 = np.roll(S, -1, axis=-2)
    S3 = np.roll(np.roll(S, -1, axis=-2), -1, axis=-1)
    S4 = np.roll(S, -1, axis=-1)
    return (_solid(S1, S2, S3) + _solid(S1, S3, S4)) / (4 * np.pi)


def chirality(S):
    """<r_ij . (S_i x S_j)> per bond; sign follows the sign of D."""
    Sxp = np.roll(S, -1, axis=-2); Syp = np.roll(S, -1, axis=-1)
    cx = np.cross(S, Sxp, axis=0)[0]
    cy = np.cross(S, Syp, axis=0)[1]
    return 0.5 * (cx.mean() + cy.mean())


def energy(S, J, D, h):
    B = eff_field(S, J, D, 0.0)
    return float(-0.5 * (S * B).sum(0).mean() - h * S[2].mean())
