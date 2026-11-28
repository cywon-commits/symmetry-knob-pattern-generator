"""Symmetry-restricted diffusion model for unit-vector (S^2) fields, trained on ONE sample.

Noise is added in the embedding space R^3; the denoiser predicts the unit-spin field.
Equivariance: translations + joint rotation of lattice and spin about z (the symmetry of
Heisenberg + DMI + field along z).  In the basis  a = (S_z, i k^.S, i t^.S),  t^ = z x k^,
every equivariant linear map is a REAL 3x3 matrix depending on |k| only; the z-T (Bloch) or
z-L (Neel) element carries the chirality.

D(x, sigma) = u + sum_p A_p(|k|) g_p[u],   u = W(|k|) x,
g_p = equivariant local nonlinear vector fields: u, u/|u| (learns the |S|=1 constraint).
Fitted by denoising score matching = linear least squares per radial band and noise level.
"""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq


def _basis(L):
    k1 = fftfreq(L) * L
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    kr = np.sqrt(KX**2 + KY**2)
    safe = np.where(kr > 0, kr, 1.0)
    khx, khy = KX / safe, KY / safe
    khx[0, 0], khy[0, 0] = 1.0, 0.0
    ph = np.where(kr > 0, 1j, 1.0)            # factor i (1 at k=0 so that a stays real there)
    return kr, khx, khy, ph


def to_basis(S, bas):
    """S: (3, n, L, L) real -> a: (3, n, L, L) complex in (z, iL, iT)."""
    kr, khx, khy, ph = bas
    F = fft2(S)
    return np.stack([F[2], ph * (khx * F[0] + khy * F[1]), ph * (-khy * F[0] + khx * F[1])])


def from_basis(a, bas):
    kr, khx, khy, ph = bas
    aL, aT = a[1] / ph, a[2] / ph
    F = np.stack([khx * aL - khy * aT, khy * aL + khx * aT, a[0]])
    return np.real(ifft2(F))


class S2Denoiser:
    def __init__(self, S0, sig_max=30.0, sig_min=0.01, nlev=40, nreal=6, ridge=1e-3, seed=0):
        """S0: (3, L, L) unit spins."""
        self.L = L = S0.shape[-1]
        self.sigmas = np.geomspace(sig_max, sig_min, nlev)
        self.bas = _basis(L)
        kr = self.bas[0]
        self.nb = int(kr.max()) + 2
        self.bin = np.rint(kr).astype(int)
        rng = np.random.default_rng(seed)
        x0 = S0[:, None]                                     # (3,1,L,L)
        self.nf = 4
        self.m0 = float(S0[2].mean())                        # training magnetization (uniform mode)
        self.W = np.zeros((nlev, self.nb, 3, 3))
        self.A = np.zeros((nlev, self.nb, 3, 3 * self.nf))
        self.urms = np.zeros(nlev)
        self.loss = np.zeros((nlev, 2))
        a0 = np.concatenate([to_basis(x0, self.bas)] * nreal, axis=1)
        for j, s in enumerate(self.sigmas):
            x = np.concatenate([x0 + s * rng.standard_normal(x0.shape) for _ in range(nreal)], axis=1)
            ax = to_basis(x, self.bas)
            Cxx = self._cov(ax, ax)
            C0x = self._cov(a0, ax)
            W = self._solve(C0x, Cxx, ridge)
            W[0] = 0.0                                       # k = 0 handled by _pin
            self.W[j] = W
            au = np.einsum("kab,bnk->ank", W[self.bin.ravel()], ax.reshape(3, -1, L * L)).reshape(ax.shape)
            u = self._pin(from_basis(au, self.bas), self.m0)
            au = to_basis(u, self.bas)
            self.urms[j] = np.sqrt((u * u).sum(0).mean())
            g = np.concatenate([to_basis(f, self.bas) for f in self._features(u / self.urms[j])])
            Cgg = self._cov(g, g)
            Crg = self._cov(a0 - au, g)
            A = self._solve(Crg, Cgg, ridge)
            A[0] = 0.0
            self.A[j] = A
            ad = au + np.einsum("kab,bnk->ank", A[self.bin.ravel()], g.reshape(g.shape[0], -1, L * L)).reshape(au.shape)
            n = a0.shape[1] * L**4
            self.loss[j] = [np.sum(np.abs(au - a0) ** 2) / n, np.sum(np.abs(ad - a0) ** 2) / n]

    @staticmethod
    def _pin(u, mz):
        """Fix the uniform (k=0) mode to mz * z: the single-sample posterior of the magnetization."""
        u = u - u.mean(axis=(-2, -1), keepdims=True)
        u[2] += mz
        return u

    def _features(self, v):
        """Equivariant local vector fields: odd (v, v^) and even under S -> -S (v^_z v^, z v^_z^2)."""
        vn = v / np.sqrt((v * v).sum(0) + 1e-3)
        ez = np.zeros_like(v); ez[2] = vn[2] ** 2
        return [v, vn, vn[2] * vn, ez]

    def _cov(self, a, b):
        """Re sum_{k in band} a b^dagger -> (nb, na, nb_)."""
        out = np.zeros((self.nb, a.shape[0], b.shape[0]))
        idx = self.bin.ravel()
        for i in range(a.shape[0]):
            for j in range(b.shape[0]):
                w = np.real(a[i] * np.conj(b[j])).sum(0).ravel()
                out[:, i, j] = np.bincount(idx, weights=w, minlength=self.nb)
        return out

    @staticmethod
    def _solve(Cab, Cbb, ridge):
        n = Cbb.shape[-1]
        tr = np.trace(Cbb, axis1=1, axis2=2)[:, None, None] / n
        G = Cbb + ridge * np.maximum(tr, 1e-30) * np.eye(n)
        return np.linalg.solve(G.transpose(0, 2, 1), Cab.transpose(0, 2, 1)).transpose(0, 2, 1)

    def _coef(self, sigma):
        ls = np.log(self.sigmas)[::-1]
        x = np.clip(np.log(sigma), ls[0], ls[-1])
        j = int(np.clip(np.searchsorted(ls, x) - 1, 0, len(ls) - 2))
        t = (x - ls[j]) / (ls[j + 1] - ls[j])
        jj, jj1 = len(ls) - 1 - j, len(ls) - 2 - j
        lerp = lambda a: (1 - t) * a[jj] + t * a[jj1]
        return lerp(self.W), lerp(self.A), lerp(self.urms)

    def _interp(self, M, kq):
        """M: (nb, p, q) -> (L', L', p, q) linear interpolation in |k|."""
        k0 = np.clip(np.floor(kq).astype(int), 0, self.nb - 2)
        t = np.clip(kq - k0, 0, 1)[..., None, None]
        out = (1 - t) * M[k0] + t * M[k0 + 1]
        out[kq > self.nb - 1] = 0.0
        return out

    def denoise(self, x, sigma, scale=1.0, mz=None, bas=None):
        """x: (3, n, L', L')."""
        Lp = x.shape[-1]
        bas = bas or _basis(Lp)
        kq = bas[0] * (self.L / Lp) * scale
        W, A, urms = self._coef(sigma / scale)
        Wk, Ak = self._interp(W, kq), self._interp(A, kq)
        ax = to_basis(x, bas)
        mz = self.m0 if mz is None else mz
        au = np.einsum("xyab,bnxy->anxy", Wk, ax)
        u = self._pin(from_basis(au, bas), mz)
        au = to_basis(u, bas)
        g = np.concatenate([to_basis(f, bas) for f in self._features(u / urms)])
        ad = au + np.einsum("xyab,bnxy->anxy", Ak, g)
        return self._pin(from_basis(ad, bas), mz)

    def sample(self, n=1, L=None, steps=40, eta=1.0, scale=1.0, mz=None, seed=0, normalize=True):
        L = L or self.L
        rng = np.random.default_rng(seed)
        sig = np.geomspace(self.sigmas[0] * scale, self.sigmas[-1] * scale, steps + 1)
        bas = _basis(L)
        x = sig[0] * rng.standard_normal((3, n, L, L))
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]
            D = self.denoise(x, s, scale=scale, mz=mz, bas=bas)
            d = (x - D) / s
            s_up = eta * np.sqrt(max(s2**2 * (s**2 - s2**2) / s**2, 0.0))
            s_dn = np.sqrt(max(s2**2 - s_up**2, 0.0))
            x = x + d * (s_dn - s) + s_up * rng.standard_normal(x.shape)
        D = self.denoise(x, sig[-1], scale=scale, mz=mz, bas=bas)
        norm = np.sqrt((D * D).sum(0))
        return (D / norm if normalize else D), norm
