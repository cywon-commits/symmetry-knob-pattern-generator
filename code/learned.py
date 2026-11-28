"""Symmetry-restricted diffusion model trained on ONE sample.

Denoiser D(x, sigma) = sum_p A_p(|k|; sigma) * FT[ g_p(u) ],   u = W(|k|; sigma) * x
  - W, A_p: isotropic radial filters  -> translation + rotation equivariant
  - g_p(u) = u, u^3, u^5 (odd)        -> Z2 equivariant
Fitted by denoising score matching (linear least squares per radial band and noise level).
Knobs applied WITHOUT retraining:
  scale s : k -> s k, sigma -> sigma / s        (dilation covariance in 2D)
  c       : g_p(u) -> g_p(u + c * rms_u)        (Z2-breaking deformation, locality assumption)
  steps / eta : sampler schedule
"""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq


class RadialDenoiser:
    def __init__(self, x0, sig_max=50.0, sig_min=0.02, nlev=40, nreal=6, powers=(1, 3, 5),
                 ridge=1e-3, seed=0, widths=()):
        self.widths = widths
        self.L = L = x0.shape[-1]
        self.powers = powers
        self.sigmas = np.geomspace(sig_max, sig_min, nlev)
        kx = fftfreq(L) * L
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        self.kr = np.sqrt(KX**2 + KY**2)                    # in units of 2 pi / L
        self.nb = int(self.kr.max()) + 2
        self.bin = np.rint(self.kr).astype(int)
        rng = np.random.default_rng(seed)
        x0s = np.atleast_3d(x0.T).T if x0.ndim == 2 else x0   # (n, L, L)
        f0 = fft2(x0s)
        self.W = np.zeros((nlev, self.nb))
        self.A = np.zeros((nlev, len(powers) + len(widths), self.nb))
        self.urms = np.zeros(nlev)
        self.loss = np.zeros((nlev, 2))
        cnt = np.bincount(self.bin.ravel(), minlength=self.nb)
        for j, s in enumerate(self.sigmas):
            xs = np.concatenate([x0s + s * rng.standard_normal(x0s.shape) for _ in range(nreal)])
            f0r = np.concatenate([f0] * nreal)
            fx = fft2(xs)
            # stage 1: radial Wiener filter
            num = self._bsum(np.real(f0r * np.conj(fx)))
            den = self._bsum(np.abs(fx) ** 2)
            W = num / np.maximum(den, 1e-30)
            self.W[j] = W
            u = np.real(ifft2(fx * W[self.bin]))
            self.urms[j] = max(u.std(), 1e-12)
            # stage 2: per-band regression of x0 on odd powers of u
            fu = fft2(u)
            feats = [fft2(g) for g in self._features(u / self.urms[j], 0.0)]
            P = len(feats)
            G = np.zeros((self.nb, P, P))
            b = np.zeros((self.nb, P))
            for a in range(P):
                b[:, a] = self._bsum(np.real((f0r - fu) * np.conj(feats[a])))
                for c in range(a, P):
                    G[:, a, c] = G[:, c, a] = self._bsum(np.real(feats[a] * np.conj(feats[c])))
            tr = np.trace(G, axis1=1, axis2=2)[:, None, None] / P
            G = G + ridge * np.maximum(tr, 1e-30) * np.eye(P)
            A = np.linalg.solve(G, b[..., None])[..., 0]          # (nb, P)
            self.A[j] = A.T
            # losses (per pixel): linear-only vs full
            d1 = fu - f0r
            d2 = fu + sum(A[self.bin][..., a] * feats[a] for a in range(P)) - f0r
            self.loss[j] = [np.mean(np.abs(d1) ** 2) / L**2, np.mean(np.abs(d2) ** 2) / L**2]

    def _features(self, u, c, scale=1.0):
        """Odd (Z2-equivariant), rotation-invariant local features of v = u + c."""
        from scipy import ndimage as ndi
        v = u + c
        out = [v**p for p in self.powers]
        for w in self.widths:
            loc = ndi.gaussian_filter(v * v, (0, w * scale, w * scale), mode="wrap")
            out.append(v * loc)
        return out

    def _bsum(self, a):
        return sum(np.bincount(self.bin.ravel(), weights=ai.ravel(), minlength=self.nb) for ai in a)

    def _coef(self, sigma):
        """Interpolate filters in log sigma."""
        ls = np.log(self.sigmas)[::-1]
        x = np.clip(np.log(sigma), ls[0], ls[-1])
        j = np.clip(np.searchsorted(ls, x) - 1, 0, len(ls) - 2)
        t = (x - ls[j]) / (ls[j + 1] - ls[j])
        jj, jj1 = len(ls) - 1 - j, len(ls) - 2 - j           # back to descending index
        lerp = lambda a: (1 - t) * a[jj] + t * a[jj1]
        return lerp(self.W), lerp(self.A), lerp(self.urms)

    def _nematic(self, D, gamma, R, period):
        """Self-alignment guidance: -gamma div( M grad D ) / Q^2, M = traceless director tensor
        of D itself averaged over range R (R=None: whole sample). Rotation-invariant energy
        -(gamma/2) grad D . M_R[D] . grad D ; R is the range over which orientation is committed."""
        from scipy import ndimage as ndi
        Lp = D.shape[-1]
        k1 = 2 * np.pi * fftfreq(Lp)
        KX, KY = np.meshgrid(k1, k1, indexing="ij")
        fD = fft2(D)
        gx = np.real(ifft2(1j * KX * fD)); gy = np.real(ifft2(1j * KY * fD))
        a, b, tr = gx * gx - gy * gy, 2 * gx * gy, gx * gx + gy * gy
        if R is None:
            sm = lambda q: q.mean(axis=(-2, -1), keepdims=True) * np.ones_like(q)
        else:
            sm = lambda q: ndi.gaussian_filter(q, (0, R, R), mode="wrap")
        a, b, tr = sm(a), sm(b), np.maximum(sm(tr), 1e-30)
        m11, m12 = 0.5 * a / tr, 0.5 * b / tr              # M = [[m11, m12],[m12,-m11]]
        jx, jy = m11 * gx + m12 * gy, m12 * gx - m11 * gy
        div = np.real(ifft2(1j * KX * fft2(jx) + 1j * KY * fft2(jy)))
        Q = 2 * np.pi / period
        return -gamma * div / Q**2

    def denoise(self, x, sigma, scale=1.0, c=0.0, kr=None):
        """x: (n, L', L') any size L'. scale: dilation factor of the pattern (period -> scale*period)."""
        Lp = x.shape[-1]
        if kr is None:
            kx = fftfreq(Lp) * Lp
            KX, KY = np.meshgrid(kx, kx, indexing="ij")
            kr = np.sqrt(KX**2 + KY**2)
        # physical wavenumber of training grid: k = 2 pi kr_train / L ; here k = 2 pi kr / Lp
        kq = kr * (self.L / Lp) * scale                      # index into trained radial filters
        W, A, urms = self._coef(sigma / scale)
        grid = np.arange(self.nb)
        fx = fft2(x)
        Wk = np.interp(kq, grid, W, right=0.0)
        fu = fx * Wk
        u = np.real(ifft2(fu)) / urms
        out = fu
        for a, g in enumerate(self._features(u, c, scale=scale)):
            if c != 0.0:
                g = g - g.mean(axis=(-2, -1), keepdims=True)
            out = out + np.interp(kq, grid, A[a], right=0.0) * fft2(g)
        return np.real(ifft2(out))

    def sample(self, n=1, L=None, steps=40, eta=1.0, scale=1.0, c=0.0, seed=0,
               sig_max=None, sig_min=None, return_traj=False, nem=None, period=16.0):
        L = L or self.L
        rng = np.random.default_rng(seed)
        smax = (sig_max or self.sigmas[0]) * scale
        smin = (sig_min or self.sigmas[-1]) * scale
        sig = np.geomspace(smax, smin, steps + 1)
        kx = fftfreq(L) * L
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        kr = np.sqrt(KX**2 + KY**2)
        x = sig[0] * rng.standard_normal((n, L, L))
        traj = []
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]
            D = self.denoise(x, s, scale=scale, c=c, kr=kr)
            if nem is not None:
                D = D + self._nematic(D, nem[0], None if nem[1] is None else nem[1] * scale,
                                      period * scale)
            d = (x - D) / s
            s_up = eta * np.sqrt(max(s2**2 * (s**2 - s2**2) / s**2, 0.0))
            s_dn = np.sqrt(max(s2**2 - s_up**2, 0.0))
            x = x + d * (s_dn - s) + s_up * rng.standard_normal(x.shape)
            if return_traj:
                traj.append(D.copy())
        out = self.denoise(x, sig[-1], scale=scale, c=c, kr=kr)
        return (out, traj) if return_traj else out
