"""O(n)-equivariant symmetry-restricted diffusion model for n-component fields (n = 1 scalar, 2: S^1 / C, 3: S^2),
trained on ONE sample by denoising score matching (linear least squares per radial band and noise level).

Symmetries built in: translations, lattice-independent rotations/reflections of space (radial filters),
and internal O(n) acting on the components independently of space (no spin-orbit coupling):
  D(x) = u + sum_p A_p(|k|) FT[g_p(u/rms)],   u = W(|k|) x   (same W, A_p for every component)
  g_p(v) in { v|v|^2,  v * (G_w * |v|^2),  v/|v| }   -- each transforms as a vector under O(n).
"""
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy import ndimage as ndi


class ONDenoiser:
    def __init__(self, x0, sig_max=30.0, sig_min=0.01, nlev=40, nreal=6, ridge=1e-3, seed=0, width=8.0):
        """x0: (n, L, L), normalised so that <|x0|^2> = 1."""
        self.n, self.L = x0.shape[0], x0.shape[-1]
        L = self.L
        self.width = width
        self.sigmas = np.geomspace(sig_max, sig_min, nlev)
        kx = fftfreq(L) * L
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        self.bin = np.rint(np.sqrt(KX**2 + KY**2)).astype(int)
        self.nb = self.bin.max() + 2
        self.nf = 3
        rng = np.random.default_rng(seed)
        f0 = fft2(x0)
        self.W = np.zeros((nlev, self.nb)); self.A = np.zeros((nlev, self.nf, self.nb)); self.urms = np.zeros(nlev)
        self.loss = np.zeros((nlev, 2))
        for j, s in enumerate(self.sigmas):
            num = np.zeros(self.nb); den = np.zeros(self.nb)
            G = np.zeros((self.nb, self.nf, self.nf)); b = np.zeros((self.nb, self.nf))
            l1 = l2 = 0.0
            reals = [x0 + s * rng.standard_normal(x0.shape) for _ in range(nreal)]
            for x in reals:
                fx = fft2(x)
                num += self._bs((f0 * np.conj(fx)).real); den += self._bs(np.abs(fx) ** 2)
            W = num / np.maximum(den, 1e-30); self.W[j] = W
            us = []
            for x in reals:
                us.append(np.real(ifft2(fft2(x) * W[self.bin])))
            self.urms[j] = np.sqrt(np.mean([np.mean((u**2).sum(0)) for u in us]))
            for u in us:
                fu = fft2(u)
                feats = [fft2(g) for g in self._features(u / self.urms[j])]
                r = f0 - fu
                for a in range(self.nf):
                    b[:, a] += self._bs((r * np.conj(feats[a])).real)
                    for c in range(a, self.nf):
                        G[:, a, c] += self._bs((feats[a] * np.conj(feats[c])).real)
            for a in range(self.nf):
                for c in range(a): G[:, a, c] = G[:, c, a]
            tr = np.trace(G, axis1=1, axis2=2)[:, None, None] / self.nf
            A = np.linalg.solve(G + ridge * np.maximum(tr, 1e-30) * np.eye(self.nf), b[..., None])[..., 0]
            A[0] = 0.0
            self.A[j] = A.T
            # losses on the last realisation
            u = us[-1]; fu = fft2(u); feats = [fft2(g) for g in self._features(u / self.urms[j])]
            fd = fu + sum(A[self.bin][..., a] * feats[a] for a in range(self.nf))
            self.loss[j] = [np.mean(np.abs(fu - f0) ** 2) / L**2, np.mean(np.abs(fd - f0) ** 2) / L**2]

    def _bs(self, a):
        a = a.sum(0) if a.ndim == 3 else a
        return np.bincount(self.bin.ravel(), weights=a.ravel(), minlength=self.nb)

    def _features(self, v):
        a2 = (v * v).sum(0)
        loc = ndi.gaussian_filter(a2, self.width, mode="wrap")
        return [v * a2, v * loc, v / np.sqrt(a2 + 1e-3)]

    def _coef(self, sigma):
        ls = np.log(self.sigmas)[::-1]
        x = np.clip(np.log(sigma), ls[0], ls[-1])
        j = int(np.clip(np.searchsorted(ls, x) - 1, 0, len(ls) - 2))
        t = (x - ls[j]) / (ls[j + 1] - ls[j]); jj, jj1 = len(ls) - 1 - j, len(ls) - 2 - j
        lerp = lambda a: (1 - t) * a[jj] + t * a[jj1]
        return lerp(self.W), lerp(self.A), lerp(self.urms)

    def denoise(self, x, sigma):
        W, A, urms = self._coef(sigma)
        u = np.real(ifft2(fft2(x) * W[self.bin]))
        out = fft2(u)
        for a, g in enumerate(self._features(u / urms)):
            out = out + A[a][self.bin] * fft2(g)
        return np.real(ifft2(out))

    def sample(self, steps=40, eta=1.0, seed=0):
        rng = np.random.default_rng(seed)
        sig = np.geomspace(self.sigmas[0], self.sigmas[-1], steps + 1)
        x = sig[0] * rng.standard_normal((self.n, self.L, self.L))
        for i in range(steps):
            s, s2 = sig[i], sig[i + 1]
            D = self.denoise(x, s); d = (x - D) / s
            s_up = eta * np.sqrt(max(s2**2 * (s**2 - s2**2) / s**2, 0.0)); s_dn = np.sqrt(max(s2**2 - s_up**2, 0.0))
            x = x + d * (s_dn - s) + s_up * rng.standard_normal(x.shape)
        return self.denoise(x, sig[-1])
