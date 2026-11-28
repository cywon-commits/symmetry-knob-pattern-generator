"""Escape threshold of the frozen planar (S^1-like) quench state: D_c = lambda_max(e(x) - L)/2 over all defects."""
import numpy as np, glob, json
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from scipy.sparse.linalg import LinearOperator, eigsh
from vec import ring_op
K, P, CAP = 0.19, 16.0, 10.0
out = {}
for f in sorted(glob.glob("out/ep_D3*_T0*_t12800.npy") + glob.glob("out/ep_D0.3_T0*_t12800.npy")):
    m = np.load(f).astype(float)
    if m.ndim == 4: m = m[0]
    L = m.shape[-1]
    KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij"); Lk = ring_op(KX, KY, P, K, CAP)
    e = sum(c * irfft2(Lk * rfft2(c), s=(L, L)) for c in m[:2])
    H = LinearOperator((L*L, L*L), matvec=lambda z: (e * z.reshape(L, L) - irfft2(Lk * rfft2(z.reshape(L, L)), s=(L, L))).ravel(), dtype=float)
    lam, vec = eigsh(H, k=3, which="LA", tol=1e-5)
    v = vec[:, -1].reshape(L, L) ** 2
    print(f, "mz2", (m[2]**2).mean(), "max e", e.max().round(3), "lambda_max", lam.round(4), "-> D_c =", (lam.max()/2).round(4), "localisation (IPR*L^2)", (v**2).sum()*L*L)
    out[f] = dict(max_e=float(e.max()), Dc=float(lam.max()/2))
json.dump(out, open("out/agcore.json", "w"))
