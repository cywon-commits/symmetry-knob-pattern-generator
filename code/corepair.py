"""Where does a b = 2 dislocation core stop?  Two same-sign b = 1 dislocations at distance d along the stripes (plus the opposite pair
64 lattice units away), hard-spin S^2 helix, ring operator P = 16, K = 0.19, cap = 10, easy-plane D, T = 0 relaxation, L = 128.
Recorded: energy E_ring + D sum m_z^2, theta vortices (plaquette winding), separation of each same-sign pair.
Output: out/short4/corepair.json"""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
P, K, CAP, DT = 16.0, 0.19, 10.0, 0.4; Q = 2*np.pi/P; L = 128

def init(d, D, seed=0, dxo=0.0):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij"); cx, cy = 32.5, 64.5
    cores = [(cx - dxo/2, cy - d/2, +1), (cx + dxo/2, cy + d/2, +1), (cx + 64 - dxo/2, cy - d/2, -1), (cx + 64 + dxo/2, cy + d/2, -1)]
    th = Q*x
    for X, Y, s in cores:
        for i in range(-3, 4):
            for j in range(-3, 4): th += s*np.arctan2(y - Y - j*L, x - X - i*L)
    m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(seed).standard_normal(m.shape)
    return m/np.sqrt((m*m).sum(0))

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    return [(int(i), int(j), int(n[i, j])) for i, j in zip(*np.nonzero(n))]

def pair_d(v):
    out = []
    for s in (+1, -1):
        p = [(i, j) for i, j, n in v if n == s]
        if len(p) == 2:
            a, b = p; out.append((float((a[0]-b[0]+L/2) % L - L/2), float((a[1]-b[1]+L/2) % L - L/2)))
        else: out.append(None)
    return out

def run(job):
    d, D, tmax, dxo = job
    kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(L); KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Lk = ring_op(KX, KY, P, K, CAP); den = 1 + DT*Lk; denz = den + DT*2*D
    m = init(d, D, dxo=dxo); rec = []; t = 0
    while t < tmax:
        for _ in range(2000):
            F = np.fft.rfft2(m, axes=(-2, -1)); F[0] /= den; F[1] /= den; F[2] /= denz
            m = np.fft.irfft2(F, s=(L, L), axes=(-2, -1)); m /= np.sqrt((m*m).sum(0))
        t += 2000
        E = sum(float((c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L))).sum())/2 for c in m) + D*float((m[2]**2).sum())
        v = vortices(m); rec.append(dict(t=t, E=E, nv=len(v), pairs=pair_d(v), mz2=float((m[2]**2).mean())))
        if len(rec) > 6 and abs(rec[-1]["E"] - rec[-6]["E"]) < 2e-3: break
    return dict(d0=d, D=D, dxo=dxo, rec=rec)
