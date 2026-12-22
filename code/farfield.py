"""Is the early opening of a bound b = 2 core (to ~ L/10) caused by the far field of the initial condition?
Stripe phase elasticity of the ring operator: L(q) = K (2 q_x/Q + q_y^2/Q^2)^2 -> smectic with penetration length lam = 1/(2Q).
Equilibrium (linear) strain of dislocations with density rho(q) = 2 pi sum_i s_i exp(-i q r_i):
   w_x = i rho lam^2 q_y^3/(q_x^2 + lam^2 q_y^4),  w_y = -i rho q_x/(q_x^2 + lam^2 q_y^4)
The usual initial phase (sum of arctan) is the ISOTROPIC solution w = i rho (q_y, -q_x)/q^2.  The single-valued correction is
   dphi(q) = rho q_x q_y (lam^2 q_y^2 - 1)/((q_x^2 + lam^2 q_y^4) q^2)
init 'iso' = arctan sum;  init 'smectic' = arctan sum + dphi.  Bound core: two same-sign b = 1 at distance d along the stripes (y),
opposite pair L/2 away in x.  Hard-spin S^2 helix, P = 16, K = 0.19, cap = 10, easy-plane D, T = 0.
Output: out/short4/farfield.json"""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
P, K, CAP, DT = 16.0, 0.19, 10.0, 0.4; Q = 2*np.pi/P; LAM = 1/(2*Q)

def cores_pair(L, d):
    cx, cy = L/4 + .5, L/2 + .5
    return [(cx, cy - d/2, 1), (cx, cy + d/2, 1), (cx + L/2, cy - d/2, -1), (cx + L/2, cy + d/2, -1)]

def phase(L, cores, kind, M=3):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij"); th = Q*x
    for X, Y, s in cores:
        for i in range(-M, M + 1):
            for j in range(-M, M + 1): th += s*np.arctan2(y - Y - j*L, x - X - i*L)
    if kind == "smectic":
        k = 2*np.pi*np.fft.fftfreq(L); qx, qy = np.meshgrid(k, k, indexing="ij"); q2 = qx*qx + qy*qy
        rho = sum(2*np.pi*s*np.exp(-1j*(qx*X + qy*Y)) for X, Y, s in cores)
        den = (qx*qx + LAM**2*qy**4)*q2; den[den == 0] = np.inf
        th = th + np.real(np.fft.ifft2(rho*qx*qy*(LAM**2*qy*qy - 1)/den))
    return th

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    return [(int(i), int(j), int(n[i, j])) for i, j in zip(*np.nonzero(n))]

def core_size(v, L, rcut=9.5):
    """remove +- pairs closer than rcut (tilted patches), then distance of the two + vortices (None if not exactly two)."""
    v = list(v); dist = lambda a, b: np.hypot((a[0]-b[0]+L/2) % L - L/2, (a[1]-b[1]+L/2) % L - L/2)
    while True:
        best = None
        for i, a in enumerate(v):
            for j, b in enumerate(v):
                if a[2] > 0 > b[2]:
                    r = dist(a, b)
                    if r < rcut and (best is None or r < best[0]): best = (r, i, j)
        if best is None: break
        v = [c for k_, c in enumerate(v) if k_ not in best[1:]]
    out = []
    for s in (1, -1):
        p = [c for c in v if c[2] == s]; out.append(float(dist(p[0], p[1])) if len(p) == 2 else None)
    return out, len(v)

def run(job):
    L, d, D, kind, tmax, every = job
    kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(L); KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Lk = ring_op(KX, KY, P, K, CAP); den = 1 + DT*Lk; denz = den + DT*2*D
    th = phase(L, cores_pair(L, d), kind); m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(1000).standard_normal(m.shape); m /= np.sqrt((m*m).sum(0))
    E = lambda m: sum(float((c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L))).sum())/2 for c in m)
    rec = [dict(t=0, E=E(m), d=core_size(vortices(m), L)[0])]; t = 0
    while t < tmax:
        for _ in range(every):
            F = np.fft.rfft2(m, axes=(-2, -1)); F[0] /= den; F[1] /= den; F[2] /= denz
            m = np.fft.irfft2(F, s=(L, L), axes=(-2, -1)); m /= np.sqrt((m*m).sum(0))
        t += every; cs, nv = core_size(vortices(m), L)
        rec.append(dict(t=t, E=E(m), d=cs, nv=nv, mz2=float((m[2]**2).mean())))
    return dict(L=L, d0=d, D=D, kind=kind, rec=rec)
