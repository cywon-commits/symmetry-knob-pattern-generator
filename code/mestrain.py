"""Strain-mediated magnetoelastic coupling for the isotropic frustrated S^2 helix (no DMI, no anisotropy).
F = F_ring[m] + int [mu e_ij e_ij + (lam/2) e_kk^2] + B int e_ij m_i m_j   (i,j in {x,y}; clamped, zero mean strain; fast strain).
Equilibrium (k != 0):  u = B [ t_T/(mu k^2) + k^ (k^.t)/(M k^2) ],  t_j = i k_i s_ij,  s_ij = m_i m_j,  M = lam + 2 mu.
Spiral with plane normal n and wavevector k^ = x: only the 2Q part of s couples, gain per area
   -B^2/16 [ (1-n_x^2)^2/M + (1-n_x^2)(1-n_y^2)/mu ]   ->  n = z (spin plane = film plane) selected for every k^:
the isotropic class (S^1 x SO(3))/Z2 is reduced to the easy-plane (torus) class."""
import numpy as np, json
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from vec import ring_op, normalize
from burgers import phase, blobs, L, P, K, CAP, CORES
from scipy import ndimage as ndi
MU = 1.0; LAM = 1.0; M = LAM + 2 * MU

def setup(n):
    KX, KY = np.meshgrid(2*np.pi*fftfreq(n), 2*np.pi*rfftfreq(n), indexing="ij"); K2 = KX**2 + KY**2
    K2s = np.where(K2 > 0, K2, 1.0); return KX, KY, K2, K2s

def strain(m, B, g):
    KX, KY, K2, K2s = g; n = m.shape[-1]
    sxx, syy, sxy = rfft2(m[0]*m[0]), rfft2(m[1]*m[1]), rfft2(m[0]*m[1])
    tx = 1j*(KX*sxx + KY*sxy); ty = 1j*(KX*sxy + KY*syy)
    kt = (KX*tx + KY*ty) / K2s
    ux = B * ((tx - KX*kt)/(MU*K2s) + KX*kt/(M*K2s)); uy = B * ((ty - KY*kt)/(MU*K2s) + KY*kt/(M*K2s))
    ux[0, 0] = 0; uy[0, 0] = 0
    d = lambda F, Kc: irfft2(1j*Kc*F, s=(n, n))
    exx, eyy, exy = d(ux, KX), d(uy, KY), 0.5*(d(ux, KY) + d(uy, KX))
    E = MU*(exx**2 + eyy**2 + 2*exy**2) + 0.5*LAM*(exx + eyy)**2 + B*(exx*sx(m,0,0) + eyy*sx(m,1,1) + 2*exy*sx(m,0,1))
    return exx, eyy, exy, E

def sx(m, a, b): return m[a]*m[b]

def run(m, steps, B, dt=0.2, T=0.0, rng=None):
    n = m.shape[-1]; g = setup(n)
    den = 1 + dt * ring_op(g[0], g[1], P, K, CAP)
    for _ in range(steps):
        f = np.zeros_like(m)
        if B:
            exx, eyy, exy, _ = strain(m, B, g)
            f[0] = -2*B*(exx*m[0] + exy*m[1]); f[1] = -2*B*(exy*m[0] + eyy*m[1])
        rhs = m + dt*f
        if T > 0: rhs = rhs + np.sqrt(2*T*dt)*rng.standard_normal(m.shape)
        m = normalize(irfft2(rfft2(rhs) / den, s=(n, n)))
    return m

def plane_normal(m):
    """local spin-plane normal n ~ m x d_s m along the stripe normal; returns <n_z^2>"""
    g = setup(m.shape[-1]); KX, KY = g[0], g[1]
    d = lambda f, Kc: irfft2(1j*Kc*rfft2(f), s=f.shape)
    gx = np.stack([d(m[a], KX) for a in range(3)]); gy = np.stack([d(m[a], KY) for a in range(3)])
    cx = np.cross(m, gx, axis=0); cy = np.cross(m, gy, axis=0)
    # chirality vectors; for a spiral both are parallel to n (times q components); use the larger
    c = np.where((cx**2).sum(0) > (cy**2).sum(0), cx, cy) * np.where((cx**2).sum(0) > (cy**2).sum(0), np.sign(cx[2] + 1e-30), np.sign(cy[2] + 1e-30))
    nn = c / np.sqrt((c**2).sum(0) + 1e-30)
    return float((nn[2]**2).mean())

def ring_energy(m):
    g = setup(m.shape[-1]); Lk = ring_op(g[0], g[1], P, K, CAP)
    return (m * irfft2(Lk * rfft2(m), s=m.shape[-2:])).sum(0) / 2

def burgers(b, B, tilt=0.0, steps=(0, 2000, 8000, 30000, 60000), seed=0):
    """b-quadrupole in an in-plane helix; spin plane tilted by angle `tilt` about x so that the O(3) escape path is open."""
    rng = np.random.default_rng(seed); th, _, _ = phase(b) if b else (2*np.pi/P*np.arange(L)[:, None]*np.ones((1, L)), 0, 0)
    m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)*np.cos(tilt); m[2] = np.sin(th)*np.sin(tilt)
    m = normalize(m + 1e-3*rng.standard_normal(m.shape)); out, t = [], 0; g = setup(L)
    for s in steps:
        if s > t: m = run(m, s - t, B, dt=0.4); t = s
        e = ring_energy(m); _, _, _, Em = strain(m, B, g) if B else (0, 0, 0, np.zeros_like(e))
        nb, dmax = blobs(ndi.gaussian_filter(e, 2, mode="wrap"), 0.03)
        out.append(dict(step=s, E=float(e.sum()), Eme=float(np.sum(Em)), oop=float((m[2]**2).mean()), cores=nb, moved=dmax, nz2=plane_normal(m)))
    np.save(f"out/mes_b{b}_B{B}.npy", m.astype(np.float32))
    return out

if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    args = [(b, B) for B in (0.0, 0.2, 0.5) for b in (2, 1, 0)]
    def job(a): return dict(b=a[0], B=a[1], series=burgers(*a))
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/mestrain.json", "w"), indent=1)
    for r in res: print(r["b"], r["B"], [(o["step"], round(o["E"], 2), o["cores"], round(o["moved"], 1), round(o["Eme"], 2), round(o["oop"], 3)) for o in r["series"]])
