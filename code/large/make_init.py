"""Initial fields for handoff 5 (saved as .npz, key m, float32, shape (3, L, L); pass to large_unwind.py --init).
Helix theta = Q x (P = 16) with b = 1 dislocations at chosen places; the phase is summed over periodic images.
  pair: a bound b = 2 core = two same-sign b = 1 dislocations d apart along the stripes (y), and the opposite pair L/2 away in x.
        python make_init.py pair --L 256 --d 12 --out ../../out/large/init
  gas:  segregated gas: n '+' dislocations at random places in the left half, n '-' in the right half (min distance dmin
        between any two, and from the two boundaries between the halves).  Opposite signs are at least 2*dmin apart.
        python make_init.py gas --L 384 --n 12 --seed 0 --out ../../out/large/init
The core list is written next to the field as <name>.json."""
import argparse, json, os
import numpy as np
P = 16.0; Q = 2*np.pi/P

def field(L, cores, seed=0, M=3, far="iso", Ly=None, exact=False):
    """far = 'iso': sum of arctan (isotropic far field; relaxes violently and opens b = 2 cores to ~ L/10, see code/farfield.py).
    far = 'smectic': adds the single-valued correction to the equilibrium strain of stripe elasticity, lam = 1/(2Q)."""
    Ly = Ly or L; Mx, My = (M, M) if Ly == L else (max(M, int(np.ceil(M*max(L, Ly)/L))), max(M, int(np.ceil(M*max(L, Ly)/Ly))))
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(Ly, dtype=float), indexing="ij"); th = Q*x
    if exact:
        # all y images summed exactly: sum_j arctan2(y - j*Ly, x) = arg sinh(pi (x + iy)/Ly); x images converge exponentially.
        # The linear term makes the winding along y equal to +-b in the two half boxes (a multiple of 2 pi, so the field is periodic).
        bx = sum(s for X, Y, s in cores if s > 0); th = th - np.pi*bx*y/Ly
        for X, Y, s in cores:
            for i in range(-M, M + 1):
                u = np.pi*(x - X - i*L)/Ly; v = np.pi*(y - Y)/Ly; th += s*np.arctan2(np.sin(v), np.tanh(u)*np.cos(v))
    else:
      for X, Y, s in cores:
        for i in range(-Mx, Mx + 1):
            for j in range(-My, My + 1): th += s*np.arctan2(y - Y - j*Ly, x - X - i*L)
    if far == "smectic":
        lam = 1/(2*Q); qx, qy = np.meshgrid(2*np.pi*np.fft.fftfreq(L), 2*np.pi*np.fft.fftfreq(Ly), indexing="ij"); q2 = qx*qx + qy*qy
        rho = sum(2*np.pi*s*np.exp(-1j*(qx*X + qy*Y)) for X, Y, s in cores)
        den = (qx*qx + lam**2*qy**4)*q2; den[den == 0] = np.inf
        th = th + np.real(np.fft.ifft2(rho*qx*qy*(lam**2*qy*qy - 1)/den))
    m = np.zeros((3, L, Ly)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(1000 + seed).standard_normal(m.shape)
    return (m/np.sqrt((m*m).sum(0))).astype(np.float32)

def cores_pair(L, d, Ly=None):
    cx, cy = L/4 + .5, (Ly or L)/2 + .5
    return [(cx, cy - d/2, 1), (cx, cy + d/2, 1), (cx + L/2, cy - d/2, -1), (cx + L/2, cy + d/2, -1)]

def cores_gas(L, n, dmin, seed):
    rng = np.random.default_rng(seed); out = []
    for s, x0 in ((1, 0.0), (-1, L/2)):
        pts = []
        while len(pts) < n:
            p = (x0 + dmin + rng.random()*(L/2 - 2*dmin), rng.random()*L)
            if all(np.hypot(p[0] - q[0], (p[1] - q[1] + L/2) % L - L/2) >= dmin for q in pts): pts.append(p)
        out += [(float(px) + .5, float(py) + .5, s) for px, py in pts]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("pair", "gas")); ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--d", type=float, default=12.0); ap.add_argument("--n", type=int, default=12); ap.add_argument("--dmin", type=float, default=40.0)
    ap.add_argument("--far", choices=("iso", "smectic"), default="iso", help="far field of the initial phase (default iso = handoff 5 fields)")
    ap.add_argument("--Ly", type=int, default=0, help="pair only: box size along the stripes (axis 1), 0 = L.  The field has shape (3, L, Ly); the opposite core stays L/2 away along Q")
    ap.add_argument("--jitter", type=float, default=0.0, help="pair only: shift every core by a uniform random (dx, dy), each within +- JITTER*sqrt(L), minus the mean shift of its sign (seeded by --seed); '_j<JITTER>' is added to the name; also switches to the exact periodic image sum")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="../../out/large/init"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert not a.Ly or a.kind == "pair"
    cores = cores_pair(a.L, a.d, a.Ly or None) if a.kind == "pair" else cores_gas(a.L, a.n, a.dmin, a.seed)
    if a.jitter:
        assert a.kind == "pair"
        sh = np.random.default_rng(5000 + a.seed).uniform(-1, 1, (len(cores), 2))*a.jitter*np.sqrt(a.L)
        for g in ([0, 1], [2, 3]): sh[g] -= sh[g].mean(0)      # keep both core centres: a net dipole would not fit the periodic box
        cores = [(float(X + u), float(Y + v), s) for (X, Y, s), (u, v) in zip(cores, sh)]
    name = (f"pair_L{a.L}" + (f"x{a.Ly}" if a.Ly else "") + f"_d{a.d:g}_s{a.seed}" + (f"_j{a.jitter:g}" if a.jitter else "") if a.kind == "pair" else f"gas_L{a.L}_n{a.n}_s{a.seed}") + ("_smectic" if a.far == "smectic" else "")
    np.savez_compressed(os.path.join(a.out, name + ".npz"), m=field(a.L, cores, a.seed, far=a.far, Ly=a.Ly or None, exact=a.jitter > 0))
    json.dump(dict(kind=a.kind, L=a.L, Ly=a.Ly or a.L, cores=cores), open(os.path.join(a.out, name + ".json"), "w"))
    print(os.path.join(a.out, name + ".npz"), len(cores), "cores")
