"""Single-snapshot fingerprint of the class index nu.
Walls: low coherence of the normalised spin-current tensor J_{i mu} = (m x d_mu m)_i.
kappa = excess attachment of half-disclinations to walls:  (A - A_rand) / (1 - A_rand)
  A      = fraction of +-1/2 director disclinations with a wall site within P/2
  A_rand = same fraction for uniformly random points
Omega = rho_wall * xi_nem (wall length per correlation length; dimensionless)."""
import numpy as np
from numpy.fft import fft2, ifft2
from scipy import ndimage as ndi
from vec import _grad, structure, winding, corr_length

def spin_current(m):
    """m: (n, L, L) unit field -> list of tensor components (flattened i, mu)."""
    n = m.shape[0]
    g = [_grad(m[a]) for a in range(n)]            # g[a] = (dx m_a, dy m_a)
    comps = []
    for mu in (0, 1):
        if n == 2:
            comps.append(m[0] * g[1][mu] - m[1] * g[0][mu])
        else:
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                comps.append(m[j] * g[k][mu] - m[k] * g[j][mu])
    return comps

def wall_mask(m, w=2.0, thr=0.5):
    comps = spin_current(m)
    norm = np.sqrt(sum(c * c for c in comps)) + 1e-12
    c = np.sqrt(sum(ndi.gaussian_filter(ci / norm, w, mode="wrap") ** 2 for ci in comps))
    return c < thr, c

def half_disclinations(m, P):
    step = int(P // 4)
    psi, _ = structure(m, P)
    a2 = np.angle(psi)[::step, ::step]
    w = np.rint(winding(a2)) / 2
    idx = np.argwhere(np.abs(w) == 0.5)
    return (idx * step + step // 2) % m.shape[-1]

def disk_dilate(mask, R):
    L = mask.shape[-1]
    x = np.fft.fftfreq(L) * L
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = (X**2 + Y**2 <= R * R).astype(float)
    return np.real(ifft2(fft2(mask.astype(float)) * fft2(k))) > 0.5

def fingerprint(m, P):
    L = m.shape[-1]
    W, c = wall_mask(m)
    near = disk_dilate(W, P / 2)
    pos = half_disclinations(m, P)
    A = float(near[pos[:, 0], pos[:, 1]].mean()) if len(pos) else np.nan
    Ar = float(near.mean())
    kappa = (A - Ar) / (1 - Ar) if len(pos) and Ar < 1 else np.nan
    rho_wall = W.sum() / 2.7 / P / (L / P) ** 2
    psi, _ = structure(m, P)
    xi, _ = corr_length(psi, P)
    return dict(n_half=len(pos), A=A, A_rand=Ar, kappa=kappa, rho_wall=float(rho_wall), xi=xi, Omega=float(rho_wall * xi))


def _label_wrap(mask):
    """Connected components with periodic boundaries; returns labels and per-label pixel counts and extents."""
    lab, n = ndi.label(mask)
    if n == 0:
        return lab, np.zeros(1)
    parent = np.arange(n + 1)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for u, v in zip(a, b):
            if u and v:
                ru, rv = find(u), find(v)
                if ru != rv: parent[ru] = rv
    roots = np.array([find(i) for i in range(n + 1)]); roots[0] = 0
    lab = roots[lab]
    size = np.bincount(lab.ravel(), minlength=n + 1).astype(float); size[0] = 0
    return lab, size


def fingerprint_line(m, P, min_len=1.0):
    """kappa with walls = low-coherence components whose length (area / width 2.7) >= min_len periods."""
    L = m.shape[-1]
    W, c = wall_mask(m)
    lab, size = _label_wrap(W)
    long_ids = np.where(size / 2.7 >= min_len * P)[0]
    Wl = np.isin(lab, long_ids) & W
    near = disk_dilate(Wl, P / 2)
    pos = half_disclinations(m, P)
    A = float(near[pos[:, 0], pos[:, 1]].mean()) if len(pos) else np.nan
    Ar = float(near.mean())
    kappa = (A - Ar) / (1 - Ar) if len(pos) and Ar < 1 else np.nan
    rho_wall = Wl.sum() / 2.7 / P / (L / P) ** 2
    psi, _ = structure(m, P)
    xi, _ = corr_length(psi, P)
    return dict(n_half=len(pos), A=A, A_rand=Ar, kappa=kappa, rho_wall=float(rho_wall), xi=xi, Omega=float(rho_wall * xi))


def wall_parity(m, P, fracs=(0.25, 0.32, 0.4), min_len=1.0, rmin=0.3, min_sep=0.8):
    """Topological test separating nu-walls from pi_0 domain walls.
    Around each +-1/2 disclination draw circles of radius f * d_nn (d_nn: distance to the nearest other
    disclination, so no other end point is enclosed; radius >= rmin*P). The number of times the circle crosses
    the line-like wall mask is odd iff an odd number of walls END inside it. nu-walls end at disclinations
    (odd); closed pi_0 domain walls never end (even). Returns the fraction of odd parities (majority vote)."""
    from scipy.spatial import cKDTree
    L = m.shape[-1]
    W, c = wall_mask(m)
    lab, size = _label_wrap(W)
    long_ids = np.where(size / 2.7 >= min_len * P)[0]
    Wl = np.isin(lab, long_ids) & W
    pos = half_disclinations(m, P)
    if len(pos) < 2:
        return float("nan"), 0
    d, _ = cKDTree(pos, boxsize=L).query(pos, k=2); dnn = d[:, 1]
    odd = []
    for (i, j), dn in zip(pos, dnn):
        if dn < min_sep * P:
            continue
        votes = []
        for f in fracs:
            R = max(f * dn, rmin * P)
            n = max(64, int(4 * np.pi * R))
            th = np.linspace(0, 2 * np.pi, n, endpoint=False)
            xi = np.rint(i + R * np.cos(th)).astype(int) % L
            yj = np.rint(j + R * np.sin(th)).astype(int) % L
            s_ = Wl[xi, yj].astype(int)
            votes.append((np.abs(np.diff(np.concatenate([s_, s_[:1]]))).sum() // 2) % 2)
        odd.append(np.mean(votes) > 0.5)
    return (float(np.mean(odd)) if odd else float("nan")), len(odd)


def flip_parity(m, P, fracs=(0.25, 0.32, 0.4), rmin=0.3, min_sep=0.8, w=2.0):
    """Holonomy version of the wall test: along a circle around each +-1/2 disclination count sign reversals of
    the smoothed spin-current tensor J (consecutive samples with J.J' < 0). Odd count <=> the polar structure
    does not close (nu = 1 wall ends inside); closed pi_0 walls give even counts. Returns fraction odd."""
    from scipy.spatial import cKDTree
    L = m.shape[-1]
    comps = [ndi.gaussian_filter(c_, w, mode="wrap") for c_ in spin_current(m)]
    pos = half_disclinations(m, P)
    if len(pos) < 2:
        return float("nan"), 0
    d, _ = cKDTree(pos, boxsize=L).query(pos, k=2); dnn = d[:, 1]
    odd = []
    for (i, j), dn in zip(pos, dnn):
        if dn < min_sep * P:
            continue
        votes = []
        for f in fracs:
            R = max(f * dn, rmin * P); n = max(128, int(8 * np.pi * R))
            th = np.linspace(0, 2 * np.pi, n, endpoint=False)
            x = (i + R * np.cos(th)) % L; y = (j + R * np.sin(th)) % L
            Js = np.stack([ndi.map_coordinates(c_, [x, y], order=1, mode="grid-wrap") for c_ in comps])
            dots = (Js * np.roll(Js, -1, axis=1)).sum(0)
            votes.append(int((dots < 0).sum()) % 2)
        odd.append(np.mean(votes) > 0.5)
    return (float(np.mean(odd)) if odd else float("nan")), len(odd)


def flip_parity_sc(m, P, radii=(0.4, 0.55, 0.7, 0.85, 1.0), w=2.0, step=4):
    """Self-consistent holonomy test. Candidate centres: coarse-grid half-disclinations. For each centre and radius,
    keep the circle only if the director (structure-tensor angle, period/2 smoothing) winds by exactly +-1/2 along
    it; on kept circles count sign reversals of the smoothed spin-current tensor J. Per centre, majority parity.
    nu = 1 -> odd (a polar wall must cross an odd number of times); nu = 0 -> even."""
    L = m.shape[-1]
    psi, _ = structure(m, P)
    comps = [ndi.gaussian_filter(c_, w, mode="wrap") for c_ in spin_current(m)]
    pos = half_disclinations(m, P)
    out = []
    for (i, j) in pos:
        votes = []
        for f in radii:
            R = f * P; n = max(128, int(8 * np.pi * R))
            th = np.linspace(0, 2 * np.pi, n, endpoint=False)
            x = (i + R * np.cos(th)) % L; y = (j + R * np.sin(th)) % L
            p2 = ndi.map_coordinates(psi.real, [x, y], order=1, mode="grid-wrap") + 1j * ndi.map_coordinates(psi.imag, [x, y], order=1, mode="grid-wrap")
            a = np.angle(p2); da = np.angle(np.exp(1j * (np.roll(a, -1) - a)))
            wd = da.sum() / (2 * np.pi) / 2
            if abs(abs(wd) - 0.5) > 0.1:
                continue
            Js = np.stack([ndi.map_coordinates(c_, [x, y], order=1, mode="grid-wrap") for c_ in comps])
            votes.append(int(((Js * np.roll(Js, -1, axis=1)).sum(0) < 0).sum()) % 2)
        if votes:
            out.append(np.mean(votes) > 0.5)
    return (float(np.mean(out)) if out else float("nan")), len(out)
