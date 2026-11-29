"""Clean Klein-class tests in a larger Neumann box (192^2), field built in the DIRECT chart (no seam on the right axis).
Right of the tip (x > X0): Theta = Q(y - y0) + sum_i c_i phi_i   (standard arctan2: branch cuts run to the left)
Left  of the tip (x < X0): Theta = Q r + sign(y - y0) sum_i c_i phi_i
The two pieces agree on x = X0 (cos is even); on the left axis sum c_i phi_i = 0 (mod 2pi) for a mirror pair and for a
single dislocation on the axis, so the only defect-free mismatch is a weak slope kink there.
E1 pure tip.  E2 mirror pair, same sign straight across (c = +1, +1).  E3 same pair, straight stripes (no tip).
E4/E5 a single dislocation on the axis in front of the tip, c = +1 / -1.
Klein prediction: E2 -> bare tip of the SAME type (b a^2 ~ b); E4/E5 -> tip of the OTHER type (b a ~ b a^-1, not ~ b):
the finger colour at the core flips.  E3: the pair cannot annihilate (leaves only through the wall)."""
import numpy as np, json
from scipy.fft import dctn, idctn
from scipy import ndimage as ndi
from vec import ring_op
L, P = 192, 16.0; Q = 2*np.pi/P; X0, Y0 = 64.0, 96.0
x, y = np.meshgrid(np.arange(L) + .5, np.arange(L) + .5, indexing="ij")
k = np.pi*np.arange(L)/L; KX, KY = np.meshgrid(k, k, indexing="ij")
zc = lambda v: int((np.sign(v[1:]) != np.sign(v[:-1])).sum())

def field(cores, tip=True):
    S = sum(c*np.arctan2(y - yc, x - xc) for (xc, yc, c) in cores) if cores else 0*x
    if not tip: return Q*(y - Y0) + S
    right = Q*(y - Y0) + S
    left = Q*np.hypot(x - X0, y - Y0) + np.sign(y - Y0)*S
    return np.where(x < X0, left, right)

def cores_of(psi):
    g0, g1 = np.gradient(psi); A2 = psi**2 + (g0**2 + g1**2)/Q**2
    lab, n = ndi.label(ndi.gaussian_filter(A2, 1.5) < 0.5*np.median(A2))
    pos = ndi.center_of_mass(lab > 0, lab, range(1, n + 1)) if n else []
    return [[round(p[0], 1), round(p[1], 1)] for p in pos if 10 < p[0] < L - 10 and 10 < p[1] < L - 10]

def tip_state(psi):
    """axis profile: x of the finger end (last sign change of psi along the axis going left) and the colour there."""
    j = int(Y0); prof = psi[:, j]
    return dict(core_val=round(float(psi[int(X0) - 4:int(X0) + 12, j - 1:j + 1].mean()), 2), axis_sign_right=int(np.sign(prof[150])))

def run(cores, tip=True, eps=0.3, steps=(0, 50, 100, 200, 400, 1000, 3000, 10000, 30000), dt=0.4, tag=""):
    th = field(cores, tip); psi = np.sqrt(4*eps/3)*np.cos(th)
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t): psi = I(D(psi - dt*psi**3)/den)
        t = s; snaps[s] = psi.copy()
        out.append(dict(step=s, c_left=zc(psi[int(X0) + 8, 10:-10]), c_mid=zc(psi[int(X0) + 48, 10:-10]),
                        c_right=zc(psi[L - 20, 10:-10]), cores=cores_of(psi), **tip_state(psi)))
    if tag: np.save(f"out/k2_{tag}.npy", psi.astype(np.float32))
    return out, snaps

XD, H = X0 + 2*P, 1.25*P
CASES = {"E1_pure": ([], True), "E2_pair_tip": ([(XD, Y0 + H, 1), (XD, Y0 - H, 1)], True),
         "E3_pair_notip": ([(XD, Y0 + H, 1), (XD, Y0 - H, 1)], False),
         "E4_single_plus": ([(XD, Y0, 1)], True), "E5_single_minus": ([(XD, Y0, -1)], True)}
if __name__ == "__main__":
    res = {}
    for name, (cores, tip) in CASES.items():
        o, _ = run(cores, tip, tag=name); res[name] = o
        print(name); [print("   ", r) for r in o]
    json.dump(res, open("out/klein2.json", "w"), indent=1)

def field_rightcut(xc, c):
    """single dislocation on the axis with its branch cut to the RIGHT: phi = 0 on the left axis, so the tip keeps its white core."""
    S = c*np.arctan2(-(y - Y0), -(x - xc))
    right = Q*(y - Y0) + S; left = Q*np.hypot(x - X0, y - Y0) + np.sign(y - Y0)*S
    return np.where(x < X0, left, right)

def run_field(th, eps=0.3, steps=(0, 100, 300, 1000, 3000, 10000, 30000), dt=0.4, T=0.0, seed=0):
    psi = np.sqrt(4*eps/3)*np.cos(th); rng = np.random.default_rng(seed)
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t):
            r = psi - dt*psi**3
            if T: r = r + np.sqrt(2*T*dt)*rng.standard_normal(psi.shape)
            psi = I(D(r)/den)
        t = s; snaps[s] = psi.copy()
        out.append(dict(step=s, cores=cores_of(psi), **tip_state(psi)))
    return out, snaps
