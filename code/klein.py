"""Non-abelian test: same-sign dislocations around a +1/2 disclination, R (Klein bottle) vs C (torus).
Neumann box (DCT), L x L, +1/2 disclination ('finger tip') at (x0, y0): stripes || x for x > x0, semicircles for x < x0.
Phase chart Theta = Q d,  d = r (x < x0), |y - y0| (x > x0)  -- smooth around the tip, mirror-glued across the right axis.
Two dislocations at (xd, y0 +- h) with charges s1, s2 in this chart:  Theta += s1 phi1 + s2 phi2.
R: psi = a cos Theta.  s1 = s2: same sign around the tip, opposite across the axis.  s1 = -s2: the reverse.
   In R both are the same class (b ~ -b by the monodromy), so both should annihilate.
C: psi = a exp(i Theta) (the gluing leaves a chirality wall on the right axis).  Winding of arg psi is a global integer:
   s1 = s2 -> +1, +1: total +2, cannot annihilate;  s1 = -s2 -> annihilate.
Control R0: straight stripes, no disclination, Theta = Q (y - y0) + phi1 + phi2 (same sign, only one chart): persist."""
import numpy as np, json, sys
from scipy.fft import dctn, idctn
from scipy import ndimage as ndi
from vec import ring_op
L, P = 128, 16.0; Q = 2*np.pi/P; X0, Y0 = 48.0, 64.0
x, y = np.meshgrid(np.arange(L) + .5, np.arange(L) + .5, indexing="ij")
k = np.pi*np.arange(L)/L; KX, KY = np.meshgrid(k, k, indexing="ij")

def theta(tip, xd, h, s1, s2):
    if tip: d = np.where(x < X0, np.hypot(x - X0, y - Y0), np.abs(y - Y0))
    else:   d = y - Y0
    th = Q*d
    for (yc, s) in ((Y0 + h, s1), (Y0 - h, s2)):
        th = th + s*np.arctan2(y - yc, x - xd)
    return th

def run(kind, tip, s1, s2, eps=0.3, xd=None, h=1.25*P, steps=(0, 500, 2000, 8000, 20000, 40000), dt=0.4):
    xd = X0 + 1.5*P if xd is None else xd
    th = theta(tip, xd, h, s1, s2)
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    if kind == "R": psi = np.sqrt(4*eps/3)*np.cos(th)
    else:           psi = np.sqrt(eps)*np.exp(1j*th)
    out, t = [], 0; snaps = {}
    for s in steps:
        for _ in range(s - t):
            if kind == "R": psi = I(D(psi - dt*psi**3)/den)
            else:
                r = psi - dt*np.abs(psi)**2*psi; psi = I(D(r.real)/den) + 1j*I(D(r.imag)/den)
        t = s; out.append(dict(step=s, **count(psi, kind))); snaps[s] = psi
    return out, psi

def count(psi, kind):
    if kind == "C":
        a = np.angle(psi); w = lambda u: (u + np.pi) % (2*np.pi) - np.pi
        wind = (w(a[1:, :-1] - a[:-1, :-1]) + w(a[1:, 1:] - a[1:, :-1]) + w(a[:-1, 1:] - a[1:, 1:]) + w(a[:-1, :-1] - a[:-1, 1:]))/(2*np.pi)
        wind = np.rint(wind); wind[:3] = 0; wind[-3:] = 0; wind[:, :3] = 0; wind[:, -3:] = 0
        return dict(plus=int((wind > 0).sum()), minus=int((wind < 0).sum()), total=int(wind.sum()))
    gx = idctn(dctn(psi, norm="ortho"), norm="ortho")  # placeholder (unused)
    g0, g1 = np.gradient(psi)
    A2 = psi**2 + (g0**2 + g1**2)/Q**2
    m = np.median(A2); lab, n = ndi.label(ndi.gaussian_filter(A2, 1.5) < 0.5*m)
    pos = ndi.center_of_mass(lab > 0, lab, range(1, n + 1)) if n else []
    pos = [p for p in pos if 3 < p[0] < L - 4 and 3 < p[1] < L - 4]   # ignore boundary layer
    return dict(cores=len(pos), where=[[round(p[0], 1), round(p[1], 1)] for p in pos])

if __name__ == "__main__":
    cases = [("R", True, 1, 1), ("R", True, 1, -1), ("R", False, 1, 1), ("C", True, 1, 1), ("C", True, 1, -1)]
    res = {}
    for c in cases:
        o, psi = run(*c); key = f"{c[0]}_tip{int(c[1])}_s{c[2]}{'+' if c[3] > 0 else '-'}"
        res[key] = o; np.save(f"out/klein_{key}.npy", psi)
        print(key, [(r['step'], r.get('cores', (r.get('plus'), r.get('minus'), r.get('total')))) for r in o], flush=True)
    json.dump(res, open("out/klein.json", "w"), indent=1)

def theta_direct(xd, h, c):
    """Same-sign pair (charge c, c) in the DIRECT chart: right of the tip Theta = Q(y-y0) + c(phi1+phi2) (smooth across the axis);
    left of the tip Theta = Q r + sign(y-y0) c (phi1+phi2)  (continuous; only a weak slope kink on the LEFT axis, where Phi = 0)."""
    Phi = np.arctan2(y - (Y0 + h), x - xd) + np.arctan2(y - (Y0 - h), x - xd)
    right = Q*(y - Y0) + c*Phi
    left = Q*np.hypot(x - X0, y - Y0) + np.sign(y - Y0)*c*Phi
    return np.where(x < X0, left, np.where(y >= Y0, right, -right))   # below the axis cos(-.) = cos(.) : same field

def run_direct(kind, c, xd, h=1.25*P, eps=0.3, steps=(0, 100, 300, 1000, 4000, 20000), dt=0.4, tip=True):
    th = theta_direct(xd, h, c) if tip else Q*(y - Y0) + c*(np.arctan2(y - (Y0 + h), x - xd) + np.arctan2(y - (Y0 - h), x - xd))
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    psi = np.sqrt(4*eps/3)*np.cos(th) if kind == "R" else np.sqrt(eps)*np.exp(1j*th)
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t):
            if kind == "R": psi = I(D(psi - dt*psi**3)/den)
            else:
                r = psi - dt*np.abs(psi)**2*psi; psi = I(D(r.real)/den) + 1j*I(D(r.imag)/den)
        t = s; snaps[s] = psi.copy()
        f = psi if kind == "R" else psi.real
        zc = lambda v: int((np.sign(v[1:]) != np.sign(v[:-1])).sum())
        out.append(dict(step=s, c60=zc(f[60, 6:-6]), c90=zc(f[90, 6:-6]), c122=zc(f[122, 6:-6]), tipval=round(float(f[int(X0), int(Y0)]), 2)))
    return out, snaps

def run_C_tip(xd, h=1.25*P, eps=0.3, steps=(0, 100, 300, 1000, 4000, 20000), dt=0.4, same=True):
    """C (torus): +1/2 tip needs a chirality wall on the right axis.  Pair with absolute windings (+1, +1) if same else (+1, -1)."""
    Phi = np.arctan2(y - (Y0 + h), x - xd) + (1 if same else -1)*np.arctan2(y - (Y0 - h), x - xd)
    d = np.where(x < X0, np.hypot(x - X0, y - Y0), np.abs(y - Y0))
    psi = np.sqrt(eps)*np.exp(1j*(Q*d + Phi))
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t):
            r = psi - dt*np.abs(psi)**2*psi; psi = I(D(r.real)/den) + 1j*I(D(r.imag)/den)
        t = s; snaps[s] = psi.copy()
        a = np.angle(psi); w = lambda u: (u + np.pi) % (2*np.pi) - np.pi
        W = np.rint((w(a[1:, :-1] - a[:-1, :-1]) + w(a[1:, 1:] - a[1:, :-1]) + w(a[:-1, 1:] - a[1:, 1:]) + w(a[:-1, :-1] - a[:-1, 1:]))/(2*np.pi))
        box = W[16:112, 16:112]
        out.append(dict(step=s, plus=int((box > 0).sum()), minus=int((box < 0).sum()), total=int(box.sum())))
    return out, snaps

def run_cut(tip=True, xcut=X0 + 1.5*P, eps=0.3, steps=(0, 200, 500, 1000, 2000, 5000, 20000), dt=0.4):
    """Kink-free construction.  Start from the ideal field (finger tip, or straight stripes) and erase, for x < xcut,
    the white stripe at distance d = P from the axis (for the tip it is the first white U).  The two stripe ends at
    (xcut, y0 +- P) are mirror images: same sign when compared straight across (column counts differ by +4 = two
    same-sign dislocations).  For the tip they are also joined by the U around the tip, along which they are opposite."""
    d = np.where(x < X0, np.hypot(x - X0, y - Y0), np.abs(y - Y0)) if tip else np.abs(y - Y0)
    c = np.cos(Q*d); m = (np.abs(d - P) < P/2) * 0.5*(1 - np.tanh((x - xcut)/2.0))
    a = np.sqrt(4*eps/3); psi = a*(c - (1 + c)*m)
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    zc = lambda v: int((np.sign(v[1:]) != np.sign(v[:-1])).sum())
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t): psi = I(D(psi - dt*psi**3)/den)
        t = s; snaps[s] = psi.copy(); cc = count(psi, "R")
        out.append(dict(step=s, c56=zc(psi[56, 6:-6]), c88=zc(psi[88, 6:-6]), c120=zc(psi[120, 6:-6]), cores=cc["cores"], where=cc["where"]))
    return out, snaps

def matched(kind, h, xd=X0 + 1.5*P, eps=0.3, steps=(0, 100, 300, 1000, 3000, 10000, 30000), dt=0.4, tip=True):
    """Identical phase imprint Theta = Q d + phi1 + phi2 (same sign in the chart that runs AROUND the tip).
    R: psi = a cos Theta.  C: psi = a exp(i Theta) (windings +1, +1; the gluing leaves a chirality wall on the right axis)."""
    th = theta(tip, xd, h, 1, 1)
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    D = lambda f: dctn(f, type=2, norm="ortho"); I = lambda F: idctn(F, type=2, norm="ortho")
    psi = np.sqrt(4*eps/3)*np.cos(th) if kind == "R" else np.sqrt(eps)*np.exp(1j*th)
    zc = lambda v: int((np.sign(v[1:]) != np.sign(v[:-1])).sum())
    out, t, snaps = [], 0, {}
    for s in steps:
        for _ in range(s - t):
            if kind == "R": psi = I(D(psi - dt*psi**3)/den)
            else:
                r = psi - dt*np.abs(psi)**2*psi; psi = I(D(r.real)/den) + 1j*I(D(r.imag)/den)
        t = s; snaps[s] = psi.copy()
        if kind == "R":
            cc = count(psi, "R"); inner = [w for w in cc["where"] if 30 < w[0] < 112 and 24 < w[1] < 104]
            out.append(dict(step=s, interior_cores=len(inner), where=inner, c60=zc(psi[60, 6:-6]), c100=zc(psi[100, 6:-6])))
        else:
            a = np.angle(psi); w = lambda u: (u + np.pi) % (2*np.pi) - np.pi
            W = np.rint((w(a[1:, :-1] - a[:-1, :-1]) + w(a[1:, 1:] - a[1:, :-1]) + w(a[:-1, 1:] - a[1:, 1:]) + w(a[:-1, :-1] - a[:-1, 1:]))/(2*np.pi))
            B = W[30:112, 24:104]
            pos = [(int(i) + 30, int(j) + 24, int(B[i, j])) for i, j in zip(*np.nonzero(B))]
            out.append(dict(step=s, plus=int((B > 0).sum()), minus=int((B < 0).sum()), total=int(B.sum()), where=pos))
    return out, snaps
