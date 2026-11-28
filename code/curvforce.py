"""Measure the glide driving force on dislocations in arrested scalar labyrinths.
Phase-field theory: glide force on a dislocation ~ B * t.grad(kappa), kappa = div k_hat (stripe curvature), t = stripe tangent,
B ~ eps (bending stiffness ~ amplitude^2).  For each dislocation (envelope minimum away from +-1/2 disclinations) fit
kappa linearly on an annulus P <= r <= 2P around the core (core excluded) and take g = t0 . grad(kappa).
g is invariant under k_hat -> -k_hat; the sign is fixed locally by aligning to the window-mean director."""
import numpy as np, json, glob, re
from scipy import ndimage as ndi
from core import orientation_field, orient_corr_length
from imgfp import monogenic
from vec import winding
P = 16.0

def analyse(f):
    L = f.shape[0]
    psi, amp2, _ = orientation_field(f, P)
    u = psi / np.maximum(np.abs(psi), 1e-12)
    phi = np.angle(u) / 2
    xi, S2 = orient_corr_length(f, P)
    _, env = monogenic(f, P, w=1.0)
    from numpy.fft import fft2, ifft2, fftfreq
    k = 2 * np.pi * fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); KK = np.sqrt(KX**2 + KY**2); KK[0, 0] = 1
    F = fft2(f - f.mean()); R1 = np.real(ifft2(-1j * KX / KK * F)); R2 = np.real(ifft2(-1j * KY / KK * F)); f0 = f - f.mean()
    # +-1/2 disclinations on a coarse grid
    st = int(P // 4); a2 = np.angle(u)[::st, ::st]; w = np.rint(winding(a2)) / 2
    disc = np.argwhere(np.abs(w) == 0.5) * st + st / 2
    # dislocation candidates: local minima of the envelope
    mins = (env == ndi.minimum_filter(env, size=int(P // 2), mode="wrap")) & (env < 0.85)
    cand = np.argwhere(mins)
    out = []
    R2w = int(2 * P) + 2
    for (i, j) in cand:
        if len(disc):
            d = np.abs(disc - [i, j]); d = np.minimum(d, L - d)
            if np.hypot(d[:, 0], d[:, 1]).min() < 1.0 * P: continue
        ii = (np.arange(i - R2w, i + R2w + 1) % L); jj = (np.arange(j - R2w, j + R2w + 1) % L)
        ph = phi[np.ix_(ii, jj)]
        uw = u[np.ix_(ii, jj)]; m = uw.mean(); ref = np.angle(m) / 2
        if abs(m) < 0.5: continue                                   # director too twisted in window
        kx, ky = np.cos(ph), np.sin(ph)
        s = np.sign(kx * np.cos(ref) + ky * np.sin(ref)); s[s == 0] = 1
        kx, ky = kx * s, ky * s
        # phase winding around the candidate (radius P/2) with the locally fixed k_hat -> genuine dislocation iff |w| = 1
        tt = np.linspace(0, 2 * np.pi, 49)[:-1]; rr = P / 2
        pi_ = (np.rint(R2w + rr * np.cos(tt)).astype(int)); pj_ = (np.rint(R2w + rr * np.sin(tt)).astype(int))
        gi = ii[pi_]; gj = jj[pj_]
        qd = R1[gi, gj] * kx[pi_, pj_] + R2[gi, gj] * ky[pi_, pj_]
        th = np.arctan2(qd, f0[gi, gj]); dth = np.angle(np.exp(1j * np.diff(np.append(th, th[0]))))
        wn = int(np.rint(dth.sum() / (2 * np.pi)))
        if abs(wn) != 1: continue
        kap = np.gradient(kx, axis=0) + np.gradient(ky, axis=1)
        X, Y = np.meshgrid(np.arange(-R2w, R2w + 1), np.arange(-R2w, R2w + 1), indexing="ij"); r = np.hypot(X, Y)
        ann = (r >= P) & (r <= 2 * P)
        A = np.stack([np.ones(ann.sum()), X[ann], Y[ann]], 1)
        c, *_ = np.linalg.lstsq(A, kap[ann], rcond=None)
        t0 = np.array([-np.sin(ref), np.cos(ref)])
        g = t0 @ c[1:]
        out.append(dict(i=int(i), j=int(j), w=wn, g=float(g), kappa_rms=float(np.sqrt((kap[ann] ** 2).mean())), env=float(env[i, j])))
    return dict(xi=float(xi), n_disc=int(len(disc)), dislocations=out)

if __name__ == "__main__":
    res = {}
    for fn in sorted(glob.glob("out/arr_e*_s*.npy")):
        e, s = re.findall(r"e([\d.]+)_s(\d+)", fn)[0]
        r = analyse(np.load(fn).astype(float)); res[fn] = dict(eps=float(e), seed=int(s), **r)
        gs = np.abs([d["g"] for d in r["dislocations"]])
        print(fn, "xi %.2f" % r["xi"], "n_disl", len(gs), "n_disc", r["n_disc"], "median|g| %.2e  p90 %.2e" % (np.median(gs) if len(gs) else np.nan, np.percentile(gs, 90) if len(gs) else np.nan), flush=True)
    json.dump(res, open("out/curvforce.json", "w"))
