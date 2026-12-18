"""Handoff 3, section 3: stripe order and b = 1 core diffusion in the thermal runs (tag _h3_T<T>, quench _h3_T<T>_q).

Stripe order of a field m (3, L, L).  The start helix is th = Q x with x = axis 0 (escape.init), so the stripe peak is
k = (+-Q, 0), Q = 2 pi / 16, i.e. FFT bin (+-L/16, 0).
  f_x    = P_x(+-Q,0) / sum_{k != 0} P_x(k)        (handoff definition, m_x only; depends on the spin-plane orientation)
  f_Q    = sum_c P_c(+-Q,0) / L^4                  (all three components; invariant to a global spin rotation;
                                                     sum_c sum_k P_c = L^4 because |m| = 1; ideal helix = 2/3 ... 1)
  f_Q3   = same as f_Q but summing the 3x3 bins around (+-Q,0) (tolerates small tilt / defect broadening)
  S_max  = strongest +-k pair of sum_c P_c over all k != 0, / L^4, and its angle (deg, 0 = original stripe direction)
Snapshots (taken during the noisy run) are first relaxed for --relax steps at T = 0 (same scheme as large_unwind.py) to
remove the thermal noise before blob detection; the stripe numbers are given for both the raw and the relaxed snapshot.
Blobs: ring-energy density smoothed over 9x9, threshold 0.1 * max, labels merged across the periodic boundary,
kept if E > 1.5 (analyze_L1.py convention: b = 2 ~ 7-10, b = 1 ~ 3-4).  For D > 0 the Burgers winding (r = 16, 20) is
also computed.  Blobs are tracked between consecutive frames (start field, snapshots, final) by minimum-image
assignment (cutoff --cut), and <dr^2>(t) is the mean squared unwrapped displacement of the blobs that are still tracked
back to the start field.

Usage (code/large):  python analyze_stripe_v3.py [--summary stripe_v3_summary.json] [--fig stripe_v3.png] [--nproc 4]
"""
import argparse, glob, json, os, re, sys
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vec import ring_op
P, K, CAP = 16.0, 0.19, 10.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")

def Lk_(L):
    KX, KY = np.meshgrid(2*np.pi*np.fft.fftfreq(L), 2*np.pi*np.fft.rfftfreq(L), indexing="ij"); return ring_op(KX, KY, P, K, CAP)

def load(p):
    m = np.load(p); m = m["m"] if p.endswith(".npz") else m
    m = m.astype(np.float64); return m/np.sqrt((m*m).sum(0))

def relax(m, Lk, D, n, dt=0.4):
    L = m.shape[-1]; den = 1 + dt*Lk; denz = den + dt*2*D
    for _ in range(n):
        F = np.fft.rfft2(m, axes=(-2, -1))
        m = np.stack([np.fft.irfft2(F[0]/den, s=(L, L)), np.fft.irfft2(F[1]/den, s=(L, L)), np.fft.irfft2(F[2]/denz, s=(L, L))])
        m /= np.sqrt((m*m).sum(0))
    return m

def stripe(m):
    L = m.shape[-1]; q = int(round(L/P)); Pc = np.abs(np.fft.fft2(m, axes=(-2, -1)))**2; tot = float(L)**4
    Px = Pc[0]; fx = (Px[q, 0] + Px[-q, 0])/(Px.sum() - Px[0, 0])
    S = Pc.sum(0); fQ = (S[q, 0] + S[-q, 0])/tot
    fQ3 = sum(S[(q + a) % L, b % L] + S[(-q + a) % L, b % L] for a in (-1, 0, 1) for b in (-1, 0, 1))/tot
    S2 = S.copy(); S2[0, 0] = 0; i, j = np.unravel_index(np.argmax(S2), S2.shape)
    smax = 2*S2[i, j]/tot      # +k and -k carry the same power (real field)
    ki = i if i <= L//2 else i - L; kj = j if j <= L//2 else j - L
    ang = float(np.degrees(np.arctan2(kj, ki)) % 180.0)
    return dict(f_x=float(fx), f_Q=float(fQ), f_Q3=float(fQ3), S_max=float(smax), S_max_angle=round(ang, 1), S_max_k=[int(ki), int(kj)])

def wind(th, cx, cy, r):
    a = np.linspace(0, 2*np.pi, 400, endpoint=False); L = th.shape[0]
    x = np.round(cx + r*np.cos(a)).astype(int) % L; y = np.round(cy + r*np.sin(a)).astype(int) % L
    d = np.diff(np.r_[th[x, y], th[x[0], y[0]]]); return ((d + np.pi) % (2*np.pi) - np.pi).sum()/(2*np.pi)

def blobs(m, Lk, burgers=False, emin=1.5):
    L = m.shape[-1]; e = sum(c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L)) for c in m)/2
    es = ndimage.uniform_filter(e, 9, mode="wrap"); lab, n = ndimage.label(es > 0.1*es.max())
    if n == 0: return [], float(e.sum())
    par = list(range(n + 1))                       # merge labels across the periodic boundary
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for A, B in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for a, b in zip(A, B):
            if a and b: ra, rb = f(a), f(b); par[max(ra, rb)] = min(ra, rb)
    root = np.array([f(i) for i in range(n + 1)]); lab = root[lab]
    th = np.arctan2(m[1], m[0]) if burgers else None
    X, Y = np.meshgrid(np.arange(L), np.arange(L), indexing="ij"); out = []
    for r in np.unique(lab[lab > 0]):
        sel = lab == r; E = float(e[sel].sum())
        if E <= emin: continue
        w = np.clip(e[sel], 0, None) + 1e-12
        cx = (np.angle((w*np.exp(2j*np.pi*X[sel]/L)).sum())*L/(2*np.pi)) % L
        cy = (np.angle((w*np.exp(2j*np.pi*Y[sel]/L)).sum())*L/(2*np.pi)) % L
        b = int(round(np.mean([wind(th, cx, cy, rr) for rr in (16, 20)]))) if burgers else None
        out.append(dict(E=round(E, 2), x=round(float(cx), 2), y=round(float(cy), 2), b=b))
    return sorted(out, key=lambda d: -d["E"]), float(e.sum())

def mi(d, L): return (d + L/2) % L - L/2

def track(frames, L, cut):
    """frames: list of (t, blobs).  Returns per-time MSD of blobs tracked continuously from frame 0."""
    pos = [(b["x"], b["y"]) for b in frames[0][1]]; disp = [np.zeros(2) for _ in pos]; alive = list(range(len(pos)))
    cur = {i: np.array(p) for i, p in enumerate(pos)}; res = []
    for t, bl in frames:
        if t != frames[0][0]:
            new = np.array([(b["x"], b["y"]) for b in bl]) if bl else np.zeros((0, 2)); ids = list(cur.keys())
            if ids and len(new):
                old = np.array([cur[i] for i in ids]); dd = mi(new[None, :, :] - old[:, None, :], L)
                C = np.sqrt((dd**2).sum(-1)); r, c = linear_sum_assignment(C); nxt = {}
                for a, b in zip(r, c):
                    if C[a, b] < cut: disp[ids[a]] = disp[ids[a]] + dd[a, b]; nxt[ids[a]] = new[b]
                cur = nxt
            else: cur = {}
        dx = np.array([disp[i] for i in cur]) if cur else np.zeros((0, 2))
        res.append(dict(t=t, n_tracked=len(cur), n_blobs=len(bl), dx2=float((dx[:, 0]**2).mean()) if len(dx) else None,
                        dy2=float((dx[:, 1]**2).mean()) if len(dx) else None, dr2=float((dx**2).sum(1).mean()) if len(dx) else None))
    return res

def one(job):
    L, D, s, T, nrelax, cut = job
    stem = os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h3_T{T}"); Lk = Lk_(L); bur = D > 0
    start = load(os.path.join(OUT, "fields", f"unw_L{L}_D{D}_s{s}.npz"))
    q = load(stem + "_q.npy"); noisy = load(stem + ".npy")
    bs, Es = blobs(start, Lk, bur); bq, Eq = blobs(q, Lk, bur)
    row = dict(L=L, D=D, seed=s, T=T, start=dict(stripe(start), E=Es, blobs=bs), quench=dict(stripe(q), E=Eq, blobs=bq),
               noisy_final_raw=stripe(noisy))
    snaps = sorted(glob.glob(stem + "_snap*.npz"), key=lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)))
    frames = [(0, bs)]; ser = []
    for p in snaps:
        t = int(re.search(r"_snap(\d+)\.npz$", p).group(1)); m = load(p); raw = stripe(m)
        mr = relax(m, Lk, D, nrelax); b, E = blobs(mr, Lk, bur); st = stripe(mr)
        ser.append(dict(t=t, raw=raw, relaxed=st, E_relaxed=E, n_b1=sum(1 for x in b if (abs(x["b"]) == 1 if bur else x["E"] <= 5)),
                        n_b2=sum(1 for x in b if (abs(x["b"]) == 2 if bur else x["E"] > 5)), blobs=b))
        frames.append((t, b))
    row["snapshots"] = ser; row["track"] = track(frames, L, cut)
    print(f"done L{L} D{D} s{s} T{T}: quench f_Q {row['quench']['f_Q']:.3f} (start {row['start']['f_Q']:.3f}), {len(ser)} snaps", flush=True)
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="stripe_v3_summary.json"); ap.add_argument("--fig", default="stripe_v3.png")
    ap.add_argument("--relax", type=int, default=500); ap.add_argument("--cut", type=float, default=40.0)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    for nm in (a.summary, a.fig): assert not os.path.exists(os.path.join(OUT, nm)), f"{nm} exists, choose another name"
    jobs = []
    for f in sorted(glob.glob(os.path.join(OUT, "unw_L*_D*_s*_h3_T*_q.json"))):
        mm = re.search(r"unw_L(\d+)_D([\d.]+)_s(\d+)_h3_T([\d.]+)_q\.json$", os.path.basename(f))
        jobs.append((int(mm.group(1)), float(mm.group(2)), int(mm.group(3)), float(mm.group(4)), a.relax, a.cut))
    jobs.sort(key=lambda j: (-j[0]*(1 + 9*(j[3] == 0.005)), j))     # long run first
    with Pool(a.nproc) as pool: rows = pool.map(one, jobs, chunksize=1)
    rows.sort(key=lambda r: (r["D"], r["L"], r["seed"], r["T"]))
    json.dump(rows, open(os.path.join(OUT, a.summary), "w"), indent=0)
    print(f"{'L':<5}{'D':<7}{'s':<3}{'T':<7}{'fx0':>6}{'fxq':>6}{'fQ0':>6}{'fQq':>6}{'fQ3q':>6}{'Smxq':>6}{'ang':>6}  blobs_q(E)")
    for r in rows:
        print(f"{r['L']:<5}{r['D']:<7}{r['seed']:<3}{r['T']:<7}{r['start']['f_x']:6.3f}{r['quench']['f_x']:6.3f}{r['start']['f_Q']:6.3f}"
              f"{r['quench']['f_Q']:6.3f}{r['quench']['f_Q3']:6.3f}{r['quench']['S_max']:6.3f}{r['quench']['S_max_angle']:6.0f}  "
              f"{[x['E'] for x in r['quench']['blobs']]}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    cols = {0.005: "k", 0.01: "C0", 0.02: "C1", 0.05: "C2", 0.1: "C3"}
    for r in rows:
        ls = "-" if r["D"] == 0 else "--"
        t = [x["t"] for x in r["snapshots"]]
        ax[0].plot(t, [x["relaxed"]["f_Q"] for x in r["snapshots"]], ls, color=cols[r["T"]], lw=0.8)
        ax[1].plot(t, [x["n_b1"] for x in r["snapshots"]], ls, color=cols[r["T"]], lw=0.8)
        tr = [x for x in r["track"] if x["dr2"] is not None and x["t"] > 0]
        if r["D"] == 0 and tr: ax[2].loglog([x["t"] for x in tr], [max(x["dr2"], 1e-2) for x in tr], ls, color=cols[r["T"]], lw=0.8)
    ax[0].set(xlabel="t", ylabel="f_Q (relaxed snapshot)", title="stripe order at (Q,0); solid D=0, dashed D=0.002")
    ax[1].set(xlabel="t", ylabel="n(b=1 blobs)", title="b = 1 count (relaxed snapshot)")
    ax[2].set(xlabel="t", ylabel="<dr^2> (lattice^2)", title="D = 0 blob MSD (tracked from start)")
    for T, c in cols.items(): ax[0].plot([], [], color=c, label=f"T={T}")
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(OUT, a.fig), dpi=110)
