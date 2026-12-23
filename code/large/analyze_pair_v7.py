"""Handoff 7: protection threshold of a bound b = 2 core in rectangular boxes Lx x Ly (axis 0 = Q direction, field (3, Lx, Ly)).
Same measures and criteria as analyze_pair_v5.py / analyze_pair_v6.py, with minimum images, FFTs and blob positions generalised to
Lx != Ly.  For a square box the results are identical to v6 (--check compares with pair_v6_summary.json).
Per run:
  event        first of  ev_net  (a core disc, radius 48, loses its net charge +2 / -2),
                         ev_drop (E_ring falls by > 2 within one 1e4-step log interval),
                         ev_far  (clean theta-vortex distance of the two b = 1 > 30)
  ev_blob      first snapshot with an energy-blob distance > 30 within a core disc (reported next to 'event', not part of it:
               below D ~ 0.0007 the helix plane tilts and theta vortices are often not clean)
  d_max_early  largest same-sign vortex distance up to t = 2e4
  mz2_last, area_tilt_last  from the log;  mz2_out  mean m_z^2 of the final field outside discs of radius 48 around the cores' start
               positions (handoff 7: runs with mz2_out > 0.05 are left out of the threshold)
  dEdt_last    E_ring slope over the last 1e5 steps (per 1e5)
Writes out/large/<--summary> (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_pair_v7.py --summary pair_v7_summary.json [--nproc 7] [--dry] [--boxes 512x256,...]
                     python analyze_pair_v7.py --check          (square runs of handoff 6 against pair_v6_summary.json)"""
import argparse, glob, json, os, re, sys
import numpy as np
from scipy import ndimage
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from vec import ring_op
OUT = os.path.normpath(os.path.join(HERE, "../../out/large"))
P, K, CAP = 16.0, 0.19, 10.0
DROP, FAR, PAIR, RCORE = 2.0, 30.0, 9.5, 48.0

def Lk_(Lx, Ly):
    KX, KY = np.meshgrid(2*np.pi*np.fft.fftfreq(Lx), 2*np.pi*np.fft.rfftfreq(Ly), indexing="ij"); return ring_op(KX, KY, P, K, CAP)

def load(p):
    m = np.load(p); m = (m["m"] if p.endswith(".npz") else m).astype(np.float64); return m/np.sqrt((m*m).sum(0))

def mi(d, L): return (d + L/2) % L - L/2
def dist(a, b, box): return float(np.hypot(mi(a[0] - b[0], box[0]), mi(a[1] - b[1], box[1])))

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    return [(i + .5, j + .5, int(np.sign(n[i, j]))) for i, j in zip(*np.nonzero(n)) for _ in range(abs(n[i, j]))]

def strip_pairs(v, box, rmax):
    """remove +/- pairs closer than rmax, closest first."""
    Pl = [i for i, p in enumerate(v) if p[2] > 0]; Mi = [i for i, p in enumerate(v) if p[2] < 0]
    cand = sorted((dist(v[i], v[j], box), i, j) for i in Pl for j in Mi); gone = set()
    for d, i, j in cand:
        if d >= rmax: break
        if i not in gone and j not in gone: gone |= {i, j}
    return [p for k, p in enumerate(v) if k not in gone]

def blobs(m, Lk, emin=1.5):
    """analyze_stripe_v3.blobs without the Burgers winding, for Lx != Ly."""
    Lx, Ly = m.shape[1:]; e = sum(c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(Lx, Ly)) for c in m)/2
    es = ndimage.uniform_filter(e, 9, mode="wrap"); lab, n = ndimage.label(es > 0.1*es.max())
    if n == 0: return [], float(e.sum())
    par = list(range(n + 1))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for A, B in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for a, b in zip(A, B):
            if a and b: ra, rb = f(a), f(b); par[max(ra, rb)] = min(ra, rb)
    lab = np.array([f(i) for i in range(n + 1)])[lab]
    X, Y = np.meshgrid(np.arange(Lx), np.arange(Ly), indexing="ij"); out = []
    for r in np.unique(lab[lab > 0]):
        sel = lab == r; E = float(e[sel].sum())
        if E <= emin: continue
        w = np.clip(e[sel], 0, None) + 1e-12
        cx = (np.angle((w*np.exp(2j*np.pi*X[sel]/Lx)).sum())*Lx/(2*np.pi)) % Lx
        cy = (np.angle((w*np.exp(2j*np.pi*Y[sel]/Ly)).sum())*Ly/(2*np.pi)) % Ly
        out.append(dict(E=round(E, 2), x=round(float(cx), 2), y=round(float(cy), 2)))
    return sorted(out, key=lambda d: -d["E"]), float(e.sum())

def centers(box): return (("plus", 1, (box[0]/4 + .5, box[1]/2 + .5)), ("minus", -1, (3*box[0]/4 + .5, box[1]/2 + .5)))

def frame(m, box, Lk):
    v0 = vortices(m); v = strip_pairs(v0, box, PAIR); b, Etot = blobs(m, Lk); out = dict(n_vort_raw=len(v0))
    out["n_out"] = sum(all(dist(p, c, box) >= RCORE for _, _, c in centers(box)) for p in v)      # unpaired vortices outside both discs
    out["nb_out"] = sum(all(dist((x["x"], x["y"]), c, box) >= RCORE for _, _, c in centers(box)) for x in b)
    for name, s, c in centers(box):
        vd = [p for p in v if dist(p, c, box) < RCORE]; vs = [p for p in vd if p[2] == s]
        out[f"net_{name}"] = sum(p[2] for p in vd); out[f"n_{name}"] = len(vs); out[f"n_{name}_opp"] = len(vd) - len(vs)
        out[f"d_{name}"] = round(dist(vs[0], vs[1], box), 1) if len(vs) == 2 else None
        out[f"pos_{name}"] = [[p[0], p[1]] for p in vs] if len(vs) == 2 else None
        bb = [x for x in b if dist((x["x"], x["y"]), c, box) < RCORE]
        out[f"nb_{name}"] = len(bb); out[f"Eb_{name}"] = round(sum(x["E"] for x in bb), 2)
        out[f"db_{name}"] = round(dist((bb[0]["x"], bb[0]["y"]), (bb[1]["x"], bb[1]["y"]), box), 1) if len(bb) >= 2 else None
    out["E_ring"] = round(Etot, 2); return out

def one(job):
    Lx, Ly, D, s, tag, stem = job; box = (Lx, Ly); Lk = Lk_(Lx, Ly); snap_t = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1))
    log = json.load(open(stem + ".json")); g = {r["t"]: r["E_ring"] for r in log if r["t"] % 10000 == 0}; ts = sorted(g)
    dr = [[u, round(g[t] - g[u], 2)] for t, u in zip(ts[:-1], ts[1:]) if g[t] - g[u] > DROP]
    fr = [dict(t=snap_t(p), **frame(load(p), box, Lk)) for p in sorted(glob.glob(stem + "_snap*.npz"), key=snap_t)]
    m = load(stem + ".npy"); fr.append(dict(t=log[-1]["t"], final=True, **frame(m, box, Lk)))
    x, y = np.meshgrid(np.arange(Lx), np.arange(Ly), indexing="ij"); out = np.ones((Lx, Ly), bool)
    for _, _, c in centers(box): out &= np.hypot(mi(x - c[0], Lx), mi(y - c[1], Ly)) >= RCORE
    first = lambda c: next((f["t"] for f in fr if c(f)), None)
    r = dict(Lx=Lx, Ly=Ly, D=D, seed=s, tag=tag, t_end=log[-1]["t"], E_first=round(log[0]["E_ring"], 2), E_last=round(log[-1]["E_ring"], 2),
             mz2_last=round(log[-1]["mz2_mean"], 4), area_tilt_last=round(log[-1]["area_tilt"], 4), mz2_out=round(float((m[2]**2)[out].mean()), 4))
    r["ev_drop"] = dr[0][0] if dr else None; r["drops"] = dr[:10]
    r["ev_net"] = first(lambda f: (f["net_plus"], f["net_minus"]) != (2, -2))
    r["ev_far"] = first(lambda f: f["n_plus"] == 2 and f["n_minus"] == 2 and max(f["d_plus"], f["d_minus"]) > FAR)
    r["ev_blob"] = first(lambda f: max(f["db_plus"] or 0, f["db_minus"] or 0) > FAR)
    ev = [t for t in (r["ev_net"], r["ev_drop"], r["ev_far"]) if t is not None]; r["event"] = min(ev) if ev else None
    r["unwound"] = next((q["t"] for q in log if q["E_ring"] < 3), None)
    old = [q for q in log if q["t"] <= log[-1]["t"] - 100000]; r["dEdt_last"] = round(log[-1]["E_ring"] - old[-1]["E_ring"], 3) if old else None
    clean = [f for f in fr if (f["n_plus"], f["n_minus"], f["n_plus_opp"], f["n_minus_opp"]) == (2, 2, 0, 0)]; r["clean_frac"] = round(len(clean)/len(fr), 2)
    ds = [d for f in fr if f["t"] <= 20000 for d in (f["d_plus"], f["d_minus"]) if d is not None]; r["d_max_early"] = max(ds) if ds else None
    r["d_last"] = [fr[-1]["d_plus"], fr[-1]["d_minus"]]; r["db_last"] = [fr[-1]["db_plus"], fr[-1]["db_minus"]]; r["frames"] = fr
    return r

def find(pattern, rx, square=False):
    J = []
    for f in glob.glob(os.path.join(OUT, pattern)):
        g = re.match(rx, os.path.basename(f))
        if g: J.append((int(g["Lx"]), int(g["Lx"] if square else g["Ly"]), float(g["D"]), int(g["s"]), g["tag"], f[:-5]))
    return sorted(J, key=lambda j: (j[4], j[0], j[1], j[2], j[3]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", default="pair_v7_summary.json"); ap.add_argument("--nproc", type=int, default=7)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--boxes", default=""); a = ap.parse_args()
    dst = os.path.join(OUT, a.summary); assert a.dry or a.check or not os.path.exists(dst), dst
    if a.check: jobs = [j for j in find("unw_L*_h6_sm_d12.done", r"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h6_sm_d12)\.done$", True) if j[0] <= 384]
    else: jobs = find("unw_L*_h7_sm_d12*.done", r"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h7_sm_d12(?:_early)?)_Ly(?P<Ly>\d+)\.done$")
    if a.boxes: jobs = [j for j in jobs if f"{j[0]}x{j[1]}" in a.boxes.split(",")]
    with Pool(a.nproc) as pool: rows = pool.map(one, jobs, chunksize=1)
    if a.check:
        ref = {(r["L"], r["D"], r["seed"], r["tag"]): r for r in json.load(open(os.path.join(OUT, "pair_v6_summary.json")))}; bad = 0
        for r in rows:
            q = ref[(r["Lx"], r["D"], r["seed"], r["tag"])]
            keys = [k for k in ("event", "ev_net", "ev_drop", "ev_far", "unwound", "clean_frac", "d_max_early", "d_last", "db_last") if r[k] != q[k]]
            bad += bool(keys)
            if keys: print("DIFFERS", r["Lx"], r["D"], r["seed"], {k: (r[k], q[k]) for k in keys})
        print(f"check: {len(rows)} square runs, {bad} differ"); raise SystemExit(bad > 0)
    for r in rows:
        print(f"{r['Lx']}x{r['Ly']} {r['tag'][4:]:<13} D{r['D']:<7} s{r['seed']} t_end {r['t_end']:>7} E {r['E_first']:>6}->{r['E_last']:<6} event {r['event']} (net {r['ev_net']} "
              f"drop {r['ev_drop']} far {r['ev_far']}) blob {r['ev_blob']} dmax_early {r['d_max_early']} clean {r['clean_frac']} d {r['d_last']} db {r['db_last']} "
              f"mz2 {r['mz2_last']} out {r['mz2_out']} area {r['area_tilt_last']} dE/1e5 {r['dEdt_last']}")
    if not a.dry: json.dump(rows, open(dst, "w"), indent=1); print("wrote", dst)
