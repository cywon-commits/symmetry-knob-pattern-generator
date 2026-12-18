"""Handoff 3, section 4: events in the b = 2 quadrupole runs (tags _h3, _h3_long; L 288/320/352/448/512) from the
E_ring log and the snapshots (<stem>_snap<t>.npz, every 2e4 steps).

Per snapshot:
  * energy blobs + Burgers winding on r = 16, 20 (same rules as analyze_L1.py): n_b2, n_b1, n_b0
  * theta-vortices: plaquette winding of theta = atan2(m_y, m_x).  For D > 0 the helix lies in the xy plane and every
    b = 1 dislocation is one unit theta-vortex; a b = 2 core is two same-sign vortices.  For each vortex the distance to
    the nearest same-sign vortex (d_same) and to the nearest opposite-sign vortex (d_opp) is recorded.
Events (first snapshot time, resolution 2e4):
  blob_split : analyze_L1 criterion, some blob with |b| = 1 (n_b1 > 0)  [what was called "갈라짐" in handoff 2]
  far_split  : some vortex with d_same > --far (default 32 = 2 periods): the two b = 1 of a core really separated
  annihil    : number of vortices dropped below the initial 8 (+/- b = 1 met and annihilated)
  unwound    : E_ring < 3
For far-split vortices the path length and net displacement are measured by tracking vortices between snapshots
(minimum-image assignment, same sign only), until the vortex disappears (annihilation) or the run ends.
Usage (code/large):  python analyze_split_v3.py [--summary split_v3_summary.json] [--fig split_v3.png]
"""
import argparse, glob, json, os, re, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from multiprocessing import Pool
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "analyze_stripe_v3.py")); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
OUT = st.OUT

def vort(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    a = np.roll(th, -1, 0); b = np.roll(a, -1, 1); c = np.roll(th, -1, 1)
    q = np.rint((w(a - th) + w(b - a) + w(c - b) + w(th - c))/(2*np.pi)).astype(int); xs, ys = np.nonzero(q)
    return [(float(x) + 0.5, float(y) + 0.5, int(q[x, y])) for x, y in zip(xs, ys)]

def dists(v, L):
    out = []
    for i, (x, y, s) in enumerate(v):
        ds = [np.hypot(st.mi(x - x2, L), st.mi(y - y2, L)) for j, (x2, y2, s2) in enumerate(v) if j != i and s2 == s]
        do = [np.hypot(st.mi(x - x2, L), st.mi(y - y2, L)) for (x2, y2, s2) in v if s2 != s]
        out.append((round(min(ds), 1) if ds else None, round(min(do), 1) if do else None))
    return out

def one(job):
    f, far = job
    mm = re.search(r"unw_L(\d+)_D([\d.]+)_s(\d+)(_h3(?:_long)?)\.json$", os.path.basename(f))
    L, D, s, tag = int(mm.group(1)), float(mm.group(2)), int(mm.group(3)), mm.group(4)
    log = json.load(open(f)); tl = np.array([r["t"] for r in log]); El = np.array([r["E_ring"] for r in log])
    stem = f[:-5]; Lk = st.Lk_(L)
    snaps = sorted(glob.glob(stem + "_snap*.npz"), key=lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)))
    ser = []
    for p in snaps:
        t = int(re.search(r"_snap(\d+)\.npz$", p).group(1)); m = st.load(p)
        b, E = st.blobs(m, Lk, True); v = vort(m); d = dists(v, L)
        ser.append(dict(t=t, E=round(E, 3), n_b2=sum(abs(x["b"]) == 2 for x in b), n_b1=sum(abs(x["b"]) == 1 for x in b),
                        n_b0=sum(x["b"] == 0 for x in b), blobE=[x["E"] for x in b], vort=v, d_same=[x[0] for x in d], d_opp=[x[1] for x in d]))
    nv0 = len(ser[0]["vort"]) if ser else None
    first = lambda cond: next((x["t"] for x in ser if cond(x)), None)
    ev = dict(blob_split=first(lambda x: x["n_b1"] > 0),
              far_split=first(lambda x: any(dd is not None and dd > far for dd in x["d_same"]) or (len(x["vort"]) and any(dd is None for dd in x["d_same"]))),
              annihil=first(lambda x: len(x["vort"]) < 8), unwound=(int(tl[np.argmax(El < 3)]) if (El < 3).any() else None))
    # tracking of vortices that far-split
    travel = []
    if ev["far_split"] is not None:
        frames = [(x["t"], x["vort"]) for x in ser]; ids = {i: np.array(v[:2]) for i, v in enumerate(frames[0][1])}
        sign = {i: v[2] for i, v in enumerate(frames[0][1])}; path = {i: 0.0 for i in ids}; disp = {i: np.zeros(2) for i in ids}
        last_t = {i: frames[0][0] for i in ids}; dsame = {i: [] for i in ids}
        for k, (t, v) in enumerate(frames[1:], 1):
            new = [np.array(x[:2]) for x in v]; nsg = [x[2] for x in v]; keys = list(ids); nxt = {}
            if keys and new:
                C = np.full((len(keys), len(new)), 1e9)
                for a, i in enumerate(keys):
                    for c, (pn, sg) in enumerate(zip(new, nsg)):
                        if sg == sign[i]: C[a, c] = np.hypot(*st.mi(pn - ids[i], L))
                r, c = linear_sum_assignment(C)
                for a, cc in zip(r, c):
                    if C[a, cc] < 60:
                        i = keys[a]; dd = st.mi(new[cc] - ids[i], L); path[i] += float(np.hypot(*dd)); disp[i] = disp[i] + dd
                        nxt[i] = new[cc]; last_t[i] = t; dsame[i].append(ser[k]["d_same"][cc])
            ids = nxt
        for i in path:
            fs = any(x is not None and x > far for x in dsame[i])
            travel.append(dict(id=i, sign=sign[i], far=fs, path=round(path[i], 1), net=round(float(np.hypot(*disp[i])), 1),
                               alive_to_end=i in ids, t_last=last_t[i]))
    # E_ring early rate and plateau
    i1 = np.searchsorted(tl, 40000); rate = float((El[min(i1, len(El) - 1)] - El[0])/(tl[min(i1, len(El) - 1)] - tl[0] + 1e-9))
    fin = ser[-1] if ser else None
    cls = []
    for k in sorted([k for k in ("blob_split", "far_split", "annihil", "unwound") if ev[k] is not None], key=lambda k: ev[k]): cls.append(k)
    row = dict(L=L, D=D, seed=s, tag=tag, t_last=int(tl[-1]), E_first=float(El[0]), E_last=float(El[-1]), dEdt_10k_40k=rate,
               events=ev, sequence=cls, n_snap=len(ser), first_snap=ser[0] if ser else None, final_snap=fin, travel=travel, series=ser,
               E_series=[[int(a), round(float(b), 3)] for a, b in zip(tl, El)])
    print(f"L{L} D{D} s{s}{tag}: {cls} {ev}", flush=True)
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="split_v3_summary.json"); ap.add_argument("--fig", default="split_v3.png")
    ap.add_argument("--far", type=float, default=32.0); ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    for nm in (a.summary, a.fig): assert not os.path.exists(os.path.join(OUT, nm)), f"{nm} exists, choose another name"
    fs = [f for f in glob.glob(os.path.join(OUT, "unw_L*_D*_s*_h3*.json")) if re.search(r"_h3(_long)?\.json$", f)]
    with Pool(a.nproc) as pool: rows = pool.map(one, [(f, a.far) for f in sorted(fs)], chunksize=1)
    rows.sort(key=lambda r: (r["tag"], r["L"], r["D"], r["seed"]))
    json.dump(rows, open(os.path.join(OUT, a.summary), "w"), indent=0)
    print(f"{'tag':<9}{'L':<5}{'D':<8}{'s':<3}{'t_last':<9}{'E0':>7}{'Elast':>7}{'blob_sp':>9}{'far_sp':>9}{'annih':>9}{'unw':>9}  final vort d_same")
    for r in rows:
        e = r["events"]; fn = r["final_snap"]
        print(f"{r['tag']:<9}{r['L']:<5}{r['D']:<8}{r['seed']:<3}{r['t_last']:<9}{r['E_first']:7.2f}{r['E_last']:7.2f}"
              f"{str(e['blob_split']):>9}{str(e['far_split']):>9}{str(e['annihil']):>9}{str(e['unwound']):>9}  {len(fn['vort'])} {sorted(x for x in fn['d_same'] if x is not None)}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = sorted({r["L"] for r in rows}); fig, ax = plt.subplots(1, len(Ls), figsize=(4*len(Ls), 3.8), sharey=True)
    for k, Lv in enumerate(Ls):
        for r in rows:
            if r["L"] != Lv: continue
            t, E = np.array(r["E_series"]).T
            ax[k].plot(t, E, "--" if r["tag"] == "_h3_long" else "-", lw=0.8, label=f"D={r['D']} s{r['seed']}{r['tag'][3:]}")
        ax[k].set(title=f"L = {Lv}", xlabel="t", xscale="log"); ax[k].legend(fontsize=5)
    ax[0].set_ylabel("E_ring"); fig.tight_layout(); fig.savefig(os.path.join(OUT, a.fig), dpi=110)
