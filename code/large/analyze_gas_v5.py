"""Handoff 5, section 2: Z vs Z2 with a segregated b = 1 gas (tag _h5_gas_T<T>, quench _h5_gas_T<T>_q, control _h5_gas_T0).

Start field: make_init.py gas, L 384, 12 '+' dislocations in the left half (x = axis 0 < L/2), 12 '-' in the right half.
For each run the counts are taken per half (left x < L/2, right x >= L/2) on
  - the start field (out/large/init/gas_L384_n12_s<s>.npz), raw (start_raw) and relaxed like the snapshots (start),
  - every snapshot of the noisy run, first relaxed for --relax steps at T = 0 (analyze_stripe_v3.relax, handoff 3 section 3),
  - the quenched final field (<stem>_q.npy; for the T = 0 control the final field <stem>.npy).
Counts:
  theta vortices: plaquette winding of theta = atan2(m_y, m_x) (code/corepair.py); +/- pairs closer than --pair (9.5)
                  are removed (greedy, closest first, minimum image); n_plus, n_minus and net = n_plus - n_minus per half.
                  Meaningful only for D > 0 (for D = 0 the helix plane tilts and theta is undefined).
  energy blobs:   analyze_stripe_v3.blobs (E > 1.5), number and summed blob energy per half (b = 1 core ~ 3.5-4.3).
  stripe order:   analyze_stripe_v3.stripe (S_max, f_Q3) of the whole field.
Writes out/large/gas_v5_summary.json (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_gas_v5.py [--nproc 4]
"""
import argparse, glob, json, os, re
import numpy as np
from multiprocessing import Pool
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "analyze_stripe_v3.py")); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
OUT = os.path.normpath(st.OUT); L = 384

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    return [(i + .5, j + .5, int(n[i, j])) for i, j in zip(*np.nonzero(n))]

def strip_pairs(v, rmax):
    """remove +/- pairs closer than rmax, closest first; also splits |n| > 1 into unit charges."""
    pts = [(x, y, int(np.sign(n))) for x, y, n in v for _ in range(abs(n))]
    P = [i for i, p in enumerate(pts) if p[2] > 0]; M = [i for i, p in enumerate(pts) if p[2] < 0]
    cand = sorted((np.hypot(st.mi(pts[i][0] - pts[j][0], L), st.mi(pts[i][1] - pts[j][1], L)), i, j) for i in P for j in M)
    gone = set()
    for d, i, j in cand:
        if d >= rmax: break
        if i not in gone and j not in gone: gone |= {i, j}
    return [p for k, p in enumerate(pts) if k not in gone]

def count(m, Lk):
    v = strip_pairs(vortices(m), A.pair); b, Etot = st.blobs(m, Lk, False)
    out = {}
    for h, sel in (("left", lambda x: x < L/2), ("right", lambda x: x >= L/2)):
        np_ = sum(1 for x, y, s in v if sel(x % L) and s > 0); nm = sum(1 for x, y, s in v if sel(x % L) and s < 0)
        bb = [x for x in b if sel(x["x"] % L)]
        nb = sum(1 for x, y, s in v if sel(x % L) and min(x % L, abs(x % L - L/2), L - x % L) < A.edge)
        out[h] = dict(n_plus=np_, n_minus=nm, net=np_ - nm, n_blob=len(bb), E_blob=round(sum(x["E"] for x in bb), 2), n_edge=nb)
    s = st.stripe(m)
    out.update(S_max=round(s["S_max"], 4), f_Q3=round(s["f_Q3"], 4), S_max_angle=s["S_max_angle"], E_ring=round(Etot, 2),
               n_vort_raw=len(vortices(m)))
    return out

def one(job):
    D, T, s = job; Lk = st.Lk_(L)
    stem = os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h5_gas_T{T}")
    m0 = st.load(os.path.join(OUT, "init", f"gas_L{L}_n12_s{s}.npz"))
    row = dict(D=D, T=T, seed=s, start_raw=count(m0, Lk), start=count(st.relax(m0, Lk, D, A.relax), Lk))
    snaps = sorted(glob.glob(stem + "_snap*.npz"), key=lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)))
    row["snaps"] = [dict(t=int(re.search(r"_snap(\d+)\.npz$", p).group(1)), **count(st.relax(st.load(p), Lk, D, A.relax), Lk))
                    for p in snaps]
    fin = stem + ("_q.npy" if T != 0 else ".npy")
    row["final"] = count(st.load(fin), Lk) if os.path.exists(fin) else None
    return row

ap = argparse.ArgumentParser(); ap.add_argument("--nproc", type=int, default=4); ap.add_argument("--relax", type=int, default=500)
ap.add_argument("--pair", type=float, default=9.5); ap.add_argument("--summary", default="gas_v5_summary.json")
ap.add_argument("--edge", type=float, default=20.0, help="unpaired vortices closer than this to a half boundary are counted as n_edge")
ap.add_argument("--test", default="", help="'D,T,s': analyze one run, print, write nothing")
A = ap.parse_args()

if __name__ == "__main__":
    if A.test:
        D, T, s = A.test.split(","); r = one((float(D), float(T) if float(T) else 0, int(s)))
        print(json.dumps(dict(start=r["start"], final=r["final"])))
        for x in r["snaps"]: print(x["t"], x["left"], x["right"], x["S_max"])
        raise SystemExit
    dst = os.path.join(OUT, A.summary); assert not os.path.exists(dst), dst
    jobs = [(D, T, s) for D in (0.0, 0.002, 0.005) for T in (0.05, 0.07, 0.1) for s in (0, 1, 2)] + [(D, 0, 0) for D in (0.0, 0.002, 0.005)]
    with Pool(A.nproc) as pool: rows = pool.map(one, jobs)
    json.dump(rows, open(dst, "w"), indent=1)
    f = lambda c: f"{c['left']['net']:+d}/{c['right']['net']:+d} b{c['left']['n_blob']}/{c['right']['n_blob']} S{c['S_max']:.2f}"
    for r in rows:
        print(f"D{r['D']:<6} T{r['T']:<5} s{r['seed']}  start {f(r['start'])}  final {f(r['final']) if r['final'] else '-'}  "
              f"snaps net L: {[x['left']['net'] for x in r['snaps']]}  R: {[x['right']['net'] for x in r['snaps']]}")
    print("wrote", dst)
