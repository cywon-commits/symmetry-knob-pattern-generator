"""Handoff 8: scaling test of the protection threshold in delta = D Lx^2, scaled time tau = t/Lx^2.
Cores are followed as in analyze_track_v7.py, with the disc radius R = 2 sqrt(Lx) (32, 48, 64 for Lx = 256, 576, 1024).
Per snapshot and core (half box |x - x0| < Lx/4):
  c         energy-weighted centre of the (at most) two strongest energy blobs,  db  their distance (core size d)
  net_disc  net charge of the vortices (+- pairs closer than 9.5 removed) within R of c,   net_half  net charge of the half box
Per snapshot:  dy  offset along y of the two core centres,  mz2  box mean,  mz2_out  mean m_z^2 farther than R from both centres
EVENT (fixed in the handoff before the runs): one core has net_disc != 2 AND net_half != 2 (own sign) in a snapshot and in the next one,
  or the run ended by stop_E.  First departure in the last snapshot = "undecided".
Reported next to it, not part of it: E_ring drops > 2 within 1e4 steps after 2e4 steps, largest db.
seed_diff: max |m_a - m_b| of the final fields of two seeds (smaller of the values with and without m_z -> -m_z).
Writes out/large/<--summary> (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_scale_v8.py --set scale --boxes 256,576 --summary scale_v8_stage1_summary.json [--nproc 4]
                     python analyze_scale_v8.py --set ext --summary ext_v8_summary.json"""
import argparse, glob, itertools, json, os, re
import numpy as np
from multiprocessing import Pool
from analyze_pair_v7 import OUT, PAIR, Lk_, blobs, centers, dist, find, load, mi, strip_pairs, vortices

def frame(p, box, Lk):
    m = load(p); R = 2*np.sqrt(box[0]); v0 = vortices(m); v = strip_pairs(v0, box, PAIR); b, E = blobs(m, Lk)
    out = dict(E_ring=round(E, 2), mz2=round(float((m[2]**2).mean()), 5), n_raw=len(v0)); C = []
    for name, s, c0 in centers(box):
        half = lambda x: abs(mi(x - c0[0], box[0])) < box[0]/4
        bb = [q for q in b if half(q["x"])][:2]; o = dict(net_half=s*sum(q[2] for q in v0 if half(q[0])), Eb=[q["E"] for q in bb], db=None, net_disc=None)
        if bb:
            w = np.array([q["E"] for q in bb]); w /= w.sum()
            k = w @ np.array([[mi(q["x"] - bb[0]["x"], box[0]), mi(q["y"] - bb[0]["y"], box[1])] for q in bb])
            c = (float((bb[0]["x"] + k[0]) % box[0]), float((bb[0]["y"] + k[1]) % box[1])); C.append(c); o["c"] = [round(q, 1) for q in c]
            if len(bb) == 2: o["db"] = round(dist((bb[0]["x"], bb[0]["y"]), (bb[1]["x"], bb[1]["y"]), box), 1)
            o["net_disc"] = s*sum(q[2] for q in v if dist(q, c, box) < R)
        out[name] = o
    out["dy"] = round(abs(float(mi(C[0][1] - C[1][1], box[1]))), 1) if len(C) == 2 else None
    x, y = np.meshgrid(np.arange(box[0]), np.arange(box[1]), indexing="ij"); far = np.ones(box, bool)
    for c in C: far &= np.hypot(mi(x - c[0], box[0]), mi(y - c[1], box[1])) >= R
    out["mz2_out"] = round(float((m[2]**2)[far].mean()), 5); return out

def one(job):
    Lx, Ly, D, s, tag, stem = job; box = (Lx, Ly); Lk = Lk_(Lx, Ly); snap_t = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1))
    log = json.load(open(stem + ".json")); tend = log[-1]["t"]
    S = [p for p in sorted(glob.glob(stem + "_snap*.npz"), key=snap_t) if snap_t(p) < tend]
    fr = [dict(t=snap_t(p), **frame(p, box, Lk)) for p in S] + [dict(t=tend, final=True, **frame(stem + ".npy", box, Lk))]
    for f in fr: f["tau"] = round(f["t"]/Lx**2, 3)
    r = dict(Lx=Lx, Ly=Ly, D=D, delta=round(D*Lx**2, 1), seed=s, tag=tag, t_end=tend, stop_E=log[-1]["E_ring"] < 3)
    ev, first = [], []
    for k in ("plus", "minus"):
        out = [f[k]["net_disc"] != 2 and f[k]["net_half"] != 2 for f in fr]
        ev += [fr[i]["t"] for i in range(len(fr) - 1) if out[i] and out[i + 1]][:1]
        first += [f["t"] for f, o in zip(fr, out) if o][:1]
    r["event"] = min(ev) if ev else (tend if r["stop_E"] else None)
    r["undecided"] = r["event"] is None and tend in first; r["event_tau"] = round(r["event"]/Lx**2, 2) if r["event"] else None
    r["one_sided"] = {q: next((f["t"] for f in fr if any(f[k][q] != 2 for k in ("plus", "minus"))), None) for q in ("net_disc", "net_half")}
    g = {q["t"]: q["E_ring"] for q in log if q["t"] % 10000 == 0}; ts = sorted(g)
    r["drops"] = [[t, round(g[u] - g[t], 2)] for u, t in zip(ts[:-1], ts[1:]) if u >= 20000 and g[u] - g[t] > 2]
    r["db_max"] = max([f[k]["db"] or 0 for f in fr for k in ("plus", "minus")]); r["frames"] = fr
    r["E_log"] = [[round(q["t"]/Lx**2, 4), round(q["E_ring"], 2)] for q in log]
    return r

def seed_diffs(jobs):
    G, out = {}, []
    for j in jobs: G.setdefault(j[:3] + (j[4],), []).append(j)
    for (Lx, Ly, D, tag), js in G.items():
        M = {j[3]: load(j[5] + ".npy") for j in js}; f = np.array([1, 1, -1])[:, None, None]
        out.append(dict(Lx=Lx, Ly=Ly, D=D, tag=tag, diff={f"{a}-{b}": round(float(min(np.abs(M[a] - M[b]).max(), np.abs(M[a] - f*M[b]).max())), 3)
                                                          for a, b in itertools.combinations(sorted(M), 2)}))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=("scale", "ext"), required=True); ap.add_argument("--summary", required=True)
    ap.add_argument("--boxes", default=""); ap.add_argument("--nproc", type=int, default=4); a = ap.parse_args()
    dst = os.path.join(OUT, a.summary); assert not os.path.exists(dst), dst
    J = find(f"unw_L*_h8_{a.set}_Ly*.done", rf"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h8_{a.set})_Ly(?P<Ly>\d+)\.done$")
    if a.boxes: J = [j for j in J if str(j[0]) in a.boxes.split(",")]
    with Pool(a.nproc) as pool: rows = pool.map(one, J, chunksize=1)
    sd = seed_diffs(J)
    for r in rows:
        l = r["frames"][-1]; q = np.sqrt(r["Lx"])
        print(f"{r['Lx']}x{r['Ly']} delta {r['delta']:<5} s{r['seed']} event {r['event']} tau {r['event_tau']} {'UNDECIDED' if r['undecided'] else ''} stopE {r['stop_E']} one-sided {list(r['one_sided'].values())} "
              f"drops {r['drops'][:3]} E {l['E_ring']} d/q {[round(l[k]['db']/q, 2) if l[k]['db'] else None for k in ('plus', 'minus')]} dy/q {round(l['dy']/q, 2) if l['dy'] is not None else None} "
              f"mz2 {l['mz2']} out {l['mz2_out']} last disc {[l[k]['net_disc'] for k in ('plus', 'minus')]} half {[l[k]['net_half'] for k in ('plus', 'minus')]} dbmax {r['db_max']}")
    for s in sd: print("seed diff", s["Lx"], s["D"], s["diff"])
    json.dump(dict(runs=rows, seed_diff=sd), open(dst, "w"), indent=1); print("wrote", dst)
