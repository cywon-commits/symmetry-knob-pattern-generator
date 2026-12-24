"""Handoff 7, section 2: core charge measured in discs that FOLLOW the cores.
analyze_pair_v5/6/7.py count the net theta charge in discs of radius 48 fixed at the cores' start positions.  In long boxes the cores
open to ~ 40 sites and drift ~ 25 sites along the stripes, so a vortex can leave the fixed disc without any change of the core.
Here, per snapshot and core (half box |x - x0| < Lx/4):
  c      energy-weighted centre of the (at most) two strongest energy blobs in the half box,   db  their distance
  net48, net64  net charge of the vortices (+- pairs closer than 9.5 removed) within 48 / 64 of c
  net_half      net charge of all vortices of the half box
Writes out/large/<--summary> (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_track_v7.py --set h7 --summary track_v7_h7_summary.json [--nproc 4]
                     python analyze_track_v7.py --set h6 --summary track_v7_h6_summary.json     (square boxes of handoff 6)"""
import argparse, glob, json, os, re
import numpy as np
from multiprocessing import Pool
from analyze_pair_v7 import OUT, PAIR, Lk_, blobs, centers, dist, find, load, mi, strip_pairs, vortices

def frame(p, box, Lk):
    m = load(p); v0 = vortices(m); v = strip_pairs(v0, box, PAIR); b, E = blobs(m, Lk); out = dict(E_ring=round(E, 2))
    for name, s, c0 in centers(box):
        half = lambda x: abs(mi(x - c0[0], box[0])) < box[0]/4
        bb = [q for q in b if half(q["x"])][:2]; o = dict(nb=len([q for q in b if half(q["x"])]), net_half=s*sum(q[2] for q in v0 if half(q[0])))
        o["Eb"] = [q["E"] for q in bb]
        if bb:
            w = np.array([q["E"] for q in bb]); o["E"] = round(float(w.sum()), 2); w /= w.sum()
            d = np.array([[mi(q["x"] - bb[0]["x"], box[0]), mi(q["y"] - bb[0]["y"], box[1])] for q in bb]); k = w @ d
            c = ((bb[0]["x"] + k[0]) % box[0], (bb[0]["y"] + k[1]) % box[1]); o["c"] = [round(float(q), 1) for q in c]
            o["db"] = round(dist((bb[0]["x"], bb[0]["y"]), (bb[1]["x"], bb[1]["y"]), box), 1) if len(bb) == 2 else None
            for R in (48, 64): o[f"net{R}"] = s*sum(q[2] for q in v if dist(q, c, box) < R)
        out[name] = o
    return out

def one(job):
    Lx, Ly, D, s, tag, stem = job; box = (Lx, Ly); Lk = Lk_(Lx, Ly); snap_t = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1))
    log = json.load(open(stem + ".json"))
    fr = [dict(t=snap_t(p), **frame(p, box, Lk)) for p in sorted(glob.glob(stem + "_snap*.npz"), key=snap_t)]
    fr.append(dict(t=log[-1]["t"], final=True, **frame(stem + ".npy", box, Lk))); r = dict(Lx=Lx, Ly=Ly, D=D, seed=s, tag=tag)
    for R in ("net48", "net64", "net_half"):
        r["ev_" + R] = next((f["t"] for f in fr if any(f[k].get(R) != 2 for k in ("plus", "minus"))), None)
        r["last_" + R] = [fr[-1][k].get(R) for k in ("plus", "minus")]
    g = {q["t"]: q["E_ring"] for q in log if q["t"] % 10000 == 0}; ts = sorted(g)
    r["dE_steps"] = [[t, round(g[u] - g[t], 2)] for u, t in zip(ts[:-1], ts[1:])][:3]                 # first three 1e4-step intervals
    r["drop_late"] = next((t for u, t in zip(ts[:-1], ts[1:]) if u >= 20000 and g[u] - g[t] > 2), None)  # E drop > 2 after 2e4 steps
    r["db_last"] = [fr[-1][k].get("db") for k in ("plus", "minus")]
    r["db_max"] = max([f[k].get("db") or 0 for f in fr for k in ("plus", "minus")]); r["frames"] = fr; return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=("h6", "h7"), required=True); ap.add_argument("--summary", required=True)
    ap.add_argument("--nproc", type=int, default=4); a = ap.parse_args(); dst = os.path.join(OUT, a.summary); assert not os.path.exists(dst), dst
    if a.set == "h7": J = find("unw_L*_h7_sm_d12*.done", r"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h7_sm_d12)_Ly(?P<Ly>\d+)\.done$")
    else: J = find("unw_L*_h6_sm_d12.done", r"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h6_sm_d12)\.done$", True)
    with Pool(a.nproc) as pool: rows = pool.map(one, J, chunksize=1)
    for r in rows:
        print(f"{r['Lx']}x{r['Ly']} D{r['D']:<7} s{r['seed']} ev48 {r['ev_net48']} ev64 {r['ev_net64']} half {r['ev_net_half']} last {r['last_net48']} {r['last_net64']} {r['last_net_half']} "
              f"late drop {r['drop_late']} db_last {r['db_last']} db_max {r['db_max']} dE {[q[1] for q in r['dE_steps']]}")
    json.dump(rows, open(dst, "w"), indent=1); print("wrote", dst)
