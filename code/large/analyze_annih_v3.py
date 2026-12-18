"""Handoff 3, section 4 (last item): distance travelled by the defects that annihilate, from the snapshots.

For every _h3 / _h3_long run whose E_ring drops by more than --drop in one log interval (an annihilation), the energy
blobs (E > 1.5, analyze_stripe_v3.blobs; Burgers winding r = 16, 20) are tracked between snapshots (2e4 steps apart)
by minimum-image assignment (cutoff --cut).  A track that ends (no partner in the next frame) at the snapshot where the
blob count drops is counted as annihilated.  For each annihilated track: blob energy at the start, path length and net
displacement from the first snapshot to its last appearance, and the distance at the first snapshot to the nearest
other annihilated track that ended at the same time (its partner).
Usage (code/large):  python analyze_annih_v3.py [--summary annih_v3_summary.json]
"""
import argparse, glob, json, os, re
import numpy as np
from scipy.optimize import linear_sum_assignment
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "analyze_stripe_v3.py")); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
OUT = st.OUT

ap = argparse.ArgumentParser()
ap.add_argument("--summary", default="annih_v3_summary.json"); ap.add_argument("--drop", type=float, default=2.0)
ap.add_argument("--cut", type=float, default=40.0)
a = ap.parse_args(); assert not os.path.exists(os.path.join(OUT, a.summary))
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "unw_L*_D*_s*_h3*.json"))):
    mm = re.search(r"unw_L(\d+)_D([\d.]+)_s(\d+)(_h3(?:_long)?)\.json$", os.path.basename(f))
    if not mm: continue
    L, D, s, tag = int(mm.group(1)), float(mm.group(2)), int(mm.group(3)), mm.group(4)
    log = json.load(open(f)); t = np.array([r["t"] for r in log]); E = np.array([r["E_ring"] for r in log])
    dE = np.diff(E)
    if dE.min() > -a.drop: continue
    drops = [(int(t[i + 1]), round(float(dE[i]), 2)) for i in np.where(dE < -a.drop)[0]]
    Lk = st.Lk_(L); stem = f[:-5]
    snaps = sorted(glob.glob(stem + "_snap*.npz"), key=lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)))
    frames = []
    for p in snaps:
        tt = int(re.search(r"_snap(\d+)\.npz$", p).group(1)); b, _ = st.blobs(st.load(p), Lk, True); frames.append((tt, b))
    tracks = [dict(t=[frames[0][0]], pos=[np.array([x["x"], x["y"]])], E=[x["E"]], b=[x["b"]], path=0.0, disp=np.zeros(2)) for x in frames[0][1]]
    alive = list(range(len(tracks)))
    for tt, bl in frames[1:]:
        new = [np.array([x["x"], x["y"]]) for x in bl]; nxt = []; used = set()
        if alive and new:
            C = np.array([[np.hypot(*st.mi(n - tracks[i]["pos"][-1], L)) for n in new] for i in alive])
            r, c = linear_sum_assignment(C)
            for ai, ci in zip(r, c):
                if C[ai, ci] < a.cut:
                    i = alive[ai]; d = st.mi(new[ci] - tracks[i]["pos"][-1], L); tr = tracks[i]
                    tr["path"] += float(np.hypot(*d)); tr["disp"] = tr["disp"] + d; tr["t"].append(tt); tr["pos"].append(new[ci])
                    tr["E"].append(bl[ci]["E"]); tr["b"].append(bl[ci]["b"]); nxt.append(i); used.add(ci)
        for ci, x in enumerate(bl):          # new blobs (e.g. a core falling apart into two)
            if ci not in used:
                tracks.append(dict(t=[tt], pos=[new[ci]], E=[x["E"]], b=[x["b"]], path=0.0, disp=np.zeros(2))); nxt.append(len(tracks) - 1)
        alive = nxt
    tend = frames[-1][0]; ended = [i for i, tr in enumerate(tracks) if tr["t"][-1] < tend]
    out = []
    for i in ended:
        tr = tracks[i]; te = tr["t"][-1]
        mates = [j for j in ended if j != i and tracks[j]["t"][-1] == te]
        p0 = tr["pos"][0]
        dm = [float(np.hypot(*st.mi(tracks[j]["pos"][0] - p0, L))) for j in mates if tracks[j]["t"][0] == tr["t"][0]]
        dl = [float(np.hypot(*st.mi(tracks[j]["pos"][-1] - tr["pos"][-1], L))) for j in mates]
        out.append(dict(t_first=tr["t"][0], t_last=te, E_first=tr["E"][0], b_first=tr["b"][0], b_last=tr["b"][-1],
                        start=[round(float(v), 1) for v in p0], end=[round(float(v), 1) for v in tr["pos"][-1]],
                        path=round(tr["path"], 1), net=round(float(np.hypot(*tr["disp"])), 1),
                        d_partner_start=round(min(dm), 1) if dm else None, d_partner_last=round(min(dl), 1) if dl else None))
    rows.append(dict(L=L, D=D, seed=s, tag=tag, drops=drops, n_frames=len(frames), ended=out))
    print(f"L{L} D{D} s{s}{tag} drops {drops}")
    for o in out: print("   ", o)
json.dump(rows, open(os.path.join(OUT, a.summary), "w"), indent=1)
