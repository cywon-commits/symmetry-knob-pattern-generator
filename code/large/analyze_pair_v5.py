"""Handoff 5, section 3: protection threshold of a bound b = 2 core (tags _h5_pair_d12, _h5_pair_d24, _h5_pair_d12_early).

Start field (make_init.py pair): two '+' b = 1 at (L/4, L/2 -+ d/2) (a bound +2 core) and two '-' at (3L/4, L/2 -+ d/2).
Runs are T = 0 (no noise), snapshots every 2e4 steps (early runs: every 1e3).
Per run, from the E_ring log (every 1e4 steps):
  ev_drop  first log time at which E_ring fell by more than --drop (2) within one log interval
  unwound  first log time with E_ring < 3 (both cores gone)
Per snapshot (no relaxation; T = 0 fields are already smooth):
  theta vortices (plaquette winding of atan2(m_y, m_x)), unit charges; +/- pairs closer than --pair (9.5) removed;
  net charge per half (net_left starts at +2, net_right at -2), number of each sign, and when exactly two of a sign
  remain their distance (d_plus, d_minus, minimum image).
  Meaningful for D >= 0.001 (handoff: below that the helix plane tilts; n_vort_raw says how many vortices were found).
  energy blobs (analyze_stripe_v3.blobs, E > 1.5) in the left half (+ core) and right half (- core): number, energy, and
  for two blobs in a half their distance (d_blob); one blob means the two b = 1 are not resolved (d < ~15).
  Core-local counts (net_plus, net_minus, d_plus, d_minus, blobs) use a disc of radius --rcore (48) around each core's start,
  because L = 384 fields carry a cluster of +/- pairs ~15 apart near the corner (0, 0) (an artifact of the start field).
  ev_net   first snapshot where a core's disc net charge is not +2 / -2.
  ev_far   first snapshot with a same-sign vortex distance > --far (30), counted only where the vortex count is clean (2 per sign).
Writes out/large/pair_v5_summary.json (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_pair_v5.py [--nproc 6] [--test L,D,s,d]
"""
import argparse, glob, json, os, re
import numpy as np
from multiprocessing import Pool
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "analyze_stripe_v3.py")); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
OUT = os.path.normpath(st.OUT)

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    return [(i + .5, j + .5, int(np.sign(n[i, j]))) for i, j in zip(*np.nonzero(n)) for _ in range(abs(n[i, j]))]

def dist(a, b, L): return float(np.hypot(st.mi(a[0] - b[0], L), st.mi(a[1] - b[1], L)))

def strip_pairs(v, L, rmax):
    """remove +/- pairs closer than rmax, closest first (as analyze_gas_v5.py)."""
    P = [i for i, p in enumerate(v) if p[2] > 0]; M = [i for i, p in enumerate(v) if p[2] < 0]
    cand = sorted((dist(v[i], v[j], L), i, j) for i in P for j in M); gone = set()
    for d, i, j in cand:
        if d >= rmax: break
        if i not in gone and j not in gone: gone |= {i, j}
    return [p for k, p in enumerate(v) if k not in gone]

def frame(m, L, Lk):
    v0 = vortices(m); v = strip_pairs(v0, L, A.pair); out = dict(n_vort_raw=len(v0))
    out["net_left"] = sum(p[2] for p in v if p[0] % L < L/2); out["net_right"] = sum(p[2] for p in v if p[0] % L >= L/2)
    b, Etot = st.blobs(m, Lk, False)
    for name, s, cx in (("plus", 1, L/4 + .5), ("minus", -1, 3*L/4 + .5)):     # disc of radius --rcore around each core's start
        c = (cx, L/2 + .5); vd = [p for p in v if dist(p, c, L) < A.rcore]; vs = [p for p in vd if p[2] == s]
        out[f"net_{name}"] = sum(p[2] for p in vd); out[f"n_{name}"] = len(vs); out[f"n_{name}_opp"] = len(vd) - len(vs)
        out[f"d_{name}"] = round(dist(vs[0], vs[1], L), 1) if len(vs) == 2 else None
        bb = sorted([x for x in b if dist((x["x"], x["y"]), c, L) < A.rcore], key=lambda x: -x["E"])
        out[f"nb_{name}"] = len(bb); out[f"Eb_{name}"] = round(sum(x["E"] for x in bb), 2)
        out[f"db_{name}"] = round(dist((bb[0]["x"], bb[0]["y"]), (bb[1]["x"], bb[1]["y"]), L), 1) if len(bb) >= 2 else None
    out["E_ring"] = round(Etot, 2)
    return out

def one(job):
    L, D, s, tag = job; Lk = st.Lk_(L); stem = os.path.join(OUT, f"unw_L{L}_D{D}_s{s}{tag}")
    log = json.load(open(stem + ".json")); t = np.array([r["t"] for r in log]); E = np.array([r["E_ring"] for r in log])
    dE = -np.diff(E); i = np.nonzero(dE > A.drop)[0]
    row = dict(L=L, D=D, seed=s, tag=tag, d0=int(re.search(r"_d(\d+)", tag).group(1)), t_end=int(t[-1]), done=os.path.exists(stem + ".done"),
               E_first=round(float(E[0]), 2), E_last=round(float(E[-1]), 2), E_min=round(float(E.min()), 2),
               ev_drop=int(t[i[0] + 1]) if len(i) else None, drops=[[int(t[k + 1]), round(float(dE[k]), 2)] for k in i][:10],
               unwound=int(t[np.argmax(E < 3)]) if (E < 3).any() else None)
    snaps = sorted(glob.glob(stem + "_snap*.npz"), key=lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)))
    fr = [dict(t=int(re.search(r"_snap(\d+)\.npz$", p).group(1)), **frame(st.load(p), L, Lk)) for p in snaps]
    if os.path.exists(stem + ".npy"): fr.append(dict(t=int(t[-1]), final=True, **frame(st.load(stem + ".npy"), L, Lk)))
    row["frames"] = fr
    far = [f["t"] for f in fr if f["n_plus"] == 2 and f["n_minus"] == 2 and max(f["d_plus"], f["d_minus"]) > A.far]
    row["ev_far"] = far[0] if far else None
    clean = [f for f in fr if (f["n_plus"], f["n_minus"], f["n_plus_opp"], f["n_minus_opp"]) == (2, 2, 0, 0)]
    row["clean_frac"] = round(len(clean)/len(fr), 2) if fr else None
    ch = [f["t"] for f in fr if (f["net_plus"], f["net_minus"]) != (2, -2)]
    row["ev_net"] = ch[0] if ch else None
    row["net_last"] = [fr[-1]["net_plus"], fr[-1]["net_minus"]] if fr else None
    row["net_half_last"] = [fr[-1]["net_left"], fr[-1]["net_right"]] if fr else None
    row["d_series"] = [[f["t"], f["d_plus"], f["d_minus"]] for f in fr]
    row["d_last"] = [fr[-1]["d_plus"], fr[-1]["d_minus"]] if fr else None
    row["db_last"] = [fr[-1]["db_plus"], fr[-1]["db_minus"]] if fr else None
    row["nb_last"] = [fr[-1]["nb_plus"], fr[-1]["nb_minus"]] if fr else None
    return row

ap = argparse.ArgumentParser(); ap.add_argument("--nproc", type=int, default=6); ap.add_argument("--drop", type=float, default=2.0)
ap.add_argument("--far", type=float, default=30.0); ap.add_argument("--pair", type=float, default=9.5)
ap.add_argument("--rcore", type=float, default=48.0, help="radius of the disc around each core's start position")
ap.add_argument("--summary", default="pair_v5_summary.json")
ap.add_argument("--test", default="", help="'L,D,s,d': analyze one run, print, write nothing")
A = ap.parse_args()
DS = (0.0, 0.0003, 0.0005, 0.0007, 0.001, 0.0014, 0.002)

if __name__ == "__main__":
    if A.test:
        L, D, s, d = A.test.split(","); r = one((int(L), float(D), int(s), f"_h5_pair_d{d}"))
        fr = r.pop("frames"); print(json.dumps(r))
        for f in fr: print(f)
        raise SystemExit
    dst = os.path.join(OUT, A.summary); assert not os.path.exists(dst), dst
    jobs = [(L, D, s, f"_h5_pair_d{d}") for d in (12, 24) for L in (256, 384) for D in DS for s in (0, 1, 2)]
    jobs += [(256, D, 0, "_h5_pair_d12_early") for D in (0.0005, 0.001, 0.002)]
    with Pool(A.nproc) as pool: rows = pool.map(one, jobs)
    json.dump(rows, open(dst, "w"), indent=1)
    for r in rows:
        print(f"L{r['L']} d{r['d0']:<3}{r['tag'][-6:]:>7} D{r['D']:<7} s{r['seed']} t_end {r['t_end']:>8} E {r['E_first']:>6}->{r['E_last']:<6} "
              f"drop {r['ev_drop']} far {r['ev_far']} net {r['ev_net']} {r['net_last']} unw {r['unwound']} clean {r['clean_frac']} d_last {r['d_last']} db_last {r['db_last']}")
    print("wrote", dst)
