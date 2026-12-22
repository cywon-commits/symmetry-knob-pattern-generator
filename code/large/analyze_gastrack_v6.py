"""Handoff 6, section 2: same-sign annihilation events (Z2) in the handoff-5 segregated gas runs (unw_L384_*_h5_gas_T*).  CPU only.

Frames: snapshots (1e5 steps apart), each relaxed for --relax (500) steps at T = 0 (handoff 3, sec. 3).  Frame 0 is the list of the
24 constructed cores (init/gas_*.json): the relaxed start field is still too far from equilibrium (blobs of E up to 84).
Units (= b = 1 cores) of a frame, three ways:
  blob     energy blobs (analyze_stripe_v3.blobs) turned into a number of cores by energy.  D = 0: single core 2-4, bound pair 5.5-8
           (histogram has a clean gap at 4-5.5), 8-10.5 = 3, above = round(E/3).  D = 0.002: < 8 one, 8-14 two, above round(E/5.7).
  vortex   D > 0 only: theta vortices (+/- pairs < 9.5 removed), used WITHOUT their sign for tracking; the sign is the truth.
Tracking between consecutive frames: one minimum-cost matching (scipy milp) in which an old core is linked to a new one (cost =
distance), two old cores annihilate (cost = distance + --lam), two new cores are created as a pair (same cost), or a core is left over
(cost --slack; counting error).  Home (L or R half = sign '+' or '-' by construction) is carried along the links; created or left-over
cores have home '?'.
Ambiguity: a link is flagged if the best matching that gives the new core another home costs < --margin more; the flag is inherited.
  An annihilation is flagged if the best matching with one pair less of its class (same / cross) costs < --margin more.
Classes of annihilation events:  same = both cores have the same home, cross = different homes, unclear = distance at the last
  frame > --cut (50), home '?', or a flag.  dcost = extra cost of that alternative matching (lattice units).  same_loose / cross_loose ignore the flags (distance and '?' still apply).
Balance test (needs no identification of the partner): +/- annihilation removes equal numbers of '+' and '-' cores, so the losses of
  the two homes must be equal in every interval.  An interval is 'clean' if cores vanish in pairs, nothing is created or left over and
  no vanished core has home '?' or a flag; it is 'one_sided' if the losses of the homes differ (allowed only for Z2), else 'balanced'.
  For D > 0 the true charge is conserved, so every one_sided interval there is a tracking error (false-positive rate).
Energy left within 16 of the mid-point in the next frame is listed (E_after; handoff criterion < 1 for a pair that vanishes).
Writes out/large/<--summary> (refuses to overwrite).
Usage (code/large):  python analyze_gastrack_v6.py --cache <dir for relaxed frames> [--nproc 4] [--margin 15] [--dry]"""
import argparse, glob, json, os, re
import numpy as np
from multiprocessing import Pool
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack, csr_matrix
import analyze_stripe_v3 as st
OUT = os.path.normpath(st.OUT); L = 384

def vortices(m):
    th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
    dx = w(np.roll(th, -1, 0) - th); dy = w(np.roll(th, -1, 1) - th)
    n = np.rint((dx + np.roll(dy, -1, 0) - np.roll(dx, -1, 1) - dy)/(2*np.pi)).astype(int)
    v = [(i + .5, j + .5, int(np.sign(n[i, j]))) for i, j in zip(*np.nonzero(n)) for _ in range(abs(n[i, j]))]
    P = [i for i, p in enumerate(v) if p[2] > 0]; M = [i for i, p in enumerate(v) if p[2] < 0]; gone = set()
    for d, i, j in sorted((dist(v[i], v[j]), i, j) for i in P for j in M):
        if d >= 9.5: break
        if i not in gone and j not in gone: gone |= {i, j}
    return [p for k, p in enumerate(v) if k not in gone]

def dist(a, b): return float(np.hypot(st.mi(a[0] - b[0], L), st.mi(a[1] - b[1], L)))

def frame(job):
    path, D, nrelax, cache = job; f = os.path.join(cache, os.path.basename(path) + f"_D{D}_r{nrelax}.npz")
    if os.path.exists(f): return
    Lk = st.Lk_(L); m = st.relax(st.load(path), Lk, D, nrelax)
    e = sum(c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L)) for c in m)/2; b, E = st.blobs(m, Lk, False)
    np.savez_compressed(f + ".tmp.npz", e=e.astype(np.float32), b=np.array([(x["x"], x["y"], x["E"]) for x in b]).reshape(-1, 3),
                        v=np.array(vortices(m) if D > 0 else []).reshape(-1, 3))
    os.replace(f + ".tmp.npz", f)

def paths(D, T, s):
    p = glob.glob(os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h5_gas_T{T}_snap*.npz"))
    t = lambda q: int(re.search(r"_snap(\d+)\.npz$", q).group(1))
    return [(0, os.path.join(OUT, "init", f"gas_L{L}_n12_s{s}.npz"))] + sorted((t(q), q) for q in p)

XX, YY = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
def elocal(e, p, r=16): return float(e[st.mi(XX - p[0], L)**2 + st.mi(YY - p[1], L)**2 < r*r].sum())
def mid(a, b): return ((a[0] + st.mi(b[0] - a[0], L)/2) % L, (a[1] + st.mi(b[1] - a[1], L)/2) % L)
def ncore(E, D):
    if D == 0: return 1 if E < 4.5 else 2 if E < 8 else 3 if E < 10.5 else int(round(E/3))
    return 1 if E < 8 else 2 if E < 14 else int(round(E/5.7))

class Match:
    """minimum-cost matching of old cores (points A) and new cores (points B); see the module text."""
    def __init__(s, A, B, a):
        s.v = [("link", i, j, dist(A[i], B[j])) for i in range(len(A)) for j in range(len(B))]
        s.v += [("die", i, k, dist(A[i], A[k]) + a.lam) for i in range(len(A)) for k in range(i)]
        s.v += [("born", i, k, dist(B[i], B[k]) + a.lam) for i in range(len(B)) for k in range(i)]
        s.v += [("lose", i, i, a.slack) for i in range(len(A))] + [("gain", j, j, a.slack) for j in range(len(B))]
        M = lil_matrix((len(A) + len(B), len(s.v)))
        for c, (k, i, j, _) in enumerate(s.v):
            for r in {"link": (i, len(A) + j), "die": (i, j), "born": (len(A) + i, len(A) + j), "lose": (i,), "gain": (len(A) + j,)}[k]: M[r, c] = 1
        s.M = csr_matrix(M); s.c = np.array([x[3] for x in s.v])
    def solve(s, forbid=None, row=None, ub=None):
        u = np.ones(len(s.v)); n = s.M.shape[0]
        if forbid is not None: u[forbid] = 0
        cons = [LinearConstraint(s.M, np.ones(n), np.ones(n))]
        if row is not None: cons.append(LinearConstraint(csr_matrix(row), -np.inf, ub))
        r = milp(s.c, integrality=np.ones(len(s.v)), bounds=Bounds(0, u), constraints=cons)
        return (r.fun, np.nonzero(r.x > .5)[0]) if r.x is not None else (np.inf, [])

def analyze(job):
    D, T, s, method, a = job; F = []
    for t, p in paths(D, T, s):
        if t == 0:
            pts = [(x, y) for x, y, q in json.load(open(p[:-4] + ".json"))["cores"]]; F.append((0, None, pts, None)); continue
        z = np.load(os.path.join(a.cache, os.path.basename(p) + f"_D{D}_r{a.relax}.npz"))
        if method == "vortex": pts = [tuple(v[:2]) for v in z["v"]]; q = [int(v[2]) for v in z["v"]]
        else: pts = [tuple(b[:2]) for b in z["b"] for _ in range(ncore(b[2], D))]; q = None
        F.append((t, z["e"], pts, q))
    cur = [dict(p=p, home="L" if p[0] < L/2 else "R", amb=False, q=1 if p[0] < L/2 else -1) for p in F[0][2]]
    ev = []; iv = []; steps = []; born = lost1 = gain1 = homeok = homebad = 0
    for (t0, _, _, _), (t1, e1, P1, q1) in zip(F[:-1], F[1:]):
        M = Match([o["p"] for o in cur], P1, a); f0, sol = M.solve(); new = [None]*len(P1)
        cls = lambda i, k: "?" if "?" in (cur[i]["home"], cur[k]["home"]) else "same" if cur[i]["home"] == cur[k]["home"] else "cross"
        b0 = (born, lost1, gain1, len(ev))
        kinds = np.array([cls(x[1], x[2]) if x[0] == "die" else "" for x in M.v])
        for c in sol:
            k, i, j, w = M.v[c]
            if k == "link":
                h = cur[i]["home"]; other = [z for z, o in enumerate(cur) if o["home"] != h and dist(o["p"], P1[j]) < w + 60]; amb = cur[i]["amb"]
                if other and not amb:
                    fb = [z for z, x in enumerate(M.v) if x[0] == "link" and x[2] == j and cur[x[1]]["home"] == h]
                    amb = M.solve(forbid=fb)[0] - f0 < a.margin
                new[j] = dict(p=P1[j], home=h, amb=bool(amb)); steps.append(w)
            elif k == "born": new[i] = dict(p=P1[i], home="?", amb=True); new[j] = dict(p=P1[j], home="?", amb=True); born += 1
            elif k == "gain": new[j] = dict(p=P1[j], home="?", amb=True); gain1 += 1
            elif k == "lose": lost1 += 1
            else:
                d = w - a.lam; A, B = cur[i], cur[j]; kc = kinds[c]; loose = "unclear" if kc == "?" or d > a.cut else kc; amb = A["amb"] or B["amb"]; dc = None
                if loose != "unclear":
                    row = (kinds == kc).astype(float)[None, :]; dc = round(float(M.solve(row=row, ub=row[0, sol].sum() - 1)[0] - f0), 1); amb = amb or dc < a.margin
                ev.append(dict(t0=t0, t1=t1, cls="unclear" if amb else loose, loose=loose, d=round(d, 1), homes=[A["home"], B["home"]], amb=bool(amb), dcost=dc,
                               pos=[[round(float(x), 1) for x in o["p"]] for o in (A, B)], E_after=round(elocal(e1, mid(A["p"], B["p"])), 2),
                               true=None if q1 is None else "opposite" if A["q"]*B["q"] < 0 else "like"))
        E = ev[b0[3]:]; nL = sum(x["homes"].count("L") for x in E); nR = sum(x["homes"].count("R") for x in E)
        clean = (born, lost1, gain1) == b0[:3] and all("?" not in x["homes"] and not x["amb"] for x in E)
        if E: iv.append(dict(t0=t0, t1=t1, lost_L=nL, lost_R=nR, clean=clean, kind="not clean" if not clean else "one_sided" if nL != nR else "balanced"))
        for j, n in enumerate(new):
            n["q"] = q1[j] if q1 is not None else 0
            if q1 is not None and n["home"] != "?" and not n["amb"]:
                ok = (n["home"] == "L") == (n["q"] > 0); homeok += ok; homebad += not ok
        cur = new
    n = lambda k, c: sum(1 for x in ev if x[k] == c)
    return dict(D=D, T=T, seed=s, method=method, n_core=[len(f[2]) for f in F], n_events=len(ev), same=n("cls", "same"), cross=n("cls", "cross"),
                unclear=n("cls", "unclear"), same_loose=n("loose", "same"), cross_loose=n("loose", "cross"), born_pairs=born, left_over=[lost1, gain1],
                step_median=round(float(np.median(steps)), 1), step_p90=round(float(np.quantile(steps, .9)), 1), home_ok_bad=[homeok, homebad],
                one_sided=sum(x["kind"] == "one_sided" for x in iv), balanced=sum(x["kind"] == "balanced" for x in iv),
                not_clean=sum(x["kind"] == "not clean" for x in iv), intervals=iv, events=ev)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--relax", type=int, default=500); ap.add_argument("--cut", type=float, default=50.0); ap.add_argument("--margin", type=float, default=15.0)
    ap.add_argument("--lam", type=float, default=40.0); ap.add_argument("--slack", type=float, default=60.0)
    ap.add_argument("--summary", default="gastrack_v6_summary.json"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    dst = os.path.join(OUT, a.summary); assert a.dry or not os.path.exists(dst), dst
    os.makedirs(a.cache, exist_ok=True)
    runs = [(D, T, s) for D in (0.0, 0.002) for T in (0.05, 0.07, 0.1) for s in (0, 1, 2)] + [(D, 0, 0) for D in (0.0, 0.002)]
    jobs = sorted({(p, D, a.relax, a.cache) for D, T, s in runs for t, p in paths(D, T, s) if t})
    with Pool(a.nproc) as pool:
        pool.map(frame, jobs, chunksize=1)
        rows = pool.map(analyze, [(*r, "blob", a) for r in runs] + [(*r, "vortex", a) for r in runs if r[0] > 0], chunksize=1)
    for r in rows:
        print(f"{r['method']:<6} D{r['D']:<6}T{r['T']:<5}s{r['seed']} ev {r['n_events']:>2}: same {r['same']} cross {r['cross']} unclear {r['unclear']} | loose {r['same_loose']}/{r['cross_loose']} "
              f"| 1-sided {r['one_sided']} bal {r['balanced']} notclean {r['not_clean']} | born {r['born_pairs']} left {r['left_over']} step {r['step_median']}/{r['step_p90']} home ok/bad {r['home_ok_bad']} | {r['n_core']}")
    if not a.dry: json.dump(dict(args={k: v for k, v in vars(a).items() if k != "cache"}, rows=rows), open(dst, "w"), indent=1); print("wrote", dst)
