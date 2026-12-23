"""Handoff 6, section 3: direct test of same-sign annihilation (runs _h6_smT<T> and their T = 0 quenches _q, L = 384).

Start field (make_init.py pair, d 12): '+' core (two b = 1) at (L/4, L/2) = (96, 192), '-' core at (3L/4, L/2) = (288, 192).
Every snapshot (2e4 steps apart) is relaxed --relax (500) steps at T = 0 (GPU batch, float32; --cpu for numpy), then
  blobs    energy blobs (analyze_stripe_v3.blobs, E > 1.5): position, energy
  vortices D > 0 only: theta vortices after removing +/- pairs < 9.5
The corner region (within --rcorner of (0, 0)) carries a cluster of defects from the start field (periodic images do not match
there); blobs in it are listed but are not counted as part of the two cores.
Following a core: start from its construction point; in each frame take the blobs within --cut of the last position(s).  Blobs
nearer to the other core's last position are given to that core.  The state per frame is the energy and centre(s) of each core.
A core is 'gone' in a frame if the blobs assigned to it add up to less than --emin (2.5; when no defect is left the blob
threshold, 0.1 * max, picks up thermal noise of 1.5-2.1 per blob); t_gone = first frame from which it stays gone to the end.
Per run: t_gone of both cores, positions just before, smallest distance between a '+' and a '-' blob up to then, quench result.
Class of a run (from the last frame in which both cores are seen, dpm = distance of their nearest blobs there):
  none       both cores are there to the end
  alone      one core goes while the other one is still there in the first frame without it, and dpm > --near (120) in every
             frame: the pair vanished on its own, 2 x same sign (allowed only for Z2)
  both_far   both cores go within one snapshot interval, dpm > --near before: no partner seen near, order not resolved
  approach   dpm fell below --near before the first loss: +/- annihilation cannot be excluded (it is what conserves charge)
  early      a core is already gone in the first snapshot (2e4 steps): not resolved
Writes out/large/<--summary> (refuses to overwrite).
Usage (code/large):  python analyze_smT_v6.py --cache <dir> [--nproc 6] [--dry] [--verbose]"""
import argparse, glob, json, os, re, time
import numpy as np
from multiprocessing import Pool
import analyze_stripe_v3 as st
import analyze_gastrack_v6 as gt
OUT = os.path.normpath(st.OUT); L = 384; C0 = {"plus": (96.5, 192.5), "minus": (288.5, 192.5)}
dist = gt.dist

def runs(): return [(D, T, s) for D in (0.0, 0.002) for T in (0.02, 0.05, 0.1) for s in (0, 1, 2)]
def stem(D, T, s): return os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h6_smT{T}")
def snaps(D, T, s):
    t = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1))
    return sorted((t(p), p) for p in glob.glob(stem(D, T, s) + "_snap*.npz"))

def relax_run(D, T, s, a):
    f = os.path.join(a.cache, os.path.basename(stem(D, T, s)) + f"_r{a.relax}.npz")
    if os.path.exists(f): return
    if a.cpu: xp = np
    else: import cupy as xp
    S = snaps(D, T, s); Lk = xp.asarray(st.Lk_(L), xp.float32); dt = 0.4; den = 1 + dt*Lk; dn = xp.stack([den, den, den + dt*2*D]); res = []
    for i in range(0, len(S), 10):
        m = xp.asarray(np.stack([st.load(p) for _, p in S[i:i + 10]]), xp.float32)
        for _ in range(a.relax):
            m = xp.fft.irfft2(xp.fft.rfft2(m, axes=(-2, -1))/dn, s=(L, L), axes=(-2, -1)).astype(xp.float32)
            m /= xp.sqrt((m*m).sum(1, keepdims=True))
        res.append(m if a.cpu else xp.asnumpy(m))
    np.savez(f + ".tmp.npz", t=[t for t, _ in S], m=np.concatenate(res).astype(np.float32)); os.replace(f + ".tmp.npz", f)

def measure(job):
    D, T, s, a = job; Lk = st.Lk_(L); fr = []
    z = np.load(os.path.join(a.cache, os.path.basename(stem(D, T, s)) + f"_r{a.relax}.npz")); M = z["m"]
    fields = [(int(t), m.astype(float)) for t, m in zip(z["t"], M)] + [("q", st.load(stem(D, T, s) + "_q.npy"))]
    for t, m in fields:
        b, E = st.blobs(m, Lk, False)
        fr.append(dict(t=t, E=round(E, 2), blobs=[(x["x"], x["y"], x["E"]) for x in b], vort=[list(map(float, v)) for v in gt.vortices(m)] if D > 0 else None))
    es = lambda c: sum(x[2] for x in c)
    last = {k: [c] for k, c in C0.items()}; ser = []
    for f in fr:
        got = {"plus": [], "minus": []}
        for x in f["blobs"]:
            if dist(x, (0, 0)) < a.rcorner: continue
            d = {k: min(dist(x, p) for p in last[k]) for k in last}; k = min(d, key=d.get)
            if d[k] < a.cut: got[k].append(x)
        for k in got:
            if es(got[k]) < a.emin: got[k] = []
            if got[k]: last[k] = [x[:2] for x in got[k]]
        dpm = min((dist(x, y) for x in got["plus"] for y in got["minus"]), default=None)
        ser.append(dict(t=f["t"], plus=got["plus"], minus=got["minus"], dpm=dpm, E=f["E"]))
    r = dict(D=D, T=T, seed=s, frames=fr, cores=ser)
    for k in ("plus", "minus"):
        there = [i for i, f in enumerate(ser) if f[k]]; i = there[-1] if there else -1
        r[k] = dict(E_first=round(sum(x[2] for x in ser[0][k]), 2), E_quench=round(sum(x[2] for x in ser[-1][k]), 2),
                    t_gone=None if i == len(ser) - 1 else ser[i + 1]["t"], last_seen=ser[i]["t"] if there else None, last=ser[i][k] if there else None)
    ds = [f["dpm"] for f in ser if f["dpm"] is not None]; r["dpm_min"] = round(min(ds), 1) if ds else None
    n = len(ser); g = {k: next((i for i in range(n) if not any(f[k] for f in ser[i:])), n) for k in C0}; i = min(g.values()); r["cls"] = "none"
    if i == 0: r["cls"] = "early"
    elif i < n:
        near = min((f["dpm"] for f in ser[:i] if f["dpm"] is not None), default=np.inf); r["dpm_before"] = round(ser[i - 1]["dpm"], 1) if ser[i - 1]["dpm"] else None
        r["cls"] = "approach" if near < a.near else "alone" if max(g.values()) > i else "both_far"
        r["dE"] = [ser[i - 1]["E"], ser[i]["E"]]; r["dt_between"] = None if max(g.values()) == n else ser[max(g.values())]["t"] - ser[i]["t"] if isinstance(ser[max(g.values())]["t"], int) else None
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--relax", type=int, default=500)
    ap.add_argument("--nproc", type=int, default=6); ap.add_argument("--cut", type=float, default=45.0); ap.add_argument("--near", type=float, default=120.0); ap.add_argument("--emin", type=float, default=2.5)
    ap.add_argument("--rcorner", type=float, default=90.0); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--summary", default="smT_v6_summary.json"); a = ap.parse_args()
    dst = os.path.join(OUT, a.summary); assert a.dry or not os.path.exists(dst), dst
    os.makedirs(a.cache, exist_ok=True); t0 = time.time()
    for r in runs(): relax_run(*r, a)
    print(f"relaxed in {time.time() - t0:.0f} s", flush=True)
    with Pool(a.nproc) as pool: rows = pool.map(measure, [(*r, a) for r in runs()], chunksize=1)
    f = lambda c: " ".join(f"({x:.0f},{y:.0f}|{e:.1f})" for x, y, e in c)
    for r in rows:
        print(f"\nD{r['D']} T{r['T']} s{r['seed']}: + gone {r['plus']['t_gone']}  - gone {r['minus']['t_gone']}  dpm_min {r['dpm_min']}  class {r['cls']} {r.get('dpm_before')} {r.get('dE')} E_q {r['cores'][-1]['E']}")
        if not a.verbose: continue
        for i, c in enumerate(r["cores"]):
            if i % 6 == 0 or i >= len(r["cores"]) - 2 or any(c["t"] in (r[k]["t_gone"], r[k]["last_seen"]) for k in ("plus", "minus")):
                print(f"   {c['t']:>8} E {c['E']:6.1f}  + {f(c['plus']):<42} - {f(c['minus'])}")
    if not a.dry: json.dump(rows, open(dst, "w")); print("wrote", dst)
