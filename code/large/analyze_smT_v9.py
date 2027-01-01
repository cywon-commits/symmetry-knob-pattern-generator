"""Handoff 9, section 3: does one core vanish on its own at T = 0.05?  Same D in two boxes (256 x 256, 576 x 384), runs _h9_T0.05.
analyze_smT_v6.py carried over to rectangular boxes; no corner region is left out (the exactly periodic start fields have no corner defects).
Every snapshot is relaxed --relax (500) steps at T = 0 (GPU batches, float32; --cpu for numpy), then per frame:
  E, mz2 (box mean), n_vortex (theta vortices, pairs not removed), energy blobs (analyze_pair_v7.blobs, E > 1.5) assigned to the two
  cores: a blob belongs to the core whose last position(s) is nearest, if within --cut (45); other blobs are kept as 'rest'.
Criteria (fixed in docs/handoff_large9.md before the results):
  gone      first snapshot from which the blob energies of a core add up to < 2.5 until the end
  alone     in the first 'gone' frame the other core is still there, and the distance of the two cores (nearest blobs) was never
            below Lx/4 up to then.  Only this counts as the Z2 signal
  both_far  both cores gone in the same snapshot interval, distance never below Lx/4
  approach  distance fell below Lx/4 before the first loss (+/- annihilation)
  none      both cores there to the end;   early: a core is missing already in the first snapshot (not resolved)
  t_tilt    first snapshot with n_vortex > Lx/8 that also holds in the next one (not for D = 0)
Also: late = mean and linear change of relaxed E and mz2 over the last 3e5 steps (is the end state at rest?).
Finished runs (.done) only.  Writes out/large/<--summary> (refuses to overwrite).
Usage (code/large):
  python analyze_smT_v9.py --cache <dir> --D 0.0003,0.0006,0.0012 --summary smT_v9_stage1_summary.json [--nproc 6] [--dry] [--verbose]
  python analyze_smT_v9.py --check --cache <dir>      (some frames of handoff 6, L = 384, against smT_v6_summary.json)"""
import argparse, glob, json, os, re, time
import numpy as np
from multiprocessing import Pool
import analyze_pair_v7 as p7
OUT = p7.OUT; BOXES = ((256, 256), (576, 384)); EMIN = 2.5

def stem(box, D, s): return os.path.join(OUT, f"unw_L{box[0]}_D{D}_s{s}_h9_T0.05_Ly{box[1]}")
def snaps(st):
    t = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1))
    return sorted((t(p), p) for p in glob.glob(glob.escape(st) + "_snap*.npz"))

def relax(ms, box, D, n, cpu=False):
    if cpu: xp = np
    else: import cupy as xp
    dt = 0.4; den = 1 + dt*xp.asarray(p7.Lk_(*box), xp.float32); dn = xp.stack([den, den, den + dt*2*D]); m = xp.asarray(ms, xp.float32)
    for _ in range(n):
        m = xp.fft.irfft2(xp.fft.rfft2(m, axes=(-2, -1))/dn, s=box, axes=(-2, -1)).astype(xp.float32); m /= xp.sqrt((m*m).sum(1, keepdims=True))
    return (m if cpu else xp.asnumpy(m)).astype(np.float32)

def cache_file(a, box, D, s): return os.path.join(a.cache, os.path.basename(stem(box, D, s)) + f"_r{a.relax}.npz")
def relax_run(a, box, D, s):
    f = cache_file(a, box, D, s)
    if os.path.exists(f): return
    S = snaps(stem(box, D, s)); nb = 10 if box[0] < 400 else 4
    res = [relax(np.stack([p7.load(p) for _, p in S[i:i + nb]]), box, D, a.relax, a.cpu) for i in range(0, len(S), nb)]
    np.savez(f + ".tmp.npz", t=[t for t, _ in S], m=np.concatenate(res)); os.replace(f + ".tmp.npz", f)

def frame(t, m, box, Lk):
    m = m.astype(float); b, E = p7.blobs(m, Lk)
    return dict(t=int(t), E=round(E, 2), mz2=round(float((m[2]**2).mean()), 4), n_vortex=len(p7.vortices(m)), blobs=[(x["x"], x["y"], x["E"]) for x in b])

def follow(fr, box, cut):
    """blobs of every frame -> cores.  Positions of a core that is not seen stay at the last place."""
    last = {"plus": [(box[0]/4 + .5, box[1]/2 + .5)], "minus": [(3*box[0]/4 + .5, box[1]/2 + .5)]}; ser = []
    for f in fr:
        got = {"plus": [], "minus": []}; rest = []
        for x in f["blobs"]:
            d = {k: min(p7.dist(x, p, box) for p in last[k]) for k in last}; k = min(d, key=d.get)
            (got[k] if d[k] < cut else rest).append(x)
        for k in got:
            if sum(x[2] for x in got[k]) < EMIN: got[k] = []
            if got[k]: last[k] = [x[:2] for x in got[k]]
        dpm = min((p7.dist(x, y, box) for x in got["plus"] for y in got["minus"]), default=None)
        ser.append(dict(t=f["t"], plus=got["plus"], minus=got["minus"], rest=rest, dpm=None if dpm is None else round(dpm, 1)))
    return ser

def classify(fr, ser, box, D):
    n = len(ser); near = box[0]/4; r = {}; g = {}
    for k in ("plus", "minus"):
        i = max((i for i, f in enumerate(ser) if f[k]), default=-1) + 1; g[k] = i
        r[k] = dict(t_gone=ser[i]["t"] if i < n else None, last_seen=ser[i - 1]["t"] if i else None, last=ser[i - 1][k] if i else None)
    i = min(g.values()); ds = [f["dpm"] for f in ser[:i] if f["dpm"] is not None]; r["dpm_min_before"] = min(ds, default=None); r["t_first"] = ser[i]["t"] if i < n else None
    if i == 0: r["cls"] = "early"
    elif i == n: r["cls"] = "none"
    elif min(ds, default=np.inf) < near: r["cls"] = "approach"
    else: r["cls"] = "alone" if max(g.values()) > i else "both_far"
    j = max(g.values()); r["t_second"] = ser[j]["t"] if i < n and j < n else None
    r["frames_after_first"] = n - i                                     # small: the 'stays gone' criterion rests on few frames
    nv = [f["n_vortex"] for f in fr]; c = [q for q in range(n - 1) if nv[q] > box[0]/8 and nv[q + 1] > box[0]/8]
    r["t_tilt"] = fr[c[0]]["t"] if c and D > 0 else None; r["n_vortex_last"] = nv[-1]
    L = [f for f in fr if f["t"] >= fr[-1]["t"] - 300000]; t = np.array([f["t"] for f in L], float)
    for k in ("E", "mz2"):
        y = np.array([f[k] for f in L]); sl = float(np.polyfit(t, y, 1)[0]*3e5) if len(L) > 2 else None
        r["late_" + k] = dict(mean=round(float(y.mean()), 4), sd=round(float(y.std()), 4), change=None if sl is None else round(sl, 4))
    return r

def measure(job):
    a, box, D, s = job; z = np.load(cache_file(a, box, D, s)); Lk = p7.Lk_(*box); fr = [frame(t, m, box, Lk) for t, m in zip(z["t"], z["m"])]
    ser = follow(fr, box, a.cut); return dict(Lx=box[0], Ly=box[1], D=D, delta=round(D*box[0]**2, 1), seed=s, **classify(fr, ser, box, D), frames=fr, cores=ser)

def check(a):
    """frames of handoff 6 (same relaxation): E and blobs must agree with smT_v6_summary.json."""
    box = (384, 384); Lk = p7.Lk_(*box); bad = 0
    for r in json.load(open(os.path.join(OUT, "smT_v6_summary.json"))):
        if (r["T"], r["seed"]) != (0.05, 0): continue
        S = dict(snaps(os.path.join(OUT, f"unw_L384_D{r['D']}_s0_h6_smT0.05"))); F = [f for f in r["frames"] if f["t"] in S][::10]
        if not F: print("D", r["D"], ": no handoff-6 snapshots on disk"); bad += 1; continue
        M = relax(np.stack([p7.load(S[f["t"]]) for f in F]), box, r["D"], a.relax, a.cpu)
        for f, m in zip(F, M):
            n = frame(f["t"], m, box, Lk); o = sorted(map(tuple, f["blobs"])); w = sorted(map(tuple, n["blobs"]))
            dev = max((abs(u - v) for p, q in zip(o, w) for u, v in zip(p, q)), default=0); ok = len(o) == len(w) and abs(n["E"] - f["E"]) < 0.1 and dev < 0.5; bad += not ok
            print(f"D{r['D']} t {f['t']}: E {f['E']} / {n['E']}, blobs {len(o)} / {len(w)}, largest difference {dev:.2f}", "ok" if ok else "DIFFERENT")
    print("CHECK OK" if not bad else f"CHECK: {bad} problems")

def table(rows):
    from scipy.stats import fisher_exact
    med = lambda v: f"{int(np.median(v))} ({min(v)}-{max(v)})" if v else "-"
    print("\n   D      box  delta  n  alone both_far approach none early | t_first median (range) | t_tilt median (range) | tilt before first loss")
    cnt = {}
    for D in sorted({r["D"] for r in rows}):
        for Lx in sorted({r["Lx"] for r in rows}):
            R = [r for r in rows if r["D"] == D and r["Lx"] == Lx]
            if not R: continue
            c = {k: sum(r["cls"] == k for r in R) for k in ("alone", "both_far", "approach", "none", "early")}; cnt[D, Lx] = (c["alone"], len(R))
            o = [r for r in R if r["t_first"] and r["t_tilt"]]
            print(f"{D:<8} {Lx} {D*Lx**2:6.0f} {len(R):>2}  " + "  ".join(f"{v:>5}" for v in c.values()), "|", med([r["t_first"] for r in R if r["t_first"]]), "|", med([r["t_tilt"] for r in R if r["t_tilt"]]), "|", f"{sum(r['t_tilt'] < r['t_first'] for r in o)}/{len(o)}")
        if (D, 256) in cnt and (D, 576) in cnt:
            (p, n), (q, k) = cnt[D, 256], cnt[D, 576]; print(f"         Fisher exact (alone, 256 against 576, two-sided): p = {fisher_exact([[p, n - p], [q, k - q]])[1]:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--D", default="0.0,0.00015,0.0003,0.0006,0.0012,0.0024")
    ap.add_argument("--relax", type=int, default=500); ap.add_argument("--cut", type=float, default=45.0); ap.add_argument("--nproc", type=int, default=6)
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--verbose", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--unfinished", action="store_true", help="also take runs without .done (testing; needs --dry)"); ap.add_argument("--summary", default="smT_v9_summary.json"); a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    if a.check: check(a); raise SystemExit
    assert a.dry or not a.unfinished; dst = os.path.join(OUT, a.summary); assert a.dry or not os.path.exists(dst), dst
    J = [(a, box, float(D), s) for D in a.D.split(",") for box in BOXES for s in range(6) if os.path.exists(stem(box, float(D), s) + ".done") or a.unfinished and len(snaps(stem(box, float(D), s))) > 2]
    t0 = time.time()
    for j in J: relax_run(*j)
    print(f"{len(J)} runs relaxed in {time.time() - t0:.0f} s", flush=True)
    with Pool(a.nproc) as pool: rows = pool.map(measure, J, chunksize=1)
    f = lambda c: " ".join(f"({x:.0f},{y:.0f}|{e:.1f})" for x, y, e in c)
    for r in rows:
        print(f"L{r['Lx']} D{r['D']} s{r['seed']}: {r['cls']:<8} + gone {r['plus']['t_gone']}  - gone {r['minus']['t_gone']}  dpm_min {r['dpm_min_before']}  tilt {r['t_tilt']}  nv_last {r['n_vortex_last']}  late E {r['late_E']}  mz2 {r['late_mz2']}")
        if a.verbose:
            for g, c in zip(r["frames"], r["cores"]): print(f"   {c['t']:>8} E {g['E']:6.1f} mz2 {g['mz2']:.3f} nv {g['n_vortex']:>3}  + {f(c['plus']):<36} - {f(c['minus']):<36} rest {f(c['rest'])}")
    table(rows)
    if not a.dry: json.dump(rows, open(dst, "w")); print("wrote", dst)
