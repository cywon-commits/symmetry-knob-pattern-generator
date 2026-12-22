"""Handoff 6, section 1: protection threshold from smectic-equilibrium start fields.  Same measures and criteria as
analyze_pair_v5.py (imported, not copied); this file only selects the finished handoff-6 runs (tags _h6_sm_d12, _h6_sm_d18,
_h6_sm_d12_early) and adds
  d_max_early  largest same-sign vortex distance of either core up to t = 2e4 (clean frames only; early runs: every 1e3 steps)
  ev_drop      recomputed on the 1e4-step grid (the early runs log every 1e3 steps; there the start-up relaxation alone drops
               E_ring by > 2 per interval, which is not an event)
  event        first time of a core disc net-charge change, an E_ring drop > 2 in one log interval, or a b = 1 distance > 30
Writes out/large/<--summary> (refuses to overwrite).  CPU only.
Usage (code/large):  python analyze_pair_v6.py --summary pair_v6_stage1_summary.json [--nproc 4] [--dry]"""
import argparse, glob, json, os, re, sys
ap = argparse.ArgumentParser(); ap.add_argument("--summary", default="pair_v6_summary.json"); ap.add_argument("--nproc", type=int, default=4)
ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
argv, sys.argv = sys.argv, sys.argv[:1]          # analyze_pair_v5 parses the command line on import: give it its defaults
import analyze_pair_v5 as v5
sys.argv = argv
OUT = v5.OUT

def one(job):
    r = v5.one(job); ds = [x for t, p, m in r["d_series"] if t <= 20000 for x in (p, m) if x is not None]
    r["d_max_early"] = max(ds) if ds else None
    log = {x["t"]: x["E_ring"] for x in json.load(open(os.path.join(OUT, f"unw_L{r['L']}_D{r['D']}_s{r['seed']}{r['tag']}.json"))) if x["t"] % 10000 == 0}
    ts = sorted(log); dr = [[u, round(log[t] - log[u], 2)] for t, u in zip(ts[:-1], ts[1:]) if log[t] - log[u] > v5.A.drop]
    r["drops"] = dr[:10]; r["ev_drop"] = dr[0][0] if dr else None
    ev = [t for t in (r["ev_net"], r["ev_drop"], r["ev_far"]) if t is not None]; r["event"] = min(ev) if ev else None
    return r

if __name__ == "__main__":
    dst = os.path.join(OUT, a.summary); assert a.dry or not os.path.exists(dst), dst
    jobs = []
    for f in glob.glob(os.path.join(OUT, "unw_L*_h6_sm_d*.done")):
        g = re.match(r"unw_L(\d+)_D([\d.]+)_s(\d+)(_h6_sm_d\d+(?:_early)?)\.done$", os.path.basename(f))
        if g: jobs.append((int(g[1]), float(g[2]), int(g[3]), g[4]))
    jobs.sort(key=lambda j: (j[3], j[0], j[1], j[2]))
    with v5.Pool(a.nproc) as pool: rows = pool.map(one, jobs, chunksize=1)
    for r in rows:
        print(f"L{r['L']} {r['tag'][4:]:<13} D{r['D']:<7} s{r['seed']} t_end {r['t_end']:>7} E {r['E_first']:>6}->{r['E_last']:<6} event {r['event']} "
              f"(net {r['ev_net']} drop {r['ev_drop']} far {r['ev_far']}) dmax_early {r['d_max_early']} clean {r['clean_frac']} d_last {r['d_last']} db_last {r['db_last']}")
    if not a.dry: json.dump(rows, open(dst, "w"), indent=1); print("wrote", dst)
