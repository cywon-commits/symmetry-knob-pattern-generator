"""Handoff 3, section 4: per-run event table from split_v3b_summary.json (analyze_split_v3.py) and
L1_v3_split_summary.json (analyze_L1.py --tag "_h3(_long)?").

theta-vortex lists are cleaned by removing +/- pairs closer than --pair (local pairs created inside tilted regions);
if 8 vortices remain, they are grouped into the 4 cores by nearest same-sign partner and the core sizes d (distance
between the two b = 1 of a core) are reported at the first snapshot (2e4) and at the end.  t_bind = first snapshot from
which every core size stays within 1.5 of its final value.  Valid only where the helix stays in the xy plane
(D >= 0.001 here); for D <= 0.0007 the vortex count explodes (tilted regions) and only the energy classification is used.
Classes: 'unwound' (E_ring < 3), 'annihil' (E_ring drop > 2 within one log interval; time = that interval),
'split_far' (analyze_L1 energy method finds b = 1 blobs, E_ring falls to ~30: b = 1 separated as at D = 0),
'pair_d~20' (analyze_L1 'split' but all cores still two b = 1 at d <= 24, no E_ring drop),
'none' (analyze_L1 intact).
Usage (code/large):  python analyze_split_table_v3.py [--summary split_table_v3_summary.json]
"""
import argparse, json, os
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
ap = argparse.ArgumentParser(); ap.add_argument("--summary", default="split_table_v3_summary.json"); ap.add_argument("--pair", type=float, default=9.5)
a = ap.parse_args(); assert not os.path.exists(os.path.join(OUT, a.summary))
mi = lambda d, L: (d + L/2) % L - L/2

def clean(v, L):
    v = list(v)
    while True:
        best = None
        for i, p in enumerate(v):
            for j, q in enumerate(v):
                if j > i and p[2] != q[2]:
                    d = np.hypot(mi(p[0] - q[0], L), mi(p[1] - q[1], L))
                    if d < a.pair and (best is None or d < best[0]): best = (d, i, j)
        if best is None: return v
        v = [x for k, x in enumerate(v) if k not in best[1:]]

def cores(v, L):
    v = clean(v, L)
    if len(v) != 8: return None
    used, out = set(), []
    for i, p in enumerate(v):
        if i in used: continue
        ds = [(np.hypot(mi(p[0] - q[0], L), mi(p[1] - q[1], L)), j) for j, q in enumerate(v) if j != i and j not in used and q[2] == p[2]]
        if not ds: return None
        d, j = min(ds); used |= {i, j}; out.append(round(float(d), 1))
    return sorted(out)

S = json.load(open(os.path.join(OUT, "split_v3b_summary.json")))
L1 = {(r["L"], r["D"], r["seed"], r["tag"]): r for r in json.load(open(os.path.join(OUT, "L1_v3_split_summary.json")))}
rows = []
for r in S:
    L = r["L"]; q = L1[(L, r["D"], r["seed"], r["tag"])]
    t, E = np.array(r["E_series"]).T; dE = np.diff(E); drops = [(int(t[i + 1]), round(float(dE[i]), 2)) for i in np.where(dE < -2)[0]]
    cs = [(x["t"], cores(x["vort"], L)) for x in r["series"]]
    d0 = cs[0][1]; dfin = cs[-1][1]; tb = None
    if dfin is not None:
        for k in range(len(cs)):
            if all(c is not None and max(abs(np.array(c) - np.array(dfin))) <= 1.5 for _, c in cs[k:]): tb = cs[k][0]; break
    if E[-1] < 3: cls = "unwound"
    elif drops: cls = "annihil"
    elif q["state"] == "split" and q["method"] == "energy": cls = "split_far"
    elif q["state"] == "split" and q["method"] == "burgers" and q["n_b0"] == 0 and E[0] - E[-1] < 5 and (dfin is None or max(dfin) <= 24): cls = "pair_d~20"
    elif q["state"] == "split": cls = "split_other"
    else: cls = "none"
    rows.append(dict(L=L, D=r["D"], seed=r["seed"], tag=r["tag"], t_last=r["t_last"], E_first=round(float(E[0]), 2), E_last=round(float(E[-1]), 2),
                     L1_state=q["state"], n_b2=q["n_b2"], n_b1=q["n_b1"], n_b0=q["n_b0"], method=q["method"], drops=drops,
                     nv_first=len(r["series"][0]["vort"]), nv_last=len(r["series"][-1]["vort"]), d_first=d0, d_final=dfin, t_bind=tb, cls=cls))
json.dump(rows, open(os.path.join(OUT, a.summary), "w"), indent=1)
print(f"{'tag':<9}{'L':<5}{'D':<8}{'s':<3}{'t_last':<9}{'E0':>7}{'Elast':>7}  {'L1':<9}{'b2/b1/b0':<9}{'class':<12}{'drops':<22}d(2e4) -> d(end) [t_bind]")
for x in rows:
    print(f"{x['tag']:<9}{x['L']:<5}{x['D']:<8}{x['seed']:<3}{x['t_last']:<9}{x['E_first']:7.2f}{x['E_last']:7.2f}  {x['L1_state']:<9}"
          f"{x['n_b2']}/{x['n_b1']}/{x['n_b0']:<5}{x['cls']:<12}{str(x['drops']):<22}{x['d_first']} -> {x['d_final']} [{x['t_bind']}]")
