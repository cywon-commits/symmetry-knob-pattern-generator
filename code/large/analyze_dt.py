"""Handoff 3, section 2: time-step (dt) dependence of the kappa = 0 transition.
Measured branch energies (out/large/fo_dt*_v3_summary.json / L1fo_v2_summary.json from analyze_firstorder.py) are
compared with the Hartree closure of code/hartree_c.py at the same dt and L = 256.  hartree_c.py writes out/short3 when
run as a script, so only its function definitions (everything before `out = {}`) are executed here; nothing is written
outside out/large.

Per dt: ordered (stripes) and disordered Hartree energies on a 0.01 T grid (ordered branch by continuation from T = 0.02),
linearly interpolated to the measured temperatures.  Writes out/large/dt_hartree_v3_summary.json."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, ".."); OUT = os.path.join(HERE, "../../out/large")
ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=256); ap.add_argument("--dts", default="0.4,0.2,0.1")
ap.add_argument("--summary", default="dt_hartree_v3_summary.json")
ap.add_argument("--fo", default="0.4=L1fo_v2_summary.json,0.2=fo_dt0.2_v3_summary.json,0.1=fo_dt0.1_v3_summary.json",
                help="dt=analyze_firstorder summary pairs (out/large) with the measured energies"); a = ap.parse_args()

sys.path.insert(0, CODE)
src = open(os.path.join(CODE, "hartree_c.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(CODE, "hartree_c.py"), "__name__": "hartree_c_defs"}
exec(compile(src[:src.index("\nout = {}")], "hartree_c.py", "exec"), ns)
setup, disordered, ordered = ns["setup"], ns["disordered"], ns["ordered"]

Lk, lp, lm = setup(a.L); res = {}
for dt in [float(x) for x in a.dts.split(",")]:
    Ts = np.round(np.arange(0.02, 0.7001, 0.01), 3); rows = []; g1, g2 = 1e-3, 5e-3; alive = True
    for T in Ts:
        dis = disordered(T, Lk, dt); o = ordered(T, lp, lm, dt, g1, g2) if alive else None
        if o is None: alive = False
        else: g1, g2 = o["g1"], o["g2"]
        rows.append(dict(T=float(T), E_dis=dis["E"], E_ord=(o["E"] if o else None)))
    last = [r for r in rows if r["E_ord"] is not None][-1]
    res[str(dt)] = dict(rows=rows, ordered_end=last["T"])
    print(f"dt={dt}: ordered branch ends at T={last['T']}")

def interp(dt, T, key):
    R = [r for r in res[str(dt)]["rows"] if r[key] is not None]; x = [r["T"] for r in R]; y = [r[key] for r in R]
    return float(np.interp(T, x, y)) if x[0] <= T <= x[-1] else None

def branches(fn, L):
    """measured mean E per T at size L from an analyze_firstorder summary"""
    p = os.path.join(OUT, fn)
    if not os.path.exists(p): return {}
    return {r["T"]: r["E_mean"] for r in json.load(open(p))["per_LT"] if r["L"] == L}

cmp = []
for dt, fn in (p.split("=", 1) for p in a.fo.split(",")):
    for T, E in sorted(branches(fn, a.L).items()):
        if dt not in res: continue
        eo, ed = interp(float(dt), T, "E_ord"), interp(float(dt), T, "E_dis")
        cmp.append(dict(dt=float(dt), T=T, E_meas=E, E_hartree_ord=eo, E_hartree_dis=ed,
                        rel_ord=(E/eo - 1 if eo else None), rel_dis=(E/ed - 1 if ed else None)))
print(f"{'dt':<5}{'T':<7}{'E_meas':<10}{'H_ord':<10}{'H_dis':<10}{'meas/ord-1':<12}{'meas/dis-1':<12}")
f = lambda v, w=10, p=4: f"{v:<{w}.{p}f}" if isinstance(v, float) else f"{'-':<{w}}"
for c in cmp:
    print(f"{c['dt']:<5}{c['T']:<7}{f(c['E_meas'])}{f(c['E_hartree_ord'])}{f(c['E_hartree_dis'])}{f(c['rel_ord'], 12, 3)}{f(c['rel_dis'], 12, 3)}")
json.dump(dict(L=a.L, hartree={k: v for k, v in res.items()}, compare=cmp), open(os.path.join(OUT, a.summary), "w"), indent=1)
