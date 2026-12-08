"""Handoff 2, section 3: chirality T_I from both sides.  Reads ph_L*_k{0.1,0.2}_T*_{stripes,stripes_mixed}_s*_h2.json.
Per run: <|m_chi|> in the first and second half of the measurement window; flagged 'noneq' when the halves differ by more
than 3 sigma (sigma from 10-sample blocks) and by more than 0.02.
Per (kappa, start, L, T): Binder U = 1 - <m^4>/(3 <m^2>^2) with samples pooled over seeds, and the seed-to-seed spread.
Crossings: T where U_L1(T) = U_L2(T) for each pair of sizes (linear interpolation between neighbouring T), per start.
Writes out/large/L3ti_v2_summary.json.
  python analyze_ti.py"""
import glob, itertools, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")

def halves(x, blk=10):
    h = len(x)//2; res = []
    for y in (x[:h], x[h:2*h]):
        b = y[:len(y)//blk*blk].reshape(-1, blk).mean(1)
        res.append((float(y.mean()), float(b.std(ddof=1)/np.sqrt(len(b))) if len(b) > 1 else np.nan))
    return res

runs = []
for f in sorted(glob.glob(os.path.join(OUT, "ph_L*_k0.[12]_T*_s*_h2.json"))):
    m = re.search(r"ph_L(\d+)_k([\d.]+)_T([\d.]+)_(stripes|stripes_mixed)_s(\d+)_h2\.json$", os.path.basename(f))
    if not m: continue
    d = json.load(open(f)); a = d["args"]
    if a["eq"] != 800000: continue            # section 2 (seed repeats) runs share the tag; keep only section 3
    x = np.array([r["m_chi"] for r in d["rows"]], dtype=float)
    if len(x) < 20: continue
    (h1, e1), (h2, e2) = halves(np.abs(x)); dlt = h2 - h1; sig = np.hypot(e1, e2)
    runs.append(dict(L=int(m[1]), kappa=float(m[2]), T=float(m[3]), start=m[4], seed=int(m[5]), done=bool(d.get("done")), n=len(x),
                     m_abs=float(np.abs(x).mean()), m_abs_h1=h1, m_abs_h2=h2, noneq=bool(abs(dlt) > 3*sig and abs(dlt) > 0.02),
                     U=float(1 - (x**4).mean()/(3*(x**2).mean()**2)), _x=x))

groups = {}
for r in runs: groups.setdefault((r["kappa"], r["start"], r["L"], r["T"]), []).append(r)
cells = []
for (k, st, L, T), g in sorted(groups.items()):
    x = np.concatenate([r["_x"] for r in g]); U = float(1 - (x**4).mean()/(3*(x**2).mean()**2))
    Us = [r["U"] for r in g]
    cells.append(dict(kappa=k, start=st, L=L, T=T, seeds=len(g), U=U, U_seed_spread=float(np.std(Us)) if len(Us) > 1 else None,
                      m_abs=float(np.abs(x).mean()), noneq=sum(r["noneq"] for r in g)))

def crossing(c1, c2):
    """temperatures where U(L1) - U(L2) changes sign, linear interpolation."""
    T = sorted(set(c1) & set(c2)); out = []
    d = [c1[t] - c2[t] for t in T]
    for i in range(len(T) - 1):
        if d[i] == 0: out.append(T[i])
        elif d[i]*d[i+1] < 0: out.append(T[i] + (T[i+1] - T[i])*d[i]/(d[i] - d[i+1]))
    return out

cross = []
for k in sorted({c["kappa"] for c in cells}):
    for st in ("stripes", "stripes_mixed"):
        U = {L: {c["T"]: c["U"] for c in cells if c["kappa"] == k and c["start"] == st and c["L"] == L} for L in (128, 256, 512)}
        for L1, L2 in itertools.combinations((128, 256, 512), 2):
            cross.append(dict(kappa=k, start=st, L1=L1, L2=L2, T_cross=crossing(U[L1], U[L2])))

for r in runs: del r["_x"]
json.dump(dict(runs=runs, cells=cells, crossings=cross), open(os.path.join(OUT, "L3ti_v2_summary.json"), "w"), indent=1)

print("kappa start          L    T      seeds  U        spread   <|m|>   noneq")
for c in cells:
    sp = f"{c['U_seed_spread']:.3f}" if c["U_seed_spread"] is not None else "-"
    print(f"{c['kappa']:<6}{c['start']:<15}{c['L']:<5}{c['T']:<7}{c['seeds']:<7}{c['U']:<9.4f}{sp:<9}{c['m_abs']:<8.3f}{c['noneq']}")
print("\ncrossings")
for x in cross: print(f"kappa={x['kappa']} {x['start']:<14} L {x['L1']}-{x['L2']}: {[round(t, 4) for t in x['T_cross']]}")
print("\nnon-equilibrated runs (halves differ):")
for r in runs:
    if r["noneq"]: print(f"  L={r['L']} k={r['kappa']} T={r['T']} {r['start']} s{r['seed']}: {r['m_abs_h1']:.3f} -> {r['m_abs_h2']:.3f}")
