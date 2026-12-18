"""Handoff 2, section 3: chirality T_I from both sides.  Reads ph_L*_k{0.1,0.2}_T*_{stripes,stripes_mixed}_s*_h2.json.
Per run: <|m_chi|> in the first and second half of the measurement window; flagged 'noneq' when the halves differ by more
than 3 sigma (sigma from 10-sample blocks) and by more than 0.02.
Per (kappa, start, L, T): Binder U = 1 - <m^4>/(3 <m^2>^2) with samples pooled over seeds, and the seed-to-seed spread.
Crossings: T where U_L1(T) = U_L2(T) for each pair of sizes (linear interpolation between neighbouring T), per start.
Writes out/large/L3ti_v2_summary.json.
  python analyze_ti.py

Handoff 3, section 5 (options; the defaults above are unchanged):
  --extra _h3          add the runs with this tag (any eq/meas; e.g. L = 512, meas 1.6e6, stripes s0/1, stripes_mixed s2/3)
  --base-L 128,256     keep only these sizes from the base (--tag) runs, e.g. to replace the handoff-2 L = 512 by --extra
  --par                use m_par = m_x cos q + m_y sin q on rows that carry m_chi_x/q_angle (handoff 3 section 0.1);
                       rows without the new keys keep m_chi
  --pooled             also cross U pooled over both starts ('both')
  --dedup              drop base runs whose (L, kappa, T, start, seed) also exists in --extra (a GPU run with the same seed and eq
                       reproduces the base trajectory row by row, so the extra run is the base run extended)
  --boot N             bootstrap error of the crossings: resample seeds of each cell, then 10 blocks inside each run
  --summary NAME       output name in out/large
  python analyze_ti.py --extra _h3 --base-L 128,256 --par --pooled --boot 2000 --summary L3ti_v3_summary.json"""
import argparse, glob, itertools, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="_h2", help="base tag (handoff 2 section 3 runs, eq = 800000)")
ap.add_argument("--extra", default=None, help="additional tag whose runs are added (no eq filter)")
ap.add_argument("--base-L", default=None, help="comma list of sizes kept from the base tag (default all)")
ap.add_argument("--par", action="store_true", help="use m_par where the rotation-invariant keys exist")
ap.add_argument("--dedup", action="store_true", help="drop base runs duplicated by --extra runs (same L, kappa, T, start, seed)")
ap.add_argument("--pooled", action="store_true", help="also give crossings of U pooled over both starts")
ap.add_argument("--boot", type=int, default=0, help="bootstrap resamples for the crossing errors (0 = none)")
ap.add_argument("--summary", default="L3ti_v2_summary.json")
A = ap.parse_args()
BASE_L = None if A.base_L is None else {int(x) for x in A.base_L.split(",")}

def halves(x, blk=10):
    h = len(x)//2; res = []
    for y in (x[:h], x[h:2*h]):
        b = y[:len(y)//blk*blk].reshape(-1, blk).mean(1)
        res.append((float(y.mean()), float(b.std(ddof=1)/np.sqrt(len(b))) if len(b) > 1 else np.nan))
    return res

def series(rows):
    if not A.par: return np.array([r["m_chi"] for r in rows], dtype=float)
    return np.array([r["m_chi_x"]*np.cos(r["q_angle"]) + r["m_chi"]*np.sin(r["q_angle"]) if "q_angle" in r else r["m_chi"]
                     for r in rows], dtype=float)

def load(tag, base):
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, f"ph_L*_k0.[12]_T*_s*{tag}.json"))):
        m = re.search(rf"ph_L(\d+)_k([\d.]+)_T([\d.]+)_(stripes|stripes_mixed)_s(\d+){re.escape(tag)}\.json$", os.path.basename(f))
        if not m: continue
        if base and BASE_L is not None and int(m[1]) not in BASE_L: continue
        d = json.load(open(f)); a = d["args"]
        if base and a["eq"] != 800000: continue            # section 2 (seed repeats) runs share the tag; keep only section 3
        x = series(d["rows"])
        if len(x) < 20: continue
        (h1, e1), (h2, e2) = halves(np.abs(x)); dlt = h2 - h1; sig = np.hypot(e1, e2)
        r = dict(L=int(m[1]), kappa=float(m[2]), T=float(m[3]), start=m[4], seed=int(m[5]), done=bool(d.get("done")), n=len(x),
                 m_abs=float(np.abs(x).mean()), m_abs_h1=h1, m_abs_h2=h2, noneq=bool(abs(dlt) > 3*sig and abs(dlt) > 0.02),
                 U=float(1 - (x**4).mean()/(3*(x**2).mean()**2)), _x=x)
        if A.extra is not None: r.update(tag=tag, meas=a["meas"])
        out.append(r)
    return out

runs = load(A.tag, True) + (load(A.extra, False) if A.extra else [])
if A.dedup and A.extra:
    key = lambda r: (r["L"], r["kappa"], r["T"], r["start"], r["seed"])
    ex = {key(r) for r in runs if r["tag"] == A.extra}
    runs = [r for r in runs if r["tag"] == A.extra or key(r) not in ex]
STARTS = ("stripes", "stripes_mixed") + (("both",) if A.pooled else ())
def binder(x): return float(1 - (x**4).mean()/(3*(x**2).mean()**2))

groups = {}
for r in runs:
    groups.setdefault((r["kappa"], r["start"], r["L"], r["T"]), []).append(r)
    if A.pooled: groups.setdefault((r["kappa"], "both", r["L"], r["T"]), []).append(r)
cells = []
for (k, st, L, T), g in sorted(groups.items()):
    x = np.concatenate([r["_x"] for r in g]); U = binder(x)
    Us = [r["U"] for r in g]
    c = dict(kappa=k, start=st, L=L, T=T, seeds=len(g), U=U, U_seed_spread=float(np.std(Us)) if len(Us) > 1 else None,
             m_abs=float(np.abs(x).mean()), noneq=sum(r["noneq"] for r in g))
    if A.extra is not None: c.update(n=int(len(x)), U_runs=[round(u, 4) for u in Us])
    cells.append(c)

def crossing(c1, c2):
    """temperatures where U(L1) - U(L2) changes sign, linear interpolation."""
    T = sorted(set(c1) & set(c2)); out = []
    d = [c1[t] - c2[t] for t in T]
    for i in range(len(T) - 1):
        if d[i] == 0: out.append(T[i])
        elif d[i]*d[i+1] < 0: out.append(T[i] + (T[i+1] - T[i])*d[i]/(d[i] - d[i+1]))
    return out

Ls = sorted({r["L"] for r in runs})
rng = np.random.default_rng(12345)
def boot_U(g):
    """one hierarchical resample: seeds with replacement, then 10 blocks inside each run with replacement."""
    xs = []
    for i in rng.integers(0, len(g), len(g)):
        b = np.array_split(g[i]["_x"], 10); xs += [b[j] for j in rng.integers(0, 10, 10)]
    return binder(np.concatenate(xs))

cross = []
for k in sorted({c["kappa"] for c in cells}):
    for st in STARTS:
        U = {L: {c["T"]: c["U"] for c in cells if c["kappa"] == k and c["start"] == st and c["L"] == L} for L in Ls}
        bs = []
        for _ in range(A.boot):
            bs.append({L: {T: boot_U(groups[(k, st, L, T)]) for T in U[L]} for L in Ls})
        for L1, L2 in itertools.combinations(Ls, 2):
            x = dict(kappa=k, start=st, L1=L1, L2=L2, T_cross=crossing(U[L1], U[L2]))
            if A.boot:
                tc = [crossing(b[L1], b[L2]) for b in bs]; one = np.array([t[0] for t in tc if len(t) == 1])
                x.update(boot_n=A.boot, boot_frac_single=len(one)/A.boot, boot_frac_none=sum(len(t) == 0 for t in tc)/A.boot,
                         boot_median=float(np.median(one)) if len(one) else None,
                         boot_p16=float(np.percentile(one, 16)) if len(one) else None, boot_p84=float(np.percentile(one, 84)) if len(one) else None,
                         boot_std=float(one.std()) if len(one) > 1 else None)
            cross.append(x)

for r in runs: del r["_x"]
json.dump(dict(runs=runs, cells=cells, crossings=cross, **({"options": vars(A)} if A.extra is not None or A.par or A.boot or A.pooled or A.dedup or BASE_L else {})),
          open(os.path.join(OUT, A.summary), "w"), indent=1)

print("kappa start          L    T      seeds  U        spread   <|m|>   noneq")
for c in cells:
    sp = f"{c['U_seed_spread']:.3f}" if c["U_seed_spread"] is not None else "-"
    print(f"{c['kappa']:<6}{c['start']:<15}{c['L']:<5}{c['T']:<7}{c['seeds']:<7}{c['U']:<9.4f}{sp:<9}{c['m_abs']:<8.3f}{c['noneq']}")
print("\ncrossings")
for x in cross:
    s = f"kappa={x['kappa']} {x['start']:<14} L {x['L1']}-{x['L2']}: {[round(t, 4) for t in x['T_cross']]}"
    if A.boot and x["boot_median"] is not None:
        s += (f"   boot: median {x['boot_median']:.4f}, 16-84% [{x['boot_p16']:.4f}, {x['boot_p84']:.4f}], std {x['boot_std']:.4f}, "
              f"single {x['boot_frac_single']:.2f}, none {x['boot_frac_none']:.2f}")
    elif A.boot: s += f"   boot: no single crossing (none {x['boot_frac_none']:.2f})"
    print(s)
print("\nnon-equilibrated runs (halves differ):")
for r in runs:
    if r["noneq"]: print(f"  L={r['L']} k={r['kappa']} T={r['T']} {r['start']} s{r['seed']}: {r['m_abs_h1']:.3f} -> {r['m_abs_h2']:.3f}")
