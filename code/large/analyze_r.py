"""Handoff 3, section 6: eta_2 -> 1/4 in R (kappa = 0.3).  Reads ph_L*_k0.3_T*_stripes_s*{,_h2,_h3}.json with 0.9 <= T <= 1.05
(handoff 1 untagged: seed 0, eq = meas = 2e5; handoff 2 _h2: seeds 1, 2, eq = meas = 2e5; handoff 3 _h3: L = 512, 1024,
seeds 0, 1, eq 4e5, meas 8e5).  _h3_re runs are skipped (they reproduce the _h2 runs row by row).
Per run:
  eta2        mean of the per-row eta_2 (log-log slope of G2 on [2P, L/4], as stored by large_phase.py), and its two halves
  eta2_G      eta_2 fitted to the time-averaged G2 on the same window
  eta_eff     running exponent of the time-averaged G2 on fixed windows r in [32, 64], [64, 128], [128, 256] (where r <= L/4):
              L-independent and r-independent in a KT (quasi-long-range) phase, growing with r above T_KT
  n_half      mean number of +-1/2 disclinations, rho = n_half / L^2, and its two halves
  C           L^2 var(E) / T^2 from E_series (handoff 3 runs only)
Per (L, T, src) with src = 'old' (handoff 1+2) or 'h3': seed mean and half spread.
Crossings per L and src: T where eta2 = 1/4 and where rho = 1e-4 (linear in T, log rho), and eta2 at that rho-crossing.
Writes out/large/<--summary> and a figure out/large/<--fig>.
  python analyze_r.py --summary r_k0.3_v3_summary.json --fig r_eta2_k0.3_v3.png"""
import argparse, glob, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
ap = argparse.ArgumentParser()
ap.add_argument("--summary", default="r_k0.3_v3_summary.json"); ap.add_argument("--fig", default="r_eta2_k0.3_v3.png")
ap.add_argument("--rho", type=float, default=1e-4, help="+-1/2 density threshold that marks the rise of n_half")
A = ap.parse_args()
P = 16.0; WIN = ((32, 64), (64, 128), (128, 256))

def fit(r, g, lo, hi):
    s = (r >= lo) & (r <= hi) & (g > 1e-6)
    return float(-np.polyfit(np.log(r[s]), np.log(g[s]), 1)[0]) if s.sum() > 3 else None

runs = []
for f in sorted(glob.glob(os.path.join(OUT, "ph_L*_k0.3_T*_stripes_s*.json"))):
    m = re.search(r"ph_L(\d+)_k0\.3_T([\d.]+)_stripes_s(\d+)(_h2|_h3)?\.json$", os.path.basename(f))
    if not m: continue
    L, T, seed, tag = int(m[1]), float(m[2]), int(m[3]), m[4] or ""
    if not (0.9 <= T <= 1.05) or L < 256: continue
    d = json.load(open(f)); R = d["rows"]
    if len(R) < 20: continue
    e2 = np.array([r["eta2"] for r in R], float); nh = np.array([r["n_half"] for r in R], float); h = len(R)//2
    G = np.mean([r["G2"] for r in R], 0); rg = 4.0*np.arange(len(G))      # G2 stored at r = 0, 4, 8, ...
    E = np.array([e[1] for e in d.get("E_series", [])])
    runs.append(dict(L=L, T=T, seed=seed, tag=tag, src="h3" if tag == "_h3" else "old", eq=d["args"]["eq"], meas=d["args"]["meas"], n=len(R),
                     eta2=float(np.nanmean(e2)), eta2_h1=float(np.nanmean(e2[:h])), eta2_h2=float(np.nanmean(e2[h:])),
                     eta2_G=fit(rg, G, 2*P, L/4), eta_eff={f"{lo}-{hi}": fit(rg, G, lo, hi) for lo, hi in WIN if hi <= L/4},
                     n_half=float(nh.mean()), n_half_h1=float(nh[:h].mean()), n_half_h2=float(nh[h:].mean()), rho=float(nh.mean()/L**2),
                     C=(float(L**2*E.var()/T**2) if len(E) > 20 else None)))

cells = {}
for r in runs: cells.setdefault((r["L"], r["src"], r["T"]), []).append(r)
def mean_sp(v):
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), float(np.ptp(v)/2) if len(v) > 1 else None) if v else (None, None)
rows = []
for (L, src, T), g in sorted(cells.items()):
    c = dict(L=L, src=src, T=T, seeds=[r["seed"] for r in g])
    for k in ("eta2", "eta2_G", "n_half", "rho", "C"):
        c[k], c[k + "_sp"] = mean_sp([r[k] for r in g])
    for w in {w for r in g for w in r["eta_eff"]}:
        c["eta_" + w], _ = mean_sp([r["eta_eff"].get(w) for r in g])
    rows.append(c)

def cross(T, y, level, logy=False):
    out = []
    for i in range(len(T) - 1):
        a, b = (np.log(y[i]), np.log(y[i+1])) if logy else (y[i], y[i+1]); l = np.log(level) if logy else level
        if (a - l)*(b - l) <= 0 and a != b: out.append(float(T[i] + (T[i+1] - T[i])*(l - a)/(b - a)))
    return out
crossings = []
for L, src in sorted({(c["L"], c["src"]) for c in rows}):
    cs = sorted([c for c in rows if c["L"] == L and c["src"] == src], key=lambda c: c["T"]); T = [c["T"] for c in cs]
    t14 = cross(T, [c["eta2"] for c in cs], 0.25); tr = cross(T, [c["rho"] for c in cs], A.rho, logy=True)
    e_at = [float(np.interp(t, T, [c["eta2"] for c in cs])) for t in tr]
    crossings.append(dict(L=L, src=src, T_eta2_quarter=t14, T_rho=tr, eta2_at_T_rho=e_at, rho_level=A.rho))

json.dump(dict(runs=runs, cells=rows, crossings=crossings), open(os.path.join(OUT, A.summary), "w"), indent=1)
f = lambda v, p=3: f"{v:.{p}f}" if isinstance(v, float) else "-"
print(f"{'L':<6}{'src':<5}{'T':<7}{'seeds':<10}{'eta2':<14}{'eta2_G':<8}{'eta32-64':<9}{'eta64-128':<10}{'eta128-256':<11}{'n_half':<14}{'rho*1e5':<9}C")
for c in rows:
    print(f"{c['L']:<6}{c['src']:<5}{c['T']:<7}{str(c['seeds']):<10}{f(c['eta2'])+' ±'+f(c['eta2_sp']):<14}{f(c['eta2_G']):<8}"
          f"{f(c.get('eta_32-64')):<9}{f(c.get('eta_64-128')):<10}{f(c.get('eta_128-256')):<11}{f(c['n_half'],1)+' ±'+f(c['n_half_sp'],1):<14}"
          f"{f(c['rho']*1e5 if c['rho'] else None,2):<9}{f(c['C'])}")
print("\ncrossings")
for x in crossings:
    print(f"L={x['L']:<5}{x['src']:<4} eta2=1/4 at {[round(t,4) for t in x['T_eta2_quarter']]}; rho={A.rho:g} at {[round(t,4) for t in x['T_rho']]}, eta2 there {[round(e,3) for e in x['eta2_at_T_rho']]}")
print("\nhalves (eta2, n_half) of handoff-3 runs")
for r in runs:
    if r["src"] == "h3": print(f"  L={r['L']} T={r['T']} s{r['seed']}: eta2 {r['eta2_h1']:.3f} -> {r['eta2_h2']:.3f}   n_half {r['n_half_h1']:.1f} -> {r['n_half_h2']:.1f}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for L, src in sorted({(c["L"], c["src"]) for c in rows}):
        cs = sorted([c for c in rows if c["L"] == L and c["src"] == src], key=lambda c: c["T"]); T = [c["T"] for c in cs]
        lab = f"L={L} ({src})"; ls = "-" if src == "h3" else "--"
        ax[0].errorbar(T, [c["eta2"] for c in cs], yerr=[c["eta2_sp"] or 0 for c in cs], ls=ls, marker="o", ms=3, label=lab)
        ax[1].semilogy(T, [c["rho"] for c in cs], ls=ls, marker="o", ms=3, label=lab)
        if src == "h3":
            for w, mk in (("32-64", "o"), ("64-128", "s"), ("128-256", "^")):
                y = [c.get("eta_" + w) for c in cs]
                if any(v is not None for v in y): ax[2].plot(T, [np.nan if v is None else v for v in y], ls=ls, marker=mk, ms=3, label=f"L={L} r {w}")
    for a_ in (ax[0], ax[2]): a_.axhline(0.25, color="k", lw=0.6); a_.set_ylim(0, 1.0); a_.set_xlabel("T")
    ax[1].axhline(A.rho, color="k", lw=0.6); ax[1].set_xlabel("T")
    ax[0].set_ylabel("eta_2 (fit [2P, L/4])"); ax[1].set_ylabel("n_half / L^2"); ax[2].set_ylabel("eta_eff of <G2> on r window")
    for a_ in ax: a_.legend(fontsize=7); a_.set_xlim(0.935, 1.005)
    ax[0].set_title("kappa = 0.3"); fig.tight_layout(); fig.savefig(os.path.join(OUT, A.fig), dpi=130)
except Exception as e:
    print("figure skipped:", e)
