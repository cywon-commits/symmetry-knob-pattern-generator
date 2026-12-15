"""Handoff 2, section 1: is the kappa = 0 (C) transition first order?  Reads ph_L*_k0.0_T*_{stripes,quench}_s*_h2.json (E_series).
Per run: mean energy per site in the two halves of the measurement window (equilibration check), switching events
(E crossing the midpoint between the two branch energies), and the energy histogram.
Per (L, T): pooled P(E) over starts and seeds, energy Binder cumulant V_L = 1 - <E^4>/(3 <E^2>^2), bimodality
(two maxima of the smoothed histogram, depth of the minimum between them relative to the lower peak), hysteresis
(|<E>_stripes - <E>_quench| / pooled std).  Writes out/large/L1fo_v2_summary.json and a figure out/large/fo_PE.png."""
import argparse, glob, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
ap = argparse.ArgumentParser(); ap.add_argument("--bins", type=int, default=80); ap.add_argument("--tag", default="_h2")
ap.add_argument("--summary", default="L1fo_v2_summary.json")
ap.add_argument("--kappa", type=float, default=0.0, help="kappa of the runs (handoff 3 section 1: 0.02-0.08)")
ap.add_argument("--fig", default="fo_PE.png", help="figure name in out/large; use a new name for new data"); a = ap.parse_args()
KS = str(a.kappa)   # as in the file names: k0.0, k0.02, ...

runs = []
for f in sorted(glob.glob(os.path.join(OUT, f"ph_L*_k{KS}_T*_s*{a.tag}.json"))):
    m = re.search(rf"ph_L(\d+)_k{re.escape(KS)}_T([\d.]+)_(stripes|quench)_s(\d+){re.escape(a.tag)}\.json$", f)
    if not m: continue
    d = json.load(open(f)); E = np.array([e[1] for e in d.get("E_series", [])])
    if len(E) < 20: continue
    runs.append(dict(L=int(m[1]), T=float(m[2]), start=m[3], seed=int(m[4]), done=bool(d.get("done")), E=E))

def smooth_hist(E, lo, hi, bins):
    h, edges = np.histogram(E, bins=bins, range=(lo, hi), density=True)
    from scipy.ndimage import gaussian_filter1d
    hs = gaussian_filter1d(h, 2.0, mode="constant")   # ~2-bin smoothing; raise --bins for long series
    return hs, 0.5*(edges[1:] + edges[:-1])

def bimodality(hs):
    pk = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i-1] and hs[i] > hs[i+1] and hs[i] > 0.2*hs.max()]
    if len(pk) < 2: return dict(n_peaks=len(pk), dip=None)
    i, j = sorted(sorted(pk, key=lambda p: -hs[p])[:2]); valley = hs[i:j+1].min()
    return dict(n_peaks=len(pk), dip=float(1 - valley/min(hs[i], hs[j])), peaks=[int(i), int(j)])

rows, per_run = [], []
groups = {}
for r in runs: groups.setdefault((r["L"], r["T"]), []).append(r)
for (L, T), g in sorted(groups.items()):
    E = np.concatenate([r["E"] for r in g]); lo, hi = E.min(), E.max(); pad = 0.05*(hi - lo + 1e-12)
    hs, x = smooth_hist(E, lo - pad, hi + pad, a.bins); bm = bimodality(hs)
    mid = 0.5*(x[bm["peaks"][0]] + x[bm["peaks"][1]]) if bm.get("peaks") else None
    E2, E4 = float((E**2).mean()), float((E**4).mean())
    st = {s: np.concatenate([r["E"] for r in g if r["start"] == s]) for s in ("stripes", "quench") if any(r["start"] == s for r in g)}
    hyst = (abs(st["stripes"].mean() - st["quench"].mean())/E.std()) if len(st) == 2 and E.std() > 0 else None
    for r in g:
        h = len(r["E"])//2; sw = None
        if mid is not None:
            side = np.sign(r["E"] - mid); sw = int((np.diff(side[side != 0]) != 0).sum())
        per_run.append(dict(L=L, T=T, start=r["start"], seed=r["seed"], done=r["done"], n=len(r["E"]),
                            E_first_half=float(r["E"][:h].mean()), E_second_half=float(r["E"][h:].mean()), E_std=float(r["E"].std()), switches=sw))
    rows.append(dict(L=L, T=T, n_runs=len(g), E_mean=float(E.mean()), E_std=float(E.std()), V_L=float(1 - E4/(3*E2**2)),
                     n_peaks=bm["n_peaks"], dip=bm["dip"], latent=(float(x[bm["peaks"][1]] - x[bm["peaks"][0]]) if bm.get("peaks") else None),
                     hysteresis=hyst, hist_x=x.tolist(), hist=hs.tolist()))

json.dump(dict(per_LT=rows, per_run=per_run), open(os.path.join(OUT, a.summary), "w"), indent=1)
print(f"{'L':<6}{'T':<8}{'runs':<6}{'<E>':<11}{'std':<10}{'V_L':<10}{'peaks':<7}{'dip':<7}{'latent':<10}hyst")
for r in rows:
    f = lambda v, w, p: f"{v:<{w}.{p}f}" if isinstance(v, float) else f"{'-':<{w}}"
    print(f"{r['L']:<6}{r['T']:<8}{r['n_runs']:<6}{f(r['E_mean'], 11, 5)}{f(r['E_std'], 10, 5)}{f(r['V_L'], 10, 6)}{r['n_peaks']:<7}"
          f"{f(r['dip'], 7, 2)}{f(r['latent'], 10, 5)}{f(r['hysteresis'], 6, 2)}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = sorted({r["L"] for r in rows}); fig, axs = plt.subplots(1, len(Ls), figsize=(5*len(Ls), 3.6), squeeze=False)
    for ax, L in zip(axs[0], Ls):
        for r in [r for r in rows if r["L"] == L]: ax.plot(r["hist_x"], r["hist"], label=f"T={r['T']}")
        ax.set_title(f"kappa = {a.kappa}, L = {L}"); ax.set_xlabel("E per site"); ax.set_ylabel("P(E)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, a.fig), dpi=130)
except Exception as e:
    print("figure skipped:", e)
