"""Handoff 2, section 1 add-on: times of branch switches in the kappa = 0 energy series (ph_L*_k0.0_*_h2.json, E_series).
Branch lines: the ordered (low E) and disordered (high E) branch energies are fitted as straight lines in T from the
runs that stay on one branch (std of E below --std_max).  A run is on the low branch while its smoothed E is below
mid(T) - band*gap and on the high branch above mid(T) + band*gap; a switch is a change of branch (the band between is
ignored).  Writes out/large/L1fo_v2_switch.json and prints one line per run.
  python analyze_fo_switch.py [--smooth 20] [--band 0.25]"""
import argparse, glob, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_h2"); ap.add_argument("--smooth", type=int, default=20)
ap.add_argument("--band", type=float, default=0.25); ap.add_argument("--std_max", type=float, default=0.0015)
ap.add_argument("--out", default="L1fo_v2_switch.json"); a = ap.parse_args()

runs = []
for f in sorted(glob.glob(os.path.join(OUT, f"ph_L*_k0.0_T*_s*{a.tag}.json"))):
    m = re.search(rf"ph_L(\d+)_k0\.0_T([\d.]+)_(stripes|quench)_s(\d+){re.escape(a.tag)}\.json$", f)
    if not m: continue
    d = json.load(open(f)); S = np.array(d.get("E_series", []), dtype=float)
    if len(S) < 50: continue
    runs.append(dict(L=int(m[1]), T=float(m[2]), start=m[3], seed=int(m[4]), t=S[:, 0], E=S[:, 1]))

# single-branch runs -> two straight lines; split them around the overall linear trend
one = [r for r in runs if r["E"].std() < a.std_max]
T1 = np.array([r["T"] for r in one]); E1 = np.array([r["E"].mean() for r in one])
trend = np.polyfit(T1, E1, 1); hi = E1 > np.polyval(trend, T1)
fit_lo, fit_hi = np.polyfit(T1[~hi], E1[~hi], 1), np.polyfit(T1[hi], E1[hi], 1)

res = dict(fit_low=list(fit_lo), fit_high=list(fit_hi), smooth=a.smooth, band=a.band, runs=[])
print(f"low branch  E = {fit_lo[0]:.4f} T + {fit_lo[1]:.4f}   high branch E = {fit_hi[0]:.4f} T + {fit_hi[1]:.4f}")
for r in sorted(runs, key=lambda r: (r["L"], r["T"], r["seed"], r["start"])):
    lo, hh = np.polyval(fit_lo, r["T"]), np.polyval(fit_hi, r["T"]); gap = hh - lo; mid = 0.5*(lo + hh)
    Es = np.convolve(r["E"], np.ones(a.smooth)/a.smooth, mode="valid"); ts = r["t"][a.smooth - 1:]
    state, events, occ = None, [], []
    for t, e in zip(ts, Es):
        s = "low" if e < mid - a.band*gap else ("high" if e > mid + a.band*gap else None)
        if s is None: continue
        if state is not None and s != state: events.append([int(t), s])
        state = s; occ.append(s == "high")
    row = dict(L=r["L"], T=r["T"], start=r["start"], seed=r["seed"], gap=float(gap), frac_high=float(np.mean(occ)) if occ else None,
               n_switch=len(events), first=[e for e in events[:5]], final=state)
    res["runs"].append(row)
    print(f"L={r['L']:<4} T={r['T']:<6} {r['start']:<8} s{r['seed']}  gap={gap:.4f}  frac_high={row['frac_high']:.2f}  "
          f"switches={len(events):<3} first={events[:3]}  final={state}")
json.dump(res, open(os.path.join(OUT, a.out), "w"), indent=1)
