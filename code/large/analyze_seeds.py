"""Handoff 2, section 2: seed-to-seed spread of the transition temperatures (kappa 0.1, 0.2, 0.3; L 256, 512; stripes start).
Seed 0 = earlier L2/L3 runs (out/large/L23_summary.json, untagged; its own, coarser temperature grid);
seeds 1, 2 = handoff-2 runs (L23_v2_summary.json, tag _h2, eq 2e5 so that the section-3 runs are left out).
Each seed uses every temperature it has inside the window of its kappa.  Per seed:
  T(eta2 = 1/4): linear interpolation of eta2(T) between the neighbouring temperatures that bracket 1/4 (as in results_large.md);
  T(S_q = 0.1): same interpolation for the loss of positional order (S_q falls from ~0.4-0.5 to ~0.01);
  bracket widths, so that interpolations over coarse grids can be told apart.
Writes out/large/L2seeds_v2_summary.json.
  python analyze_seeds.py"""
import json, os
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
WIN = {0.1: (0.50, 0.66), 0.2: (0.70, 0.84), 0.3: (0.84, 1.01)}

rows = [r for r in json.load(open(os.path.join(OUT, "L23_summary.json"))) if r["seed"] == 0 and r.get("tag", "") == ""]
rows += [r for r in json.load(open(os.path.join(OUT, "L23_v2_summary.json"))) if r["seed"] in (1, 2) and r["eq"] == 200000]

def cross(T, y, level, rising):
    """first bracket where y passes level (rising or falling); returns (T_cross, bracket width)."""
    for i in range(len(T) - 1):
        a, b = y[i], y[i+1]
        if a is None or b is None or a == b: continue
        if (rising and a < level <= b) or (not rising and a > level >= b):
            return T[i] + (T[i+1] - T[i])*(level - a)/(b - a), T[i+1] - T[i]
    return None, None

out = []
for k, (lo, hi) in WIN.items():
    for L in (256, 512):
        per = {}
        for s in (0, 1, 2):
            R = sorted((r for r in rows if r["kappa"] == k and r["L"] == L and r["seed"] == s and r["start"] == "stripes"
                        and lo <= r["T"] <= hi), key=lambda r: r["T"])
            if not R: continue
            T = [r["T"] for r in R]
            te, we = cross(T, [r["eta2"] for r in R], 0.25, True)
            ts, ws = cross(T, [r["S_q"] for r in R], 0.1, False)
            per[s] = dict(T=T, eta2=[r["eta2"] for r in R], S_q=[r["S_q"] for r in R], n_half=[r["n_half"] for r in R],
                          T_eta2=te, dT_eta2=we, T_Sq=ts, dT_Sq=ws)
        def stat(key, seeds):
            v = [per[s][key] for s in seeds if s in per and per[s][key] is not None]
            return (float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v))
        out.append(dict(kappa=k, L=L, per_seed=per, eta2_all=stat("T_eta2", (0, 1, 2)), eta2_s12=stat("T_eta2", (1, 2)),
                        Sq_all=stat("T_Sq", (0, 1, 2)), Sq_s12=stat("T_Sq", (1, 2))))
json.dump(out, open(os.path.join(OUT, "L2seeds_v2_summary.json"), "w"), indent=1)

f = lambda v, p=4: "-" if v is None else f"{v:.{p}f}"
for o in out:
    print(f"\nkappa={o['kappa']} L={o['L']}")
    for name in ("eta2_all", "eta2_s12", "Sq_all", "Sq_s12"):
        m, sd, n = o[name]; print(f"  {name:<9} mean {f(m)}  std {f(sd)}  n={n}")
    for s, p in o["per_seed"].items():
        print(f"  seed {s}: T(eta2=1/4) {f(p['T_eta2'])} (bracket {f(p['dT_eta2'], 3)})   T(S_q=0.1) {f(p['T_Sq'])} (bracket {f(p['dT_Sq'], 3)})")
        print("     T    " + " ".join(f"{t:>6}" for t in p["T"]))
        print("     eta2 " + " ".join(f"{f(v, 3):>6}" for v in p["eta2"]))
        print("     S_q  " + " ".join(f"{f(v, 3):>6}" for v in p["S_q"]))
        print("     n1/2 " + " ".join(f"{f(v, 0):>6}" for v in p["n_half"]))
