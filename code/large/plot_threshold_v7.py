"""Handoff 7: protection threshold D_p against Lx (log-log).  Bars = intervals (largest D with an event, smallest D without one).
Event = the net theta charge of a core changes, measured in a disc that follows the core (analyze_track_v7.py; net64 or half box),
or E_ring falls by > 2 in a 1e4-step interval after 2e4 steps.  Open lower end: the runs with events have a tilted background
(m_z^2 > 0.05 outside the cores) and do not count, so only the upper end is a measurement.  Prints the intervals and slopes too.
Usage (code/large):  python plot_threshold_v7.py [--fig pair_v7_threshold.png]"""
import argparse, itertools, json, math, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analyze_pair_v7 import OUT
ap = argparse.ArgumentParser(); ap.add_argument("--fig", default="pair_v7_threshold.png"); a = ap.parse_args()
J = lambda n: json.load(open(os.path.join(OUT, n)))
mz = {(r["Lx"], r["Ly"], r["D"], r["seed"]): r["mz2_out"] for n in ("pair_v7_stage1_summary.json", "pair_v7_stage2_summary.json") for r in J(n) if "early" not in r["tag"]}
B = {}
for r in J("track_v7_h6_summary.json") + J("track_v7_h7_summary.json"):
    k = (r["Lx"], r["Ly"]); ev = any(r[q] is not None for q in ("ev_net64", "ev_net_half", "drop_late"))
    B.setdefault(k, {}).setdefault(r["D"], []).append((ev, mz.get((*k, r["D"], r["seed"]), 0) > 0.05))
I = {}
for k, d in sorted(B.items()):
    lo = max(D for D, v in d.items() if any(e for e, _ in v)); hi = min(D for D in d if D > lo)
    tilt = all(t for D, v in d.items() for e, t in v if e); I[k] = (lo, hi, tilt)
    print(k, "D_p in", (lo, hi), "lower end from tilted runs only" if tilt else "", {D: f"{sum(e for e, _ in v)}/{len(v)}" for D, v in sorted(d.items())})
F = {256: I[256, 256], **{x: I[x, 256] for x in (384, 512, 768, 1024)}}
for p, q in itertools.combinations(sorted(F), 2):
    s = lambda u, v: math.log(v/u)/math.log(q/p); (l0, h0, _), (l1, h1, _) = F[p], F[q]
    print(f"slope {p}->{q}: {s(h0, l1):.2f} .. {s(l0, h1):.2f}")
INK, MUTED = "#0b0b0b", "#52514e"; fig, ax = plt.subplots(figsize=(7.2, 5), dpi=150, facecolor="#ffffff"); ax.set_facecolor("#ffffff")
x = np.array([230, 1150.]); l0, h0, _ = F[256]; ax.fill_between(x, l0*(x/256)**-1.5, h0*(x/256)**-1.5, color="#d9d8d4", lw=0, label=r"$L_x^{-3/2}$ from the 256 x 256 interval")
groups = [("$L_y$ = 256", "#257de0", "o", 1.0, {k[0]: v for k, v in I.items() if k[1] == 256}),
          ("square, $L_y$ = $L_x$ (handoff 6)", "#f47230", "s", 1.035, {k[0]: v for k, v in I.items() if k[0] == k[1] and k[0] > 256}),
          ("256 x 512", "#00b894", "^", 0.965, {256: I[256, 512]})]
for lab, c, mk, off, g in groups:
    for n, (X, (lo, hi, t)) in enumerate(sorted(g.items())):
        ax.plot([X*off]*2, [lo, hi], color=c, lw=2, ls=(0, (2, 1.5)) if t else "-", zorder=3)
        ax.plot(X*off, hi, mk, color=c, ms=8, mec="#ffffff", mew=1.5, zorder=4, label=lab if n == 0 else None)
        if not t: ax.plot(X*off, lo, "_", color=c, ms=9, mew=2, zorder=4)
ax.annotate("dashed: events only in runs\nwith a tilted background", (768, 0.00017), (520, 0.000105), color=MUTED, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(230, 1150); ax.set_ylim(8e-5, 2e-3); ax.minorticks_off()
ax.set_xticks([256, 384, 512, 768, 1024], ["256", "384", "512", "768", "1024"]); ax.set_yticks([1e-4, 2e-4, 5e-4, 1e-3, 2e-3], ["0.0001", "0.0002", "0.0005", "0.001", "0.002"])
ax.set_xlabel("$L_x$ (opposite core at $L_x$/2)", color=INK); ax.set_ylabel("protection threshold $D_p$ (marker = no event)", color=INK)
ax.tick_params(colors=MUTED); ax.grid(color="#e7e6e2", lw=.7); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK); fig.tight_layout()
p = os.path.join(OUT, a.fig); assert not os.path.exists(p), p; fig.savefig(p); print("wrote", p)
