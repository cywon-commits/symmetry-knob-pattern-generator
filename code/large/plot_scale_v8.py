"""Handoff 8, section 1: overlay of the similar boxes at equal delta = D Lx^2 against tau = t/Lx^2, and the comparison table.
Rows: dv/sqrt(Lx) (theta-vortex distance within a core, mean of the clean cores), dy/sqrt(Lx) (y offset of the two cores), box mean m_z^2, E_ring.
One line per run; dots mark events (criterion of analyze_scale_v8.py), after an event the line is thin and only E_ring and m_z^2 are drawn.
Usage (code/large):  python plot_scale_v8.py --runs scale_v8_stage1_summary.json --sym scale_v8_stage1_sym.json --fig scale_v8_stage1.png
(--runs and --sym take comma-separated lists)"""
import argparse, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analyze_pair_v7 import OUT
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--sym", required=True); ap.add_argument("--fig", required=True); a = ap.parse_args()
J = lambda n: json.load(open(os.path.join(OUT, n))); R = [r for n in a.runs.split(",") for r in J(n)["runs"]]
V = {(q["Lx"], q["D"], q["seed"], q["t"]): q["dv"] for n in a.sym.split(",") for q in J(n)["dv"]}
near = (63, 80, 100, 125, 160, 200, 250); dl = lambda r: min(near, key=lambda x: abs(x - r["delta"]))
def series(r):
    q = np.sqrt(r["Lx"]); o = dict(tau=[], dv=[], dy=[], mz2=[], out=[], E=[])
    for f in r["frames"]:
        alive = r["event"] is None or f["t"] < r["event"]
        d = [x for x in V.get((r["Lx"], r["D"], r["seed"], f["t"]), []) if x is not None]
        o["tau"].append(f["tau"]); o["dv"].append(np.mean(d)/q if d and alive else np.nan); o["dy"].append(f["dy"]/q if f["dy"] is not None and alive else np.nan)
        o["mz2"].append(f["mz2"]); o["out"].append(f["mz2_out"]); o["E"].append(f["E_ring"])
    return {k: np.array(v, float) for k, v in o.items()}
S = [(r, series(r)) for r in R]; boxes = sorted({r["Lx"] for r in R}); deltas = [d for d in near if any(dl(r) == d for r in R)]
print("runs without an event at that time: mean (sd between seeds) [n]")
for d in deltas:
    for tau in (0.5, 1.0, 2.0, 3.8):
        for L in boxes:
            G = [(r, s, int(np.argmin(abs(s["tau"] - tau)))) for r, s in S if dl(r) == d and r["Lx"] == L]
            G = [g for g in G if (g[0]["event"] is None or g[0]["frames"][g[2]]["t"] < g[0]["event"]) and abs(g[1]["tau"][g[2]] - tau) < 0.12]
            if not G: print(f"delta {d} tau {tau} Lx {L}: none left"); continue
            f = lambda k, n: (lambda x: f"{np.mean(x):.{n}f}({np.std(x):.{n}f})[{len(x)}]" if len(x) else "-")([g[1][k][g[2]] for g in G if np.isfinite(g[1][k][g[2]])])
            print(f"delta {d} tau {tau} Lx {L}: dv/q {f('dv', 2)} dy/q {f('dy', 2)} mz2 {f('mz2', 4)} out {f('out', 4)} E {f('E', 2)}")
INK, MUTED = "#0b0b0b", "#52514e"; col = {256: "#257de0", 576: "#f47230", 1024: "#00b894"}
rows = (("dv", r"$d/\sqrt{L_x}$"), ("dy", r"$\Delta y/\sqrt{L_x}$"), ("mz2", r"box mean $m_z^2$"), ("E", r"$E_{ring}$"))
fig, ax = plt.subplots(4, len(deltas), figsize=(2.35*len(deltas) + .6, 8.4), dpi=140, sharex=True, sharey="row", facecolor="#ffffff", squeeze=False)
for j, d in enumerate(deltas):
    for i, (k, lab) in enumerate(rows):
        x = ax[i, j]
        for r, s in S:
            if dl(r) != d: continue
            c = col[r["Lx"]]; pre = np.array([r["event"] is None or f["t"] <= r["event"] for f in r["frames"]])
            x.plot(np.where(pre, s["tau"], np.nan), s[k], color=c, lw=1.6, alpha=.85)
            if not pre.all() and k in ("mz2", "E"):
                x.plot(s["tau"], s[k], color=c, lw=.7, alpha=.6); n = int(pre.sum()) - 1; x.plot(s["tau"][n], s[k][n], "o", color=c, ms=5, mec="#ffffff", mew=.8, zorder=5)
        if j == 0: x.set_ylabel(lab, color=INK)
        if i == 0: x.set_title(rf"$\delta$ = {d}", color=INK, fontsize=11)
        if i == 3: x.set_xlabel(r"$\tau = t/L_x^2$", color=INK)
        x.grid(color="#e7e6e2", lw=.7); x.set_axisbelow(True); x.tick_params(colors=MUTED, labelsize=8)
        for q in x.spines.values(): q.set_visible(False)
H = [plt.Line2D([], [], color=col[L], lw=2, label=f"$L_x$ = {L}") for L in boxes] + [plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=5, label="event")]
fig.legend(handles=H, loc="upper center", ncol=len(H), frameon=False, labelcolor=INK); fig.tight_layout(rect=(0, 0, 1, .96))
p = os.path.join(OUT, a.fig); assert not os.path.exists(p), p; fig.savefig(p); print("wrote", p)
