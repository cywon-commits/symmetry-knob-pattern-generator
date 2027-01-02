"""Handoff 9: second reading of the summaries of analyze_smT_v9.py, and the figure.  Reads only summary JSONs, no fields.

Why: the criterion fixed in the handoff ('gone' = blob energy of a core < 2.5 until the end) can be reset by ONE late frame in which a
thermal-noise blob of 2.5-3.9 lies near the old place of a core, although the relaxed energy of the whole box is already 1-2.
AUXILIARY criterion, chosen AFTER seeing stage 1 (not in the handoff): a frame whose total relaxed E is < --Emin (4, box 256 x 256) contains no core;
for 576 x 384 the limit is --Emin + 2.5, because the relaxed thermal background is larger there (E 3.3-4.7 without cores, 256: 0.6-3).
One core left adds about 5 to this background.  Everything else is unchanged:
gone = first snapshot from which the core stays absent; classes as in analyze_smT_v9.classify.
Both readings are printed side by side; --scan repeats the auxiliary one for several Emin.
Writes out/large/<--out>_summary.json and out/large/<--out>.png (refuses to overwrite).
Usage (code/large):  python analyze_smT_v9_robust.py --summary smT_v9_stage1_summary.json --out smT_v9_stage1_robust [--dry] [--scan 3,3.5,4,4.5,5]"""
import argparse, json, os
import numpy as np
from scipy.stats import fisher_exact
import analyze_smT_v9 as a9
OUT = a9.OUT

def reread(r, Emin):
    ser = [dict(c, plus=[], minus=[], dpm=None) if f["E"] < Emin + (2.5 if r["Lx"] == 576 else 0) else c for f, c in zip(r["frames"], r["cores"])]
    return a9.classify(r["frames"], ser, (r["Lx"], r["Ly"]), r["D"])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--Emin", type=float, default=4.0); ap.add_argument("--scan", default=""); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    dst = [os.path.join(OUT, a.out + e) for e in ("_summary.json", ".png")]; assert a.dry or not any(map(os.path.exists, dst)), dst
    R = json.load(open(os.path.join(OUT, a.summary))); rows = []
    for r in R:
        q = reread(r, a.Emin)
        rows.append(dict(Lx=r["Lx"], D=r["D"], delta=r["delta"], seed=r["seed"], t_tilt=r["t_tilt"], cls_handoff=r["cls"], t_first_handoff=r["t_first"],
                         cls=q["cls"], t_first=q["t_first"], t_second=q["t_second"], gone_plus=q["plus"]["t_gone"], gone_minus=q["minus"]["t_gone"]))
        x = rows[-1]
        if r["cls"] != "none": print(f"L{x['Lx']} D{x['D']} s{x['seed']}: handoff {x['cls_handoff']:<8} {r['plus']['t_gone']} / {r['minus']['t_gone']}   auxiliary {x['cls']:<8} {x['gone_plus']} / {x['gone_minus']}   tilt {x['t_tilt']}")
    for E in [float(v) for v in a.scan.split(",") if v]:
        q = [(r, reread(r, E)) for r in R]; print(f"Emin {E}:", {f"{L}/{D}": [sum(x["cls"] == k for r, x in q if (r["Lx"], r["D"]) == (L, D)) for k in ("alone", "both_far", "approach", "none", "early")] for L, D in sorted({(r["Lx"], r["D"]) for r in R})})
    tab = []
    for D in sorted({x["D"] for x in rows}):
        for L in (256, 576):
            S = [x for x in rows if (x["D"], x["Lx"]) == (D, L)]
            if not S: continue
            t = [x["t_first"] for x in S if x["t_first"]]; n = lambda k, c: sum(x[c] == k for x in S); order = [x for x in S if x["t_first"] and x["t_tilt"]]
            tab.append(dict(D=D, Lx=L, delta=S[0]["delta"], n=len(S), alone_handoff=n("alone", "cls_handoff"), alone=n("alone", "cls"), both_far=n("both_far", "cls"), approach=n("approach", "cls"), none=n("none", "cls"),
                            early=n("early", "cls"), lost=len(S) - n("none", "cls"), t_first_median=float(np.median(t)) if t else None, t_first_range=[min(t), max(t)] if t else None,
                            tilt_before=sum(x["t_tilt"] < x["t_first"] for x in order), tilt_same=sum(x["t_tilt"] == x["t_first"] for x in order), tilt_n=len(order))); print(tab[-1])
        P = [x for x in tab if x["D"] == D]
        if len(P) == 2:
            for k in ("alone_handoff", "alone", "lost"): print(f"   D {D} Fisher two-sided, {k}: {P[0][k]}/{P[0]['n']} against {P[1][k]}/{P[1]['n']}: p = {fisher_exact([[P[0][k], P[0]['n'] - P[0][k]], [P[1][k], P[1]['n'] - P[1][k]]])[1]:.4f}")
    if a.dry: return
    json.dump(dict(source=a.summary, Emin=a.Emin, runs=rows, table=tab), open(dst[0], "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True); sty = {256: ("#2a78d6", "o", "256 x 256"), 576: ("#eb6834", "s", "576 x 384")}
    for L, (c, mk, lab) in sty.items():
        S = [x for x in tab if x["Lx"] == L and x["D"] > 0]
        for q, k in zip(ax, ("D", "delta")):
            X = [x[k] for x in S]; q.plot(X, [x["lost"]/x["n"] for x in S], c=c, marker=mk, lw=2, ms=8, label=f"{lab}, any loss"); q.plot(X, [x["alone_handoff"]/x["n"] for x in S], c=c, marker=mk, mfc="white", ls=":", lw=1.5, ms=7, label=f"{lab}, alone (handoff)")
    for q, l in zip(ax, ("D", r"$\delta = D L_x^2$")): q.set_xscale("log"); q.set_xlabel(l); v = sorted({x["D" if l == "D" else "delta"] for x in tab if x["D"] > 0}); q.set_xticks(v, [f"{x:g}" if l == "D" else f"{x:.0f}" for x in v], fontsize=8); q.minorticks_off(); q.grid(alpha=.25, lw=.6); q.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("fraction of runs"); ax[0].set_ylim(-.05, 1.05); ax[1].legend(frameon=False, fontsize=8); fig.suptitle("Core loss at T = 0.05 within $10^6$ steps", fontsize=11); fig.tight_layout(); fig.savefig(dst[1], dpi=160)
    print("wrote", *dst)

if __name__ == "__main__":
    main()
