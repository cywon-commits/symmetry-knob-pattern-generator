"""Handoff 4 final report: extra checks beyond analyze_firstorder / analyze_L23 / analyze_dt.
(1) kappa = 0.03, L = 512, T = 0.479-0.483: P(m_chi_abs) per start (histogram over the 200 measurements), quarter means
    of m_chi_abs and E, and the final fields (Re psi) of the two starts -> figure k03_branches_v4.png.
(2) kappa = 0.025: quarter means of m_chi_abs and E for both L at T = 0.479-0.485 (two branches or one?).
(3) dt = 0.05 (tag _h4_dt0.05): per run m_chi_abs, eta2, E halves at T = 0.429-0.441.
(4) T*(dt) for dt = 0.4, 0.2, 0.1, 0.05 (kappa = 0, L = 256): changes per halving and polynomial fits in dt (a + b dt,
    a + b dt + c dt^2).  Writes out/large/h4_final_v4_summary.json.  Reads only out/large; writes only new files there."""
import json, os
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")
SUM = os.path.join(OUT, "h4_final_v4_summary.json"); FIG = os.path.join(OUT, "k03_branches_v4.png")
for p in (SUM, FIG):
    if os.path.exists(p): raise SystemExit(f"{p} exists; not overwriting")

def load(L, k, T, start, seed, tag):
    f = os.path.join(OUT, f"ph_L{L}_k{k}_T{T}_{start}_s{seed}{tag}")
    return json.load(open(f + ".json")), f + ".npy"

def quarters(d):
    m = np.array([r["m_chi_abs"] for r in d["rows"]]); E = np.array([e[1] for e in d["E_series"]])
    return dict(m_q=[float(x.mean()) for x in np.array_split(m, 4)], E_q=[float(x.mean()) for x in np.array_split(E, 4)],
                m_mean=float(m.mean()), m_std=float(m.std()), E_mean=float(E.mean()))

res = dict(k03={}, k025={}, dt05={})
# (1) kappa 0.03
hist_T = (0.479, 0.48, 0.481, 0.483); bins = np.linspace(0, 0.6, 31)
for T in hist_T:
    for start, seed in (("stripes", 0), ("quench", 1)):
        d, _ = load(512, 0.03, T, start, seed, "_h4"); q = quarters(d)
        m = np.array([r["m_chi_abs"] for r in d["rows"]]); h, _ = np.histogram(m, bins=bins)
        q["P_m"] = h.tolist(); q["P_m_peaks"] = int(sum(1 for i in range(1, len(h) - 1) if h[i] >= h[i-1] and h[i] > h[i+1] and h[i] > 0.2*h.max()))
        res["k03"][f"{T}_{start}"] = q
# (2) kappa 0.025
for L in (256, 512):
    for T in (0.479, 0.48, 0.481, 0.483, 0.485):
        for start, seed in (("stripes", 0), ("quench", 1)):
            d, _ = load(L, 0.025, T, start, seed, "_h4"); res["k025"][f"{L}_{T}_{start}"] = quarters(d)
# (3) dt 0.05
for T in (0.429, 0.43, 0.431, 0.433, 0.435, 0.437, 0.439, 0.44, 0.441):
    for start, seed in (("stripes", 0), ("quench", 1)):
        d, _ = load(256, 0.0, T, start, seed, "_h4_dt0.05"); q = quarters(d)
        rr = d["rows"]; q["eta2"] = float(np.mean([r["eta2"] for r in rr[len(rr)//2:]]))
        q["n_half"] = float(np.mean([r["n_half"] for r in rr[len(rr)//2:]])); res["dt05"][f"{T}_{start}"] = q
# (4) T*(dt): handoff 3 values for 0.4/0.2/0.1 (results_large3.md), 0.1 repeat and 0.05 from this handoff
Ts = {0.4: 0.477, 0.2: 0.473, 0.1: 0.454, 0.05: 0.436}
dts = np.array(sorted(Ts)); y = np.array([Ts[x] for x in dts]); fits = {}
for deg in (1, 2):
    for sub in ("all", "small3"):
        x_, y_ = (dts, y) if sub == "all" else (dts[:3], y[:3])
        if len(x_) <= deg: continue
        c = np.polyfit(x_, y_, deg); fits[f"deg{deg}_{sub}"] = dict(T0=float(c[-1]), coef=c.tolist(), resid=float(np.sqrt(np.mean((np.polyval(c, x_) - y_)**2))))
res["Tstar"] = dict(values=Ts, drops={"0.4->0.2": Ts[0.4] - Ts[0.2], "0.2->0.1": Ts[0.2] - Ts[0.1], "0.1->0.05": Ts[0.1] - Ts[0.05]}, fits=fits)
json.dump(res, open(SUM, "w"), indent=1)

f = lambda v: " ".join(f"{x:.3f}" if abs(x) > 0.05 else f"{x:.5f}" for x in v)
print("(1) kappa 0.03 L512: key, m quarters, E quarters, P(m) peaks")
for k, q in res["k03"].items(): print(k, f(q["m_q"]), "|", f(q["E_q"]), "| peaks", q["P_m_peaks"], "| m", round(q["m_mean"], 3), "+-", round(q["m_std"], 3))
print("(2) kappa 0.025")
for k, q in res["k025"].items(): print(k, f(q["m_q"]), "|", f(q["E_q"]))
print("(3) dt 0.05")
for k, q in res["dt05"].items(): print(k, f(q["m_q"]), "|", f(q["E_q"]), "| eta2", round(q["eta2"], 3), "n_half", round(q["n_half"], 1))
print("(4) T*(dt)", res["Tstar"]["drops"]); [print(k, v) for k, v in fits.items()]

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 3, figsize=(13, 8.4))
for i, T in enumerate((0.48, 0.481)):
    for j, (start, seed) in enumerate((("stripes", 0), ("quench", 1))):
        _, npy = load(512, 0.03, T, start, seed, "_h4"); psi = np.load(npy)
        ax = axs[i, j]; ax.imshow(psi.real, cmap="RdBu", interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"kappa 0.03, L 512, T {T}, {start}: Re psi (final)", fontsize=9)
    ax = axs[i, 2]
    for start in ("stripes", "quench"): ax.stairs(res["k03"][f"{T}_{start}"]["P_m"], bins, label=start)
    ax.set_xlabel("m_chi_abs"); ax.set_ylabel("count (200 meas.)"); ax.set_title(f"P(m_chi_abs), T {T}", fontsize=9); ax.legend()
fig.tight_layout(); fig.savefig(FIG, dpi=110); print("wrote", FIG)
