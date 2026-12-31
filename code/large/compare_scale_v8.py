"""Handoff 8, section 1, final comparison of the three similar boxes (CPU, seconds; reads only the summaries of analyze_scale*_v8.py).
Independent samples: seeds whose final m_z^2 maps agree up to translation and reflection (rel. difference <= 0.21, the value used in the
interim report) are counted once: 576 seeds 0,2 (delta <= 160) and 1024 seeds 0,1 (all delta; delta 250 included) -> seeds 2 resp. 1 dropped.
  compare  per (delta, tau): mean and sd over independent runs without an event so far, of  mz2, mz2_out, E_ring, dy/sqrt(Lx), db/sqrt(Lx)
           (db = blob distance, both cores), and  step_ratio = [q(1024) - q(576)]/[q(576) - q(256)].
           A correction ~ Lx^(-1/2) gives 0.50, ~ Lx^(-1) gives 0.35, no decrease gives >= 1.
  events   snapshot before the event, at the event, and the last one
Also exports the final field just above the threshold (seed 0) of each box to out/large/fields/ as float16 with manifest_h8.json.
Writes out/large/scale_v8_compare.json; refuses to overwrite.   Usage (code/large):  python compare_scale_v8.py"""
import hashlib, json, os
import numpy as np
from analyze_pair_v7 import OUT
dst = os.path.join(OUT, "scale_v8_compare.json"); FD = os.path.join(OUT, "fields"); man = os.path.join(FD, "manifest_h8.json")
assert not os.path.exists(dst) and not os.path.exists(man)
R = [r for n in ("scale_v8_stage1_summary.json", "scale_v8_s1024_summary.json") for r in json.load(open(os.path.join(OUT, n)))["runs"]]
near = (63, 80, 100, 125, 160, 200, 250); dl = lambda r: min(near, key=lambda x: abs(x - r["delta"]))
drop = lambda r: (r["Lx"] == 576 and r["seed"] == 2 and dl(r) <= 160) or (r["Lx"] == 1024 and r["seed"] == 1)
at = lambda r, tau: min(r["frames"], key=lambda f: abs(f["tau"] - tau)); KEYS = ("mz2", "mz2_out", "E_ring", "dy", "db"); cmp_, ev = [], []
for d, tau in ((100, 1.0), (125, 2.0), (160, 2.0), (200, 2.0), (125, 3.4), (160, 3.8), (200, 3.8)):
    M, o = {}, dict(delta=d, tau=tau)
    for L in (256, 576, 1024):
        q = np.sqrt(L); G = [f for r in R if r["Lx"] == L and dl(r) == d and not drop(r) for f in [at(r, tau)] if r["event"] is None or f["t"] < r["event"]]
        v = {k: [f[k] for f in G] for k in KEYS[:3]}; v["dy"] = [f["dy"]/q for f in G]; v["db"] = [f[c]["db"]/q for f in G for c in ("plus", "minus") if f[c]["db"]]
        M[L] = {k: (float(np.mean(x)) if x else None) for k, x in v.items()}
        o[str(L)] = dict(n=len(G), **{k: [round(float(np.mean(x)), 4), round(float(np.std(x)), 4)] if x else None for k, x in v.items()})
    o["step_ratio"] = {k: round((M[1024][k] - M[576][k])/(M[576][k] - M[256][k]), 2) for k in KEYS[:4]}
    cmp_.append(o); print(d, tau, "n", [o[str(L)]["n"] for L in (256, 576, 1024)], *[f"\n   {k}: {[o[str(L)][k] for L in (256, 576, 1024)]} ratio {o['step_ratio'].get(k)}" for k in KEYS])
S = lambda f: dict(tau=f["tau"], E_ring=f["E_ring"], mz2=f["mz2"], mz2_out=f["mz2_out"], n_raw=f["n_raw"], dy=f["dy"], net_disc=[f[c]["net_disc"] for c in ("plus", "minus")], net_half=[f[c]["net_half"] for c in ("plus", "minus")])
for r in R:
    if r["event"]:
        F = r["frames"]; i = next(i for i, f in enumerate(F) if f["t"] >= r["event"]); ev.append(dict(Lx=r["Lx"], delta=dl(r), seed=r["seed"], stop_E=r["stop_E"], drops=r["drops"], before=S(F[max(i - 1, 0)]), event=S(F[i]), last=S(F[-1])))
W = {L: [json.load(open(os.path.join(OUT, f"unw_L{L}_D{r['D']}_s{r['seed']}_h8_scale_Ly{r['Ly']}.json")))[-1]["wall"]/3600 for r in R if r["Lx"] == L] for L in (256, 576, 1024)}
print("hours per run, median", {L: round(float(np.median(w)), 2) for L, w in W.items()}); print("events with a drop:", [(e["Lx"], e["delta"], e["seed"]) for e in ev if e["drops"]], "of", len(ev))
mf = {}
for stem in ("unw_L256_D0.001526_s0_h8_scale_Ly256", "unw_L576_D0.0004823_s0_h8_scale_Ly384", "unw_L1024_D0.0001192_s0_h8_scale_Ly512"):
    p = os.path.join(OUT, stem); log = json.load(open(p + ".json")); r = next(r for r in R if stem.startswith(f"unw_L{r['Lx']}_D{r['D']}_s{r['seed']}_")); f = os.path.join(FD, stem + ".npz"); assert not os.path.exists(f), f
    np.savez_compressed(f, m=np.load(p + ".npy").astype(np.float16))
    mf[stem + ".npz"] = dict(Lx=r["Lx"], Ly=r["Ly"], D=r["D"], seed=r["seed"], t_last=log[-1]["t"], E_ring_last=log[-1]["E_ring"], done=os.path.exists(p + ".done"), sha256_src=hashlib.sha256(open(p + ".npy", "rb").read()).hexdigest())
json.dump(mf, open(man, "w"), indent=1); json.dump(dict(compare=cmp_, events=ev, hours_median={L: float(np.median(w)) for L, w in W.items()}), open(dst, "w"), indent=1); print("wrote", dst, man)
