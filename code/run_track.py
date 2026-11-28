"""Track the glide-force / pinning-force ratio on dislocations during T = 0 quenches (candidate 1: arrest leaves no threshold trace)."""
import numpy as np, json, os
from multiprocessing import Pool
from vec import run_scalar
import curvforce
P = 16.0; L = 256
STEPS = [250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000]
dE = {float(k): v for k, v in json.load(open("out/arrest_summary.json"))["barrier"].items()}
Q = 2 * np.pi / P

def job(a):
    eps, seed = a
    rng = np.random.default_rng(seed); phi = 0.01 * rng.standard_normal((1, L, L)); t = 0; out = []
    prev = None
    for s in STEPS:
        phi = run_scalar(phi, [0.0] * (s - t), period=P, eps=eps, dt=0.4); t = s
        f = phi[0].astype(float)
        r = curvforce.analyse(f)
        g = np.abs([d["g"] for d in r["dislocations"]])
        ratio = np.pi * (4 * eps / 3) * g / Q**3 / (Q * dE[eps])          # F_glide / F_pin
        change = float(np.sqrt(((f - prev) ** 2).mean()) / f.std()) if prev is not None else np.nan
        prev = f
        out.append(dict(step=s, xi=r["xi"], n_disl=len(g), n_disc=r["n_disc"], change=change,
                        ratio_med=float(np.median(ratio)) if len(g) else np.nan,
                        ratio_p90=float(np.percentile(ratio, 90)) if len(g) else np.nan,
                        ratio_max=float(ratio.max()) if len(g) else np.nan,
                        frac_above=float((ratio > 1).mean()) if len(g) else np.nan))
    return dict(eps=eps, seed=seed, series=out)

if __name__ == "__main__":
    jobs = [(e, s) for e in (0.5, 0.8) for s in (2, 3)]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r); print(r["eps"], r["seed"], flush=True)
            for o in r["series"]:
                print("  step %5d xi %.2f disl %3d disc %3d change %.1e  ratio med %.3f p90 %.3f max %.3f  frac>1 %.2f" % (o["step"], o["xi"], o["n_disl"], o["n_disc"], o["change"], o["ratio_med"], o["ratio_p90"], o["ratio_max"], o["frac_above"]), flush=True)
            json.dump(res, open("out/track.json.tmp", "w")); os.replace("out/track.json.tmp", "out/track.json")
