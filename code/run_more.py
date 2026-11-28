"""Supplement: (a) more eps points and seeds for the scalar T=0 arrest, (b) glide barrier at small and intermediate eps."""
import numpy as np, json, os
from multiprocessing import Pool
import run_arrest, pindisl

def arrest(a):
    eps, seed = a
    run_arrest.STEPS = [1000, 2000, 4000, 8000, 16000, 24000, 32000]
    r = run_arrest.job((eps, seed)); r["kind"] = "arrest"; return r

def barrier(a):
    eps, phi = a
    E, conv, ys, cmin = pindisl.relax(eps, phi, steps=20000 if eps < 0.15 else 15000)
    return dict(kind="barrier", eps=eps, phi=phi, E=E, conv=conv, ys=ys, core_min=cmin)

def job(a):
    return arrest(a[1:]) if a[0] == "a" else barrier(a[1:])

if __name__ == "__main__":
    jobs = [("b", e, p) for e in (0.1, 0.12, 0.35, 0.6, 0.7, 1.15) for p in (0.0, np.pi / 2)]
    jobs += [("a", e, s) for e in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0) for s in (2, 3, 4, 5)]
    res = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r)
            print(r["kind"], r["eps"], r.get("seed", r.get("phi")), [round(o["xi"], 2) for o in r["series"]] if r["kind"] == "arrest" else (r["E"], r["conv"]), flush=True)
            json.dump(res, open("out/more.json.tmp", "w")); os.replace("out/more.json.tmp", "out/more.json")
