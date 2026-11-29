"""Threshold D_x(L) for b = 2 protection, four box sizes, fine D grid (2.13 follow-up).
Run in chunks; stop early once the b = 2 quadrupole has unwound (E_ring < 3)."""
import numpy as np, json
from multiprocessing import Pool
from ep import run_ep
from escape import init, energy
P, K, CAP = 16.0, 0.19, 10.0
TMAX = {128: 40000, 160: 50000, 192: 60000, 224: 70000}
def job(a):
    L, D = a; m = init(L, 2); t = 0; out = []
    while t < TMAX[L]:
        m = run_ep(m, [0.0]*5000, D=D, period=P, K=K, cap=CAP, dt=0.4); t += 5000
        ex, ea = energy(m, D); out.append((t, round(ex, 2)))
        if ex < 3: break
    return dict(L=L, D=D, unwound=bool(out[-1][1] < 3), E_end=out[-1][1], t_end=t, series=out)
if __name__ == "__main__":
    args = [(L, D) for L in (224, 192, 160, 128) for D in (0.0, 0.0005, 0.0007, 0.001, 0.0014, 0.002, 0.0028)]
    with Pool(2) as p: res = p.map(job, args, chunksize=1)
    json.dump(res, open("out/escape_scan2.json", "w"), indent=1)
    for r in res: print(r["L"], r["D"], r["unwound"], r["E_end"], r["t_end"], flush=True)
    print("done", flush=True)
