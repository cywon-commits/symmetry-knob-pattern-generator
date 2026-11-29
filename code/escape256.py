import json, numpy as np
from multiprocessing import Pool
from escape import init, energy
from ep import run_ep
P, K, CAP = 16.0, 0.19, 10.0
def job(a):
    L, D = a; m = init(L, 2); out = []; t = 0
    for s in (5000, 20000, 40000, 60000, 80000):
        m = run_ep(m, [0.0]*(s - t), D=D, period=P, K=K, cap=CAP, dt=0.4); t = s
        ex, ea = energy(m, D); out.append(dict(step=s, E_ring=ex, E_aniso=ea, mz2=float((m[2]**2).mean())))
        print(L, D, s, round(ex, 2), round(float((m[2]**2).mean()), 3), flush=True)
    return dict(L=L, D=D, b=2, series=out)
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [(256, 0.0), (256, 0.0003), (256, 0.001), (256, 0.003)])
    json.dump(res, open("out/escape256.json", "w"), indent=1)
