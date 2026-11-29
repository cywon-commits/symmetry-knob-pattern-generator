"""T_c with three noise realisations per point near the chirality threshold (2.15c follow-up)."""
import numpy as np, json
from multiprocessing import Pool
import chiralT as C
def job(a):
    kap, T, seed = a
    C_rng = np.random.default_rng(seed)
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: C_rng          # chiralT.job seeds with 7; route it to this seed
    try: r = C.job((kap, T))
    finally: np.random.default_rng = orig
    r["seed"] = seed; return r
if __name__ == "__main__":
    grid = {0.23: (0.0125, 0.015, 0.0175, 0.02), 0.22: (0.035, 0.04, 0.045, 0.05), 0.2: (0.07, 0.08, 0.09, 0.1)}
    args = [(k, T, s) for k, Ts in grid.items() for T in Ts for s in (11, 12, 13)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/chiralT3.json", "w"), indent=1)
    print("done", flush=True)
