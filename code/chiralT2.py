import json
from multiprocessing import Pool
from chiralT import job
if __name__ == "__main__":
    args = [(0.23, T) for T in (0.015, 0.02, 0.025)] + [(0.22, T) for T in (0.04, 0.05, 0.065, 0.08)] + \
           [(0.2, T) for T in (0.05, 0.065, 0.08)] + [(0.15, T) for T in (0.13, 0.16, 0.2)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/chiralT2.json", "w"), indent=1)
    for r in res: print(r, flush=True)
