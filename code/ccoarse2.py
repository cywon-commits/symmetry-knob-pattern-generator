import json
from multiprocessing import Pool
from ccoarse import job
if __name__ == "__main__":
    args = [(k, s) for k in (0.0, 0.05, 0.1, 0.15, 0.2) for s in (5, 6, 7)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/ccoarse2.json", "w"), indent=1)
    print("done", flush=True)
