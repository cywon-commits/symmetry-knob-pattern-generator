import json
from multiprocessing import Pool
from short_all import dmi_b2
if __name__ == "__main__":
    with Pool(2) as p: r = p.map(dmi_b2, (0.0005, 0.001, 0.0015))
    json.dump(r, open("out/dmi_b2_fine.json", "w"), indent=1)
    for x in r: print(x["lam"], x["unwound"], x["series"][-1], flush=True)
