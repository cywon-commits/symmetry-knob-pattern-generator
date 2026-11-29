"""Independent check of the unified crossover rule on the magnetoelastic knob (2.10):
effective easy-plane strength D_eff = B^2/6 (mu = lam = 1, average of the n_x and n_y tilt costs),
easy-plane threshold from escape.py at L = 128: D_x ~ 0.0017  ->  B_x = sqrt(6 D_x) ~ 0.10.
Prediction: B = 0.07 unwinds, B = 0.15 protected (B = 0.2, 0.5 protected already in 2.10)."""
import json
from multiprocessing import Pool
import mestrain as ms
def job(B): return dict(B=B, series=ms.burgers(2, B))
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [0.07, 0.1, 0.15])
    json.dump(res, open("out/me_check.json", "w"), indent=1)
    for r in res: print(r["B"], [(o["step"], round(o["E"], 2), round(o["Eme"], 2), round(o["oop"], 3)) for o in r["series"]], flush=True)
