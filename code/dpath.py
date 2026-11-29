"""S^2 helix quench along the easy-plane knob D (energy D m_z^2), 192^2, seeds 2-3; snapshots for fingerprints (item 4)
and coarsening curves (item 5).  Thresholds from 2.13-2.14: b = 2 protection D_x(R) ~ dE/L^2 ~ 1e-3; polar-wall escape 0.054;
dislocation-core escape 0.18-0.29."""
import numpy as np, json
from multiprocessing import Pool
from ep import run_ep
P, K, CAP, L = 16.0, 0.19, 10.0, 192
SNAP = (500, 1000, 2000, 4000, 8000, 16000, 32000)
def job(a):
    D, seed = a; rng = np.random.default_rng(seed)
    m = rng.standard_normal((3, L, L)); m /= np.sqrt((m*m).sum(0)); t = 0
    for s in SNAP:
        m = run_ep(m, [0.0]*(s - t), D=D, period=P, K=K, cap=CAP, dt=0.4); t = s
        np.save(f"out/dp_D{D}_s{seed}_t{s}.npy", m.astype(np.float32))
    return dict(D=D, seed=seed)
if __name__ == "__main__":
    args = [(D, s) for D in (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3) for s in (2, 3)]
    with Pool(2) as p: p.map(job, args)
    print("done", flush=True)
