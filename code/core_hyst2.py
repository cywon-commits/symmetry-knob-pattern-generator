"""Refinement of core_hyst.py: fine sweeps near threshold, stationarity of the escaped wall, energies of both branches."""
import numpy as np, json
from ep import run_ep
from escape import energy
from core_hyst import walls, disl, P, K, CAP
rng = np.random.default_rng(2); res = {}
def E(m, D): ex, ea = energy(m, D); return ex + ea
# (1) dislocation core, fine sweep, longer relaxation, larger seed on the way down
m = run_ep(disl(), [0.0]*4000, D=0.3, period=P, K=K, cap=CAP)
dn, up = [], []
for D in np.arange(0.23, 0.15, -0.005):
    m[2] += 1e-3*rng.standard_normal(m[2].shape); m /= np.sqrt((m*m).sum(0))
    m = run_ep(m, [0.0]*8000, D=D, period=P, K=K, cap=CAP); dn.append((float(D), float(np.abs(m[2]).max()), E(m, D)))
for D in np.arange(0.155, 0.235, 0.005):
    m = run_ep(m, [0.0]*8000, D=D, period=P, K=K, cap=CAP); up.append((float(D), float(np.abs(m[2]).max()), E(m, D)))
res["disl"] = dict(down=dn, up=up); print("disl down", [(round(a,3), round(b,3)) for a,b,_ in dn]); print("disl up", [(round(a,3), round(b,3)) for a,b,_ in up], flush=True)
# (2) wall: escaped branch from D = 0.03, then up in fine steps with long holds; planar branch energies at same D
me = walls(); me = run_ep(me, [0.0]*4000, D=0.12, period=P, K=K, cap=CAP)
mp = me.copy()
me[2] += 1e-3*rng.standard_normal(me[2].shape); me /= np.sqrt((me*me).sum(0)); me = run_ep(me, [0.0]*8000, D=0.03, period=P, K=K, cap=CAP)
br = []
for D in (0.03, 0.045, 0.06, 0.08, 0.10, 0.105, 0.11, 0.1125, 0.115, 0.1175, 0.12):
    me = run_ep(me, [0.0]*15000, D=D, period=P, K=K, cap=CAP)
    mpD = run_ep(mp.copy(), [0.0]*2000, D=D, period=P, K=K, cap=CAP)     # planar branch (m_z = 0 exactly stays planar)
    br.append(dict(D=D, a_esc=float(np.abs(me[2]).max()), E_esc=E(me, D), E_planar=E(mpD, D)))
    print(f"wall D={D}: max|mz|={br[-1]['a_esc']:.3f}  E_esc-E_planar={br[-1]['E_esc']-br[-1]['E_planar']:+.3f}", flush=True)
    if D == 0.06: np.save("out/wall_escaped_D0.06.npy", me.astype(np.float32))
res["wall"] = br
json.dump(res, open("out/core_hyst2.json", "w"), indent=1)
