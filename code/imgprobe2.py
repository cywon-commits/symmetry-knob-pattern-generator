import numpy as np, json
from imgfp import *
from cplx import as_m
P=16
def imgs():
    for r in (0.0,0.5):
        for t in (3200,12800):
            m=np.load(f"out/vq_S1_r{r}_t{t}.npy").astype(float); yield ("S1",r,t,m[0]); yield ("S1 (m_y)",r,t,m[1])
            m=np.load(f"out/vq_S2_r{r}_t{t}.npy").astype(float); yield ("S2",r,t,m[0])
        for t in (400,1600):
            yield ("scalar",r,t,np.load(f"out/vq_scalar_r{r}_t{t}.npy").astype(float))
        for e in (0.3,1.5):
            for tt in (32,128):
                p=np.load(f"out/cq_e{e}_r{r}_tt{tt}.npy").astype(complex); yield (f"C{e}",r,tt,p.real)
    for tau in (200,2000):
        S=np.load(f"out/s_lin_h0.0_tau{tau}.npy").astype(float)
        for s in range(2): yield ("S2DMI (S_z)",None,tau,S[2,s])
rows=[]
for name,r,t,f in imgs():
    kloc,amp=monogenic(f,P)
    o=image_fingerprint(f,P); rows.append(dict(name=name,r=r,t=t,**o))
    print(f"{name:12} r={r} t={t:6}: frac k>1.3 {np.mean(kloc>1.3):.3f}  lines {o['rho_all']:.3f}  zero-misor {o['rho_w']:.3f}  n_half {o['n_half']:3d}  Rw_img {o['Rw_img']:.2f}")
json.dump(rows,open("out/imgfp_probe.json","w"))
