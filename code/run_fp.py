import numpy as np, json, glob
from fingerprint import fingerprint_line as fingerprint
from cplx import as_m
P=16; DV=4.92; DC=25.86
res={}
def add(key,tt,m):
    f=fingerprint(m,P); res.setdefault(key,[]).append(dict(tt=tt,**f))
for r in (0.0,0.5):
    for t in [100,400,1600,3200,6400,12800]:
        add(f"S1,{r}",DV*t/P**2,np.load(f"out/vq_S1_r{r}_t{t}.npy").astype(float))
        add(f"S2,{r}",DV*t/P**2,np.load(f"out/vq_S2_r{r}_t{t}.npy").astype(float))
    for eps in (0.3,1.5):
        for tt in [2,8,32,128,250,500]:
            add(f"C{eps},{r}",tt,as_m(np.load(f"out/cq_e{eps}_r{r}_tt{tt}.npy").astype(complex)))
# DMI S^2 (director class with intrinsic chirality), earlier schedule runs, both samples
for tau in (20,200,2000):
    S=np.load(f"out/s_lin_h0.0_tau{tau}.npy").astype(float)
    for s in range(S.shape[1]):
        m=S[:,s]/np.linalg.norm(S[:,s],axis=0); add("S2DMI",tau,m)
json.dump(res,open("out/fp_line.json","w"))
for k,rows in res.items():
    print(k)
    for r in rows: print("   "+" ".join(f"{q}={v:.3f}" if isinstance(v,float) else f"{q}={v}" for q,v in r.items()))
