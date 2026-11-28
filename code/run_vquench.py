"""Quench from random at T = r * T_m and follow coarsening. Same ring operator for all models."""
import numpy as np, json, time, sys
from multiprocessing import Pool
from vec import *
P=16; L=256; DT=0.4
TM={"scalar":0.40,"S1":0.50,"S2":0.31}
TIMES=[25,50,100,200,400,800,1600,3200,6400,12800]
def evolve(model,m,nsteps,T,rng):
    if model=="scalar": return run_scalar(m,np.full(nsteps,T),rng=rng)
    return run(m,np.full(nsteps,T),rng=rng)
def relax(model,m):
    return run_scalar(m,np.zeros(50)) if model=="scalar" else run(m,np.zeros(50))
def job(a):
    model,r=a; T=r*TM[model]; rng=np.random.default_rng(7); t0=time.time()
    if model=="scalar": m=0.1*rng.standard_normal((2,L,L))
    else: m=random_field(2 if model=="S1" else 3,2,L,rng)
    done=0; rows=[]
    for t in TIMES:
        n=int(round(t/DT))-done; m=evolve(model,m,n,T,rng); done+=n
        mr=relax(model,m)
        for s in range(2):
            ms=mr[s][None] if model=="scalar" else mr[:,s]
            rows.append(dict(t=t,s=s,**metrics(ms,P)))
        np.save(f"out/vq_{model}_r{r}_t{t}.npy",(mr[0] if model=="scalar" else mr[:,0]).astype(np.float32))
    return model,r,rows,time.time()-t0
if __name__=="__main__":
    jobs=[(m,r) for r in (0.5,0.0) for m in ("S1","S2","scalar")]
    res={}
    with Pool(2) as p:
        for model,r,rows,dt in p.imap_unordered(job,jobs):
            res[f"{model},{r}"]=rows; print(model,r,round(dt),flush=True)
            json.dump(res,open("out/vquench.json","w"))
