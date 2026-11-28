"""Anneal schedule T: 1.5 T_m -> 0 over tau, then 20 time units at T=0. Same operator for all models."""
import numpy as np, json, time
from multiprocessing import Pool
from vec import *
P=16; L=256; DT=0.4
TM={"scalar":0.40,"S1":0.50,"S2":0.31}
def job(a):
    model,tau=a; rng=np.random.default_rng(11); t0=time.time()
    na=int(round(tau/DT)); Ts=np.concatenate([1.5*TM[model]*(1-np.arange(na)/na),np.zeros(50)])
    if model=="scalar": m=run_scalar(0.1*rng.standard_normal((2,L,L)),Ts,rng=rng)
    else: m=run(random_field(2 if model=="S1" else 3,2,L,rng),Ts,rng=rng)
    rows=[]
    for s in range(2):
        ms=m[s][None] if model=="scalar" else m[:,s]; rows.append(metrics(ms,P))
    np.save(f"out/va_{model}_tau{tau}.npy",(m[0] if model=="scalar" else m[:,0]).astype(np.float32))
    return model,tau,rows,time.time()-t0
if __name__=="__main__":
    jobs=[("S1",10000),("S2",10000),("S1",1000),("S2",1000),("scalar",1700),("scalar",170)]   # matched in D_par*tau/P^2
    res={}
    with Pool(2) as p:
        for model,tau,rows,dt in p.imap_unordered(job,jobs):
            res[f"{model},{tau}"]=rows; print(model,tau,round(dt),{k:round(np.mean([r[k] for r in rows]),3) for k in rows[0]},flush=True)
            json.dump(res,open("out/vanneal.json","w"))
