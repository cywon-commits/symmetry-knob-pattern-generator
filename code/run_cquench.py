import numpy as np, json, time
from multiprocessing import Pool
from cplx import *
P=16; L=256; D=25.86
TM={0.3:0.35,1.5:0.55}
TT=[0.5,1,2,4,8,16,32,64,128,250,500]          # target dimensionless times D t / P^2
def job(a):
    kind,eps,x=a; dt=0.4 if eps<1 else 0.2; rng=np.random.default_rng(7 if kind=="q" else 11); t0=time.time()
    psi=0.05*(rng.standard_normal((2,L,L))+1j*rng.standard_normal((2,L,L)))
    rows=[]
    if kind=="q":
        T=x*TM[eps]; done=0.0
        for tt in TT:
            t=tt*P**2/D; n=int(round((t-done)/dt)); psi=run_c(psi,np.full(n,T),eps=eps,dt=dt,rng=rng); done+=n*dt
            pr=run_c(psi,np.zeros(int(20/dt)),eps=eps,dt=dt)
            for s in range(2):
                o,_=cmetrics(pr[s],P); rows.append(dict(tt=tt,s=s,**o))
            np.save(f"out/cq_e{eps}_r{x}_tt{tt}.npy",pr[0].astype(np.complex64))
    else:
        tau=x*P**2/D; na=int(round(tau/dt))
        Ts=np.concatenate([1.5*TM[eps]*(1-np.arange(na)/na),np.zeros(int(20/dt))])
        psi=run_c(psi,Ts,eps=eps,dt=dt,rng=rng)
        for s in range(2):
            o,_=cmetrics(psi[s],P); rows.append(dict(tt=x,s=s,**o))
        np.save(f"out/ca_e{eps}_tt{x}.npy",psi[0].astype(np.complex64))
    return kind,eps,x,rows,time.time()-t0
if __name__=="__main__":
    jobs=[("q",0.3,0.5),("q",1.5,0.5),("q",0.3,0.0),("q",1.5,0.0),("a",0.3,190),("a",1.5,190),("a",0.3,19),("a",1.5,19)]
    res={}
    with Pool(2) as p:
        for kind,eps,x,rows,dt in p.imap_unordered(job,jobs):
            res[f"{kind},{eps},{x}"]=rows; print(kind,eps,x,round(dt),flush=True); json.dump(res,open("out/cquench.json","w"))
