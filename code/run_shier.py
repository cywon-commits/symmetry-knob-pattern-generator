"""S^2 two-level hierarchy: frozen parent spin texture (period 48) acts on a child spin layer
(period 12) through an interlayer exchange  -lam * S_parent . S_child  (a local field)."""
import numpy as np, time, json
from multiprocessing import Pool
from spin import *
L=384; PP=48; PC=12; DC=d_of_period(PC); E0=DC*DC      # child field scale D^2/J
def parent():
    return np.load("out/shier_parent.npy").astype(float)
def measure(S,Sp):
    q=topo_density(S); up=Sp[2]>0.5; dn=Sp[2]<-0.5
    area=lambda m: m.sum()/PC**2
    return dict(Am=float((S*Sp).sum(0).mean()), rhoQ_up=float(q[up].sum()/area(up)), rhoQ_dn=float(q[dn].sum()/area(dn)), Q=float(q.sum()))
def job(a):
    kind,lt,x,seed=a; Sp=parent(); rng=np.random.default_rng(seed); lam=lt*E0
    S=random_spins((L,L),rng)
    if kind=="eq":
        S=langevin(S,np.full(1500,x),1.0,DC,0.0,0.1,rng,extra=lam*Sp); acc=[]
        for _ in range(10):
            S=langevin(S,np.full(150,x),1.0,DC,0.0,0.1,rng,extra=lam*Sp); acc.append((S*Sp).sum(0).mean())
        return dict(kind=kind,lt=lt,lam=lam,x=x,Am=float(np.mean(acc)),se=float(np.std(acc)/np.sqrt(len(acc))))
    na=int(x/0.1); Ts=np.concatenate([1.0*(1-np.arange(na)/na),np.zeros(200)])
    S=langevin(S,Ts,1.0,DC,0.0,0.1,rng,extra=lam*Sp)
    np.save(f"out/shier_child_l{lt}_tau{x}.npy",S.astype(np.float32))
    return dict(kind=kind,lt=lt,lam=lam,x=x,**measure(S,Sp))
if __name__=="__main__":
    t=time.time()
    Sp=generate(L=L,period=PP,htil=0.0,T0=1.0,tau=3000,seed=21)[:,0]; np.save("out/shier_parent.npy",Sp.astype(np.float32))
    print("parent done",time.time()-t,"Q",topo_density(Sp).sum(),"frac |Sz|>0.5",(abs(Sp[2])>0.5).mean(),flush=True)
    LT=[0.0,0.05,0.1,0.2,0.4,0.8,1.5]
    jobs=[("eq",l,T,5) for T in (0.5,0.8,1.2) for l in LT]+[("an",l,tau,6) for tau in (20,400) for l in LT]
    res=[]
    with Pool(2) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True); res.append(r)
    json.dump(res,open("out/shier.json","w"))
