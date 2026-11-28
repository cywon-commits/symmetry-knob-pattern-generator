"""First-order test: long equilibrium runs near melting, L = 96, 128, 160 (ordered start).
Records (E, S2) time series to look for bimodality and its size dependence."""
import numpy as np, json, time
from multiprocessing import Pool
from numpy.fft import fft2, fftfreq
from vec import run_scalar, helix, ring_op, structure
from cplx import run_c, helix_c, as_m, A2
P=16
CFG={"scalar":dict(Tm=0.40,D=29.17,grid=[0.86,0.88,0.90,0.92,0.94]),"C03":dict(Tm=0.35,D=25.86,grid=[1.04,1.06,1.08,1.10,1.12])}
def job(a):
    model,r,L=a; c=CFG[model]; T=r*c["Tm"]; dt=0.4; rng=np.random.default_rng(int(1000*r)+L); t0=time.time()
    k=2*np.pi*fftfreq(L); KX,KY=np.meshgrid(k,k,indexing="ij"); Lk=ring_op(KX,KY,P,1.0,10.0)-0.3
    nb=4
    f=np.repeat(helix(1,L,P).reshape(1,L,L),nb,0) if model=="scalar" else np.repeat(helix_c(L,P)[None],nb,0).astype(complex)
    ttot=2400*P**2/c["D"]; n=int(ttot/dt); nm=400; ch=n//nm
    step=lambda f,n: run_scalar(f,np.full(n,T),dt=dt,rng=rng) if model=="scalar" else run_c(f,np.full(n,T),eps=0.3,dt=dt,rng=rng)
    E=[];S=[]
    for i in range(nm):
        f=step(f,ch)
        for b in range(nb):
            fb=f[b]; F=fft2(fb)
            if model=="scalar": e=(0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*(fb**4).sum())/fb.size; m=fb[None]
            else: e=(0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*(0.3/A2)*(np.abs(fb)**4).sum())/fb.size; m=as_m(fb)
            psi,_=structure(m,P); u=psi/np.maximum(np.abs(psi),1e-30)
            E.append(float(e)); S.append(float(np.abs(u.mean())))
    E=np.array(E).reshape(nm,nb).T.tolist(); S=np.array(S).reshape(nm,nb).T.tolist()
    return dict(model=model,r=r,L=L,E=E,S=S,sec=time.time()-t0)
if __name__=="__main__":
    jobs=[(m,r,L) for L in (160,128,96) for m in ("C03","scalar") for r in CFG[m]["grid"]]
    res=[]
    with Pool(2) as p:
        for o in p.imap_unordered(job,jobs):
            res.append(o); s=np.array(o["S"]); print(o["model"],o["r"],o["L"],"S mean",round(s.mean(),3),"S late",round(s[:,-100:].mean(),3),round(o["sec"]),flush=True)
            import os; json.dump(res,open("out/bimod.json.tmp","w")); os.replace("out/bimod.json.tmp","out/bimod.json")
