"""Hysteresis / latent heat near melting, L = 128, two starts (ordered helix vs disordered)."""
import numpy as np, json, time
from multiprocessing import Pool
from numpy.fft import fft2, fftfreq
from vec import run, run_scalar, helix, normalize, random_field, ring_op, structure
from cplx import run_c, helix_c, as_m, A2
P=16; L=128
CFG={"scalar":dict(Tm=0.40,D=29.17),"S1":dict(Tm=0.50,D=4.92),"C03":dict(Tm=0.35,D=25.86)}
GRID={"scalar":[0.84,0.86,0.88,0.9,0.92],"S1":[0.94,0.955,0.97,0.985,1.0],"C03":[1.0,1.02,1.04,1.06,1.08,1.1]}
k=2*np.pi*fftfreq(L); KX,KY=np.meshgrid(k,k,indexing="ij")
def energy(model,f):
    if model=="scalar":
        Lk=ring_op(KX,KY,P,1.0,10.0)-0.3; F=fft2(f); return float((0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*(f**4).sum())/f.size)
    if model=="S1":
        Lk=ring_op(KX,KY,P,0.19,10.0); F=fft2(f); return float(0.5*(Lk*np.abs(F)**2).sum()/L**2/(f[0].size))
    Lk=ring_op(KX,KY,P,1.0,10.0)-0.3; F=fft2(f); u=0.3/A2
    return float((0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*u*(np.abs(f)**4).sum())/f.size)
def S2of(model,f):
    m=f[None] if model=="scalar" else (as_m(f) if model=="C03" else f)
    psi,_=structure(m,P); u=psi/np.maximum(np.abs(psi),1e-30); return float(np.abs(u.mean()))
def job(a):
    model,r,start=a; c=CFG[model]; T=r*c["Tm"]; dt=0.4; rng=np.random.default_rng(int(1000*r)+(7 if start=="ord" else 9))
    nb=2
    if start=="ord":
        f=np.repeat(helix(1,L,P).reshape(1,L,L),nb,0) if model=="scalar" else (normalize(np.repeat(helix(2,L,P)[:,None],nb,1)+1e-3*rng.standard_normal((2,nb,L,L))) if model=="S1" else np.repeat(helix_c(L,P)[None],nb,0).astype(complex))
    else:
        f=0.3*rng.standard_normal((nb,L,L)) if model=="scalar" else (random_field(2,nb,L,rng) if model=="S1" else np.sqrt(A2)*(rng.standard_normal((nb,L,L))+1j*rng.standard_normal((nb,L,L)))/np.sqrt(2))
    ttot=150*P**2/c["D"]; n=int(ttot/dt); nm=20; ch=int(n/2/nm)
    step=lambda f,n: run_scalar(f,np.full(n,T),dt=dt,rng=rng) if model=="scalar" else (run(f,np.full(n,T),dt=dt,rng=rng) if model=="S1" else run_c(f,np.full(n,T),eps=0.3,dt=dt,rng=rng))
    f=step(f,n//2); E=[]; S=[]
    for i in range(nm):
        f=step(f,ch)
        for b in range(nb):
            fb=f[:,b] if model=="S1" else f[b]; E.append(energy(model,fb)); S.append(S2of(model,fb))
    return dict(model=model,r=r,start=start,E=float(np.mean(E)),E_sd=float(np.std(E)),S2=float(np.mean(S)),S2_last=float(np.mean(S[-2*nb:])))
if __name__=="__main__":
    jobs=[(m,r,s) for m in ("S1","scalar","C03") for r in GRID[m] for s in ("ord","dis")]
    res=[]; t0=time.time()
    with Pool(2) as p:
        for o in p.imap_unordered(job,jobs):
            res.append(o); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items()},flush=True); json.dump(res,open("out/hyst.json","w"))
    print("total",time.time()-t0)
