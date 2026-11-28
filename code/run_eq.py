"""Equilibrium finite-size estimate of orientational correlation exponents.
eta_m = -log2( <S_m^2>_{L=256} / <S_m^2>_{L=128} ),  S_m = |<exp(i m alpha)>| of the local wavevector angle.
Start from a perfect helix, equilibrate t~ = D t / P^2 = 150, measure in the second half."""
import numpy as np, json, time
from multiprocessing import Pool
from vec import run, run_scalar, helix, normalize, structure, polar_q
from cplx import run_c, helix_c, as_m
P=16
CFG={"scalar":dict(Tm=0.40,D=29.17,dt=0.4),"S1":dict(Tm=0.50,D=4.92,dt=0.4),"C03":dict(Tm=0.35,D=25.86,dt=0.4)}
R=[0.6,0.7,0.8,0.85,0.9,0.95,1.0,1.1]
def orders(model,f):
    """f: one sample. Returns S2 (nematic) and S1 (polar, or nan)."""
    if model=="scalar": m=f[None]
    elif model=="C03": m=as_m(f)
    else: m=f
    psi,_=structure(m,P); u=psi/np.maximum(np.abs(psi),1e-30); S2=np.abs(u.mean())
    S1=np.nan
    if model!="scalar":
        j=polar_q(m,P); u=j/np.maximum(np.abs(j),1e-30); S1=np.abs(u.mean())
    return S2,S1
def job(a):
    model,r,L=a; c=CFG[model]; T=r*c["Tm"]; dt=c["dt"]; rng=np.random.default_rng(int(1000*r)+L); t0=time.time()
    nb=4 if L==128 else 2
    if model=="scalar": f=np.repeat(helix(1,L,P).reshape(1,L,L),nb,0)
    elif model=="S1": f=normalize(np.repeat(helix(2,L,P)[:,None],nb,1)+1e-3*rng.standard_normal((2,nb,L,L)))
    else: f=np.repeat(helix_c(L,P)[None],nb,0).astype(complex)
    ttot=150*P**2/c["D"]; nsteps=int(ttot/dt); nmeas=25; chunk=int(nsteps/2/nmeas)
    step=lambda f,n: run_scalar(f,np.full(n,T),dt=dt,rng=rng) if model=="scalar" else (run(f,np.full(n,T),dt=dt,rng=rng) if model=="S1" else run_c(f,np.full(n,T),eps=0.3,dt=dt,rng=rng))
    f=step(f,nsteps//2); s2=[]; s1=[]
    for k in range(nmeas):
        f=step(f,chunk)
        for b in range(nb):
            fb=f[:,b] if model=="S1" else f[b]
            a2,a1=orders(model,fb); s2.append(a2**2); s1.append(a1**2)
    s2=np.array(s2).reshape(nmeas,nb); s1=np.array(s1).reshape(nmeas,nb)
    # drift check: first vs second half of the measurement window
    return dict(model=model,r=r,L=L,S2sq=float(s2.mean()),S1sq=float(np.nanmean(s1)) if model!="scalar" else None,
                S2sq_first=float(s2[:nmeas//2].mean()),S2sq_last=float(s2[nmeas//2:].mean()),
                S2sq_sem=float(s2.mean(0).std()/np.sqrt(nb)),sec=time.time()-t0)
if __name__=="__main__":
    jobs=[(m,r,L) for m in ("S1","scalar","C03") for r in R for L in (256,128)]
    res=[]
    with Pool(2) as p:
        for out in p.imap_unordered(job,jobs):
            res.append(out); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in out.items()},flush=True)
            json.dump(res,open("out/eq.json","w"))
