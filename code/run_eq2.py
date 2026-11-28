"""Larger systems: scalar (nu=0) vs complex eps=0.3 (nu=1). Ordered start, t~ = D t/P^2 = 300.
Records global orders (S2, S1), energy time series, and radial correlations g2(r), g1(r)."""
import numpy as np, json, time
from multiprocessing import Pool
from numpy.fft import fft2, ifft2, fftfreq
from vec import run_scalar, helix, ring_op, structure, polar_q
from cplx import run_c, helix_c, as_m, A2
P=16
CFG={"scalar":dict(Tm=0.40,D=29.17),"C03":dict(Tm=0.35,D=25.86)}
GRID={"scalar":[0.84,0.86,0.88,0.9,0.92],"C03":[1.02,1.04,1.06,1.08,1.1]}
def radial(u):
    L=u.shape[-1]; c=np.real(ifft2(np.abs(fft2(u))**2))/L**2
    x=fftfreq(L)*L; X,Y=np.meshgrid(x,x,indexing="ij"); r=np.sqrt(X**2+Y**2)
    rb=np.arange(0,L//2); idx=np.digitize(r.ravel(),rb)-1; ok=idx<len(rb)
    g=np.bincount(idx[ok],weights=c.ravel()[ok],minlength=len(rb))/np.maximum(np.bincount(idx[ok],minlength=len(rb)),1)
    return g
def unit(z): return z/np.maximum(np.abs(z),1e-30)
def energy(model,f,KX,KY):
    L=f.shape[-1]; F=fft2(f); Lk=ring_op(KX,KY,P,1.0,10.0)-0.3
    if model=="scalar": return float((0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*(f**4).sum())/f.size)
    return float((0.5*(Lk*np.abs(F)**2).sum()/L**2+0.25*(0.3/A2)*(np.abs(f)**4).sum())/f.size)
def job(a):
    model,r,L=a; c=CFG[model]; T=r*c["Tm"]; dt=0.4; rng=np.random.default_rng(int(1000*r)+L); t0=time.time()
    k=2*np.pi*fftfreq(L); KX,KY=np.meshgrid(k,k,indexing="ij")
    nb=2 if L==256 else 1
    f=np.repeat(helix(1,L,P).reshape(1,L,L),nb,0) if model=="scalar" else np.repeat(helix_c(L,P)[None],nb,0).astype(complex)
    n=int(300*P**2/c["D"]/dt); nm=40; ch=int(n/2/nm)
    step=lambda f,n: run_scalar(f,np.full(n,T),dt=dt,rng=rng) if model=="scalar" else run_c(f,np.full(n,T),eps=0.3,dt=dt,rng=rng)
    f=step(f,n//2); S2=[];S1=[];E=[]; g2=0; g1=0; ng=0
    for i in range(nm):
        f=step(f,ch)
        for b in range(nb):
            fb=f[b]; m=fb[None] if model=="scalar" else as_m(fb)
            psi,_=structure(m,P); u2=unit(psi); S2.append(float(np.abs(u2.mean())**2)); E.append(energy(model,fb,KX,KY))
            if model!="scalar":
                u1=unit(polar_q(m,P)); S1.append(float(np.abs(u1.mean())**2))
            if i>=nm-10:
                g2=g2+radial(u2); ng+=1
                if model!="scalar": g1=g1+radial(u1)
    return dict(model=model,r=r,L=L,S2sq=float(np.mean(S2)),S1sq=float(np.mean(S1)) if S1 else None,E=E,S2series=S2,
                g2=(g2/ng).tolist(),g1=(g1/ng).tolist() if model!="scalar" else None,sec=time.time()-t0)
if __name__=="__main__":
    jobs=[(m,r,L) for L in (512,256) for m in ("C03","scalar") for r in GRID[m]]
    res=[]
    with Pool(2) as p:
        for o in p.imap_unordered(job,jobs):
            res.append(o); print(o["model"],o["r"],o["L"],round(o["S2sq"],4),o["S1sq"] and round(o["S1sq"],4),round(o["sec"]),flush=True)
            json.dump(res,open("out/eq2.json","w"))
