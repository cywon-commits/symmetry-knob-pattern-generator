import numpy as np, json, time, os
from multiprocessing import Pool
from melast import run, chirality, energy
from vec import random_field, structure, corr_length
from fingerprint import fingerprint_line, half_disclinations
P=16; L=256; DT=0.4
TIMES=[50,100,200,400,800,1600,3200]
def chi_metrics(m):
    chi=chirality(m,P); s=np.sign(chi)
    flips=(s!=np.roll(s,-1,0)).sum()+(s!=np.roll(s,-1,1)).sum()
    wall_chi=flips*(np.pi/4)/P/(L/P)**2                       # handedness-wall length (periods) per period^2
    xi_chi,_=corr_length(s.astype(complex),P)
    h,_=np.histogram(chi,bins=20,range=(-1,1))
    return dict(abs_chi=float(np.abs(chi).mean()),wall_chi=float(wall_chi),xi_chi=float(xi_chi),chi_hist=h.tolist())
def job(a):
    lam,T=a; rng=np.random.default_rng(int(10*lam)+int(100*T)); t0=time.time()
    m=random_field(3,2,L,rng); done=0; rows=[]
    for t in TIMES:
        n=int(round(t/DT))-done; m=run(m,np.full(n,T),lam=lam,rng=rng); done+=n
        mr=run(m,np.zeros(20),lam=lam)
        for s in range(2):
            ms=mr[:,s]; f=fingerprint_line(ms,P)
            rows.append(dict(t=t,s=s,E=energy(ms,P,0.19,lam),rho_half=f["n_half"]/(L/P)**2,xi=f["xi"],rho_wall=f["rho_wall"],
                             Rw=f["rho_wall"]/np.sqrt(f["n_half"]/(L/P)**2) if f["n_half"] else float("nan"),**chi_metrics(ms)))
        np.save(f"out/me_l{lam}_T{T}_t{t}.npy",mr[:,0].astype(np.float32))
    return lam,T,rows,time.time()-t0
if __name__=="__main__":
    jobs=[(10.0,0.15),(10.0,0.0),(3.0,0.15),(3.0,0.0),(0.0,0.15),(0.0,0.0)]
    res={}
    with Pool(2) as p:
        for lam,T,rows,dt in p.imap_unordered(job,jobs):
            res[f"{lam},{T}"]=rows; print(lam,T,round(dt),flush=True)
            json.dump(res,open("out/melast.json.tmp","w")); os.replace("out/melast.json.tmp","out/melast.json")
