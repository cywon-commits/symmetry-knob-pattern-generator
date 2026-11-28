import numpy as np, json, time, os
from multiprocessing import Pool
from ep import run_ep
from vec import random_field, winding
from fingerprint import fingerprint_line
from melast import chirality
P=16; L=256; DT=0.4
TIMES=[50,100,200,400,800,1600,3200,6400,12800]
def metrics(m):
    f=fingerprint_line(m,P); nh=f["n_half"]/(L/P)**2
    mz=m[2]; th=np.arctan2(m[1],m[0]); v=np.rint(winding(th))
    return dict(xi=f["xi"],rho_half=nh,rho_wall=f["rho_wall"],Rw=f["rho_wall"]/np.sqrt(nh) if nh>0 else float("nan"),
                abs_chi=float(np.abs(chirality(m,P)).mean()),mz2=float((mz**2).mean()),esc=float((np.abs(mz)>0.5).mean()),
                vort=float((np.abs(v)>0).sum()/(L/P)**2))
def job(a):
    D,T=a; rng=np.random.default_rng(int(1000*D)+int(100*T)+5); t0=time.time()
    m=random_field(3,2,L,rng); done=0; rows=[]
    for t in TIMES:
        n=int(round(t/DT))-done; m=run_ep(m,np.full(n,T),D=D,rng=rng); done+=n
        mr=run_ep(m,np.zeros(20),D=D)
        for s in range(2): rows.append(dict(t=t,s=s,**metrics(mr[:,s])))
        np.save(f"out/ep_D{D}_T{T}_t{t}.npy",mr[:,0].astype(np.float32))
    return D,T,rows,time.time()-t0
if __name__=="__main__":
    jobs=[(D,0.0) for D in (3.0,0.3,0.1,0.03,0.01,0.0)]+[(D,0.15) for D in (3.0,0.1,0.0)]
    res={}
    with Pool(2) as p:
        for D,T,rows,dt in p.imap_unordered(job,jobs):
            res[f"{D},{T}"]=rows; print(D,T,round(dt),flush=True)
            json.dump(res,open("out/ep.json.tmp","w")); os.replace("out/ep.json.tmp","out/ep.json")
