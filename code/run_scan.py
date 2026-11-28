import numpy as np, time, sys
from multiprocessing import Pool
from core import *
HS=[0.0,0.08,0.12,0.2,0.3]; TAUS=[10,100,1000,6000]
def job(args):
    h,tau=args
    t=time.time()
    phi=sh_generate(L=256,period=16,eps=0.3,h=h,T0=1.2,tau=tau,dt=0.4,seed=int(1000*h)+int(tau),batch=3)
    np.save(f"out/scan_h{h}_tau{tau}.npy",phi.astype(np.float32))
    return (h,tau,time.time()-t)
if __name__=="__main__":
    jobs=[(h,tau) for tau in TAUS[::-1] for h in HS]
    with Pool(2) as p:
        for r in p.imap_unordered(job,jobs):
            print(r,flush=True)
