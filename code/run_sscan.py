import numpy as np, time
from multiprocessing import Pool
from spin import *
HT=[0.0,0.2,0.4,0.6,0.8]; TAUS=[20,200,2000]
def job(a):
    kind,ht,tau=a; t=time.time()
    if kind=="lin":
        S=generate(L=256,period=16,htil=ht,T0=1.0,tau=tau,seed=int(100*ht)+tau,batch=2)
    else:   # hold near the ordering window: 1.0 -> 0.45 (500), hold 0.45 (7000), -> 0 (500)
        rng=np.random.default_rng(int(100*ht)+7); D=d_of_period(16)
        Ts=np.concatenate([np.linspace(1.0,0.45,5000),np.full(70000,0.45),np.linspace(0.45,0,5000),np.zeros(200)])
        S=langevin(random_spins((2,256,256),rng),Ts,1.0,D,ht*D*D,0.1,rng)
    np.save(f"out/s_{kind}_h{ht}_tau{tau}.npy",S.astype(np.float32)); return (kind,ht,tau,round(time.time()-t,1))
if __name__=="__main__":
    jobs=[("lin",0.0,8000),("lin",0.4,8000),("hold",0.0,8000),("hold",0.4,8000)]+[("lin",h,tau) for tau in TAUS[::-1] for h in HT]
    with Pool(2) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True)
