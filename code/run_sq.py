import numpy as np, json
from spin import *
from core import topology, peak_period
res={}
for P in [8,16,32]:
    D=d_of_period(P); tau=200*(d_of_period(16)/D)**2      # same schedule in units of J/D^2
    L=256
    for ht in [0.0,0.4]:
        S=generate(L=L,period=P,htil=ht,T0=1.0,tau=tau,seed=9)[:,0]; phi=S[2]-S[2].mean()
        q=topo_density(S).sum(); helixE=-1-np.sqrt(1+D*D)
        res[f"{P},{ht}"]=dict(D=D,tau=tau,period=float(peak_period(phi)),Q=float(q),QperP2=float(q)/(L/P)**2,mz=float(S[2].mean()),chir=float(chirality(S)),E=energy(S,1.0,D,0.0),E_helix=helixE)
        np.save(f"out/sq_P{P}_h{ht}.npy",S.astype(np.float32))
        print(P,ht,{k:round(v,4) for k,v in res[f"{P},{ht}"].items()},flush=True)
json.dump(res,open("out/sq_metrics.json","w"))
