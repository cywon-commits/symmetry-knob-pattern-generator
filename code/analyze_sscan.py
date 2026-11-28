import numpy as np, json, glob, re
from spin import *
from core import topology, orient_corr_length, peak_period, hexatic
P=16; D=d_of_period(P); res={}
for f in sorted(glob.glob("out/s_*_h*_tau*.npy")):
    kind,ht,tau=re.match(r"out/s_(\w+)_h([\d.]+)_tau(\d+).npy",f).groups(); ht=float(ht); tau=int(tau)
    S=np.load(f).astype(float); S/=np.linalg.norm(S,axis=0); rows=[]
    for i in range(S.shape[1]):
        s=S[:,i]; q=topo_density(s).sum(); phi=s[2]-s[2].mean(); tp=topology(phi,P); xi,S2=orient_corr_length(phi,P); h6=hexatic(phi,P)
        rows.append([q/(256/P)**2, tp['n_dn'], tp['n_up'], xi, S2, peak_period(phi), s[2].mean(), chirality(s), energy(s,1.0,D,ht*D*D), h6[0], q])
    a=np.array(rows); res[f"{kind},{ht},{tau}"]=dict(mean=a.mean(0).tolist(),sd=a.std(0).tolist(),Q=a[:,10].tolist())
    m=a.mean(0); print(f"{kind:4} h~={ht} tau={tau:<5} Q/P2={m[0]:+.3f} n_dn={m[1]:.3f} n_up={m[2]:.3f} xi={m[3]:.2f} S2={m[4]:.2f} period={m[5]:.2f} mz={m[6]:.3f} chir={m[7]:.3f} E={m[8]:.4f} psi6={m[9]:.2f} Q={a[:,10]}")
json.dump(res,open("out/sscan_metrics.json","w"))
