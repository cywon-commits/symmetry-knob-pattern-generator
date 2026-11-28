import numpy as np, json
from core import *
HS=[0.0,0.08,0.12,0.2,0.3]; TAUS=[10,100,1000,6000]; P=16
res={}
for h in HS:
    for tau in TAUS:
        phi=np.load(f"out/scan_h{h}_tau{tau}.npy").astype(float)
        m=[]
        for s in phi:
            tp=topology(s,P); xi,S2=orient_corr_length(s,P); h6=hexatic(s,P)
            m.append([max(tp['n_up'],tp['n_dn']),min(tp['n_up'],tp['n_dn']),xi,S2,peak_period(s),h6[0],h6[1],tp['frac_up'],s.std()])
        m=np.array(m); res[f"{h},{tau}"]=dict(mean=m.mean(0).tolist(),sd=m.std(0).tolist())
        a=m.mean(0); sd=m.std(0)
        print(f"h={h:<5} tau={tau:<5} n_minor={a[0]:.3f}±{sd[0]:.3f} n_major={a[1]:.3f} xi={a[2]:.2f}±{sd[2]:.2f} S2={a[3]:.2f} period={a[4]:.2f} psi6loc={a[5]:.2f} psi6glob={a[6]:.2f} fup={a[7]:.2f}")
json.dump(res,open("out/scan_metrics.json","w"))
# Q knob
for per in [8,16,32]:
    phi=sh_generate(L=256,period=per,eps=0.3,h=0.0,T0=1.2,tau=100,dt=0.4,seed=3)[0]
    phib=sh_generate(L=256,period=per,eps=0.3,h=0.2,T0=1.2,tau=100,dt=0.4,seed=3)[0]
    np.save(f"out/q_per{per}.npy",np.stack([phi,phib]).astype(np.float32))
    print("period set",per,"measured stripe",round(peak_period(phi),2),"bubble",round(peak_period(phib),2),"std",round(phi.std(),3),"n_dn*P^2",round(topology(phib,per)['n_dn'],3))
