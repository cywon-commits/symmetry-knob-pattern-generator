import numpy as np, json
from core import *
from learned import RadialDenoiser
names="n_minor n_major xi S2 period std kurt".split()
def met(s,P=16):
    tp=topology(s,P); xi,S2=orient_corr_length(s,P)
    return [max(tp['n_up'],tp['n_dn']),min(tp['n_up'],tp['n_dn']),xi,S2,peak_period(s),s.std(),np.mean(s**4)/np.mean(s**2)**2]
allp=np.load("out/scan_h0.0_tau6000.npy").astype(float)
for i,p in enumerate(allp): print("candidate",i," ".join(f"{n}={v:.3f}" for n,v in zip(names,met(p/p.std()))))
i=int(np.argmax([met(p)[3] for p in allp])); x0=allp[i]/allp[i].std()
m=RadialDenoiser(x0,powers=(1,3),widths=(8.0,))
res={"train":dict(zip(names,met(x0)))}; imgs={"train":x0.astype(np.float32)}
for tag,kw in [("base",{}),("g0.3",dict(nem=(0.3,32.0)))]:
    y=m.sample(n=3,steps=40,seed=5,**kw); a=np.mean([met(s) for s in y],0)
    res[tag]=dict(zip(names,a.tolist())); imgs[tag]=y[0].astype(np.float32)
    print(tag," ".join(f"{n}={v:.3f}" for n,v in zip(names,a)))
json.dump(res,open("out/stripe_metrics.json","w")); np.savez("out/stripe_imgs.npz",**imgs)
