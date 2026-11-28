import numpy as np, json, pickle, time
from core import *
from learned import RadialDenoiser
t=time.time()
x0=np.load("out/train_lab.npy")
m=RadialDenoiser(x0,powers=(1,3),widths=(8.0,))
P=16
def met(y,P=16):
    out=[]
    for s in y:
        tp=topology(s,P); xi,S2=orient_corr_length(s,P); h6=hexatic(s,P)
        out.append([max(tp['n_up'],tp['n_dn']),min(tp['n_up'],tp['n_dn']),xi,S2,peak_period(s)/P*16,h6[0],tp['frac_up'],s.std(),np.mean(s**4)/np.mean(s**2)**2])
    a=np.array(out); return a.mean(0),a.std(0)
names="n_minor n_major xi S2 period16 psi6 fup std kurt".split()
res={}; imgs={}
def run(tag,P=16,**kw):
    y=m.sample(n=3,seed=5,**kw); a,sd=met(y,P); res[tag]=dict(zip(names,a.tolist())); res[tag]["sd"]=dict(zip(names,sd.tolist())); imgs[tag]=y[0].astype(np.float32)
    print(tag," ".join(f"{n}={v:.3f}" for n,v in zip(names,a)),flush=True)
a,sd=met(x0[None]); res["train"]=dict(zip(names,a.tolist())); print("train"," ".join(f"{n}={v:.3f}" for n,v in zip(names,a)))
run("base",steps=40)
for st,eta in [(10,1.0),(160,1.0),(40,0.0)]: run(f"steps{st}_eta{eta}",steps=st,eta=eta)
for sc in [0.5,2.0]: run(f"scale{sc}",P=16*sc,steps=40,scale=sc,L=512 if sc==2 else 256)
for c in [0.2,0.4,0.6,0.8]: run(f"c{c}",steps=40,c=c)
for g in [0.05,0.1,0.2,0.3]: run(f"g{g}",steps=40,nem=(g,32.0))
for g in [0.1,0.3]: run(f"g{g}_glob",steps=40,nem=(g,None))
run("c0.6_scale2",P=32,steps=40,c=0.6,scale=2.0,L=512)
run("c0.6_g0.2",steps=40,c=0.6,nem=(0.2,32.0))
json.dump(res,open("out/learned_metrics.json","w")); np.savez("out/learned_imgs.npz",**imgs)
print(time.time()-t)
