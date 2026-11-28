import numpy as np, json, time, pickle
from learned_on import ONDenoiser
from fingerprint import fingerprint_line, wall_mask, spin_current
from vec import structure, corr_length, polar_q
from scipy import ndimage as ndi
P=16
def load(name):
    if name=="scalar": x=np.load("out/vq_scalar_r0.5_t400.npy").astype(float)[None]
    elif name=="S1": x=np.load("out/vq_S1_r0.5_t3200.npy").astype(float)
    elif name=="S2": x=np.load("out/vq_S2_r0.5_t3200.npy").astype(float)
    else:
        p=np.load("out/cq_e0.3_r0.5_tt32.npy").astype(complex); x=np.stack([p.real,p.imag])
    x=x-x.mean(axis=(1,2),keepdims=True) if name=="scalar" else x
    return x/np.sqrt(np.mean((x*x).sum(0)))
def helicity(m):
    """Coherence of the spin-current tensor over a half period: helix -> 1, fan / collinear -> 0."""
    comps=spin_current(m); norm=np.sqrt(sum(c*c for c in comps))+1e-12
    return float(np.mean(np.sqrt(sum(ndi.gaussian_filter(c/norm,P/4,mode="wrap")**2 for c in comps))))
def evaluate(x):
    n=x.shape[0]; amp=np.sqrt((x*x).sum(0)); out=dict(amp_cv=float(amp.std()/amp.mean()))
    if n==1:
        psi,_=structure(x,P); xi,_=corr_length(psi,P)
        from fingerprint import half_disclinations
        out.update(Rw=0.0,n_half=int(len(half_disclinations(x,P))),xi=xi,Omega=0.0,helicity=float("nan"))
        return out
    m=x/np.maximum(amp,1e-12)
    f=fingerprint_line(m,P); rho_half=f["n_half"]/256.0
    out.update(Rw=float(f["rho_wall"]/np.sqrt(rho_half)) if f["n_half"] else float("nan"),n_half=f["n_half"],xi=f["xi"],Omega=f["Omega"],helicity=helicity(m))
    return out
res={}; imgs={}
for name in ("scalar","S1","S2","C"):
    t=time.time(); x0=load(name); mdl=ONDenoiser(x0); tf=time.time()-t
    res[name]={"train":evaluate(x0),"gen":[]}; imgs[name+"_train"]=x0.astype(np.float32)
    for s in range(3):
        y=mdl.sample(steps=40,seed=s); res[name]["gen"].append(evaluate(y)); imgs[f"{name}_gen{s}"]=y.astype(np.float32)
    print(name,f"fit {tf:.0f}s","train",{k:round(v,3) for k,v in res[name]["train"].items()},flush=True)
    for g in res[name]["gen"]: print("   gen",{k:round(v,3) if isinstance(v,float) else v for k,v in g.items()},flush=True)
json.dump(res,open("out/gen_on.json","w")); np.savez("out/gen_on_imgs.npz",**imgs)
