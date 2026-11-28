import numpy as np, json, pickle, time
from spin import *
from learned_s2 import S2Denoiser
from core import topology, orient_corr_length, peak_period, hexatic
t=time.time(); D16=d_of_period(16)
def met(S,P=16):
    D=d_of_period(P); q=topo_density(S).sum(); phi=S[2]-S[2].mean(); tp=topology(phi,P); xi,_=orient_corr_length(phi,P)
    return dict(period=peak_period(phi),xi=xi,Q=float(q),QperP2=float(q)/(S.shape[-1]/P)**2,mz=float(S[2].mean()),chir=float(chirality(S)),
                E=energy(S,1.0,D,0.0),n_dn=tp['n_dn'],n_up=tp['n_up'],psi6=float(hexatic(phi,P)[0]))
res={}; imgs={}
def run(m,tag,P=16,n=3,**kw):
    Y,norm=m.sample(n=n,seed=5,**kw); ms=[met(Y[:,i],P) for i in range(n)]
    a={k:float(np.mean([x[k] for x in ms])) for k in ms[0]}; a["Dnorm_mean"]=float(norm.mean()); a["Dnorm_sd"]=float(norm.std()); a["Q_all"]=[x["Q"] for x in ms]
    res[tag]=a; imgs[tag]=Y[:,0].astype(np.float32)
    print(tag," ".join(f"{k}={v:.3f}" for k,v in a.items() if k!="Q_all"),a["Q_all"],flush=True)
mh=pickle.load(open("out/s2model_h0.0.pkl","rb")); ms_=pickle.load(open("out/s2model_h0.4.pkl","rb"))
for ht in (0.0,0.4):
    S0=np.load(f"out/s2_train_h{ht}.npy"); res[f"train_h{ht}"]=met(S0); print(f"train_h{ht}",res[f"train_h{ht}"])
run(mh,"helix_base")
run(mh,"helix_scale0.5",P=8,scale=0.5)
run(mh,"helix_scale2",P=32,scale=2.0,L=512,n=1)
for mz in (0.1,0.2,0.3,0.4,0.5): run(mh,f"helix_mz{mz}",mz=mz)
run(mh,"helix_mz-0.3",mz=-0.3)
run(mh,"helix_steps160",steps=160); run(mh,"helix_eta0",eta=0.0)
run(ms_,"sk_base"); run(ms_,"sk_scale2",P=32,scale=2.0,L=512,n=1); run(ms_,"sk_mz0.0",mz=0.0); run(ms_,"sk_mz-0.416",mz=-0.416)
# energies for scaled samples are evaluated with the D of the scaled period (done in met via P)
json.dump(res,open("out/slearned_metrics.json","w")); np.savez("out/slearned_imgs.npz",**imgs); print(time.time()-t)
