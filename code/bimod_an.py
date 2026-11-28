import numpy as np, json
B=json.load(open("out/bimod.json"))
out=[]
for o in sorted(B,key=lambda o:(o["model"],o["L"],o["r"])):
    S=np.array(o["S"]); E=np.array(o["E"]); nb,nt=S.shape; s=S[:,nt//4:].ravel(); e=E[:,nt//4:].ravel()
    ordm=s>0.6; dism=s<0.35
    fo=ordm.mean(); fd=dism.mean()
    dE=(e[dism].mean()-e[ordm].mean()) if ordm.sum()>20 and dism.sum()>20 else np.nan
    # switches: crossings of S=0.5 along each chain (after burn-in)
    sw=int(sum(np.sum(np.abs(np.diff((S[b,nt//4:]>0.5).astype(int)))) for b in range(nb)))
    h,edges=np.histogram(s,bins=20,range=(0,1)); 
    out.append(dict(model=o["model"],L=o["L"],r=o["r"],f_ord=float(fo),f_dis=float(fd),dE=float(dE),switches=sw,hist=h.tolist()))
    print(f"{o['model']:6} L={o['L']:3} r={o['r']:.2f}: f_ord={fo:.2f} f_dis={fd:.2f} switches={sw:3d} dE={dE:.4f}  hist={h.tolist()}")
json.dump(out,open("out/bimod_an.json","w"))
