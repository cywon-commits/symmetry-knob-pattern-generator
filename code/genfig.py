import numpy as np, json
from style import *
from vec import polar_q, winding
from fingerprint import wall_mask, spin_current
from scipy import ndimage as ndi
I=np.load("out/gen_on_imgs.npz"); R=json.load(open("out/gen_on.json")); P=16
def polar_hue(x):
    m=x/np.maximum(np.sqrt((x*x).sum(0)),1e-12); return (np.angle(polar_q(m,4.0))/(2*np.pi))%1, m
fig,axs=plt.subplots(4,4,figsize=(12.6,13.0))
rows=[("scalar","스칼라 ℝ (n = 1)"),("S2","S² 등방 (n = 3)"),("S1","S¹ (n = 2)"),("C","복소 ℂ ε = 0.3 (n = 2)")]
for i,(k,lab) in enumerate(rows):
    tr=I[f"{k}_train"].astype(float); g=I[f"{k}_gen0"].astype(float)
    rt=R[k]["train"]; rg=R[k]["gen"][0]
    show(axs[i,0],tr[0],f"{lab}\n학습 표본 (첫 성분)",vmax=abs(tr[0]).max())
    show(axs[i,1],g[0],f"생성 표본 (첫 성분)\nR_w = {rg['Rw']:.2f}",vmax=abs(g[0]).max())
    for j,(x,r) in enumerate(((tr,rt),(g,rg))):
        ax=axs[i,2+j]; ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        if k in ("S1","C"):
            h,m=polar_hue(x); ax.imshow(h.T,cmap="hsv",origin="lower",interpolation="nearest",vmin=0,vmax=1)
            W,_=wall_mask(m); 
            ax.set_title(f"{'학습' if j==0 else '생성'}: 극성 파수 방향\n나선성 {r['helicity']:.2f}, Ω = {r['Omega']:.2f}",fontsize=9.5,color=INK,pad=3)
        elif k=="S2":
            m=x/np.maximum(np.sqrt((x*x).sum(0)),1e-12); comps=spin_current(m); norm=np.sqrt(sum(c*c for c in comps))+1e-12
            c=np.sqrt(sum(ndi.gaussian_filter(cc/norm,2.0,mode="wrap")**2 for cc in comps))
            ax.imshow(c.T,cmap="Greys_r",origin="lower",vmin=0,vmax=1,interpolation="nearest")
            ax.set_title(f"{'학습' if j==0 else '생성'}: 스핀 전류 정합도 (검을수록 낮음)\n나선성 {r['helicity']:.2f}",fontsize=9.5,color=INK,pad=3)
        else:
            show(ax,np.abs(x[0]),f"{'학습' if j==0 else '생성'}: |φ|",vmax=abs(x[0]).max())
fig.suptitle("O(n) 등변 diffusion 생성기: 표본 한 장으로 학습한 뒤 생성 (256², 주기 16)",fontsize=12.5,y=0.995)
fig.tight_layout(rect=(0,0,1,0.975),h_pad=1.2); fig.savefig("out/figG1_generators.png"); plt.close(fig)
