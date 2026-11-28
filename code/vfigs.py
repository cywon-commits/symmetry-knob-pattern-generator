import numpy as np, json
from style import *
from vec import *
from scipy import ndimage as ndi
P=16; D={"scalar":29.17,"S1":4.92,"S2":4.92}
R=json.load(open("out/vquench.json"))
TIMES=[25,50,100,200,400,800,1600,3200,6400,12800]
COL={"scalar":"#257de0","S1":"#f47230","S2":"#00b894"}; NAME={"scalar":"스칼라 (ℝ)","S1":"S¹","S2":"S² (DMI 없음)"}
tt=lambda model,t: D[model]*t/P**2
def series(model,r,key):
    rows=R[f"{model},{r}"]; ts=sorted(set(x["t"] for x in rows))
    return np.array([tt(model,t) for t in ts]),np.array([np.mean([x[key] for x in rows if x["t"]==t]) for t in ts]),np.array([np.std([x[key] for x in rows if x["t"]==t]) for t in ts])
# wall length (S1) recomputed on saved snapshots of sample 0 is already in rows via metrics? recompute with the sharpened measure
wl={}
for r in (0.5,0.0):
    wl[r]=[]
    for t in TIMES:
        m=np.load(f"out/vq_S1_r{r}_t{t}.npy").astype(float); d=defects(m,P); wl[r].append((tt("S1",t),d["wall_len"],d["vort"]))
# ---------------- Fig V2 metrics
fig,axs=plt.subplots(1,3,figsize=(12.6,4.0))
for model in ("scalar","S2","S1"):
    for r,ls,mf in ((0.5,"-",None),(0.0,"--","white")):
        x,y,e=series(model,r,"xi_nem")
        axs[0].errorbar(x,y,e,color=COL[model],ls=ls,marker="o",ms=5,mfc=mf,capsize=2,label=f"{NAME[model]}, T = {r} T_m")
        x,y,e=series(model,r,"disc_half")
        axs[1].errorbar(x,y,e,color=COL[model],ls=ls,marker="o",ms=5,mfc=mf,capsize=2)
axs[0].axhline(8,color="#c2c2c2",lw=1,ls=":"); axs[0].text(1500,8.2,"계 크기 한계",fontsize=8.5,color=SUB,ha="right")
for ax in axs[:2]: ax.set_xscale("log"); ax.set_xlabel("무차원 시간 D∥t / P²")
axs[0].set_ylabel("방향 상관 길이 ξ / 주기"); axs[0].set_ylim(0,10.5); axs[0].set_title("(a) 미로가 풀리는 정도",loc="left")
axs[0].legend(fontsize=7.8,loc="upper left",ncol=1)
axs[1].set_ylabel("반정수 회위 밀도 / 주기²"); axs[1].set_title("(b) U자·Y자 결함 (±1/2 회위)",loc="left"); axs[1].set_ylim(0,0.25)
ax=axs[2]
for r,ls,mf in ((0.5,"-",None),(0.0,"--","white")):
    a=np.array(wl[r]); ax.plot(a[:,0],a[:,2],color=COL["S1"],ls=ls,marker="o",ms=5,mfc=mf,label=f"소용돌이(전위), T = {r} T_m")
    ax.plot(a[:,0],a[:,1],color="#6a4ce2",ls=ls,marker="s",ms=5,mfc=mf,label=f"q 반전 벽 길이, T = {r} T_m")
ax.set_xscale("log"); ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("주기²당 개수 / 길이(주기)"); ax.set_title("(c) S¹ 전용: 전위와 q 반전 벽",loc="left"); ax.legend(fontsize=7.8,loc="lower left"); ax.set_ylim(0,2.6)
fig.text(0.5,0.005,"실선·채운 점: T = 0.5 T_m, 점선·빈 점: T = 0. 표본 2개 평균, 막대: 표준편차. 세 모형 모두 같은 고리 연산자, 256², 주기 16",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figV2_coarsening.png"); plt.close(fig)
# ---------------- Fig V1 images
import matplotlib.colors as mcl
def hue_dir(m,model):
    if model=="S1":
        j=polar_q(m,4.0); a=(np.angle(j)/(2*np.pi))%1
    else:
        psi,_=structure(m if model!="scalar" else m,P); a=(np.angle(psi)/(2*np.pi))%1   # director: 2*angle, mod 2pi
    return a
fig,axs=plt.subplots(3,4,figsize=(12.4,9.6))
cols={"scalar":[50,400,1600],"S1":[400,3200,12800],"S2":[400,3200,12800]}
for i,model in enumerate(("scalar","S1","S2")):
    for j,t in enumerate(cols[model]):
        m=np.load(f"out/vq_{model}_r0.5_t{t}.npy").astype(float)
        img=m[0] if model!="scalar" else m
        show(axs[i,j],img,f"{NAME[model]}  D∥t/P² = {tt(model,t):.0f}",vmax=abs(img).max())
    m=np.load(f"out/vq_{model}_r0.5_t{cols[model][-1]}.npy").astype(float)
    a=hue_dir(m if model!="scalar" else m,model)
    axs[i,3].imshow(a.T,cmap="hsv",origin="lower",interpolation="nearest",vmin=0,vmax=1); axs[i,3].set_xticks([]); axs[i,3].set_yticks([]); axs[i,3].grid(False)
    for s in axs[i,3].spines.values(): s.set_visible(False)
    axs[i,3].set_title("파수 방향 (색상환 = 0–360°, 극성)" if model=="S1" else "파수 방향 (색상환 = 0–180°, 방향자)",fontsize=9.5,color=INK,pad=3)
    if model=="S1":
        th=np.arctan2(m[1],m[0]); v=np.rint(winding(th)); pos=np.argwhere(v!=0)
        axs[i,2].plot(pos[:,0],pos[:,1],"o",ms=2.6,color="#ec4647",mec="none")
fig.suptitle("같은 고리 연산자, 다른 장의 다양체: T = 0.5 T_m 급랭 후 (흑백: 스칼라 φ 또는 m_x)",fontsize=12.5,y=0.995)
fig.text(0.5,0.006,"S¹ 셋째 칸의 빨간 점: 위상 소용돌이(나선의 전위). 넷째 칸은 각 행의 마지막 시각",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.02,1,0.975),h_pad=1.2); fig.savefig("out/figV1_images.png"); plt.close(fig)
