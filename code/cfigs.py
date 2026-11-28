import numpy as np, json
from style import *
from cplx import *
from vec import winding, polar_q, structure
from scipy import ndimage as ndi
P=16
C=json.load(open("out/cquench.json")); V=json.load(open("out/vquench.json"))
DV={"scalar":29.17,"S1":4.92,"S2":4.92}
COL={"scalar":"#257de0","S1":"#f47230","S2":"#00b894","c0.3":"#f2a600","c1.5":"#e24d8b"}
NAME={"scalar":"스칼라 ℝ","S1":"S¹","S2":"S²","c0.3":"복소 ℂ, 무른 진폭 (ε = 0.3)","c1.5":"복소 ℂ, 중간 (ε = 1.5)"}
def ser_v(model,r,key):
    rows=V[f"{model},{r}"]; ts=sorted(set(x["t"] for x in rows))
    return np.array([DV[model]*t/P**2 for t in ts]),np.array([np.mean([x[key] for x in rows if x["t"]==t]) for t in ts])
def ser_c(eps,r,key):
    rows=C[f"q,{eps},{r}"]; ts=sorted(set(x["tt"] for x in rows))
    return np.array(ts),np.array([np.mean([x[key] for x in rows if x["tt"]==t]) for t in ts])
fig,axs=plt.subplots(1,3,figsize=(13.2,4.2))
for ax,r,title in ((axs[0],0.0,"(a) T = 0 급랭"),(axs[1],0.5,"(b) T = 0.5 T_m 급랭")):
    for key in ("scalar","c0.3","c1.5","S2","S1"):
        x,y=ser_v(key,r,"xi_nem") if key in DV else ser_c(float(key[1:]),r,"xi_nem")
        ax.plot(x,y,color=COL[key],marker="o",ms=4.5,label=NAME[key])
    ax.axhline(8,color="#c2c2c2",lw=1,ls=":"); ax.text(1400,8.2,"계 크기 한계",fontsize=8.5,color=SUB,ha="right")
    ax.set_xscale("log"); ax.set_ylim(0,9.6); ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("방향 상관 길이 ξ / 주기"); ax.set_title(title,loc="left")
axs[0].legend(fontsize=8,loc="upper left")
ax=axs[2]
for key,src in (("c0.3",0.3),("c1.5",1.5),("S1",None)):
    x,y=(ser_c(src,0.0,"wall_len") if src else None) or (None,None)
    if src is None:
        a=[]; 
        for t in [25,50,100,200,400,800,1600,3200,6400,12800]:
            from vec import defects
            m=np.load(f"out/vq_S1_r0.0_t{t}.npy").astype(float); a.append((DV["S1"]*t/P**2,defects(m,P)["wall_len"]))
        a=np.array(a); x,y=a[:,0],a[:,1]
    ax.plot(x,y,color=COL[key],marker="o",ms=4.5,label=NAME[key])
ax.set_xscale("log"); ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("q 반전 벽 길이 (주기 / 주기²)"); ax.set_title("(c) 숨은 벽의 소멸 (T = 0)",loc="left"); ax.legend(fontsize=8,loc="lower left"); ax.set_ylim(0,1.6)
fig.text(0.5,0.005,"같은 자른 고리 연산자, 256², 주기 16, 표본 2개 평균. 시간은 압축 위상 확산 계수 D∥로, 온도는 각 모형의 녹는 온도 T_m으로 맞춤",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figC2_metrics.png"); plt.close(fig)
# images
def lo_local(psi,w=3.0):
    p2=psi*psi; a2=np.abs(psi)**2; sm=lambda f: ndi.gaussian_filter(f,w,mode="wrap")
    return np.abs(sm(p2.real)+1j*sm(p2.imag))/np.maximum(sm(a2),1e-12)
fig,axs=plt.subplots(3,4,figsize=(12.4,9.8))
rows=[("c0.3",[8,64,500]),("c1.5",[8,64,500]),("S1",[400,3200,12800])]
for i,(key,ts) in enumerate(rows):
    for j,t in enumerate(ts):
        if key=="S1":
            m=np.load(f"out/vq_S1_r0.0_t{t}.npy").astype(float); img=m[0]; tt=DV["S1"]*t/P**2
            th=np.arctan2(m[1],m[0]); pos=np.argwhere(np.rint(winding(th))!=0)
        else:
            psi=np.load(f"out/cq_e{key[1:]}_r0.0_tt{t}.npy").astype(complex); img=psi.real/np.sqrt(A2); tt=t
            m=as_m(psi); pos=np.argwhere(np.rint(winding(np.angle(psi)))!=0)
        show(axs[i,j],img,f"{NAME[key]}\nD∥t/P² = {tt:.0f}",vmax=1.2 if key!="S1" else 1)
        axs[i,j].plot(pos[:,0],pos[:,1],"o",ms=2.2,color="#ec4647",mec="none")
    # 4th column: amplitude (complex) or polar q (S1), at middle time, 128^2 zoom
    t=ts[1]
    ax=axs[i,3]; ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    if key=="S1":
        m=np.load(f"out/vq_S1_r0.0_t{t}.npy").astype(float); a=(np.angle(polar_q(m,4.0))/(2*np.pi))%1
        ax.imshow(a.T,cmap="hsv",origin="lower",interpolation="nearest"); ax.set_title("극성 파수 방향 (색상환 0–360°)\n같은 시각",fontsize=9.5,color=INK,pad=3)
    else:
        psi=np.load(f"out/cq_e{key[1:]}_r0.0_tt{t}.npy").astype(complex)
        ax.imshow((np.abs(psi)**2/A2).T,cmap="Blues_r",vmin=0,vmax=1.1,origin="lower",interpolation="nearest")
        ax.set_title("진폭 |ψ|² / A² (어두울수록 작음)\n같은 시각",fontsize=9.5,color=INK,pad=3)
fig.suptitle("진폭이 무를 수 있는 복소 스칼라 vs 단위 길이 S¹  (T = 0 급랭, 흑백: Re ψ 또는 m_x, 빨간 점: 위상 소용돌이)",fontsize=12,y=0.995)
fig.text(0.5,0.006,"복소 스칼라의 소용돌이 사슬은 진폭이 꺼진 띠(LO형 정상파) 위에 놓이고, 시간이 지나면 띠째 사라진다. S¹은 같은 사슬이 그대로 남는다",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.02,1,0.975),h_pad=1.2); fig.savefig("out/figC1_images.png"); plt.close(fig)
