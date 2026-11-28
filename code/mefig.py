import numpy as np, json
from style import *
from melast import chirality
P=16
def chi_im(ax,chi,title):
    ax.imshow(chi.T,cmap="RdBu_r",vmin=-1,vmax=1,origin="lower",interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title,fontsize=9.5,color=INK,pad=3)
fig,axs=plt.subplots(3,4,figsize=(13.4,10.6),gridspec_kw=dict(width_ratios=[1,1,1,0.85]))
for row,(lam,lab) in zip(axs,((0.0,"λ = 0 (결합 없음)"),(3.0,"λ = 3"),(10.0,"λ = 10"))):
    m4=np.load(f"out/me_l{lam}_T0.15_t400.npy").astype(float); m32=np.load(f"out/me_l{lam}_T0.15_t3200.npy").astype(float)
    c4=chirality(m4,P); c32=chirality(m32,P)
    show(row[0],m4[0],f"{lab}\nm_x, t = 400",vmax=1)
    chi_im(row[1],c4,"손잡이 χ = q̂·n, t = 400")
    chi_im(row[2],c32,"손잡이 χ, t = 3200")
    for c,col,l in ((c4,"#84b9f3","t = 400"),(c32,"#0e3d7e","t = 3200")):
        h,e=np.histogram(c,bins=40,range=(-1,1),density=True); row[3].plot(0.5*(e[1:]+e[:-1]),h,color=col,label=l)
    row[3].set_xlim(-1,1); row[3].set_ylim(0,None); row[3].set_title("χ 분포",fontsize=9.5,color=INK,pad=3); row[3].legend(fontsize=8,loc="upper center")
axs[2,3].set_xlabel("χ")
fig.suptitle("DMI 없는 등방 S² + 자기탄성형 고정 항 (T = 0.15 급랭): 손잡이 도메인의 자발적 형성 (빨강 +1, 파랑 −1)",fontsize=12,y=0.995)
fig.tight_layout(rect=(0,0,1,0.975),h_pad=1.2); fig.savefig("out/figM1_chirality.png"); plt.close(fig)
# time series
R=json.load(open("out/melast.json")); COL={0.0:"#00b894",3.0:"#84b9f3",10.0:"#0e3d7e"}
def ser(lam,T,key):
    rows=R[f"{lam},{T}"]; ts=sorted(set(r["t"] for r in rows))
    return np.array(ts),np.array([np.nanmean([r[key] for r in rows if r["t"]==t]) for t in ts])
fig,axs=plt.subplots(1,3,figsize=(13,4.0))
for lam in (0.0,3.0,10.0):
    for T,ls,mf in ((0.15,"-",None),(0.0,"--","white")):
        x,y=ser(lam,T,"xi_chi"); axs[0].plot(x,y,color=COL[lam],ls=ls,marker="o",ms=4.5,mfc=mf,label=f"λ = {lam:g}, T = {T}")
        x,y=ser(lam,T,"xi"); axs[1].plot(x,y,color=COL[lam],ls=ls,marker="o",ms=4.5,mfc=mf)
        if lam>0:
            x,y=ser(lam,T,"Rw"); axs[2].plot(x,y,color=COL[lam],ls=ls,marker="o",ms=4.5,mfc=mf,label=f"λ = {lam:g}, T = {T}")
for ax,yl,tl in ((axs[0],"손잡이 상관 길이 / 주기","(a) 손잡이 도메인 (π₀ = ℤ₂)"),(axs[1],"줄무늬 방향 상관 길이 ξ / 주기","(b) 줄무늬 방향 (미로)"),(axs[2],"R_w = ρ_벽 / √ρ_½","(c) R_w: 손잡이 벽에 속는다")):
    ax.set_xscale("log"); ax.set_xlabel("시간 t"); ax.set_ylabel(yl); ax.set_title(tl,loc="left")
axs[0].axhline(8,color="#c2c2c2",lw=1,ls=":"); axs[0].text(55,8.15,"계 크기 한계",fontsize=8.5,color=SUB); axs[0].set_ylim(0,9.2); axs[1].set_ylim(0,3)
axs[0].legend(fontsize=7.6,loc="upper left",bbox_to_anchor=(0,0.88))
axs[2].axhline(0.25,color=SUB,lw=1,ls="--"); axs[2].text(120,0.275,"ν = 1 하한 1/4",fontsize=8.5,color=SUB); axs[2].legend(fontsize=7.6,loc="upper left")
fig.text(0.5,0.005,"256², 주기 16, K = 0.19, 표본 2개 평균. 실선·채운 점: T = 0.15, 점선·빈 점: T = 0. 손잡이 상관 길이는 sign(χ)의 상관",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figM2_timeseries.png"); plt.close(fig)
