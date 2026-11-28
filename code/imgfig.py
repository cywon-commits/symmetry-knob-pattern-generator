import numpy as np, json
from style import *
I=json.load(open("out/imgfp_probe.json")); R=json.load(open("out/fp_R.json"))
groups=[("스칼라 ℝ\n(φ)","scalar",None,"#257de0",0),("S²\nDMI 없음","S2",["S2,0.0","S2,0.5"],"#00b894",0),("S²\nDMI 있음","S2DMI (S_z)",["S2DMI"],"#00b894",0),
        ("S¹",("S1","S1 (m_y)"),["S1,0.0","S1,0.5"],"#f47230",1),("ℂ\nε = 0.3","C0.3",["C0.3,0.0","C0.3,0.5"],"#f2a600",1),("ℂ\nε = 1.5","C1.5",["C1.5,0.0","C1.5,0.5"],"#e24d8b",1)]
fig,axs=plt.subplots(1,2,figsize=(12.6,4.3),sharey=True)
rng=np.random.default_rng(1)
for ax,title,mode in ((axs[0],"(a) 전체 장 (스핀 전류 J = m × ∂m)","full"),(axs[1],"(b) 한 성분 이미지만 (φ, m_x, S_z, Re ψ)","img")):
    for i,(lab,iname,fkeys,col,nu) in enumerate(groups):
        if mode=="full":
            vals=[0.0] if fkeys is None else [v[1] for k in fkeys for v in R[k] if v[1]==v[1]]
        else:
            names=iname if isinstance(iname,tuple) else (iname,); vals=[r["Rw_img"] for r in I if r["name"] in names and r["Rw_img"]==r["Rw_img"]]
        x=i+rng.uniform(-0.18,0.18,len(vals))
        ax.plot(x,vals,"o",ms=6,color=col,mfc=col if nu else "white",ls="none")
    ax.axhline(0.25,color=SUB,lw=1,ls="--")
    ax.axvspan(-0.5,2.5,color="#f3f3f3",zorder=0)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups],fontsize=9); ax.set_xlim(-0.5,5.5); ax.set_ylim(-0.15,4.6)
    ax.set_title(title,loc="left"); ax.grid(axis="x",visible=False)
    ax.text(1,4.3,"방향자 클래스 ν = 0",ha="center",fontsize=9,color=INK); ax.text(4,4.3,"벡터 클래스 ν = 1",ha="center",fontsize=9,color=INK)
axs[0].set_ylabel("R_w = ρ_벽 / √ρ_½"); axs[0].text(-0.42,0.33,"ν = 1 하한 1/4",fontsize=8.5,color=SUB)
fig.text(0.5,0.005,"(b)의 벽: 국소 파수 > 1.3Q 또는 monogenic 진폭 < 0.7이면서 한 주기 이상 이어지고, 주변 방향자 차이가 작은(국소 정합 > 0.9) 선. S¹은 m_x와 m_y 두 경우 모두 표시",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figF2_single_component.png"); plt.close(fig)
