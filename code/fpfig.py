import numpy as np, json
from style import *
R=json.load(open("out/fp_R.json"))
groups=[("스칼라 ℝ\n(J ≡ 0)",None,"#257de0",0),("S²\nDMI 없음",["S2,0.0","S2,0.5"],"#00b894",0),("S²\nDMI 있음",["S2DMI"],"#00b894",0),
        ("S¹",["S1,0.0","S1,0.5"],"#f47230",1),("복소 ℂ\nε = 0.3",["C0.3,0.0","C0.3,0.5"],"#f2a600",1),("복소 ℂ\nε = 1.5",["C1.5,0.0","C1.5,0.5"],"#e24d8b",1)]
fig,axs=plt.subplots(1,2,figsize=(12.6,4.3),gridspec_kw=dict(width_ratios=[1.15,1]))
ax=axs[0]; rng=np.random.default_rng(0)
for i,(lab,keys,col,nu) in enumerate(groups):
    if keys is None:
        ax.plot([i],[0],marker="D",ms=8,color=col,mfc="white",ls="none")
        continue
    for k in keys:
        vals=[v[1] for v in R[k] if v[1]==v[1]]
        x=i+rng.uniform(-0.18,0.18,len(vals))
        mf=col if k.endswith(",0.5") else "white"
        ax.plot(x,vals,"o",ms=6.5,color=col,mfc=mf,ls="none")
ax.axhline(0.25,color=SUB,lw=1,ls="--"); ax.text(-0.42,0.36,"ν = 1의 위상학적 하한 1/4",fontsize=8.5,color=SUB,ha="left")
ax.axvspan(-0.5,2.5,color="#f3f3f3",zorder=0); ax.text(1,4.55,"방향자 클래스 (ν = 0)",ha="center",fontsize=9.5,color=INK); ax.text(4,4.55,"벡터 클래스 (ν = 1)",ha="center",fontsize=9.5,color=INK)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups],fontsize=9); ax.set_xlim(-0.5,5.5); ax.set_ylim(-0.15,4.9)
ax.set_ylabel("R_w = ρ_벽 / √ρ_½"); ax.set_title("(a) 표본 한 장의 클래스 지표",loc="left"); ax.grid(axis="x",visible=False)
ax.plot([],[],"o",color=SUB,mfc="white",label="T = 0 급랭 (DMI S²는 스케줄)"); ax.plot([],[],"o",color=SUB,label="T = 0.5 T_m 급랭"); ax.legend(fontsize=8,loc="upper left",bbox_to_anchor=(0,0.93))
ax=axs[1]
for key,lab,col in (("S1","S¹","#f47230"),("C0.3","ℂ, ε = 0.3","#f2a600"),("C1.5","ℂ, ε = 1.5","#e24d8b"),("S2","S² (DMI 없음)","#00b894")):
    for r,ls,mf in (("0.0","--","white"),("0.5","-",None)):
        v=np.array([(a[0],a[2]) for a in R[f"{key},{r}"]])
        ax.plot(v[:,0],v[:,1],color=col,ls=ls,marker="o",ms=5,mfc=mf,label=f"{lab}, T = {r} T_m")
ax.set_xscale("log"); ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("Ω = ρ_벽 · ξ"); ax.set_title("(b) 비보편 상수: 벽 밀도 × 상관 길이",loc="left")
ax.legend(fontsize=7.4,ncol=2,loc="upper right"); ax.set_ylim(-0.05,2.6)
fig.text(0.5,0.005,"벽 = 스핀 전류 텐서 J = m × ∂m의 정합도가 0.5 미만이면서 한 주기 이상 이어진 선. ρ_½: ±1/2 회위 밀도. 점 하나가 표본 하나",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figF1_fingerprint.png"); plt.close(fig)
