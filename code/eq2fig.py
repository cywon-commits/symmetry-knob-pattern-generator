import numpy as np, json
from style import *
E=json.load(open("out/eq2.json")); E0=json.load(open("out/eq.json"))
TM={"scalar":0.40,"C03":0.35}; DV={"scalar":29.17,"C03":25.86}
fig,axs=plt.subplots(1,3,figsize=(13.2,4.1))
Lcol={128:"#84b9f3",256:"#257de0",512:"#0e3d7e"}
for ax,m,title in ((axs[0],"scalar","(a) 스칼라 ℝ (ν = 0)"),(axs[1],"C03","(b) 복소 ℂ, ε = 0.3 (ν = 1)")):
    for L in (128,256,512):
        src=E if L in (256,512) else E0
        d=sorted([(e["r"],e["S2sq"],e.get("S1sq")) for e in src if e["model"]==m and e["L"]==L and 0.8<=e["r"]<=1.12])
        if L==256: d=sorted(d+[(e["r"],e["S2sq"],e.get("S1sq")) for e in E0 if e["model"]==m and e["L"]==256 and 0.8<=e["r"]<=1.12 and not any(abs(e["r"]-x[0])<1e-9 for x in d)])
        r,s2,s1=zip(*d)
        ax.plot(r,s2,color=Lcol[L],marker="o",ms=5,label=f"L = {L}: S₂² (방향자)")
        if m=="C03": ax.plot(r,[x if x is not None else np.nan for x in s1],color=Lcol[L],marker="s",ms=5,mfc="white",ls="--",label=f"L = {L}: S₁² (극성)")
    ax.set_xlabel("T / T_m"); ax.set_ylabel("전역 질서 S²"); ax.set_title(title,loc="left"); ax.set_ylim(-0.03,1.05)
    ax.legend(fontsize=7.5,loc="upper right" if m=="scalar" else "lower left")
ax=axs[2]
for m,r,col in (("scalar",0.86,"#257de0"),("scalar",0.88,"#84b9f3"),("C03",1.06,"#f2a600")):
    e=[x for x in E if x["model"]==m and abs(x["r"]-r)<1e-9 and x["L"]==512][0]; s=np.array(e["S2series"])
    t=150+np.arange(1,len(s)+1)*150/len(s)
    ax.plot(t,s,color=col,marker="o",ms=3.5,label=f"{'스칼라' if m=='scalar' else 'ℂ ε=0.3'}, T = {r} T_m")
ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("S₂² (L = 512, 순간값)"); ax.set_title("(c) 전이 근처 큰 계: 정렬 상태가 무너짐",loc="left"); ax.legend(fontsize=8,loc="upper right"); ax.set_ylim(-0.02,0.7)
fig.text(0.5,0.005,"완전한 나선에서 출발해 D∥t/P² = 300까지 유지(L = 128은 150), 후반부 평균. S² ∝ L^(−η): 계 크기에 따라 겹치면 η ≈ 0, L이 두 배일 때 1/4로 줄면 η ≈ 2 (단거리)",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figE2_large.png"); plt.close(fig)
