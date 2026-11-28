import numpy as np, json
from style import *
E=json.load(open("out/eq.json")); H=json.load(open("out/hyst.json"))
COL={"scalar":"#257de0","S1":"#f47230","C03":"#f2a600"}; NAME={"scalar":"스칼라 ℝ","S1":"S¹","C03":"복소 ℂ (ε = 0.3)"}
TM={"scalar":0.40,"S1":0.50,"C03":0.35}
fig=plt.figure(figsize=(13.4,4.3)); gs=fig.add_gridspec(1,4,width_ratios=[1.35,1,1,1])
ax=fig.add_subplot(gs[0])
for m in ("scalar","S1","C03"):
    rs=sorted(set(e["r"] for e in E if e["model"]==m)); e2=[];e1=[]
    for r in rs:
        a={e["L"]:e for e in E if e["model"]==m and e["r"]==r}
        e2.append(-np.log2(a[256]["S2sq"]/a[128]["S2sq"]))
        e1.append(-np.log2(a[256]["S1sq"]/a[128]["S1sq"]) if a[256]["S1sq"] is not None else np.nan)
    ax.plot(rs,e2,color=COL[m],marker="o",ms=5,label=f"{NAME[m]}: η₂ (방향자)")
    if m!="scalar": ax.plot(rs,e1,color=COL[m],marker="s",ms=5,mfc="white",ls="--",label=f"{NAME[m]}: η₁ (극성)")
for y,t in ((0.25,"KT 보편값 η₂ = 1/4 (방향자 클래스)"),(1.0,"KT 보편값 η₂ = 1 (벡터 클래스)"),(2.0,"단거리 질서 (S² ∝ L⁻²)")):
    ax.axhline(y,color="#c2c2c2",lw=1,ls=":"); ax.text(0.595,y+0.05,t,fontsize=8,color=SUB)
ax.set_xlabel("T / T_m"); ax.set_ylabel("η = −log₂(S²₂₅₆ / S²₁₂₈)"); ax.set_ylim(-0.15,3.75); ax.set_xlim(0.58,1.12)
ax.set_title("(a) 유한 크기 지수: 보편값에 머무는 구간이 없음",loc="left"); ax.legend(fontsize=7.6,loc="upper left",ncol=1)
for i,m in enumerate(("S1","scalar","C03")):
    ax=fig.add_subplot(gs[i+1]); hs=[h for h in H if h["model"]==m]; ref=min(h["E"] for h in hs)
    for s,mf,lab in (("ord",None,"정렬 출발"),("dis","white","무질서 출발")):
        d=sorted([(h["r"],(h["E"]-ref)/TM[m],h["E_sd"]/TM[m]) for h in hs if h["start"]==s])
        r,y,e=map(np.array,zip(*d)); ax.errorbar(r,y,e,color=COL[m],marker="o",ms=5,mfc=mf,capsize=2,ls="-" if s=="ord" else "--",label=lab)
    ax.set_xlabel("T / T_m"); ax.set_title(f"({'bcd'[i]}) {NAME[m]}: 에너지 가지",loc="left")
    if i==0: ax.set_ylabel("(E − E_min) / T_m  (자리당)")
    ax.legend(fontsize=8,loc="upper left")
fig.text(0.5,0.005,"평형 계산: 완전한 나선(정렬) 또는 무작위(무질서)에서 출발해 D∥t/P² = 150 동안 유지, 후반부 평균. (a)는 L = 128과 256 비교, (b)–(d)는 L = 128, 표본 2개",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figE1_equilibrium.png"); plt.close(fig)
