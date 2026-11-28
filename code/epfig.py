import numpy as np, json
from style import *
R=json.load(open("out/ep.json")); V=json.load(open("out/vquench.json")); C=json.load(open("out/cquench.json"))
P=16; DV=4.92
Ds=[0.0,0.01,0.03,0.1,0.3,3.0]
ramp={0.0:"#00b894",0.01:"#cce3fd",0.03:"#84b9f3",0.1:"#519ced",0.3:"#1b64be",3.0:"#0e3d7e"}
def ser(key,D,T,q):
    rows=R.get(f"{D},{T}"); 
    if not rows: return None,None
    ts=sorted(set(r["t"] for r in rows)); return np.array(ts)*DV/P**2,np.array([np.nanmean([r[q] for r in rows if r["t"]==t]) for t in ts])
fig,axs=plt.subplots(1,3,figsize=(13.4,4.2))
ax=axs[0]
for D in Ds:
    x,y=ser(None,D,0.0,"xi")
    if x is not None: ax.plot(x,y,color=ramp[D],marker="o",ms=4,label=f"D = {D:g}")
for key,lab,ls in (("S1,0.0","S¹ (이전 계산)",":"),):
    rows=V[key]; ts=sorted(set(r["t"] for r in rows)); ax.plot(np.array(ts)*DV/P**2,[np.mean([r["xi_nem"] for r in rows if r["t"]==t]) for t in ts],color="#f47230",ls=ls,lw=1.6,label=lab)
ax.set_xscale("log"); ax.set_xlabel("무차원 시간 D∥t / P²"); ax.set_ylabel("방향 상관 길이 ξ / 주기"); ax.set_title("(a) T = 0 급랭: 미로가 풀리는 정도",loc="left"); ax.legend(fontsize=7.8,loc="upper left")
ax=axs[1]
fin=lambda D,q: ser(None,D,0.0,q)[1][-1] if ser(None,D,0.0,q)[0] is not None else np.nan
Dx=[D for D in Ds if f"{D},0.0" in R]; Dp=[max(D,0.003) for D in Dx]
ax.plot(Dp,[fin(D,"xi") for D in Dx],color="#257de0",marker="o",label="ξ (t̃ = 246)")
ax.axhline(2.40,color="#00b894",ls=":",lw=1.4); ax.text(0.0032,2.48,"등방 S²",fontsize=8.5,color=SUB)
ax.axhline(1.38,color="#f47230",ls=":",lw=1.4); ax.text(0.0032,1.25,"S¹",fontsize=8.5,color=SUB)
ax.axvline(0.19*(2*np.pi/P)**2,color="#c2c2c2",ls="--",lw=1); ax.text(0.19*(2*np.pi/P)**2*1.1,3.3,"K Q²",fontsize=8.5,color=SUB)
ax.set_xscale("log"); ax.set_xlabel("이방성 D (D = 0은 왼쪽 끝에 표시)"); ax.set_ylabel("ξ / 주기"); ax.set_title("(b) 마지막 시각의 ξ: 교차",loc="left"); ax.set_ylim(0.8,3.6)
ax=axs[2]
for q,lab,col,mk in (("Rw","R_w (벽 / √ρ½)","#0e3d7e","o"),("abs_chi","⟨|χ|⟩ 손잡이","#e24d8b","s"),("esc","탈출 핵 면적 (|m_z| > 0.5)","#f2a600","D"),("mz2","⟨m_z²⟩","#00b894","^")):
    ax.plot(Dp,[fin(D,q) for D in Dx],color=col,marker=mk,label=lab)
ax.axhline(0.25,color=SUB,ls="--",lw=1); ax.text(0.45,0.33,"ν = 1 하한 1/4",fontsize=8.5,color=SUB)
ax.set_xscale("log"); ax.set_xlabel("이방성 D (D = 0은 왼쪽 끝)"); ax.set_title("(c) 선 벽 지표, 손잡이, 탈출 핵",loc="left"); ax.legend(fontsize=7.8,loc="center left",bbox_to_anchor=(0,0.62))
fig.text(0.5,0.005,"S² + 쉬운 평면 이방성 D m_z², 자른 고리 연산자 K = 0.19, 256², 주기 16, T = 0 급랭, 표본 2개 평균. 점선: 같은 조건의 등방 S²와 S¹",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figEP1.png"); plt.close(fig)
