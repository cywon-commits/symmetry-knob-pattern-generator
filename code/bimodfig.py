import numpy as np, json
from style import *
A=json.load(open("out/bimod_an.json"))
ramp=["#cce3fd","#84b9f3","#519ced","#257de0","#1b64be","#0e3d7e"]
fig,axs=plt.subplots(1,3,figsize=(13,4.0),sharey=True)
x=(np.arange(20)+0.5)/20
for ax,(m,L,title) in zip(axs,(("C03",128,"(a) 복소 ℂ ε = 0.3, L = 128"),("C03",160,"(b) 복소 ℂ ε = 0.3, L = 160"),("scalar",160,"(c) 스칼라 ℝ, L = 160"))):
    rows=sorted([a for a in A if a["model"]==m and a["L"]==L],key=lambda a:a["r"])
    for c,a in zip(ramp[1:],rows):
        h=np.array(a["hist"],float); h=h/h.sum()/0.05
        ax.plot(x,h,color=c,marker="o",ms=3.5,label=f"T = {a['r']:.2f} T_m")
    ax.set_xlabel("방향자 질서 S (순간값)"); ax.set_title(title,loc="left"); ax.legend(fontsize=8,loc="upper center"); ax.set_xlim(0,1)
axs[0].set_ylabel("확률 밀도 P(S)")
fig.text(0.5,0.005,"정렬 출발, 표본 4개 × 긴 평형 실행(D∥t/P² = 2400)의 후반 75%. 1차 전이라면 공존 온도에서 두 봉우리 사이에 골이 생기고 L이 클수록 깊어진다",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figB1_bimodality.png"); plt.close(fig)
