import numpy as np, json
from style import *
from scipy.special import i0, i1
from scipy.optimize import curve_fit
HS=[0.0,0.08,0.12,0.2,0.3]; TAUS=[10,100,1000,6000]
M=json.load(open("out/scan_metrics.json"))
# ---------------- Fig 1: phase grid
fig,axs=plt.subplots(4,5,figsize=(10.4,8.9))
for i,tau in enumerate(TAUS):
    for j,h in enumerate(HS):
        img=np.load(f"out/scan_h{h}_tau{tau}.npy")[0]
        show(axs[i,j],img-img.mean(),vmax=1.0)
        if i==0: axs[i,j].set_title(f"h = {h}",fontsize=11,color=INK,pad=6)
        if j==0: axs[i,j].set_ylabel(f"τ = {tau}",fontsize=11,color=INK,labelpad=6)
fig.suptitle("최소 score + 잡음 스케줄 생성기: Z₂ 깨짐 h (가로) × 스케줄 길이 τ (세로)",fontsize=12.5,x=0.5,y=0.985)
fig.text(0.5,0.012,"256×256, 주기 16 (Q 고정). 잡음 T는 1.2에서 0으로 τ 동안 선형 감소. 각 칸은 학습 데이터 없이 백색 잡음에서 생성",ha="center",fontsize=9.5,color=SUB)
fig.tight_layout(rect=(0,0.025,1,0.97),h_pad=0.6,w_pad=0.4)
fig.savefig("out/fig1_phase_grid.png"); plt.close(fig)
# ---------------- Fig 2: metrics
get=lambda h,tau,i: (M[f"{h},{tau}"]["mean"][i],M[f"{h},{tau}"]["sd"][i])
fig,axs=plt.subplots(1,3,figsize=(12.4,3.9))
ax=axs[0]
for c,tau in zip(BLUES[4],TAUS):
    y=[get(h,tau,0) for h in HS]
    ax.errorbar(HS,[a for a,_ in y],[b for _,b in y],color=c,marker="o",capsize=2,label=f"τ = {tau}")
ax.axhline(0.866,color="#c2c2c2",lw=1,ls="--"); ax.text(0.002,0.885,"육각 격자 0.866",fontsize=8.5,color=SUB)
ax.set_xlabel("Z₂ 깨짐 h"); ax.set_ylabel("소수 도메인 수 / 주기²"); ax.set_title("(a) 스트라이프 → 버블: 고립 도메인 밀도",loc="left")
ax.legend(fontsize=8.5,loc="upper left",bbox_to_anchor=(0.0,0.8)); ax.set_ylim(-0.03,0.98)
ax=axs[1]
for c,h,lab in zip(["#257de0","#f47230"],[0.0,0.08],["h = 0","h = 0.08"]):
    y=[get(h,tau,2) for tau in TAUS]
    ax.errorbar(TAUS,[a for a,_ in y],[b for _,b in y],color=c,marker="o",capsize=2,label=lab)
ax.axhline(8,color="#c2c2c2",lw=1,ls="--"); ax.text(10,8.15,"계 크기 한계 (L/2)",fontsize=8.5,color=SUB)
ax.set_xscale("log"); ax.set_xlim(7,30000); ax.set_ylim(0,9); ax.set_xlabel("스케줄 길이 τ"); ax.set_ylabel("방향 상관 길이 ξ / 주기")
ax.set_title("(b) 미로 → 스트라이프: 방향이 정해지는 범위",loc="left"); ax.legend(fontsize=8.5,loc="center left")
ax=axs[2]
for c,h in zip(BLUES[3],[0.12,0.2,0.3]):
    y=[get(h,tau,5) for tau in TAUS]
    ax.errorbar(TAUS,[a for a,_ in y],[b for _,b in y],color=c,marker="o",capsize=2,label=f"h = {h}")
ax.set_xscale("log"); ax.set_xlim(7,30000); ax.set_ylim(0,1.02); ax.set_xlabel("스케줄 길이 τ"); ax.set_ylabel("국소 육각 질서 ⟨|ψ₆|⟩")
ax.set_title("(c) 버블 액체 → 버블 격자",loc="left"); ax.legend(fontsize=8.5,loc="lower right")
fig.text(0.5,0.005,"점: 독립 표본 3개의 평균, 막대: 표준편차",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/fig2_metrics.png"); plt.close(fig)
# ---------------- Fig 3: hierarchy
R=json.load(open("out/hier.json")); par=np.load("out/hier_parent.npy")
fig=plt.figure(figsize=(12.4,7.6)); gs=fig.add_gridspec(2,4,height_ratios=[1.15,1])
ax=fig.add_subplot(gs[0,0]); show(ax,par,"부모 무늬 (주기 48)")
for j,lam in enumerate([0.0,0.03,0.3]):
    ch=np.load(f"out/hier_child_lam{lam}_tau300.npy"); ax=fig.add_subplot(gs[0,j+1])
    A=[r[3] for r in R if r[0]=="an" and r[1]==lam and r[2]==300][0]
    show(ax,ch,f"자식 (주기 12), λ = {lam}:  정렬도 A = {A:.2f}")
    ax.contour(par.T,levels=[0],colors=["#257de0"],linewidths=1.3)
ax=fig.add_subplot(gs[1,0:2])
xs=[];ys=[]
for c,T in zip(BLUES[3],[0.7,1.0,1.5]):
    d=sorted([(r[1]/T,r[3],r[4]) for r in R if r[0]=="eq" and r[2]==T])
    x,y,e=map(np.array,zip(*d)); ax.errorbar(x[1:],y[1:],e[1:],color=c,marker="o",ls="none",capsize=2,label=f"T = {T}")
    xs+=list(x);ys+=list(y)
f=lambda x,k: i1(k*x)/i0(k*x)
k,_=curve_fit(f,np.array(xs),np.array(ys),p0=[4.0]); xx=np.geomspace(1.5e-3,0.6,200)
ax.plot(xx,f(xx,k[0]),color=SUB,lw=1.2,label=f"I₁(κλ/T)/I₀(κλ/T), κ = {k[0]:.1f}")
ax.set_xscale("log"); ax.set_xlabel("λ / T  (부모의 편향 / 잡음 세기)"); ax.set_ylabel("정렬도 A")
ax.set_title("(a) 고정 잡음: 정렬도는 λ/T 하나로 정해짐",loc="left"); ax.legend(fontsize=8.5,loc="upper left"); ax.set_ylim(0,0.75)
ax=fig.add_subplot(gs[1,2:4])
for c,tau in zip(["#257de0","#f47230"],[10,300]):
    d=sorted([(r[1],r[3]) for r in R if r[0]=="an" and r[2]==tau and r[1]>0]); x,y=zip(*d)
    ax.plot(x,y,color=c,marker="o",label=f"τ = {tau}")
ax.set_xscale("log"); ax.set_ylim(0,1.02); ax.set_xlabel("결합 λ"); ax.set_ylabel("생성 후 정렬도 A")
ax.set_title("(b) 스케줄을 거친 뒤: 무작위 분기 → 규칙적 분기",loc="left"); ax.legend(fontsize=8.5,loc="lower right")
fig.text(0.5,0.006,"A = −⟨cos 2(θ자식 − θ부모)⟩. A = 0: 자식 방향이 부모와 무관 (자발적 선택), A = 1: 자식 줄무늬가 부모 줄무늬에 항상 수직 (결정론적 규칙). 파란 선: 부모 무늬의 벽",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/fig3_hierarchy.png"); plt.close(fig)
print("kappa",k)
# ---------------- Fig 4: learned model
I=np.load("out/learned_imgs.npz"); Lm=json.load(open("out/learned_metrics.json")); x0=np.load("out/train_lab.npy")
SI=np.load("out/stripe_imgs.npz"); Sm=json.load(open("out/stripe_metrics.json"))
fig,axs=plt.subplots(3,4,figsize=(12.4,10.6))
m=lambda t: Lm[t]
show(axs[0,0],x0,f"학습 표본 A (미로 한 장)\n주기 {m('train')['period16']:.1f}, ξ = {m('train')['xi']:.2f}",vmax=2)
show(axs[0,1],I["base"],f"A로 학습 → 생성 (조절 없음)\n주기 {m('base')['period16']:.1f}, ξ = {m('base')['xi']:.2f}",vmax=2)
show(axs[0,2],I["scale0.5"],f"스케일 × 0.5 (재학습 없음)\n주기 {m('scale0.5')['period16']/2:.1f}",vmax=2)
show(axs[0,3],I["scale2.0"][:256,:256],f"스케일 × 2 (512² 중 256² 부분)\n주기 {m('scale2.0')['period16']*2:.1f}",vmax=2)
show(axs[1,0],I["c0.2"],f"Z₂ 깨짐 c = 0.2\n소수 도메인 {m('c0.2')['n_minor']:.2f} / 주기²",vmax=2)
show(axs[1,1],I["c0.6"],f"Z₂ 깨짐 c = 0.6\n소수 도메인 {m('c0.6')['n_minor']:.2f} / 주기²",vmax=2)
show(axs[1,2],I["g0.1"],f"방향 정렬 γ = 0.1\nξ = {m('g0.1')['xi']:.2f}",vmax=2)
show(axs[1,3],I["g0.3"],f"방향 정렬 γ = 0.3\nξ = {m('g0.3')['xi']:.2f}",vmax=2)
show(axs[2,0],SI["train"],f"학습 표본 B (스트라이프 한 장)\nξ ≥ 8 (계 크기 한계)",vmax=2)
show(axs[2,1],SI["base"],f"B로 학습 → 생성 (조절 없음)\nξ = {Sm['base']['xi']:.2f}",vmax=2)
show(axs[2,2],SI["g0.3"],f"B로 학습 + 방향 정렬 γ = 0.3\nξ ≥ 8",vmax=2)
axs[2,3].axis("off")
axs[2,3].text(0.0,0.95,"모형: 등방 방사형 필터 4개 × 잡음 수준 40개\n(병진·회전·Z₂ 등변), 표본 한 장에\ndenoising score matching (선형 최소제곱)\n\n조절 변수는 모두 학습 후 적용:\n  스케일: k → s·k, σ → σ/s\n  Z₂ 깨짐: 비선형 항의 입력에 상수 c\n  방향 정렬: 자기 방향 텐서와의 결합 γ",va="top",fontsize=9.5,color=SUB,linespacing=1.6,transform=axs[2,3].transAxes)
fig.suptitle("표본 한 장으로 맞춘 대칭 제한 diffusion 모형 + 재학습 없는 조절 변수",fontsize=12.5,y=0.995)
fig.tight_layout(rect=(0,0,1,0.975),h_pad=1.6); fig.savefig("out/fig4_learned.png"); plt.close(fig)
