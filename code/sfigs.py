import numpy as np, json, os
from style import *
from spin import d_of_period
HT=[0.0,0.2,0.4,0.6,0.8]; TAUS=[20,200,2000]
M=json.load(open("out/sscan_metrics.json"))
ld=lambda kind,h,tau: np.load(f"out/s_{kind}_h{h}_tau{tau}.npy")[:,0]
# ---------------- Fig S1
fig,axs=plt.subplots(4,5,figsize=(10.4,8.9))
for i,tau in enumerate(TAUS):
    for j,h in enumerate(HT):
        show(axs[i,j],ld("lin",h,tau)[2],vmax=1.0)
        q=M[f"lin,{h},{tau}"]["Q"][0]
        axs[i,j].set_title((f"h̃ = {h}\n" if i==0 else "")+f"Q = {q:+.0f}",fontsize=10 if i==0 else 9,color=INK,pad=4)
        if j==0: axs[i,j].set_ylabel(f"τ = {tau}",fontsize=11,color=INK,labelpad=6)
extra=[("lin",0.0,"h̃ = 0, τ = 8000"),("hold",0.0,"h̃ = 0, T = 0.45 유지"),("lin",0.4,"h̃ = 0.4, τ = 8000"),("hold",0.4,"h̃ = 0.4, T = 0.45 유지")]
for j,(kind,h,lab) in enumerate(extra):
    show(axs[3,j],ld(kind,h,8000)[2],vmax=1.0); q=M[f"{kind},{h},8000"]["Q"][0]; axs[3,j].set_title(f"{lab}, Q = {q:+.0f}",fontsize=9,color=INK,pad=4)
axs[3,0].set_ylabel("긴 스케줄",fontsize=11,color=INK,labelpad=6)
axs[3,4].axis("off")
axs[3,4].text(0.02,0.95,"밝기: S_z (−1 … +1)\n256×256, D/J = 0.414 (주기 16)\nh̃ = hJ/D²\nQ: 격자 위상 전하 (정수)\n\n넷째 줄: 총 시간 8000.\n'유지'는 T = 0.45에서\n7000 동안 머문 뒤 냉각",va="top",fontsize=9.5,color=SUB,linespacing=1.55,transform=axs[3,4].transAxes)
fig.suptitle("S² 최소 score + 잡음 스케줄 (Heisenberg + DMI, |S| = 1): 자기장 h̃ (가로) × 스케줄 길이 τ (세로)",fontsize=12.5,y=0.99)
fig.tight_layout(rect=(0,0,1,0.97),h_pad=0.8,w_pad=0.4); fig.savefig("out/figS1_phase_grid.png"); plt.close(fig)
# ---------------- Fig S2
g=lambda kind,h,tau,i: (M[f"{kind},{h},{tau}"]["mean"][i],M[f"{kind},{h},{tau}"]["sd"][i])
fig,axs=plt.subplots(1,3,figsize=(12.4,3.9))
ax=axs[0]
for c,tau in zip(BLUES[3],TAUS):
    y=[g("lin",h,tau,0) for h in HT]; ax.errorbar(HT,[-a for a,_ in y],[b for _,b in y],color=c,marker="o",capsize=2,label=f"−Q, τ = {tau}")
    nb=[g("lin",h,tau,1)[0] for h in HT]; ax.plot(HT,nb,ls="none",marker="s",mfc="none",mec=INK,ms=9,mew=1)
ax.plot([],[],ls="none",marker="s",mfc="none",mec=INK,ms=9,mew=1,label="버블 수 (같은 표본)")
ax.set_xlabel("자기장 h̃ = hJ/D²"); ax.set_ylabel("주기²당 개수"); ax.set_title("(a) 위상 전하 = 버블 수",loc="left"); ax.legend(fontsize=8.5,loc="lower right"); ax.set_ylim(-0.05,1.25)
ax=axs[1]
taus=TAUS+[8000]; y=[g("lin",0.0,t,3) for t in taus]
ax.errorbar(taus,[a for a,_ in y],[b for _,b in y],color="#257de0",marker="o",capsize=2,label="S² (선형 스케줄)")
yh=g("hold",0.0,8000,3); ax.errorbar([8000],[yh[0]],[yh[1]],color="#257de0",marker="D",mfc="white",capsize=2,ls="none",label="S² (T = 0.45 유지)")
Ms=json.load(open("out/scan_metrics.json")); ts=[10,100,1000,6000]
ax.plot(ts,[Ms[f"0.0,{t}"]["mean"][2] for t in ts],color="#f47230",marker="o",label="스칼라 모형 (이전 계산)")
ax.axhline(8,color="#c2c2c2",lw=1,ls="--"); ax.text(9,8.15,"계 크기 한계",fontsize=8.5,color=SUB)
ax.set_xscale("log"); ax.set_xlim(7,30000); ax.set_ylim(0,9); ax.set_xlabel("스케줄 길이 τ"); ax.set_ylabel("방향 상관 길이 ξ / 주기")
ax.set_title("(b) 미로 → 스트라이프 (h̃ = 0)",loc="left"); ax.legend(fontsize=8.5,loc="center left")
ax=axs[2]
for c,h in zip(BLUES[3],[0.4,0.6,0.8]):
    tt=TAUS+([8000] if h==0.4 else []); y=[g("lin",h,t,9) for t in tt]
    ax.errorbar(tt,[a for a,_ in y],[b for _,b in y],color=c,marker="o",capsize=2,label=f"h̃ = {h}")
yh=g("hold",0.4,8000,9); ax.errorbar([8000],[yh[0]],[yh[1]],color=BLUES[3][0],marker="D",mfc="white",capsize=2,ls="none",label="h̃ = 0.4 (T = 0.45 유지)")
ax.set_xscale("log"); ax.set_xlim(12,30000); ax.set_ylim(0,1.02); ax.set_xlabel("스케줄 길이 τ"); ax.set_ylabel("국소 육각 질서 ⟨|ψ₆|⟩")
ax.set_title("(c) 스커미온 액체 → 격자",loc="left"); ax.legend(fontsize=8.5,loc="lower right")
fig.text(0.5,0.005,"점: 독립 표본 2개의 평균, 막대: 표준편차",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figS2_metrics.png"); plt.close(fig)
# ---------------- Fig S3 hierarchy
if os.path.exists("out/shier.json"):
    R=json.load(open("out/shier.json")); Sp=np.load("out/shier_parent.npy")
    fig=plt.figure(figsize=(12.4,7.6)); gs=fig.add_gridspec(2,4,height_ratios=[1.15,1])
    ax=fig.add_subplot(gs[0,0]); show(ax,Sp[2],"부모 층 S_z (주기 48)",vmax=1)
    for j,lt in enumerate([0.0,0.2,1.5]):
        ch=np.load(f"out/shier_child_l{lt}_tau400.npy"); r=[r for r in R if r["kind"]=="an" and r["lt"]==lt and r["x"]==400][0]
        ax=fig.add_subplot(gs[0,j+1]); show(ax,ch[2],f"자식 층 (주기 12), λ̃ = {lt}\n전하 밀도: 부모 S_z>0 영역 {r['rhoQ_up']:+.2f}, S_z<0 영역 {r['rhoQ_dn']:+.2f}",vmax=1)
        ax.contour(Sp[2].T,levels=[0],colors=["#257de0"],linewidths=1.3)
    ax=fig.add_subplot(gs[1,0:2])
    for c,T in zip(BLUES[3],[0.5,0.8,1.2]):
        d=sorted([(r["lam"]/T,r["Am"]) for r in R if r["kind"]=="eq" and r["x"]==T and r["lt"]>0]); x,y=zip(*d)
        ax.plot(x,y,color=c,marker="o",label=f"T = {T}")
    ax.set_xscale("log"); ax.set_xlabel("λ / T"); ax.set_ylabel("겹침 ⟨S자식·S부모⟩"); ax.set_ylim(0,1)
    ax.set_title("(a) 고정 잡음: 자식이 부모를 따르는 정도",loc="left"); ax.legend(fontsize=8.5,loc="upper left")
    ax=fig.add_subplot(gs[1,2:4])
    for c,tau in zip(["#257de0","#f47230"],[20,400]):
        d=sorted([(r["lt"],0.5*(r["rhoQ_dn"]-r["rhoQ_up"])) for r in R if r["kind"]=="an" and r["x"]==tau]); x,y=zip(*d)
        ax.plot(x,y,color=c,marker="o",label=f"τ = {tau}")
    ax.set_xlabel("결합 λ̃ = λJ/D²"); ax.set_ylabel("부모 부호를 따르는 위상 전하 / 주기²")
    ax.set_title("(b) 스케줄을 거친 뒤: 자식 스커미온의 전하 부호 선택",loc="left"); ax.legend(fontsize=8.5,loc="upper left")
    fig.text(0.5,0.006,"파란 선: 부모 층의 S_z = 0 등고선. (b)의 세로축은 (부모 S_z < −0.5 영역의 전하 밀도 − S_z > 0.5 영역의 전하 밀도)/2",ha="center",fontsize=9,color=SUB)
    fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig("out/figS3_hierarchy.png"); plt.close(fig)
# ---------------- Fig S4 learned
I=np.load("out/slearned_imgs.npz"); Lm=json.load(open("out/slearned_metrics.json"))
T0=np.load("out/s2_train_h0.0.npy"); T4=np.load("out/s2_train_h0.4.npy")
fig,axs=plt.subplots(2,4,figsize=(12.4,7.3))
def cap(t,P=1.0): m=Lm[t]; return f"Q = {m['Q_all'][0]:+.0f}, 카이랄성 {m['chir']:.2f}, E = {m['E']:.3f}"
m=Lm["train_h0.0"]; show(axs[0,0],T0[2],f"학습 표본 A (h̃ = 0, 한 장)\nQ = {m['Q']:+.0f}, 카이랄성 {m['chir']:.2f}, E = {m['E']:.3f}",vmax=1)
show(axs[0,1],I["helix_base"][2],"A로 학습 → 생성\n"+cap("helix_base"),vmax=1)
show(axs[0,2],I["helix_scale0.5"][2],"스케일 × 0.5 (재학습 없음)\n"+cap("helix_scale0.5"),vmax=1)
show(axs[0,3],I["helix_scale2"][2][:256,:256],"스케일 × 2 (512² 중 256² 부분)\n"+cap("helix_scale2"),vmax=1)
show(axs[1,0],I["helix_mz0.2"][2],"A로 학습 + 자화 m_z = 0.2\n"+cap("helix_mz0.2"),vmax=1)
show(axs[1,1],I["helix_mz0.4"][2],"A로 학습 + 자화 m_z = 0.4\n"+cap("helix_mz0.4"),vmax=1)
show(axs[1,2],I["helix_mz-0.3"][2],"A로 학습 + 자화 m_z = −0.3\n"+cap("helix_mz-0.3"),vmax=1)
show(axs[1,3],T4[2],f"참고: 실제 h̃ = 0.4 표본 (m_z = 0.42)\nQ = {Lm['train_h0.4']['Q']:+.0f}, 카이랄성 {Lm['train_h0.4']['chir']:.2f}, E = {Lm['train_h0.4']['E']:.3f}",vmax=1)
fig.suptitle("S² 표본 한 장으로 맞춘 벡터 등변 diffusion 모형 + 재학습 없는 조절 변수 (밝기: S_z)",fontsize=12.5,y=0.995)
fig.tight_layout(rect=(0,0,1,0.965),h_pad=3.2); fig.savefig("out/figS4_learned.png"); plt.close(fig)
