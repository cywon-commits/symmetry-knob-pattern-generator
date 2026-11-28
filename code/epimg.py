import numpy as np
from style import *
from epwall import normal_field
from vec import winding
fig,axs=plt.subplots(2,5,figsize=(15,7.4))
for j,D in enumerate((0.0,0.03,0.1,0.3,3.0)):
    m=np.load(f"out/ep_D{D}_T0.0_t12800.npy").astype(float)
    show(axs[0,j],m[0],f"D = {D:g}\nm_x (T = 0, D∥t/P² = 246)",vmax=1)
    th=np.arctan2(m[1],m[0]); pos=np.argwhere(np.rint(winding(th))!=0)
    if D>=0.3: axs[0,j].plot(pos[:,0],pos[:,1],"o",ms=2.2,color="#ec4647",mec="none")
    ax=axs[1,j]; ax.imshow(np.abs(m[2]).T,cmap="Blues",vmin=0,vmax=1,origin="lower",interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    nz=np.abs(normal_field(m)[...,2]); ax.contour((nz<0.5).T.astype(float),levels=[0.5],colors=["#f47230"],linewidths=0.9)
    ax.set_title(f"|m_z| (짙을수록 면 밖)\n⟨m_z²⟩ = {np.mean(m[2]**2):.3f}",fontsize=9,color=INK,pad=3)
fig.suptitle("쉬운 평면 S²: D가 작으면 핵이 면 밖으로 탈출(파랑)하고 미로가 풀리며, D ≥ 0.3이면 면내 소용돌이 사슬(빨간 점)로 얼어붙는다",fontsize=11.5,y=0.995)
fig.text(0.5,0.008,"둘째 줄 주황 선: 나선면 법선이 z축에서 60° 이상 기운 영역(넓은 극성 벽). 첫째 줄 빨간 점: 면내 소용돌이(D ≥ 0.3)",ha="center",fontsize=9,color=SUB)
fig.tight_layout(rect=(0,0.025,1,0.965),h_pad=2.2); fig.savefig("out/figEP2_images.png"); plt.close(fig)
