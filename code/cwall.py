import numpy as np
from scipy import ndimage as ndi
from cplx import *
from vec import _grad
P=16
def wallmask(m):
    gxx,gxy=_grad(m[0]); gyx,gyy=_grad(m[1])
    u=(m[0]*gyx-m[1]*gxx)+1j*(m[0]*gyy-m[1]*gxy); u=u/np.maximum(np.abs(u),1e-12)
    c=np.abs(ndi.gaussian_filter(u.real,2.0,mode="wrap")+1j*ndi.gaussian_filter(u.imag,2.0,mode="wrap"))
    return ndi.binary_dilation(c<0.5,iterations=2)
def lo_local(psi,w=3.0):
    p2=psi*psi; a2=np.abs(psi)**2; sm=lambda f: ndi.gaussian_filter(f,w,mode="wrap")
    return np.abs(sm(p2.real)+1j*sm(p2.imag))/np.maximum(sm(a2),1e-12)
for eps,r,tt in [(0.3,0.0,8),(0.3,0.0,64),(1.5,0.0,64),(1.5,0.0,500)]:
    psi=np.load(f"out/cq_e{eps}_r{r}_tt{tt}.npy").astype(complex); m=as_m(psi); W=wallmask(m)
    a2=np.abs(psi)**2/A2; lo=lo_local(psi)
    print(f"eps={eps} T=0 tt={tt}: wall area {W.mean():.3f} | |psi|^2/A^2 wall {a2[W].mean():.2f} bulk {a2[~W].mean():.2f} | frac |psi|^2<0.25 in wall {(a2[W]<0.25).mean():.2f} bulk {(a2[~W]<0.25).mean():.3f} | LO wall {lo[W].mean():.2f} bulk {lo[~W].mean():.2f}")
m=np.load("out/vq_S1_r0.0_t800.npy").astype(float); W=wallmask(m); psi=m[0]+1j*m[1]; lo=lo_local(psi)
print(f"S1 T=0 t=800: wall area {W.mean():.3f} | LO wall {lo[W].mean():.2f} bulk {lo[~W].mean():.2f}")
