"""Wide polar walls in easy-plane S^2: regions where the spiral-plane normal n (from the spin-current tensor J = n (x) q)
tilts away from +-z. n = leading left singular vector of the smoothed 3x2 tensor J."""
import numpy as np
from scipy import ndimage as ndi
from fingerprint import spin_current, half_disclinations
def normal_field(m, w=4.0):
    comps=[ndi.gaussian_filter(c,w,mode="wrap") for c in spin_current(m)]   # order: mu=x (i=x,y,z), mu=y (i=x,y,z)
    J=np.stack([np.stack(comps[:3],-1),np.stack(comps[3:],-1)],-1)          # (L,L,3,2)
    M=J@np.swapaxes(J,-1,-2)                                              # (L,L,3,3) = J J^T
    w_,v=np.linalg.eigh(M); n=v[...,:,-1]                                 # leading eigenvector
    return n
def wall_stats(m,P=16):
    n=normal_field(m); nz=np.abs(n[...,2]); L=m.shape[-1]
    tilt=nz<0.5
    return dict(tilt_frac=float(tilt.mean()),nz_mean=float(nz.mean()),n_half=len(half_disclinations(m,P)))
if __name__=="__main__":
    for D in (0.01,0.03,0.1,0.3,3.0):
        for t in (1600,12800):
            try: m=np.load(f"out/ep_D{D}_T0.0_t{t}.npy").astype(float)
            except FileNotFoundError: continue
            print(D,t,{k:round(v,3) if isinstance(v,float) else v for k,v in wall_stats(m).items()})
