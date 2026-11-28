"""Knob 4: per-level noise. Parent pattern (period 48) biases the orientation choice of the
child pattern (period 12) through  E_c = (lam/2) grad(phi) . N_parent . grad(phi) / Q_c^2,
N_parent = n n^T of the parent's local wavevector direction.  lam -> child stripes run
perpendicular to parent stripes (deterministic rule); lam = 0 -> spontaneous (random) choice."""
import numpy as np, time, sys
from multiprocessing import Pool
from numpy.fft import rfft2, irfft2
from core import *
L=384; PP=48; PC=12; EPS=0.3; DT=0.4

def parent():
    p=sh_generate(L=L,period=PP,eps=EPS,T0=1.2,tau=20,dt=DT,seed=11)[0]
    psi,amp,(Jxx,Jxy,Jyy)=orientation_field(p,PP)
    tr=np.maximum(Jxx+Jyy,1e-30)
    return p,psi,amp,(Jxx/tr,Jxy/tr,Jyy/tr)

def child_run(lam,Ts,N,seed,measure_every=None,psi_p=None,coh=None):
    rng=np.random.default_rng(seed)
    Q=2*np.pi/PC; KX,KY=kgrid(L); k2=(KX**2+KY**2)/Q**2; den=1+DT*((k2-1)**2-EPS)
    N11,N12,N22=N
    phi=0.01*rng.standard_normal((L,L)); meas=[]
    for n,T in enumerate(Ts):
        Nl=-phi**3
        if lam>0:
            fk=rfft2(phi); gx=irfft2(1j*KX*fk,s=(L,L)); gy=irfft2(1j*KY*fk,s=(L,L))
            jx=N11*gx+N12*gy; jy=N12*gx+N22*gy
            Nl=Nl+lam*irfft2(1j*KX*rfft2(jx)+1j*KY*rfft2(jy),s=(L,L))/Q**2
        rhs=phi+DT*Nl
        if T>0: rhs=rhs+np.sqrt(2*T*DT)*rng.standard_normal(phi.shape)
        phi=irfft2(rfft2(rhs)/den,s=(L,L))
        if measure_every and n>=len(Ts)//2 and n%measure_every==0:
            meas.append(align(phi,psi_p,coh))
    return phi,meas

def align(phi,psi_p,coh):
    """A = -<cos 2(theta_c - theta_p)>, weighted by parent coherence. A=1: child wavevector
    perpendicular to parent wavevector everywhere; A=0: independent."""
    psi_c,_,_=orientation_field(phi,PC)
    uc=psi_c/np.maximum(np.abs(psi_c),1e-30); up=psi_p/np.maximum(np.abs(psi_p),1e-30)
    return float(-(np.real(uc*np.conj(up))*coh).sum()/coh.sum())

def job(a):
    kind,lam,x,seed=a
    p,psi,amp,N=parent(); coh=np.abs(psi)/np.maximum(amp,1e-30)
    if kind=="eq":       # fixed noise level x=T
        Ts=np.full(int(300/DT),x)
        phi,meas=child_run(lam,Ts,N,seed,measure_every=25,psi_p=psi,coh=coh)
        return (kind,lam,x,float(np.mean(meas)),float(np.std(meas)/np.sqrt(len(meas))))
    else:                # anneal with duration x=tau
        na=int(x/DT); Ts=np.concatenate([1.2*(1-np.arange(na)/na),np.zeros(int(30/DT))])
        phi,_=child_run(lam,Ts,N,seed)
        np.save(f"out/hier_child_lam{lam}_tau{x}.npy",phi.astype(np.float32))
        return (kind,lam,x,align(phi,psi,coh),0.0)

if __name__=="__main__":
    p,psi,amp,N=parent(); np.save("out/hier_parent.npy",p.astype(np.float32))
    coh=np.abs(psi)/np.maximum(amp,1e-30); print("parent coherence mean",coh.mean(),"xi",orient_corr_length(p,PP),flush=True)
    lams=[0.0,0.003,0.01,0.03,0.1,0.3]
    jobs=[("eq",l,T,5) for T in (0.7,1.0,1.5) for l in lams]
    jobs+=[("an",l,tau,6) for tau in (10,300) for l in (0.0,0.003,0.01,0.03,0.1,0.3)]
    res=[]
    with Pool(2) as pool:
        for r in pool.imap_unordered(job,jobs):
            print(r,flush=True); res.append(r)
    import json; json.dump(res,open("out/hier.json","w"))
