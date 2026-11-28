import numpy as np
from cplx import *
P=16; L=256; Q=2*np.pi/P; kp=2*np.pi/L; a=0.5
x=np.arange(L); X,Y=np.meshgrid(x,x,indexing="ij")
for eps in (0.3,1.5):
    dt=0.4 if eps<1 else 0.2
    psi=(np.sqrt(A2)*np.exp(1j*(Q*X+a*np.sin(kp*X))))[None]
    amps=[];ts=[]
    for k in range(8):
        ph=np.unwrap(np.angle(psi[0,:,0])); dev=ph-Q*x; dev-=dev.mean(); amps.append(2*np.abs(np.fft.fft(dev)[1])/L); ts.append(k*40.0)
        psi=run_c(psi,np.zeros(int(40/dt)),eps=eps,dt=dt)
    g=np.polyfit(ts[1:],np.log(amps[1:]),1)[0]; print(eps,"D_par",-g/kp**2,np.round(amps,4))
