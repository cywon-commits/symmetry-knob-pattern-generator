"""Time-unit calibration: decay rate of a long-wavelength compression of the helix phase."""
import numpy as np
from vec import *
P=16; L=256; Q=2*np.pi/P; kp=2*np.pi/L; a=0.5
x=np.arange(L); X,Y=np.meshgrid(x,x,indexing="ij")
th=Q*X+a*np.sin(kp*X)
def amp_of(f):   # recover phase modulation amplitude from the field via local wavenumber
    return f
res={}
for model in ("scalar","S1","S2"):
    if model=="scalar":
        f=(0.6*np.cos(th))[None]; f=run_scalar(f,np.zeros(25))   # let amplitude settle
        get=lambda f: np.unwrap(np.angle(np.fft.ifft(np.fft.fft(f[0,:,0])*(np.fft.fftfreq(L)>0)*2)))
        step=lambda f,n: run_scalar(f,np.zeros(n))
    else:
        n=2 if model=="S1" else 3
        m=np.zeros((n,1,L,L)); m[0,0]=np.cos(th); m[1,0]=np.sin(th); f=m
        get=lambda f: np.unwrap(np.arctan2(f[1,0,:,0],f[0,0,:,0]))
        step=lambda f,nn: run(f,np.zeros(nn))
    amps=[]; ts=[]
    t=0
    for k in range(8):
        ph=get(f); dev=ph-Q*x; dev-=dev.mean(); A=2*np.abs(np.fft.fft(dev)[1])/L
        amps.append(A); ts.append(t*0.4); f=step(f,250); t+=250
    g=np.polyfit(ts[1:],np.log(amps[1:]),1)[0]
    res[model]=-g/kp**2
    print(model,"amps",np.round(amps,4),"D_parallel",-g/kp**2)
print("time conversion factor to scalar units: t_scalar_equiv = t * D_model/D_scalar:",{k:v/res['scalar'] for k,v in res.items()})
