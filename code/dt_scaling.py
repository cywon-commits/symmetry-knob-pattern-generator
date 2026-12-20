"""Check: is the dt dependence of the disordered-branch energy of the C model the stiff-mode factor 1/(1 + dt*Lmax/2), Lmax = K*cap = 10?
Hartree disordered branch (hartree_c.disordered) at the measured T*(dt); compared with measurements (results_large3/4).
Output: out/short3/dt_scaling.json"""
import json, os, sys
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hartree_c.py")).read()
exec(src[:src.index("out = {}")])
Lk, lp, lm = setup(256)
meas = {0.4: (0.477, 0.147), 0.2: (0.473, 0.223), 0.1: (0.454, 0.283), 0.05: (0.436, 0.320)}
rows = []
print("fraction of modes with L > 5:", float((Lk > 5).mean()), " L > 9:", float((Lk > 9).mean()), " mean L:", float(Lk.mean()))
for dt, (Ts, Em) in meas.items():
    d, d0 = disordered(Ts, Lk, dt), disordered(Ts, Lk, 0.0)
    rows.append(dict(dt=dt, Tstar=Ts, E_meas=Em, E_h=d["E"], E_h0=d0["E"], ratio_meas=Em/d0["E"], ratio_h=d["E"]/d0["E"], stiff=1/(1 + 5*dt)))
    print(f"dt={dt}: E_meas/E_h(0)={Em/d0['E']:.3f}  E_h(dt)/E_h(0)={d['E']/d0['E']:.3f}  1/(1+5dt)={1/(1+5*dt):.3f}")
x = np.array([5*r["dt"]/(1 + 5*r["dt"]) for r in rows]); T = np.array([r["Tstar"] for r in rows])
for name, sel in (("0.2,0.1,0.05", slice(1, 4)), ("all four", slice(0, 4))):
    b, a = np.polyfit(x[sel], T[sel], 1); print(f"T* = a + b x, x = 5dt/(1+5dt), points {name}: T*(0) = {a:.3f}, slope {b:.3f}, max residual {np.abs(a + b*x[sel] - T[sel]).max():.4f}")
    rows.append(dict(fit=name, T0=float(a), slope=float(b)))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../out/short3/dt_scaling.json"), "w"), indent=1)
