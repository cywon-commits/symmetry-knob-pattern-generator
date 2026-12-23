"""Interaction of a +- dislocation pair separated by x along Q (same y), stripe (smectic) elasticity vs simulation.
Linear theory, phase strain w with curl w = rho = 2 pi sum s_i delta(r - r_i), F = (B/2) int [w_x^2 + lam^2 (d_y w_y)^2], B = 4K/Q^2, lam = 1/(2Q):
   E = (B/2) (1/L^2) sum_q |rho_q|^2 lam^2 q_y^2/(q_x^2 + lam^2 q_y^4)          (periodic box, lattice sum)
   U(x, y) = - pi^(3/2) b^2 B sqrt(lam/|x|) exp(-y^2/(4 lam |x|))                (infinite system)
Simulation: hard-spin S^2 helix, P = 16, K = 0.19, cap = 10, D = 0.003, T = 0, one +- pair of b = 1, smectic initial field.
Output: out/short4/pairU.json"""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
import farfield as ff
P, K, CAP, DT = 16.0, 0.19, 10.0, 0.4; Q = 2*np.pi/P; LAM = 1/(2*Q); B = 4*K/Q**2

def cores(L, x, y=0.0): return [(L/2 - x/2 + .5, L/2 - y/2 + .5, 1), (L/2 + x/2 + .5, L/2 + y/2 + .5, -1)]

def E_lin(L, cs):
    k = 2*np.pi*np.fft.fftfreq(L); qx, qy = np.meshgrid(k, k, indexing="ij")
    rho = sum(2*np.pi*s*np.exp(-1j*(qx*X + qy*Y)) for X, Y, s in cs)
    den = qx*qx + LAM**2*qy**4; den[den == 0] = np.inf
    return float(B/2*(np.abs(rho)**2*LAM**2*qy*qy/den).sum()/L**2)

def U_inf(x, y=0.0, b=1): return -np.pi**1.5*b*b*B*np.sqrt(LAM/abs(x))*np.exp(-y*y/(4*LAM*abs(x)))

def run(job):
    L, x, y, D, steps = job
    kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(L); KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Lk = ring_op(KX, KY, P, K, CAP); den = 1 + DT*Lk; denz = den + DT*2*D
    cs = cores(L, x, y); th = ff.phase(L, cs, "smectic"); m = np.zeros((3, L, L)); m[0] = np.cos(th); m[1] = np.sin(th)
    m += 1e-3*np.random.default_rng(1000).standard_normal(m.shape); m /= np.sqrt((m*m).sum(0))
    E = lambda m: sum(float((c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L))).sum())/2 for c in m) + D*float((m[2]**2).sum())
    rec = []
    for t in range(steps):
        F = np.fft.rfft2(m, axes=(-2, -1)); F[0] /= den; F[1] /= den; F[2] /= denz
        m = np.fft.irfft2(F, s=(L, L), axes=(-2, -1)); m /= np.sqrt((m*m).sum(0))
        if (t + 1) % 2000 == 0:
            v = ff.vortices(m); rec.append(dict(t=t + 1, E=E(m), vort=[c for c in v]))
    return dict(L=L, x=x, y=y, D=D, rec=rec, E_lin=E_lin(L, cs), U_inf=U_inf(x, y) if x else None)
