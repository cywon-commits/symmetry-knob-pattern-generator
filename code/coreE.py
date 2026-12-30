"""Core energy of a single b = 1 dislocation versus easy-plane D (T = 0): why E_ring falls with Lx at fixed delta = D Lx^2.
One +- pair of b = 1, Lx/2 apart along Q, exactly periodic smectic initial phase; D is lowered step by step in one box.
At a minimum of E_tot = E_ring + D V (V = sum m_z^2), dE_tot/dD = V and dE_ring/dD = -D dV/dD.
Output: out/short5/coreE.json"""
import numpy as np, os, sys
import scipy.fft as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vec import ring_op
P, K, CAP, DT = 16.0, 0.19, 10.0, 0.4; Q = 2*np.pi/P; LAM = 1/(2*Q)
def phase(Lx, Ly, cores, M=3):
    x, y = np.meshgrid(np.arange(Lx, dtype=float), np.arange(Ly, dtype=float), indexing="ij"); th = Q*x
    for X, Y, s in cores:
        for i in range(-M, M + 1):
            v = np.pi*(y - Y)/Ly; th += s*np.arctan2(np.sin(v), np.tanh(np.pi*(x - X - i*Lx)/Ly)*np.cos(v))
    qx, qy = np.meshgrid(2*np.pi*np.fft.fftfreq(Lx), 2*np.pi*np.fft.fftfreq(Ly), indexing="ij"); q2 = qx*qx + qy*qy
    rho = sum(2*np.pi*s*np.exp(-1j*(qx*X + qy*Y)) for X, Y, s in cores)
    den = (qx*qx + LAM**2*qy**4)*q2; den[den == 0] = np.inf
    return th + np.real(np.fft.ifft2(rho*qx*qy*(LAM**2*qy*qy - 1)/den))
def chain(job):
    Lx, Ly, Ds, seed = job; rng = np.random.default_rng(seed)
    KX, KY = np.meshgrid(2*np.pi*np.fft.fftfreq(Lx), 2*np.pi*np.fft.rfftfreq(Ly), indexing="ij"); L64 = ring_op(KX, KY, P, K, CAP)
    th = phase(Lx, Ly, [(Lx/4 + .5, Ly/2 + .5, 1), (3*Lx/4 + .5, Ly/2 + .5, -1)])
    m = np.stack([np.cos(th), np.sin(th), 0*th]).astype(np.float32); out = []
    def meas(m):
        z = m.astype(float); z /= np.sqrt((z*z).sum(0))
        return sum(float((c*np.fft.irfft2(L64*np.fft.rfft2(c), s=(Lx, Ly))).sum())/2 for c in z), float((z[2]**2).sum())
    for D in Ds:
        m = m + 1e-3*rng.standard_normal(m.shape).astype(np.float32); m /= np.sqrt((m*m).sum(0))
        den = 1 + DT*L64; G = np.stack([1/den, 1/den, 1/(den + 2*DT*D)]).astype(np.float32); n = int(4000 + 6/D); rec = []
        for t in range(1, n + 1):
            m = sf.irfft2(sf.rfft2(m, axes=(1, 2))*G, s=(Lx, Ly), axes=(1, 2)); m /= np.sqrt((m*m).sum(0))
            if t in (n//2, n): rec.append(meas(m))
        out.append(dict(Lx=Lx, Ly=Ly, D=D, steps=n, E_ring=rec[-1][0], V=rec[-1][1], E_half=rec[0][0], V_half=rec[0][1]))
    return out
if __name__ == "__main__":
    # fits of E_ring per b = 1 core = E0 + c(delta)/sqrt(Lx) to these data and to the handoff-8 b = 2 runs: out/short5/coreE_fit.json
    import json
    from multiprocessing import Pool
    jobs = [(576, 384, [.003, .001, .0006, .0003, .00015], 0), (400, 320, [.003, .002, .001, .0006, .0003], 0),
            (256, 256, [.2, .1, .05, .02, .01, .005, .003, .002, .001, .0006], 0)]
    with Pool(2) as p: res = p.map(chain, jobs, chunksize=1)
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "short5"); os.makedirs(d, exist_ok=True)
    json.dump(res, open(os.path.join(d, "coreE.json"), "w"), indent=1)
