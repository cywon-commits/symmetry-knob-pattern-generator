"""pairU.py repeated with an exactly periodic initial phase.  The truncated arctan image sum of farfield.phase leaves a phase
seam at the y boundary (up to pi/2 for b = 1, x = 128; pi for the b = 2 pairs of handoffs 5-7).  Here the y images are summed exactly
(arg sinh) so the winding along y is 0 outside and 1 between the two cores.  Output: out/short4/pairU_exact.json"""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import farfield as ff, pairU
Q = pairU.Q; LAM = pairU.LAM
def phase(L, cores, kind="smectic", M=3):
    x, y = np.meshgrid(np.arange(L, dtype=float), np.arange(L, dtype=float), indexing="ij"); th = Q*x
    for X, Y, s in cores:
        for i in range(-M, M + 1):
            v = np.pi*(y - Y)/L; th += s*np.arctan2(np.sin(v), np.tanh(np.pi*(x - X - i*L)/L)*np.cos(v))
    k = 2*np.pi*np.fft.fftfreq(L); qx, qy = np.meshgrid(k, k, indexing="ij"); q2 = qx*qx + qy*qy
    rho = sum(2*np.pi*s*np.exp(-1j*(qx*X + qy*Y)) for X, Y, s in cores)
    den = (qx*qx + LAM**2*qy**4)*q2; den[den == 0] = np.inf
    return th + np.real(np.fft.ifft2(rho*qx*qy*(LAM**2*qy*qy - 1)/den))
def run(job):
    ff.phase = phase
    return pairU.run(job)
