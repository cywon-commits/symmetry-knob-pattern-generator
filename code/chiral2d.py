"""2D quench across the C -> R class boundary (kappa_c ~ eps/2 - 0.04 eps^2).  256^2 periodic, eps = 0.5.
Measures: +-1/2 disclinations of the stripe director (from a = Re psi), chirality amplitude <b^2>/<a^2>,
wall area fraction (|J| = |a grad b - b grad a| below 0.3 of its median: J is a true vector in the torus class,
so a +-1/2 of the director forces a line where J vanishes), orientation correlation length."""
import numpy as np, json
from numpy.fft import fft2, ifft2, fftfreq
from multiprocessing import Pool
from scipy import ndimage as ndi
from vec import ring_op
from anneal import ndisc
from core import orient_corr_length
P = 16.0; L = 256; Q = 2*np.pi/P
def job(a):
    eps, kap, seed = a
    k = 2*np.pi*fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); dt = 0.4
    den = 1 + dt*(ring_op(KX, KY, P, 1.0, 10.0) - eps)
    rng = np.random.default_rng(seed); psi = 0.01*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
    out = []
    for it in range(1, 20001):
        psi = ifft2(fft2(psi + dt*(kap*np.conj(psi) - np.abs(psi)**2*psi))/den)
        if it in (500, 2000, 8000, 20000):
            a, b = psi.real, psi.imag
            ax, ay = np.real(ifft2(1j*KX*fft2(a))), np.real(ifft2(1j*KY*fft2(a)))
            bx, by = np.real(ifft2(1j*KX*fft2(b))), np.real(ifft2(1j*KY*fft2(b)))
            Jx = ndi.gaussian_filter(a*bx - b*ax, P/2, mode="wrap"); Jy = ndi.gaussian_filter(a*by - b*ay, P/2, mode="wrap")
            J = np.hypot(Jx, Jy); Jref = np.sqrt((a**2).mean()*(b**2).mean())*2*Q/2   # bulk |J| = A B Q / 2 ... reference scale
            xi, _ = orient_corr_length(a, P)
            out.append(dict(step=it, nhalf=ndisc(a), chi=float((b**2).mean()/(a**2).mean()), wall=float((J < 0.3*np.median(J)).mean()),
                            xi=float(xi)))
    np.save(f"out/ch2_e{eps}_k{kap}_s{seed}.npy", psi.astype(np.complex64))
    return dict(eps=eps, kappa=kap, seed=seed, series=out)
if __name__ == "__main__":
    args = [(0.5, k, s) for k in (0.0, 0.1, 0.15, 0.2, 0.22, 0.235, 0.26, 0.3) for s in (2, 3)]
    with Pool(2) as p: res = p.map(job, args)
    json.dump(res, open("out/chiral2d.json", "w"), indent=1)
    for r in res: print(r["kappa"], r["seed"], [(o["step"], o["nhalf"], round(o["chi"], 3), round(o["wall"], 3), round(o["xi"], 2)) for o in r["series"]], flush=True)
