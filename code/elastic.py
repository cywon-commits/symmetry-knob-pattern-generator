"""Scalar ring stripes coupled to a clamped 2D elastic medium (periodic, zero mean strain).
F = F_ring[psi] + int [ mu e_ij e_ij + (lam/2) e_kk^2 ] + g int e_ij Q_ij,   Q_ij = d_i psi d_j psi - (1/2) delta_ij |grad psi|^2.
dpsi/dt = -dF/dpsi (ring part semi-implicit, coupling explicit);  du/dt = Gamma_u [ mu lap u + (mu+lam) grad div u + g div Q ] (implicit)."""
import numpy as np, json, os
from numpy.fft import rfft2, irfft2, fftfreq, rfftfreq
from multiprocessing import Pool
from vec import ring_op
from core import orient_corr_length
from anneal import ndisc
P = 16.0; L = 256; MU = 1.0; LAM = 1.0; ELL = 0.0   # strain-gradient length (substrate)
CAP = 10.0
SIG = 0.0   # coarse-graining width of Q seen by the substrate

def run(eps, g, gam, seed, steps=20000, dt=0.4, out_steps=(1000, 4000, 10000, 20000)):
    KX, KY = np.meshgrid(2*np.pi*fftfreq(L), 2*np.pi*rfftfreq(L), indexing="ij"); K2 = KX**2 + KY**2
    den = 1 + dt * (ring_op(KX, KY, P, 1.0, CAP) - eps)
    reg = 1 + ELL**2 * K2
    dL = 1 + dt * gam * (2*MU + LAM) * K2 * reg; dT = 1 + dt * gam * MU * K2 * reg
    K2s = np.where(K2 > 0, K2, 1.0)
    Gk = np.exp(-0.5 * K2 * SIG**2)
    rng = np.random.default_rng(seed); psi = 0.01 * rng.standard_normal((L, L))
    ux = np.zeros((L, L)); uy = np.zeros((L, L)); res = []
    d = lambda F, Kc: irfft2(1j * Kc * F, s=(L, L))
    for it in range(1, steps + 1):
        Fp = rfft2(psi); px, py = d(Fp, KX), d(Fp, KY)
        if g:
            Ux, Uy = rfft2(ux), rfft2(uy)
            exx, eyy = d(Ux, KX), d(Uy, KY); exy = 0.5 * (d(Ux, KY) + d(Uy, KX))
            a = irfft2(rfft2(0.5 * (exx - eyy)) * Gk, s=(L, L)); b = irfft2(rfft2(exy) * Gk, s=(L, L))
            force = g * (d(rfft2(2*a*px + 2*b*py), KX) + d(rfft2(2*b*px - 2*a*py), KY))
            # elastic update: source s_i = g d_j Q_ij
            Qxx = 0.5 * (px*px - py*py); Qxy = px * py
            FQxx, FQxy = rfft2(Qxx) * Gk, rfft2(Qxy) * Gk
            Sx = g * (1j*KX*FQxx + 1j*KY*FQxy); Sy = g * (1j*KX*FQxy - 1j*KY*FQxx)
            Rx = Ux + dt*gam*Sx; Ry = Uy + dt*gam*Sy
            kr = (KX*Rx + KY*Ry) / K2s                       # longitudinal part along k
            Lx, Ly = KX*kr, KY*kr; Tx, Ty = Rx - Lx, Ry - Ly
            Ux = Lx/dL + Tx/dT; Uy = Ly/dL + Ty/dT; Ux[0, 0] = 0; Uy[0, 0] = 0
            ux, uy = irfft2(Ux, s=(L, L)), irfft2(Uy, s=(L, L))
        else:
            force = 0.0
        psi = irfft2(rfft2(psi + dt * (-psi**3 + force)) / den, s=(L, L))
        if it in out_steps:
            xi, S2 = orient_corr_length(psi, P)
            strain = float(np.sqrt(((exx-eyy)**2/4 + exy**2).mean())) if g else 0.0
            res.append(dict(step=it, xi=float(xi), ndisc=ndisc(psi), strain=strain, finite=bool(np.isfinite(psi).all())))
    np.save(f"out/el_e{eps}_g{g}_G{gam}_l{ELL}_c{CAP}_sg{SIG}_s{seed}.npy", psi.astype(np.float32))
    return res

def job(a):
    global ELL, CAP
    eps, g, gam, seed = a[:4]
    if len(a) > 4: ELL = a[4]
    if len(a) > 5: CAP = a[5]
    global SIG
    if len(a) > 6: SIG = a[6]
    r = run(eps, g, gam, seed)
    return dict(eps=eps, g=g, gam=gam, seed=seed, ell=ELL, cap=CAP, sig=SIG, series=r)

if __name__ == "__main__":
    import sys
    jobs = json.loads(sys.argv[1]); jobs = [tuple(j) for j in jobs]
    res = []
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            res.append(r); print(r["g"], r["gam"], r["seed"], [(o["step"], round(o["xi"], 2), o["ndisc"], round(o["strain"], 4)) for o in r["series"]], flush=True)
            fn = "out/elastic.json"; old = json.load(open(fn)) if os.path.exists(fn) else []
            json.dump(old + [r], open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)
