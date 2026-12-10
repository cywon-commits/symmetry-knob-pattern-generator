"""L2+L3: finite-T phase diagram of the C + kappa model (handoff; see docs/handoff_large.md).
dpsi/dt = -(L - eps) psi + kappa psi* - |psi|^2 psi + sqrt(2 T / dt) (xi_1 + i xi_2)     (ring operator P = 16, K = 1, cap = 10)
kappa = 0: C (torus); kappa_c ~ 0.237-0.24 (eps = 0.5): above it R (Klein bottle).
Measures every --every steps after --eq steps:
  m_chi  = <J_y>/<|J|>  (only meaningful for --start stripes, q || y)     chirality (Ising) order
  S_q    = stripe peak power fraction (start stripes)                     stripe order
  n_half = +-1/2 disclinations of the stripe director (from Re psi)
  n_one  = +-1 vortices of the chirality-current direction (J = a grad b - b grad a)   [torus defects]
  G2(r), G1(r) = radial correlations of exp(2i theta_dir) and exp(i phi_J)  -> eta_2, eta_1 from log-log slope on [2P, L/4]
Usage: python large_phase.py --L 256 --kappa 0.2 --T 0.05 --seed 0 --start stripes --eq 200000 --meas 200000 --every 2000 --out ../../out/large [--gpu]"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vec import ring_op
from anneal import ndisc
from core import orientation_field

ap = argparse.ArgumentParser()
for k, ty, dv in (("L", int, 256), ("kappa", float, 0.0), ("T", float, 0.01), ("seed", int, 0), ("eps", float, 0.5),
                  ("eq", int, 200000), ("meas", int, 200000), ("every", int, 2000), ("dt", float, 0.4)):
    ap.add_argument("--" + k, type=ty, default=dv)
ap.add_argument("--start", default="stripes", choices=("stripes", "stripes_mixed", "quench")); ap.add_argument("--out", default="../../out/large")
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--eevery", type=int, default=0, help="record the energy per site every EEVERY steps during measurement (0 = off); stored as E_series")
ap.add_argument("--ckpt", type=int, default=10000, help="checkpoint interval (steps); restart resumes from <stem>_ckpt.npz")
ap.add_argument("--tag", default="", help="suffix for output names (handoff 2 uses _h2) so new runs never collide with earlier ones")
a = ap.parse_args()
xp = np
if a.gpu:
    import cupy as xp
os.makedirs(a.out, exist_ok=True)
stem = os.path.join(a.out, f"ph_L{a.L}_k{a.kappa}_T{a.T}_{a.start}_s{a.seed}{a.tag}")
P = 16.0; Q = 2*np.pi/P; L = a.L
k = 2*np.pi*np.fft.fftfreq(L); KXn, KYn = np.meshgrid(k, k, indexing="ij")
KX, KY = xp.asarray(KXn), xp.asarray(KYn); den = 1 + a.dt*(xp.asarray(ring_op(KXn, KYn, P, 1.0, 10.0)) - a.eps)
Lfull = xp.asarray(ring_op(KXn, KYn, P, 1.0, 10.0))
def energy_per_site(psi):
    """F/L^2 = < 1/2 psi* L psi - eps/2 |psi|^2 - kappa/2 (a^2 - b^2) + 1/4 |psi|^4 >"""
    Fk = xp.fft.fft2(psi)
    e_grad = 0.5*float((Lfull*xp.abs(Fk)**2).sum())/L**4
    a2, b2 = psi.real**2, psi.imag**2
    return e_grad + float((-a.eps/2*(a2 + b2) - a.kappa/2*(a2 - b2) + 0.25*(a2 + b2)**2).mean())
rng = xp.random.default_rng(a.seed) if a.gpu else np.random.default_rng(a.seed)
ygrid = xp.asarray(np.broadcast_to(np.arange(L)[None, :], (L, L)).astype(float))
if a.start in ("stripes", "stripes_mixed"):
    A0, B0 = np.sqrt(a.eps + 2*a.kappa), np.sqrt(max(a.eps - 2*a.kappa, 1e-4))
    if a.start == "stripes":
        chi_sign = 1.0
    else:   # stripes along x with random chirality domains (smoothed noise, correlation ~ 2P): T_I approached from the disordered-chirality side
        from scipy.ndimage import gaussian_filter
        chi_sign = xp.asarray(np.sign(gaussian_filter(np.random.default_rng(10_000 + a.seed).standard_normal((L, L)), 2*P, mode="wrap")))
    psi = A0*xp.cos(Q*ygrid) + 1j*B0*chi_sign*xp.sin(Q*ygrid)
else:
    psi = 0.01*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
amp = np.sqrt(2*a.T*a.dt)
peak = (xp.abs(KX) < 1e-9) & (xp.abs(xp.abs(KY) - Q) < 1e-9); ring = xp.abs(xp.sqrt(KX**2 + KY**2) - Q) < 0.25*Q

def radial(u):
    f = np.fft.fft2(u); c = np.real(np.fft.ifft2(np.abs(f)**2))/L**2
    x = np.fft.fftfreq(L)*L; X, Y = np.meshgrid(x, x, indexing="ij"); r = np.sqrt(X**2 + Y**2)
    rb = np.arange(0, L//2); idx = np.digitize(r.ravel(), rb) - 1
    g = np.bincount(idx, weights=c.ravel(), minlength=len(rb))[:len(rb)]/np.maximum(np.bincount(idx, minlength=len(rb))[:len(rb)], 1)
    return rb, g/g[0]

def eta(rb, g):
    sel = (rb >= 2*P) & (rb <= L/4) & (g > 1e-6)
    return float(-np.polyfit(np.log(rb[sel]), np.log(g[sel]), 1)[0]) if sel.sum() > 3 else float("nan")

def winding_count(phi, step):
    a2 = phi[::step, ::step]; w = lambda u: (u + np.pi) % (2*np.pi) - np.pi
    W = (w(np.roll(a2, -1, 0) - a2) + w(np.roll(np.roll(a2, -1, 0), -1, 1) - np.roll(a2, -1, 0))
         + w(np.roll(a2, -1, 1) - np.roll(np.roll(a2, -1, 0), -1, 1)) + w(a2 - np.roll(a2, -1, 1)))/(2*np.pi)
    return int((np.abs(np.rint(W)) == 1).sum())

def measure(psi):
    F = xp.fft.fft2(psi); a_, b_ = psi.real, psi.imag
    Fa, Fb = xp.fft.fft2(a_), xp.fft.fft2(b_)
    ax, ay = xp.real(xp.fft.ifft2(1j*KX*Fa)), xp.real(xp.fft.ifft2(1j*KY*Fa))
    bx, by = xp.real(xp.fft.ifft2(1j*KX*Fb)), xp.real(xp.fft.ifft2(1j*KY*Fb))
    Jx, Jy = a_*bx - b_*ax, a_*by - b_*ay
    pw = xp.abs(Fa)**2
    to = (lambda z: z.get()) if a.gpu else (lambda z: z)
    aN, JxN, JyN = to(a_), to(Jx), to(Jy)
    th = orientation_field(aN, P)[0]; u2 = th/np.maximum(np.abs(th), 1e-12)
    from scipy.ndimage import gaussian_filter
    jx, jy = gaussian_filter(JxN, P/2, mode="wrap"), gaussian_filter(JyN, P/2, mode="wrap")
    phiJ = np.arctan2(jy, jx); u1 = np.exp(1j*phiJ)
    rb, g2 = radial(u2); _, g1 = radial(u1)
    # rotation-invariant companions of m_chi and S_q (those two only see stripes whose wavevector is along y):
    # both components of the mean current, and the strongest +-k pair on the Fourier ring with its direction (mod pi)
    Jabs = float(np.hypot(JxN, JyN).mean()); pr = xp.where(ring, pw, 0.0); im = int(pr.argmax())
    kxm, kym = float(KX.ravel()[im]), float(KY.ravel()[im])
    inv = dict(m_chi_x=float(JxN.mean()/Jabs), m_chi_abs=float(np.hypot(JxN.mean(), JyN.mean())/Jabs),
               S_q_max=float(to(2*pr.ravel()[im]/pr.sum())), q_angle=float(np.arctan2(kym, kxm) % np.pi))
    return dict(**inv, m_chi=float(JyN.mean()/np.abs(np.hypot(JxN, JyN)).mean()), S_q=float(to(pw[peak].sum()/pw[ring].sum())),
                n_half=ndisc(aN), n_one=winding_count(phiJ, int(P//4)), eta2=eta(rb, g2), eta1=eta(rb, g1),
                G2=g2[::4].tolist(), G1=g1[::4].tolist())

log = []; t0 = time.time(); it0 = 0; ck = stem + "_ckpt.npz"
if os.path.exists(stem + ".json") and json.load(open(stem + ".json")).get("done"):
    print("already done", flush=True); sys.exit(0)
if os.path.exists(ck):   # resume: field, step, RNG state, measurement log
    z = np.load(ck, allow_pickle=False); psi = xp.asarray(z["psi"]); it0 = int(z["it"])
    if not a.gpu: rng.bit_generator.state = json.loads(str(z["rng"]))
    z.close()   # Windows: an open npz cannot be replaced by the next checkpoint
    log = json.load(open(stem + ".json"))["rows"] if os.path.exists(stem + ".json") else []
    log = [r for r in log if r["t"] <= it0]
    print(f"resume from it={it0}, {len(log)} rows", flush=True)

def replace(src, dst):
    """os.replace that retries for up to ~20 s: on Windows a virus scanner or indexer can hold a freshly written file
    for a moment, and os.replace then fails with PermissionError."""
    for _ in range(40):
        try: return os.replace(src, dst)
        except PermissionError: time.sleep(0.5)
    os.replace(src, dst)

def checkpoint(it):
    tmp = stem + "_ckpt.tmp.npz"
    np.savez(tmp, psi=np.asarray(psi.get() if a.gpu else psi, dtype=np.complex128), it=it,
             rng=json.dumps(rng.bit_generator.state if not a.gpu else {}))
    replace(tmp, ck)

E_series = []
if os.path.exists(stem + ".json"):
    E_series = [e for e in json.load(open(stem + ".json")).get("E_series", []) if e[0] <= it0]
for it in range(it0 + 1, a.eq + a.meas + 1):
    r = psi + a.dt*(a.kappa*xp.conj(psi) - xp.abs(psi)**2*psi) + amp*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
    psi = xp.fft.ifft2(xp.fft.fft2(r)/den)
    if a.eevery and it > a.eq and it % a.eevery == 0: E_series.append((it, energy_per_site(psi)))
    if it > a.eq and it % a.every == 0:
        row = measure(psi); row["t"] = it; row["E"] = energy_per_site(psi); log.append(row)
        json.dump(dict(args=vars(a), rows=log, E_series=E_series), open(stem + ".json.tmp", "w")); replace(stem + ".json.tmp", stem + ".json")
        np.save(stem + ".npy", np.asarray(psi.get() if a.gpu else psi, dtype=np.complex64))
        print(it, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("G1", "G2")}, f"wall={time.time()-t0:.0f}s", flush=True)
    if it % a.ckpt == 0 or (it > a.eq and it % a.every == 0): checkpoint(it)
json.dump(dict(args=vars(a), rows=log, E_series=E_series, done=True), open(stem + ".json", "w"))
if os.path.exists(ck): os.remove(ck)
