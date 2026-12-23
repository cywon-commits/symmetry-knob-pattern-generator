"""L1: b = 2 unwinding kinetics and threshold at large L (handoff; see docs/handoff_large.md).
Hard-spin S^2 helix, ring operator (P = 16, K = 0.19, cap = 10), easy-plane anisotropy D m_z^2, Burgers quadrupole (+2,-2,-2,+2) spacing L/2.
Usage:  python large_unwind.py --L 256 --D 0.001 --seed 0 --tmax 2000000 --chunk 20000 --out ../../out/large [--gpu]
Restarts from <out>/unw_L{L}_D{D}_s{seed}.npy if present.  Log: same stem .json (list of rows)."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from escape import init                     # quadrupole initial condition (numpy)
from vec import ring_op

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, required=True); ap.add_argument("--D", type=float, required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tmax", type=int, default=2000000)
ap.add_argument("--chunk", type=int, default=20000); ap.add_argument("--dt", type=float, default=0.4)
ap.add_argument("--out", default="../../out/large"); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--stop_E", type=float, default=3.0)
ap.add_argument("--plateau", type=int, default=0, help="stop if |E_ring change| < plateau_dE over the last PLATEAU steps (0 = off)")
ap.add_argument("--plateau_dE", type=float, default=0.1)
ap.add_argument("--T", type=float, default=0.0, help="Langevin noise temperature (per component, before normalisation)")
ap.add_argument("--init", default="", help="start from this saved field (.npy, or .npz with key m; shape (3,L,L)) instead of the b = 2 quadrupole")
ap.add_argument("--tag", default="", help="suffix for output names, e.g. _T0.002_from_frozen")
ap.add_argument("--snap", type=int, default=0, help="save the field every SNAP steps as <stem>_snap<t>.npz (float16, key m); 0 = off")
ap.add_argument("--Ly", type=int, default=0, help="box size along the stripes (axis 1); 0 = L (square).  --L is then the size along Q (axis 0).  Needs --init; '_Ly<Ly>' is added to the output name")
a = ap.parse_args()
xp = np
if a.gpu:
    import cupy as xp
os.makedirs(a.out, exist_ok=True)
stem = os.path.join(a.out, f"unw_L{a.L}_D{a.D}_s{a.seed}{a.tag}" + (f"_Ly{a.Ly}" if a.Ly else ""))
P, K, CAP = 16.0, 0.19, 10.0
L = a.L; Ly = a.Ly or L
assert Ly == L or a.init, "--Ly needs --init (make_init.py pair --Ly)"
kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(Ly)
KX, KY = np.meshgrid(kx, ky, indexing="ij"); Lk_np = ring_op(KX, KY, P, K, CAP)
Lk = xp.asarray(Lk_np); den = 1.0 + a.dt*Lk; denz = den + a.dt*2.0*a.D

def energy(m):
    ex = 0.0
    for c in m:
        ex += float((c*xp.fft.irfft2(Lk*xp.fft.rfft2(c), s=(L, Ly))).sum())/2
    return ex

if os.path.exists(stem + ".npy"):
    m = xp.asarray(np.load(stem + ".npy")); log = json.load(open(stem + ".json")); t = log[-1]["t"]
else:
    if a.init:
        z = np.load(a.init); z = z["m"] if a.init.endswith(".npz") else z
        assert z.shape == (3, L, Ly), f"--init shape {z.shape} != (3, {L}, {Ly})"
        z = z.astype(np.float64); z /= np.sqrt((z*z).sum(0))
    m = xp.asarray(z if a.init else init(L, 2, seed=a.seed)); log = []; t = 0
def frozen(log):
    if not a.plateau or not log or log[-1]["t"] < a.plateau: return False
    old = [r for r in log if r["t"] <= log[-1]["t"] - a.plateau]
    return bool(old) and abs(log[-1]["E_ring"] - old[-1]["E_ring"]) < a.plateau_dE
t0 = time.time()
noise_rng = (xp.random.default_rng(1000 + a.seed) if a.gpu else np.random.default_rng(1000 + a.seed))
if log and (log[-1]["E_ring"] < a.stop_E or frozen(log)): t = a.tmax   # already finished
while t < a.tmax:
    for _ in range(a.chunk):
        if a.T > 0: m = m + np.sqrt(2*a.T*a.dt)*noise_rng.standard_normal(m.shape)
        F = xp.fft.rfft2(m, axes=(-2, -1))
        m = xp.stack([xp.fft.irfft2(F[0]/den, s=(L, Ly)), xp.fft.irfft2(F[1]/den, s=(L, Ly)), xp.fft.irfft2(F[2]/denz, s=(L, Ly))])
        m /= xp.sqrt((m*m).sum(0))
    t += a.chunk
    mz2 = m[2]**2; E = energy(m)
    log.append(dict(t=t, E_ring=E, E_aniso=float(a.D*mz2.sum()), mz2_mean=float(mz2.mean()),
                    tilt_volume=float(mz2.sum()), area_tilt=float((mz2 > 0.1).mean()), wall=time.time() - t0))
    np.save(stem + ".npy", np.asarray(m.get() if a.gpu else m, dtype=np.float32)); json.dump(log, open(stem + ".json", "w"), indent=0)
    if a.snap and t % a.snap == 0: np.savez_compressed(f"{stem}_snap{t}.npz", m=np.asarray(m.get() if a.gpu else m, dtype=np.float16))
    print(f"t={t} E={E:.2f} mz2={log[-1]['mz2_mean']:.3f}", flush=True)
    if E < a.stop_E: break
    if frozen(log): print(f"plateau: |dE| < {a.plateau_dE} over {a.plateau} steps, stop", flush=True); break
