"""Speed benchmark for planning on a new machine: seconds per 1000 steps of the two kernels (same step as the drivers).
  python bench.py                 # CPU, L in 128 256 512 (single process; set OMP_NUM_THREADS to test threading)
  python bench.py --gpu --L 256 512 1024
Writes out/large/bench_<hostname>_<cpu|gpu>.json and prints a cost table for docs/handoff_large2.md."""
import argparse, json, os, platform, socket, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vec import ring_op
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--L", type=int, nargs="+", default=[128, 256, 512])
ap.add_argument("--steps", type=int, default=0, help="steps per timing (default: scaled with L)"); a = ap.parse_args()
xp = np
if a.gpu: import cupy as xp
sync = (lambda: xp.cuda.Stream.null.synchronize()) if a.gpu else (lambda: None)

def bench_unwind(L, n):
    kx = 2*np.pi*np.fft.fftfreq(L); ky = 2*np.pi*np.fft.rfftfreq(L); KX, KY = np.meshgrid(kx, ky, indexing="ij")
    den = xp.asarray(1 + 0.4*ring_op(KX, KY, 16.0, 0.19, 10.0)); denz = den + 0.4*2*0.002
    m = xp.asarray(np.random.default_rng(0).standard_normal((3, L, L))); m /= xp.sqrt((m*m).sum(0))
    def step(m):
        F = xp.fft.rfft2(m, axes=(-2, -1))
        m = xp.stack([xp.fft.irfft2(F[0]/den, s=(L, L)), xp.fft.irfft2(F[1]/den, s=(L, L)), xp.fft.irfft2(F[2]/denz, s=(L, L))])
        return m/xp.sqrt((m*m).sum(0))
    for _ in range(5): m = step(m)
    sync(); t = time.time()
    for _ in range(n): m = step(m)
    sync(); return (time.time() - t)/n*1000

def bench_phase(L, n):
    k = 2*np.pi*np.fft.fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij"); den = xp.asarray(1 + 0.4*(ring_op(KX, KY, 16.0, 1.0, 10.0) - 0.5))
    rng = xp.random.default_rng(0) if a.gpu else np.random.default_rng(0); amp = np.sqrt(2*0.4*0.4)
    psi = xp.asarray(0.1*(np.random.default_rng(0).standard_normal((L, L)) + 0j))
    def step(psi):
        r = psi + 0.4*(0.1*xp.conj(psi) - xp.abs(psi)**2*psi) + amp*(rng.standard_normal((L, L)) + 1j*rng.standard_normal((L, L)))
        return xp.fft.ifft2(xp.fft.fft2(r)/den)
    for _ in range(5): psi = step(psi)
    sync(); t = time.time()
    for _ in range(n): psi = step(psi)
    sync(); return (time.time() - t)/n*1000

res = dict(host=socket.gethostname(), platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
           python=sys.version.split()[0], numpy=np.__version__, gpu=a.gpu, omp=os.environ.get("OMP_NUM_THREADS"), rows=[])
if a.gpu:
    import cupy; res["gpu_name"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(); res["cupy"] = cupy.__version__
for L in a.L:
    n = a.steps or max(20, int(2e6/L**2))
    u, p = bench_unwind(L, n), bench_phase(L, n)
    res["rows"].append(dict(L=L, unwind_s_per_1k=u, phase_s_per_1k=p))
    print(f"L={L:<5} unwind {u:8.3f} s/1k steps   phase {p:8.3f} s/1k steps (kernel only; phase measurements add ~5-15%)", flush=True)

# cost of handoff 2 per task (single process; divide by the number of concurrent processes you can run)
cost = {}
row = {r["L"]: r for r in res["rows"]}
def h(L, steps, kind):
    if L not in row: return None
    return steps/1000*row[L][kind + "_s_per_1k"]/3600
plan = {"fo (L256,512 x7T x2 starts, 1.2e6)": [(L, 1.2e6, "phase", 14) for L in (256, 512)],
        "ti (L128-512 x12 T x2 starts x2 seeds, 1.2e6)": [(L, 1.2e6, "phase", 48) for L in (128, 256, 512)],
        "seeds (L256,512 x15 x2 seeds, 4e5)": [(L, 4e5, "phase", 30) for L in (256, 512)],
        "frozen (L224,320 x2 seeds x2 D x4 T, 5.2e5)": [(L, 5.2e5, "unwind", 16) for L in (256, 512)],   # 224/320 bracketed by 256/512
        "split (L224-384 x4 D x3 seeds, ~3e5 to plateau)": [(L, 3e5, "unwind", 24) for L in (256, 512)]}
print("\nsingle-process hours (upper bound for 'frozen' and 'split': timed at 256 and 512):")
for name, parts in plan.items():
    hs = [h(L, s, k) for L, s, k, nj in parts]; nj = [nj for *_, nj in parts]
    tot = sum(x*n for x, n in zip(hs, nj)) if all(x is not None for x in hs) else None
    cost[name] = tot; print(f"  {name:<52} {'%.0f h' % tot if tot else 'n/a (bench those L)'}")
res["handoff2_single_process_hours"] = cost
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large", f"bench_{socket.gethostname()}_{'gpu' if a.gpu else 'cpu'}.json")
json.dump(res, open(out, "w"), indent=1); print("wrote", out)
