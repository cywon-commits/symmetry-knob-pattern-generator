"""L2+L3 autonomous pipeline (CPU).  Restartable: re-run the same command; finished runs are skipped (json 'done'),
unfinished ones resume from their checkpoint, and the stage-B plan is frozen in out/large/L23_plan.json once made.

Stage A (locate): L = 128, kappa in {0, 0.1, 0.2, 0.3}, 12 temperatures 0.01-1.3, starts 'stripes' and 'quench' (history check).
Stage B (fine):   per kappa, 8 temperatures in [0.6, 1.15] x T_m (T_m: S_q crosses 0.5 in stage A, stripes start),
                  plus for kappa = 0.1, 0.2 six temperatures in [0.6, 1.5] x T_I (T_I: |m_chi| crosses 0.5) for the Binder crossing;
                  L in {128, 256, 512}, stripes start, seed 0.  Order: L = 128, 256, then 512.
Usage: nohup caffeinate -i -s python3 run_L23_pipeline.py [--nproc 12] > ../../out/large/logs/L23_pipeline.log 2>&1 &"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "../../out/large"); LOGS = os.path.join(OUT, "logs")
sys.path.insert(0, HERE)
from analyze_L23 import summarize
ap = argparse.ArgumentParser(); ap.add_argument("--nproc", type=int, default=12); a = ap.parse_args()
os.makedirs(LOGS, exist_ok=True)
KAPPAS = (0.0, 0.1, 0.2, 0.3)
T_A = (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.3)
COMMON = ["--eq", "200000", "--meas", "200000", "--every", "2000"]

def stem(L, k, T, start, s=0): return f"ph_L{L}_k{k}_T{T}_{start}_s{s}"
def done(job): f = os.path.join(OUT, stem(*job) + ".json"); return os.path.exists(f) and json.load(open(f)).get("done", False)

def run(job):
    L, k, T, start = job[:4]; seed = job[4] if len(job) > 4 else 0
    if done(job): return
    cmd = [sys.executable, "large_phase.py", "--L", str(L), "--kappa", str(k), "--T", str(T), "--seed", str(seed), "--start", start, *COMMON, "--out", OUT]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for attempt in range(3):
        with open(os.path.join(LOGS, stem(*job) + ".log"), "a") as fh:
            rc = subprocess.run(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0: break
        print(time.strftime("%F %T"), "job failed rc", rc, job, "attempt", attempt, flush=True)
    print(time.strftime("%F %T"), "finished", job, flush=True)
    subprocess.run([sys.executable, "analyze_L23.py"], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run_all(jobs, tag):
    todo = [j for j in jobs if not done(j)]
    print(time.strftime("%F %T"), f"{tag}: {len(todo)}/{len(jobs)} jobs to run", flush=True)
    with ThreadPoolExecutor(a.nproc) as ex: list(ex.map(run, todo))

def crossing(T, y, level):
    """first T (log-interpolated) where y drops below level; None if never."""
    for i in range(1, len(T)):
        if y[i-1] >= level > y[i]:
            f = (y[i-1] - level)/(y[i-1] - y[i]); return float(np.exp(np.log(T[i-1]) + f*(np.log(T[i]) - np.log(T[i-1]))))
    return None

# ---- stage A
jobsA = [(128, k, T, st) for st in ("stripes", "quench") for k in KAPPAS for T in T_A]
run_all(jobsA, "stage A")

# ---- stage B plan (frozen once written)
plan_f = os.path.join(OUT, "L23_plan.json")
if os.path.exists(plan_f):
    plan = json.load(open(plan_f))
else:
    plan = {}
    for k in KAPPAS:
        rs = sorted((summarize(os.path.join(OUT, stem(128, k, T, "stripes") + ".json")) for T in T_A), key=lambda r: r["T"])
        Ts = [r["T"] for r in rs]; Tm = crossing(Ts, [r["S_q"] for r in rs], 0.5) or Ts[-1]
        temps = set(float(f"{t:.3g}") for t in np.linspace(0.6*Tm, 1.15*Tm, 8))
        TI = None
        if k in (0.1, 0.2):
            TI = crossing(Ts, [r["m_abs"] for r in rs], 0.5)
            if TI: temps |= set(float(f"{t:.3g}") for t in np.geomspace(0.6*TI, 1.5*TI, 6))
        plan[str(k)] = dict(T_m=Tm, T_I=TI, temps=sorted(temps))
    json.dump(plan, open(plan_f, "w"), indent=1)
print(time.strftime("%F %T"), "stage B plan:", json.dumps(plan), flush=True)

# ---- stage B
for L in (128, 256, 512):
    run_all([(L, float(k), T, "stripes") for k, p in plan.items() for T in p["temps"]], f"stage B L={L}")
# ---- stage C (added after stage B; fills gaps seen in the stage-B results)
#  melt: kappa = 0.2 melting was above the stage-B grid at L >= 256; nematic -> isotropic window lies between grid points
#  binder: chirality Binder crossing brackets (0.342, 0.368) for kappa = 0.1 and (0.0733, 0.0881) for kappa = 0.2
MELT = {0.0: (0.47, 0.475, 0.48, 0.485, 0.49, 0.495), 0.1: (0.59, 0.62, 0.63, 0.64, 0.65),
        0.2: (0.72, 0.75, 0.78, 0.81, 0.84, 0.87, 0.9), 0.3: (0.92, 0.94, 0.96, 0.98, 1.0, 1.05)}
BINDER = {0.1: (0.35, 0.355, 0.36), 0.2: (0.077, 0.08, 0.084)}
jobsC = [(L, k, T, "stripes") for L in (128, 256, 512) for k, Ts in BINDER.items() for T in Ts]
jobsC += [(L, k, T, "stripes") for L in (128, 256) for k, Ts in MELT.items() for T in Ts]
jobsC += [(512, k, T, "stripes") for k, Ts in MELT.items() for T in Ts]
run_all(jobsC, "stage C")

# ---- stage D: history check at the kappa = 0 (C) transition, which looked first-order in stage C
#  quench start (cooling from disorder) vs stripes start (heating from order), plus a second seed of the stripes start
TD = (0.465, 0.47, 0.475, 0.48, 0.485)
jobsD = [(L, 0.0, T, "quench") for L in (256, 512) for T in TD] + [(256, 0.0, T, "stripes", 1) for T in TD]
run_all(jobsD, "stage D")
subprocess.run([sys.executable, "analyze_L23.py"], cwd=HERE)
print(time.strftime("%F %T"), "pipeline complete", flush=True)
