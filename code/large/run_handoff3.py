"""Job queue for docs/handoff_large3.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.

Differences from run_handoff2.py:
- workers pick the first runnable job in priority order; a dependent job (noise -> T = 0 quench) becomes runnable as soon
  as its predecessor is done, instead of waiting at the end of the queue;
- the job list is rebuilt before every pick, so follow-up runs written to out/large/h3_stage2.json (section 1 refinement,
  section 2 main runs) join the running queue without a restart;
- phase runs accept a time step (section 2): steps scale with 0.4/dt.

Tasks (handoff section, priority):
  orient   0.1  short reruns of handoff-2 fields that turned instead of melting (new rotation-invariant measurements)
  mc       1    multicritical point: kappa 0.02-0.08, L 256/512, T 0.44-0.56; stripes seed 0, quench seed 1
  mcfine   1    0.002-spaced points around the transition (from h3_stage2.json)
  dtloc    2    dt 0.2 / 0.1, L 128, stripes, T 0.30-0.50 (locate the transition)
  dtmain   2    dt 0.2 / 0.1, L 256, stripes seed 0 + quench seed 1, 7 points (from h3_stage2.json)
  diff     3    thermal diffusion of b = 1: noise T 0.01-0.1 then T = 0 quench; one long run L 224, T 0.005, 5e6 steps
  split    4    split threshold at L 448/512, 288/352, and L = 320 (incl. plateau 1e6 check)
  ti       5    T_I at L = 512 with meas 1.6e6; stripes seeds 0/1, stripes_mixed seeds 2/3
  r        6    eta2 -> 1/4 in R (kappa 0.3), L 512/1024, seeds 0/1, with energy series
Usage:
  python run_handoff3.py --list [--tasks ...]
  python run_handoff3.py --gpu --devices 0,1 --nproc 8 [--tasks orient,mc,...]
Logs: out/large/logs/<stem>.log, queue log on stdout."""
import argparse, itertools, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, "../../out/large"))
LOGS = os.path.join(OUT, "logs"); FIELDS = os.path.join(OUT, "fields"); STAGE2 = os.path.join(OUT, "h3_stage2.json")
TASK_ORDER = ("orient", "mc", "mcfine", "dtloc", "dtmain", "diff", "split", "ti", "r")

def phase(L, k, T, start, seed, eq, meas, every, eevery=0, tag="_h3", dt=0.4):
    return dict(kind="phase", L=L, kappa=k, T=T, start=start, seed=seed, eq=eq, meas=meas, every=every, eevery=eevery,
                tag=tag, dt=dt, after=None)

def unwind(L, D, seed, tag, tmax, chunk=10000, T=0.0, init="", plateau=0, snap=0, after=None):
    return dict(kind="unwind", L=L, D=D, seed=seed, tag=tag, tmax=tmax, chunk=chunk, T=T, init=init, plateau=plateau, snap=snap, after=after)

def r3(x): return round(x, 4)

# ---------------------------------------------------------------- section 0.1: fields that turned (handoff 2, section 2 runs)
def jobs_orient():
    pts = [(512, 0.1, 0.567, 1), (512, 0.1, 0.567, 2), (256, 0.2, 0.75, 1), (256, 0.3, 0.908, 1)]
    # second batch: L = 512 handoff-2 points whose final field has S_q_max well above S_q (tilted stripes), plus the
    # neighbouring higher T, to locate where S_q_max (time average) drops (same seed on GPU reproduces the h2 trajectory)
    pts += [(512, 0.1, T, s) for T in (0.61, 0.617) for s in (1, 2)]
    pts += [(512, 0.2, T, s) for T in (0.72, 0.75, 0.785, 0.791) for s in (1, 2)]
    pts += [(512, 0.3, 0.846, 1)] + [(512, 0.3, T, s) for T in (0.908, 0.965) for s in (1, 2)]
    return [phase(L, k, T, "stripes", s, 200000, 200000, 2000, tag="_h3_re") for L, k, T, s in pts]

# ---------------------------------------------------------------- section 1
T_MC = tuple(r3(0.44 + 0.01*i) for i in range(13))
STARTS = (("stripes", 0), ("quench", 1))
def jobs_mc():
    return [phase(L, k, T, st, s, 400000, 800000, 4000, 100) for L in (256, 512) for k in (0.02, 0.04, 0.06, 0.08)
            for T in T_MC for st, s in STARTS]

def stage2():
    try: return json.load(open(STAGE2))
    except (OSError, ValueError): return {}

def jobs_mcfine():
    return [phase(L, float(k), r3(T), st, s, 400000, 800000, 4000, 100) for L in (256, 512)
            for k, Ts in stage2().get("mcfine", {}).items() for T in Ts for st, s in STARTS]

# ---------------------------------------------------------------- section 2
def dtjob(L, T, st, s, dt, eq, meas, every, eevery):
    f = 0.4/dt; return phase(L, 0.0, T, st, s, int(eq*f), int(meas*f), int(every*f), int(eevery*f), tag=f"_h3_dt{dt}", dt=dt)
def jobs_dtloc():
    return [dtjob(128, r3(0.30 + 0.02*i), "stripes", 0, dt, 100000, 100000, 2000, 100) for dt in (0.2, 0.1) for i in range(11)]
def jobs_dtmain():
    return [dtjob(256, r3(T), st, s, float(dt), 400000, 800000, 4000, 100)
            for dt, Ts in stage2().get("dtmain", {}).items() for T in Ts for st, s in STARTS]

# ---------------------------------------------------------------- section 3
def jobs_diff():
    J = []
    def pair(L, D, s, T, tmax):
        src = os.path.join(FIELDS, f"unw_L{L}_D{D}_s{s}.npz")
        noisy = unwind(L, D, s, f"_h3_T{T}", tmax, T=T, init=src, snap=50000)
        quench = unwind(L, D, s, f"_h3_T{T}_q", 20000, init=os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h3_T{T}.npy"), after=noisy)
        return [noisy, quench]
    J += pair(224, 0.0, 0, 0.005, 5000000)          # the long run
    for T, L, s, D in itertools.product((0.01, 0.02, 0.05, 0.1), (224, 320), (0, 1), (0.0, 0.002)):
        J += pair(L, D, s, T, 500000)
    return J

# ---------------------------------------------------------------- section 4
def jobs_split():
    sp = lambda L, D, s, tag="_h3", plateau=200000: unwind(L, D, s, tag, 2000000, plateau=plateau, snap=20000)
    J = [sp(L, D, s) for L in (512, 448) for D in (0.0012, 0.0013, 0.0014, 0.0015) for s in (0, 1, 2)]
    J += [sp(L, D, s) for L in (352, 288) for D in (0.0012, 0.0014) for s in (0, 1, 2)]
    J += [sp(320, D, s) for D in (0.0005, 0.0007, 0.001, 0.0012) for s in range(6)]
    J += [sp(320, 0.0012, s, "_h3_long", 1000000) for s in (0, 1, 2)]
    return J

# ---------------------------------------------------------------- section 5
def jobs_ti():
    pts = {0.1: (0.34, 0.345, 0.35, 0.355), 0.2: (0.082, 0.084, 0.086, 0.088)}
    return [phase(512, k, T, st, s, 800000, 1600000, 2000) for k, Ts in pts.items() for T in Ts
            for st, s in (("stripes", 0), ("stripes", 1), ("stripes_mixed", 2), ("stripes_mixed", 3))]

# ---------------------------------------------------------------- section 6
def jobs_r():
    return [phase(L, 0.3, T, "stripes", s, 400000, 800000, 4000, 100) for L in (512, 1024) for s in (0, 1)
            for T in (0.95, 0.96, 0.965, 0.97, 0.975, 0.98, 0.99)]

BUILD = dict(orient=jobs_orient, mc=jobs_mc, mcfine=jobs_mcfine, dtloc=jobs_dtloc, dtmain=jobs_dtmain, diff=jobs_diff,
             split=jobs_split, ti=jobs_ti, r=jobs_r)

# ---------------------------------------------------------------- execution
def stem(j):
    if j["kind"] == "phase": return f"ph_L{j['L']}_k{j['kappa']}_T{j['T']}_{j['start']}_s{j['seed']}{j['tag']}"
    return f"unw_L{j['L']}_D{j['D']}_s{j['seed']}{j['tag']}"

def done(j):
    f = os.path.join(OUT, stem(j))
    if j["kind"] == "phase":
        try: return json.load(open(f + ".json")).get("done", False)
        except (OSError, ValueError): return False
    return os.path.exists(f + ".done")

def cmd(j, gpu):
    if j["kind"] == "phase":
        c = ["large_phase.py", "--L", j["L"], "--kappa", j["kappa"], "--T", j["T"], "--seed", j["seed"], "--start", j["start"],
             "--eq", j["eq"], "--meas", j["meas"], "--every", j["every"], "--tag", j["tag"], "--out", OUT]
        if j["eevery"]: c += ["--eevery", j["eevery"]]
        if j["dt"] != 0.4: c += ["--dt", j["dt"]]
    else:
        c = ["large_unwind.py", "--L", j["L"], "--D", j["D"], "--seed", j["seed"], "--tmax", j["tmax"], "--chunk", j["chunk"],
             "--tag", j["tag"], "--out", OUT]
        if j["T"]: c += ["--T", j["T"]]
        if j["init"]: c += ["--init", j["init"]]
        if j["plateau"]: c += ["--plateau", j["plateau"]]
        if j["snap"]: c += ["--snap", j["snap"]]
    if gpu: c.append("--gpu")
    return [sys.executable] + [str(x) for x in c]

def all_jobs(tasks):
    return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

def log(*a): print(time.strftime("%F %T"), *a, flush=True)

def execute(j, gpu, device):
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"), OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS", "1"))
    if device is not None: env["CUDA_VISIBLE_DEVICES"] = str(device)
    rc = 1
    for attempt in range(3):
        with open(os.path.join(LOGS, stem(j) + ".log"), "a") as fh:
            rc = subprocess.run(cmd(j, gpu), cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0: break
        log("FAILED rc", rc, stem(j), "attempt", attempt)
    if rc == 0 and j["kind"] == "unwind": open(os.path.join(OUT, stem(j) + ".done"), "w").close()
    log("finished" if rc == 0 else "GAVE UP", stem(j))
    return rc == 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASK_ORDER)); ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default="")
    ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    tasks = a.tasks.split(","); os.makedirs(LOGS, exist_ok=True)
    if a.list:
        J = all_jobs(tasks)
        for t in tasks:
            js = [j for tt, j in J if tt == t]; print(f"{t:<8}{sum(done(j) for j in js)}/{len(js)} done")
        return
    devs = [d for d in a.devices.split(",") if d] or [None]
    lock = threading.Lock(); running, failed = set(), set()
    log(f"start tasks {tasks}, nproc {a.nproc}, gpu {a.gpu}, devices {devs}")

    def pick():
        """first runnable job in priority order, or 'wait' if some job only waits for a running predecessor, or None."""
        waiting = False
        for t, j in all_jobs(tasks):
            s = stem(j)
            if s in running or s in failed or done(j): continue
            if j["after"] is not None and not done(j["after"]):
                if stem(j["after"]) in failed: continue
                waiting = True; continue
            return j
        return "wait" if waiting else None

    def worker(i):
        dev = devs[i % len(devs)]
        while True:
            with lock:
                j = pick()
                if isinstance(j, dict): running.add(stem(j))
            if j is None: return
            if j == "wait": time.sleep(30); continue
            ok = execute(j, a.gpu, dev)
            with lock:
                running.discard(stem(j))
                if not ok: failed.add(stem(j))

    th = [threading.Thread(target=worker, args=(i,)) for i in range(a.nproc)]
    for t in th: t.start(); time.sleep(2)
    for t in th: t.join()
    log("queue complete", f"({len(failed)} failed)" if failed else "")

if __name__ == "__main__":
    main()
