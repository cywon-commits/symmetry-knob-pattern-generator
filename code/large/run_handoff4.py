"""Job queue for docs/handoff_large4.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff3.py (priority-order picking, job list rebuilt before every pick so entries written to
out/large/h4_stage2.json join the running queue without a restart).

Tasks (handoff section, priority):
  k03       1   kappa 0.03, L 256/512, T 0.470-0.500 (step 0.005), stripes seed 0 + quench seed 1         (28 runs)
  k03fine   1   0.002-spaced points around the jumps (h4_stage2.json "k03fine": {kappa: [T, ...]})
                also holds the fine points of the conditional third kappa (0.025 or 0.035)
  kcond     1   conditional third kappa, stage-1 grid (h4_stage2.json "kcond": {kappa: [T, ...]})
  dt01rep   2   dt 0.1, L 256, T 0.450-0.458, stripes seed 2 + quench seed 3, tag _h4_dt0.1               (10 runs)
  dt05      2   dt 0.05, L 256, T 0.40-0.47 (step 0.01), stripes seed 0 + quench seed 1, tag _h4_dt0.05     (16 runs)
  dt05fine  2   0.002-spaced points around the dt 0.05 transition (h4_stage2.json "dt05fine": [T, ...])
  dt05low   2   conditional: 0.36-0.39 if the dt 0.05 transition is below 0.40 (h4_stage2.json "dt05low": [T, ...])
Steps: section 1 uses eq 4e5 / meas 8e5 / every 4000 / eevery 100 at dt 0.4; section 2 scales them by 0.4/dt
(dt 0.1: x4, dt 0.05: x8 = eq 3.2e6, meas 6.4e6, every 32000, eevery 800).
Usage:
  python run_handoff4.py --list [--tasks ...]
  python run_handoff4.py --gpu --devices 0 --nproc 4 [--tasks k03,...]"""
import argparse, json, os, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import phase, r3, stem, done, execute, log

OUT = h3.OUT; LOGS = h3.LOGS; STAGE2 = os.path.join(OUT, "h4_stage2.json")
TASK_ORDER = ("k03", "k03fine", "kcond", "dt01rep", "dt05", "dt05fine", "dt05low")
STARTS = (("stripes", 0), ("quench", 1))

def stage2():
    try: return json.load(open(STAGE2))
    except (OSError, ValueError): return {}

# ---------------------------------------------------------------- section 1
def mcjob(L, k, T, st, s): return phase(L, k, r3(T), st, s, 400000, 800000, 4000, 100, tag="_h4")
def jobs_k03():
    return [mcjob(L, 0.03, 0.47 + 0.005*i, st, s) for L in (256, 512) for i in range(7) for st, s in STARTS]
def jobs_k03fine():
    return [mcjob(L, float(k), T, st, s) for L in (256, 512) for k, Ts in stage2().get("k03fine", {}).items()
            for T in Ts for st, s in STARTS]
def jobs_kcond():
    return [mcjob(L, float(k), T, st, s) for L in (256, 512) for k, Ts in stage2().get("kcond", {}).items()
            for T in Ts for st, s in STARTS]

# ---------------------------------------------------------------- section 2
def dtjob(T, st, s, dt):
    f = 0.4/dt
    return phase(256, 0.0, r3(T), st, s, int(400000*f), int(800000*f), int(4000*f), int(100*f), tag=f"_h4_dt{dt}", dt=dt)
def jobs_dt01rep():
    return [dtjob(T, st, s, 0.1) for T in (0.45, 0.452, 0.454, 0.456, 0.458) for st, s in (("stripes", 2), ("quench", 3))]
def jobs_dt05():
    return [dtjob(0.40 + 0.01*i, st, s, 0.05) for i in range(8) for st, s in STARTS]
def jobs_dt05fine():
    return [dtjob(T, st, s, 0.05) for T in stage2().get("dt05fine", []) for st, s in STARTS]
def jobs_dt05low():
    return [dtjob(T, st, s, 0.05) for T in stage2().get("dt05low", []) for st, s in STARTS]

BUILD = dict(k03=jobs_k03, k03fine=jobs_k03fine, kcond=jobs_kcond, dt01rep=jobs_dt01rep, dt05=jobs_dt05,
             dt05fine=jobs_dt05fine, dt05low=jobs_dt05low)

def all_jobs(tasks):
    return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASK_ORDER)); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default="")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--cmds", action="store_true"); a = ap.parse_args()
    tasks = a.tasks.split(","); os.makedirs(LOGS, exist_ok=True)
    if a.list:
        J = all_jobs(tasks)
        for t in tasks:
            js = [j for tt, j in J if tt == t]; print(f"{t:<9}{sum(done(j) for j in js)}/{len(js)} done")
            if a.cmds:
                for j in js: print("   ", " ".join(h3.cmd(j, a.gpu)[1:]))
        return
    devs = [d for d in a.devices.split(",") if d] or [None]
    lock = threading.Lock(); running, failed = set(), set()
    log(f"start tasks {tasks}, nproc {a.nproc}, gpu {a.gpu}, devices {devs}")

    def pick():
        for t, j in all_jobs(tasks):
            s = stem(j)
            if s in running or s in failed or done(j): continue
            return j
        return None

    def worker(i):
        dev = devs[i % len(devs)]
        while True:
            with lock:
                j = pick()
                if j is not None: running.add(stem(j))
                busy = bool(running)
            if j is None:
                # stage-2 runs may be added to h4_stage2.json while others still run: wait instead of exiting
                if busy: time.sleep(120); continue
                return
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
