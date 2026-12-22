"""Job queue for docs/handoff_large6.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff5.py (priority order, dependent jobs, job list rebuilt before every pick so entries written to
out/large/h6_stage2.json join the running queue; if the queue has already ended, start it again).
Initial fields: make_init.py pair --far smectic, generated before the queue starts if missing (out/large/init/, not committed).
All runs of section 1 are T = 0 with plateau 2e5, snap 2e4, tmax 2e6.

Tasks (handoff section, priority):
  smearly  1  L 256/512, d 12, D 0.0005/0.001/0.002, seed 0, 2e4 steps, snap 1000, tag _h6_sm_d12_early             (6 runs)
              (chunk 1000: large_unwind.py only writes snapshots at chunk ends; the handoff-5 'early' runs used chunk 10000
               and so have snapshots only at 1e4 and 2e4)
  sm       1  L 256/384/512, d 12, 7 D values, seed 0-2, tag _h6_sm_d12                                            (63 runs)
  smfine   1  stage 2: h6_stage2.json "smfine": {"256": [D, ...], "384": [...], "512": [...]}, seed 0-2, same tag
  sm18     1  conditional: h6_stage2.json "sm18": [D, D, D], L 384, d 18, seed 0-2, tag _h6_sm_d18
  smT      3  conditional: h6_stage2.json "smT": true -> L 384, D 0/0.002, T 0.02/0.05/0.1, seed 0-2, 1e6 steps, then
              T = 0 quench of 2e4 steps (18 + 18), tags _h6_smT<T>, _h6_smT<T>_q
Usage:
  python run_handoff6.py --list [--cmds] [--tasks ...]
  python run_handoff6.py --gpu --devices 0 --nproc 4 [--tasks sm,...]"""
import argparse, json, os, subprocess, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import unwind, stem, done, execute, log

OUT = h3.OUT; LOGS = h3.LOGS; HERE = h3.HERE
INIT = os.path.join(OUT, "init"); STAGE2 = os.path.join(OUT, "h6_stage2.json")
TASK_ORDER = ("smearly", "sm", "smfine", "sm18", "smT")
D_SM = (0.0, 0.0003, 0.0005, 0.0007, 0.001, 0.0014, 0.002)

def stage2():
    try: return json.load(open(STAGE2))
    except (OSError, ValueError): return {}

def sm_init(L, d, s): return os.path.join(INIT, f"pair_L{L}_d{d}_s{s}_smectic.npz")
def smjob(L, D, s, d=12): return unwind(L, D, s, f"_h6_sm_d{d}", 2000000, init=sm_init(L, d, s), plateau=200000, snap=20000)

def jobs_smearly():
    return [unwind(L, D, 0, "_h6_sm_d12_early", 20000, chunk=1000, init=sm_init(L, 12, 0), snap=1000) for L in (256, 512) for D in (0.0005, 0.001, 0.002)]
def jobs_sm(): return [smjob(L, D, s) for L in (256, 384, 512) for D in D_SM for s in (0, 1, 2)]
def jobs_smfine(): return [smjob(int(L), float(D), s) for L, Ds in stage2().get("smfine", {}).items() for D in Ds for s in (0, 1, 2)]
def jobs_sm18(): return [smjob(384, float(D), s, 18) for D in stage2().get("sm18", []) for s in (0, 1, 2)]
def jobs_smT():
    J = []
    if not stage2().get("smT"): return J
    for T in (0.02, 0.05, 0.1):
        for s in (0, 1, 2):
            for D in (0.0, 0.002):
                noisy = unwind(384, D, s, f"_h6_smT{T}", 1000000, T=T, init=sm_init(384, 12, s), snap=20000)
                J += [noisy, unwind(384, D, s, f"_h6_smT{T}_q", 20000, init=os.path.join(OUT, stem(noisy) + ".npy"), after=noisy)]
    return J

BUILD = dict(smearly=jobs_smearly, sm=jobs_sm, smfine=jobs_smfine, sm18=jobs_sm18, smT=jobs_smT)

def all_jobs(tasks):
    return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

def ensure_inits():
    for L, d in ((256, 12), (384, 12), (512, 12), (384, 18)):
        for s in (0, 1, 2):
            if not os.path.exists(sm_init(L, d, s)):
                subprocess.run([sys.executable, "make_init.py", "pair", "--L", str(L), "--d", str(d), "--seed", str(s), "--far", "smectic", "--out", INIT],
                               cwd=HERE, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASK_ORDER)); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default="")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--cmds", action="store_true"); a = ap.parse_args()
    tasks = a.tasks.split(","); os.makedirs(LOGS, exist_ok=True)
    if a.list:
        J = all_jobs(tasks)
        for t in tasks:
            js = [j for tt, j in J if tt == t]; print(f"{t:<10}{sum(done(j) for j in js)}/{len(js)} done")
            if a.cmds:
                for j in js: print("   ", " ".join(h3.cmd(j, a.gpu)[1:]))
        return
    ensure_inits()
    devs = [d for d in a.devices.split(",") if d] or [None]
    lock = threading.Lock(); running, failed = set(), set()
    log(f"start tasks {tasks}, nproc {a.nproc}, gpu {a.gpu}, devices {devs}")

    def pick():
        """first runnable job in priority order, 'wait' if a job only waits for a running predecessor, or None."""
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
                busy = bool(running)
            if j == "wait" or (j is None and busy):
                time.sleep(60); continue          # stage-2 runs may be added while others still run
            if j is None: return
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
