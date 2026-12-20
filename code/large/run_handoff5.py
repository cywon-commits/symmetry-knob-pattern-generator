"""Job queue for docs/handoff_large5.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff3.py (priority-order picking, dependent jobs start as soon as their predecessor is done,
job list rebuilt before every pick so entries written to out/large/h5_stage2.json join the running queue).
Initial fields (code/large/make_init.py) are generated before the queue starts if missing (out/large/init/, not committed).

Tasks (handoff section, priority):
  k0275      1  kappa 0.0275, L 256/512, T 0.478-0.486 (step 0.002), stripes seed 0 + quench seed 1, tag _h5   (20 runs)
  k0275fine  1  0.001-spaced points inside the jump (h5_stage2.json "k0275fine": [T, ...])
  gas        2  segregated b = 1 gas, L 384, n 12: D 0/0.002/0.005, T 0.05/0.07/0.1, seed 0-2, 1e6 steps (snap 1e5),
                then a T = 0 quench of 2e4 steps (27 + 27); controls: T = 0 for 2e5 steps, seed 0 per D (3)
  pairearly  3  bound b = 2 core, L 256, d 12, D 0.0005/0.001/0.002, seed 0, 2e4 steps, snap 1000                  (3 runs)
  pair       3  bound b = 2 core, L 256/384, d 12/24, D 0-0.002 (7 values), seed 0-2, 2e6 steps, plateau 2e5, snap 2e4
                (84 runs; the handoff text says 168, but its own grid 2 x 2 x 7 x 3 is 84)
Section 4 (DMI, optional) is not included.
Usage:
  python run_handoff5.py --list [--cmds] [--tasks ...]
  python run_handoff5.py --gpu --devices 0 --nproc 4 [--tasks k0275,...]"""
import argparse, json, os, subprocess, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import phase, unwind, r3, stem, done, execute, log

OUT = h3.OUT; LOGS = h3.LOGS; HERE = h3.HERE
INIT = os.path.join(OUT, "init"); STAGE2 = os.path.join(OUT, "h5_stage2.json")
TASK_ORDER = ("k0275", "k0275fine", "gas", "pairearly", "pair")
STARTS = (("stripes", 0), ("quench", 1))
D_PAIR = (0.0, 0.0003, 0.0005, 0.0007, 0.001, 0.0014, 0.002)

def stage2():
    try: return json.load(open(STAGE2))
    except (OSError, ValueError): return {}

# ---------------------------------------------------------------- section 1
def mcjob(L, k, T, st, s): return phase(L, k, r3(T), st, s, 400000, 800000, 4000, 100, tag="_h5")
def jobs_k0275():
    return [mcjob(L, 0.0275, 0.478 + 0.002*i, st, s) for L in (256, 512) for i in range(5) for st, s in STARTS]
def jobs_k0275fine():
    return [mcjob(L, 0.0275, T, st, s) for L in (256, 512) for T in stage2().get("k0275fine", []) for st, s in STARTS]

# ---------------------------------------------------------------- section 2
def gas_init(s): return os.path.join(INIT, f"gas_L384_n12_s{s}.npz")
def jobs_gas():
    J = []
    for D in (0.0, 0.002, 0.005):
        for T in (0.05, 0.07, 0.1):
            for s in (0, 1, 2):
                noisy = unwind(384, D, s, f"_h5_gas_T{T}", 1000000, T=T, init=gas_init(s), snap=100000)
                q = unwind(384, D, s, f"_h5_gas_T{T}_q", 20000, init=os.path.join(OUT, f"unw_L384_D{D}_s{s}_h5_gas_T{T}.npy"),
                           after=noisy)
                J += [noisy, q]
    J += [unwind(384, D, 0, "_h5_gas_T0", 200000, init=gas_init(0), snap=100000) for D in (0.0, 0.002, 0.005)]
    return J

# ---------------------------------------------------------------- section 3
def pair_init(L, d, s): return os.path.join(INIT, f"pair_L{L}_d{d}_s{s}.npz")
def jobs_pairearly():
    return [unwind(256, D, 0, "_h5_pair_d12_early", 20000, init=pair_init(256, 12, 0), snap=1000) for D in (0.0005, 0.001, 0.002)]
def jobs_pair():
    return [unwind(L, D, s, f"_h5_pair_d{d}", 2000000, init=pair_init(L, d, s), plateau=200000, snap=20000)
            for d in (12, 24) for L in (256, 384) for D in D_PAIR for s in (0, 1, 2)]

BUILD = dict(k0275=jobs_k0275, k0275fine=jobs_k0275fine, gas=jobs_gas, pairearly=jobs_pairearly, pair=jobs_pair)

def all_jobs(tasks):
    return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

def ensure_inits():
    need = [("gas", "--n", 12, 384, s) for s in (0, 1, 2)] + [("pair", "--d", d, L, s) for L in (256, 384) for d in (12, 24) for s in (0, 1, 2)]
    for kind, opt, v, L, s in need:
        f = gas_init(s) if kind == "gas" else pair_init(L, v, s)
        if not os.path.exists(f):
            subprocess.run([sys.executable, "make_init.py", kind, "--L", str(L), opt, str(v), "--seed", str(s), "--out", INIT],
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
                # stage-2 runs may be added to h5_stage2.json while others still run: wait instead of exiting
                time.sleep(60); continue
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
