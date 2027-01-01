"""Job queue for docs/handoff_large9.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff8.py.  All runs: T = 0.05, 1e6 steps, chunk 1e4, --plateau 0, --stop_E 0, boxes 256 x 256 (snap 5000)
and 576 x 384 (snap 10000), d0 = 12, seed 0-5, initial fields make_init.py pair --jitter 0.1 --far smectic, tag _h9_T0.05.
NOTE chunk: large_unwind.py writes a snapshot only at the end of a chunk, so the 256 runs use chunk 5000 (snap 5000).
An interrupted run is restarted from step 0 (its partial .npy/.json/snapshots are deleted): a resumed GPU run would not restore its
RNG state and would replay the same noise.
The fields are generated and CHECKED by  python run_handoff9.py --make_init  before the queue starts (record out/large/h9_init_check.json);
until all of them are ok, --list shows "blocked" and no run is started.
Tasks (handoff section, priority):
  s1   1  D 0.0003, 0.0006, 0.0012   (36 runs)
  s2   2  D 0, 0.00015, 0.0024       (36 runs)
Usage:
  python run_handoff9.py --make_init
  python run_handoff9.py --list [--cmds] [--tasks ...]
  python run_handoff9.py --gpu --devices 0 --nproc 4 [--tasks s1,s2]"""
import argparse, glob, json, os, subprocess, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import unwind, log

OUT = h3.OUT; LOGS = h3.LOGS; HERE = h3.HERE
INIT = os.path.join(OUT, "init"); CHECK = os.path.join(OUT, "h9_init_check.json")
BOX = {256: (256, 5000, 5000), 576: (384, 10000, 10000)}      # Lx: (Ly, chunk, snap)
TASKS = dict(s1=(0.0006, 0.0003, 0.0012), s2=(0.0, 0.00015, 0.0024)); TMAX = 1000000; T = 0.05; D0 = 12; SEEDS = range(6); TAG = f"_h9_T{T}"

def init_path(Lx, s): return os.path.join(INIT, f"pair_L{Lx}x{BOX[Lx][0]}_d{D0}_s{s}_j0.1_smectic.npz")
def jobs(t):        # seed is the outer loop: a partly finished task has complete sets of (D, box)
    return [dict(unwind(Lx, D, s, TAG, TMAX, chunk=BOX[Lx][1], T=T, init=init_path(Lx, s), snap=BOX[Lx][2]), Ly=BOX[Lx][0]) for s in SEEDS for D in TASKS[t] for Lx in (576, 256)]
# large_unwind.py adds _Ly<Ly> whenever --Ly is given, so give it for the square box too and use the same name here
def stem(j): return h3.stem(j) + f"_Ly{j['Ly']}"
def done(j): return os.path.exists(os.path.join(OUT, stem(j) + ".done"))
def cmd(j, gpu): return h3.cmd(j, gpu) + ["--Ly", str(j["Ly"]), "--plateau", "0", "--stop_E", "0"]

def checked():
    try: c = json.load(open(CHECK))
    except (OSError, ValueError): return False
    return all(c.get(os.path.basename(init_path(Lx, s)), {}).get("ok") and os.path.exists(init_path(Lx, s)) for Lx in BOX for s in SEEDS)

def make_init():
    """Generate missing fields; same check as run_handoff8.py --make_init: 2 '+' and 2 '-' theta vortices, phase mismatch at the y boundary <= 0.05."""
    import numpy as np
    from analyze_pair_v7 import vortices
    out = {}
    for Lx, (Ly, *_) in BOX.items():
        for s in SEEDS:
            p = init_path(Lx, s)
            if not os.path.exists(p):
                subprocess.run([sys.executable, "make_init.py", "pair", "--L", str(Lx), "--Ly", str(Ly), "--d", str(D0), "--jitter", "0.1", "--seed", str(s),
                                "--far", "smectic", "--out", INIT], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
            m = np.load(p)["m"].astype(float); th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
            step = lambda i: w(th[:, (i + 1) % Ly] - th[:, i % Ly])
            dev = lambda i: float(np.abs(w(step(i) - (step(i - 1) + step(i + 1))/2)).max())
            q = [v[2] for v in vortices(m)]; seam = dev(-1); ref = dev(Ly//4)
            ok = m.shape == (3, Lx, Ly) and sorted(q) == [-1, -1, 1, 1] and seam <= 0.05
            out[os.path.basename(p)] = dict(ok=bool(ok), charges=[int(c) for c in q], seam=round(seam, 5), ref=round(ref, 5)); print(os.path.basename(p), out[os.path.basename(p)])
    json.dump(out, open(CHECK, "w"), indent=1); print("ALL OK" if all(r["ok"] for r in out.values()) else "CHECK FAILED")

def execute(j, gpu, device):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); f = os.path.join(OUT, stem(j))
    if device is not None: env["CUDA_VISIBLE_DEVICES"] = str(device)
    for attempt in range(3):
        for p in [f + ".npy", f + ".json"] + glob.glob(glob.escape(f) + "_snap*.npz"):
            if os.path.exists(p): os.remove(p)
        with open(os.path.join(LOGS, stem(j) + ".log"), "a") as fh:
            rc = subprocess.run(cmd(j, gpu), cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0: open(f + ".done", "w").close(); log("finished", stem(j)); return True
        log("FAILED rc", rc, stem(j), "attempt", attempt)
    log("GAVE UP", stem(j)); return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASKS)); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default=""); ap.add_argument("--make_init", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--cmds", action="store_true"); a = ap.parse_args()
    if a.make_init: return make_init()
    tasks = a.tasks.split(","); os.makedirs(LOGS, exist_ok=True); ok = checked()
    if a.list:
        for t in tasks:
            js = jobs(t)
            # no "x/y done" text while blocked: the restart script counts such lines as unfinished work
            print(f"{t:<10}{sum(done(j) for j in js)}/{len(js)} done" if ok else f"{t:<10}blocked: run --make_init first")
            if a.cmds:
                for j in js: print("   ", " ".join(cmd(j, a.gpu)[1:]))
        return
    if not ok: sys.exit("initial fields missing or not checked ok: run --make_init")
    devs = [d for d in a.devices.split(",") if d] or [None]
    lock = threading.Lock(); J = [j for t in tasks for j in jobs(t) if not done(j)]; failed = []
    log(f"start tasks {tasks}, {len(J)} runs, nproc {a.nproc}, gpu {a.gpu}, devices {devs}")

    def worker(i):
        while True:
            with lock:
                if not J: return
                j = J.pop(0)
            try: ok = execute(j, a.gpu, devs[i % len(devs)])
            except Exception as e: log("GAVE UP", stem(j), repr(e)); ok = False
            if not ok: failed.append(stem(j))

    th = [threading.Thread(target=worker, args=(i,)) for i in range(a.nproc)]
    for t in th: t.start(); time.sleep(2)
    for t in th: t.join()
    log("queue complete", f"({len(failed)} failed)" if failed else "")

if __name__ == "__main__":
    main()
