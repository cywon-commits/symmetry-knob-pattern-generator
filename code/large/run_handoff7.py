"""Job queue for docs/handoff_large7.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff6.py (priority order, job list rebuilt before every pick so entries written to
out/large/h7_stage2.json join the running queue; if the queue has already ended, start it again).
Rectangular boxes Lx x Ly (axis 0 = Q direction): large_unwind.py --L <Lx> --Ly <Ly>; '_Ly<Ly>' ends the output name.
Initial fields: make_init.py pair --far smectic --Ly, generated before the queue starts if missing (out/large/init/, not committed).
All runs are T = 0 with plateau 2e5, snap 2e4, tmax 2e6, tag _h7_sm_d12, except the early check.

Tasks (handoff section, priority):
  early  1  512 x 256, D 0.002, seed 0, 2e4 steps, snap 1000, chunk 1000, tag _h7_sm_d12_early                      (1 run)
  A      1  512 x 256, D 0.0003/0.0004/0.0005/0.0007/0.001/0.0014, seed 0-2                                         (18 runs)
  B      1  256 x 512, D 0.0005/0.0007/0.001/0.0012/0.0014/0.002, seed 0-2                                          (18 runs)
  long   2  conditional: h7_stage2.json "long": true -> 768/1024/384 x 256, 5 D values each, seed 0-2                (45 runs)
  fine   -  h7_stage2.json "fine": {"<Lx>x<Ly>": [D, ...]}, seed 0-2, same tag
A and B only appear once h7_stage2.json has "early_ok": true (the handoff asks to look at the early run first).
Usage:
  python run_handoff7.py --list [--cmds] [--tasks ...]
  python run_handoff7.py --gpu --devices 0 --nproc 4 [--tasks A,...]"""
import argparse, json, os, subprocess, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import unwind, log

OUT = h3.OUT; LOGS = h3.LOGS; HERE = h3.HERE
INIT = os.path.join(OUT, "init"); STAGE2 = os.path.join(OUT, "h7_stage2.json")
TASK_ORDER = ("early", "A", "B", "long", "fine")

# h3.execute and h3.done look stem and cmd up in the h3 module: extend them there with the box size Ly
_stem, _cmd = h3.stem, h3.cmd
h3.stem = lambda j: _stem(j) + (f"_Ly{j['Ly']}" if j.get("Ly") else "")
h3.cmd = lambda j, gpu: _cmd(j, gpu) + (["--Ly", str(j["Ly"])] if j.get("Ly") else [])
stem, done, execute = h3.stem, h3.done, h3.execute

def stage2():
    try: return json.load(open(STAGE2))
    except (OSError, ValueError): return {}

def init_path(Lx, Ly, s): return os.path.join(INIT, f"pair_L{Lx}x{Ly}_d12_s{s}_smectic.npz")
def job(Lx, Ly, D, s): return dict(unwind(Lx, D, s, "_h7_sm_d12", 2000000, init=init_path(Lx, Ly, s), plateau=200000, snap=20000), Ly=Ly)
def grid(Lx, Ly, Ds): return [job(Lx, Ly, float(D), s) for D in Ds for s in (0, 1, 2)]

def jobs_early():
    return [dict(unwind(512, 0.002, 0, "_h7_sm_d12_early", 20000, chunk=1000, init=init_path(512, 256, 0), snap=1000), Ly=256)]
def jobs_A(): return grid(512, 256, (0.0003, 0.0004, 0.0005, 0.0007, 0.001, 0.0014)) if stage2().get("early_ok") else []
def jobs_B(): return grid(256, 512, (0.0005, 0.0007, 0.001, 0.0012, 0.0014, 0.002)) if stage2().get("early_ok") else []
def jobs_long():
    if not stage2().get("long"): return []
    return (grid(768, 256, (0.0001, 0.00015, 0.0002, 0.0003, 0.0005)) + grid(1024, 256, (0.00005, 0.0001, 0.00015, 0.0002, 0.0003))
            + grid(384, 256, (0.0005, 0.0007, 0.0008, 0.001, 0.0014)))
def jobs_fine(): return [j for box, Ds in stage2().get("fine", {}).items() for j in grid(*map(int, box.split("x")), Ds)]

BUILD = dict(early=jobs_early, A=jobs_A, B=jobs_B, long=jobs_long, fine=jobs_fine)

def all_jobs(tasks): return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

ilock = threading.Lock()
def ensure_init(j):
    with ilock:
        if not os.path.exists(j["init"]):
            subprocess.run([sys.executable, "make_init.py", "pair", "--L", str(j["L"]), "--Ly", str(j["Ly"]), "--d", "12", "--seed", str(j["seed"]),
                            "--far", "smectic", "--out", INIT], cwd=HERE, check=True, stdout=subprocess.DEVNULL)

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
    devs = [d for d in a.devices.split(",") if d] or [None]
    lock = threading.Lock(); running, failed = set(), set()
    log(f"start tasks {tasks}, nproc {a.nproc}, gpu {a.gpu}, devices {devs}")

    def pick():
        for t, j in all_jobs(tasks):
            if stem(j) not in running and stem(j) not in failed and not done(j): return j
        return None

    def worker(i):
        dev = devs[i % len(devs)]
        while True:
            with lock:
                j = pick()
                if j: running.add(stem(j))
                busy = bool(running)
            if j is None:
                if not busy: return
                time.sleep(60); continue          # stage-2 runs may be added while others still run
            ok = False
            try: ensure_init(j); ok = execute(j, a.gpu, dev)
            except Exception as e: log("GAVE UP", stem(j), repr(e))
            with lock:
                running.discard(stem(j))
                if not ok: failed.add(stem(j))

    th = [threading.Thread(target=worker, args=(i,)) for i in range(a.nproc)]
    for t in th: t.start(); time.sleep(2)
    for t in th: t.join()
    log("queue complete", f"({len(failed)} failed)" if failed else "")

if __name__ == "__main__":
    main()
