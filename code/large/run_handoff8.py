"""Job queue for docs/handoff_large8.md (GPU or CPU).  Restartable: re-run the same command; finished runs are skipped.
Same machinery as run_handoff7.py (priority order, job list rebuilt before every pick so entries written to
out/large/h8_stage2.json join the running queue; if the queue has already ended, start it again).
All runs are T = 0 with --plateau 0 (no plateau stop).

Section 1: similar boxes Ly = 16 sqrt(Lx), d0 = 0.75 sqrt(Lx), equal scaled time; initial fields make_init.py pair --jitter 0.1
--far smectic (exactly periodic).  They are generated and CHECKED by  python run_handoff8.py --make_init  before the queue starts
(record: out/large/h8_init_check.json); a run whose field is not recorded there as ok is refused.
Tasks (handoff section, priority):
  s256   1  256 x 256,  d0 12, 6 D values (delta = D Lx^2 = 63 ... 200), seed 0-3, tag _h8_scale                      (24 runs)
  s576   1  576 x 384,  d0 18, 6 D values, seed 0-3                                                                  (24 runs)
  s1024  1  1024 x 512, d0 24, h8_stage2.json "D1024": [D, ...], seed 0-2                                            (12 runs)
            the handoff asks to look at the 576 threshold first, so this task stays empty ("blocked" in --list) until then
  ext    2  handoff-7 runs without an event continued from their last field: 1024 x 256 D 0.00015/0.0002 seed 0-2,
            768 x 256 D 0.0002/0.0003 seed 0, tag _h8_ext                                                            (8 runs)
Usage:
  python run_handoff8.py --make_init
  python run_handoff8.py --list [--cmds] [--tasks ...]
  python run_handoff8.py --gpu --devices 0 --nproc 4 [--tasks s256,...]"""
import argparse, json, os, subprocess, sys, threading, time
import run_handoff3 as h3
from run_handoff3 import unwind, log

OUT = h3.OUT; LOGS = h3.LOGS; HERE = h3.HERE
INIT = os.path.join(OUT, "init"); STAGE2 = os.path.join(OUT, "h8_stage2.json"); CHECK = os.path.join(OUT, "h8_init_check.json")
TASK_ORDER = ("s256", "s576", "s1024", "ext")
# Lx: (Ly, d0, tmax, chunk, snap, seeds)
BOX = {256: (256, 12, 260000, 5000, 10000, 4), 576: (384, 18, 1300000, 10000, 50000, 4), 1024: (512, 24, 4200000, 10000, 160000, 3)}
D256 = (0.0009613, 0.001221, 0.001526, 0.001907, 0.002441, 0.003052)
D576 = (0.0001899, 0.0002411, 0.0003014, 0.0003768, 0.0004823, 0.0006028)

# h3.execute and h3.done look stem and cmd up in the h3 module: extend them there with the box size Ly and an explicit plateau 0
_stem, _cmd = h3.stem, h3.cmd
h3.stem = lambda j: _stem(j) + (f"_Ly{j['Ly']}" if j.get("Ly") else "")
h3.cmd = lambda j, gpu: _cmd(j, gpu) + (["--Ly", str(j["Ly"])] if j.get("Ly") else []) + (["--plateau", "0"] if not j["plateau"] else [])
stem, done, execute = h3.stem, h3.done, h3.execute

def load(p):
    try: return json.load(open(p))
    except (OSError, ValueError): return {}

def init_path(Lx, s): Ly, d = BOX[Lx][:2]; return os.path.join(INIT, f"pair_L{Lx}x{Ly}_d{d}_s{s}_j0.1_smectic.npz")
def scale(Lx, Ds):
    Ly, d, tmax, chunk, snap, ns = BOX[Lx]
    return [dict(unwind(Lx, float(D), s, "_h8_scale", tmax, chunk=chunk, init=init_path(Lx, s), snap=snap), Ly=Ly) for D in Ds for s in range(ns)]
def ext(Lx, D, s, tmax, snap):
    return dict(unwind(Lx, D, s, "_h8_ext", tmax, init=os.path.join(OUT, f"unw_L{Lx}_D{D}_s{s}_h7_sm_d12_Ly256.npy"), snap=snap), Ly=256)

def jobs_ext():
    return ([ext(1024, D, s, 3200000, 160000) for D in (0.00015, 0.0002) for s in (0, 1, 2)] + [ext(768, D, 0, 1800000, 90000) for D in (0.0002, 0.0003)])

BUILD = dict(s256=lambda: scale(256, D256), s576=lambda: scale(576, D576), s1024=lambda: scale(1024, load(STAGE2).get("D1024", [])), ext=jobs_ext)
def all_jobs(tasks): return [(t, j) for t in TASK_ORDER if t in tasks for j in BUILD[t]()]

def make_init():
    """Generate missing section-1 fields; check 2 '+' and 2 '-' theta vortices and the phase mismatch at the y boundary (<= 0.05).
    Mismatch: y-boundary step of theta minus the mean of the two neighbouring steps, wrapped, max over x (a smooth field gives ~ 0)."""
    import numpy as np
    from analyze_pair_v7 import vortices
    out = {}
    for Lx, (Ly, d, *_, ns) in BOX.items():
        for s in range(ns):
            p = init_path(Lx, s)
            if not os.path.exists(p):
                subprocess.run([sys.executable, "make_init.py", "pair", "--L", str(Lx), "--Ly", str(Ly), "--d", str(d), "--jitter", "0.1", "--seed", str(s),
                                "--far", "smectic", "--out", INIT], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
            m = np.load(p)["m"].astype(float); th = np.arctan2(m[1], m[0]); w = lambda a: (a + np.pi) % (2*np.pi) - np.pi
            step = lambda i: w(th[:, (i + 1) % Ly] - th[:, i % Ly])
            dev = lambda i: float(np.abs(w(step(i) - (step(i - 1) + step(i + 1))/2)).max())
            q = [v[2] for v in vortices(m)]; seam = dev(-1); ref = dev(Ly//4)      # ref: same measure away from the boundary and the cores
            ok = sorted(q) == [-1, -1, 1, 1] and seam <= 0.05
            out[os.path.basename(p)] = dict(ok=bool(ok), charges=[int(c) for c in q], seam=round(seam, 5), ref=round(ref, 5)); print(os.path.basename(p), out[os.path.basename(p)])
    json.dump(out, open(CHECK, "w"), indent=1); print("ALL OK" if all(r["ok"] for r in out.values()) else "CHECK FAILED")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(TASK_ORDER)); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default=""); ap.add_argument("--make_init", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--cmds", action="store_true"); a = ap.parse_args()
    if a.make_init: return make_init()
    tasks = a.tasks.split(","); os.makedirs(LOGS, exist_ok=True)
    if a.list:
        J = all_jobs(tasks)
        for t in tasks:
            js = [j for tt, j in J if tt == t]
            # no "x/y done" text while blocked: the restart script counts such lines as unfinished work
            print(f"{t:<10}blocked: needs D1024 in h8_stage2.json" if t == "s1024" and not js else f"{t:<10}{sum(done(j) for j in js)}/{len(js)} done")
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

    def ready(j):
        if "_h8_scale" not in j["tag"]: return os.path.exists(j["init"])
        return os.path.exists(j["init"]) and load(CHECK).get(os.path.basename(j["init"]), {}).get("ok", False)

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
            try:
                if ready(j): ok = execute(j, a.gpu, dev)
                else: log("GAVE UP", stem(j), "initial field missing or not checked ok")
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
