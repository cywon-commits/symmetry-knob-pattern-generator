"""Job queue for docs/handoff_large2.md (portable: CPU or GPU, Linux or macOS).  Restartable: re-run the same command.

Every handoff-2 run carries the tag _h2 (phase runs) or _h2... (unwind runs), so it never collides with the earlier
L1/L2/L3 outputs of the same parameters (those would otherwise be skipped as "already done" or overwritten).

Tasks (section numbers of handoff_large2.md; run order = the handoff's priority):
  fo     sec 1  kappa = 0 first-order test             L 256/512, T 0.474-0.480, stripes+quench, seed 0
  fo1    sec 1  same, seed 1                           (do after fo; the handoff asks seed 1 only near the boundary,
                                                        use --T_only to restrict)
  fo1024 sec 1  L = 1024, seed 0                       (only if resources allow: GPU recommended)
  frozen sec 5  D = 0 frozen b = 1 + noise             L 224/320, seeds 0/1, T 0.0005-0.005, D 0 and control D 0.002;
                                                        noise run then T = 0 quench (dependency handled here)
  ti     sec 3  chirality T_I equilibrium              kappa 0.1/0.2, L 128/256/512, seeds 0/1, stripes + stripes_mixed
  seeds  sec 2  seed repeats                           kappa 0.1/0.2/0.3, L 256/512, seeds 1/2, stripes
  split  sec 4  b = 2 split threshold                  D 0.0011-0.0014, L 224-384, seeds 0-2

Usage:
  python run_handoff2.py --list                                   # show all jobs and their state
  python run_handoff2.py --tasks fo,frozen,ti,seeds,split --nproc 8
  python run_handoff2.py --tasks fo --gpu --nproc 4               # several processes may share one GPU
  python run_handoff2.py --tasks fo --gpu --devices 0,1 --nproc 8 # spread processes over GPUs (CUDA_VISIBLE_DEVICES)
Logs: out/large/logs/<stem>.log.  Finished runs: phase json has "done": true; unwind runs get <stem>.done.

Init fields for task 'frozen' (final L1 fields unw_L{L}_D{D}_s{s}): searched in this order
  out/large/fields/unw_L{L}_D{D}_s{s}.npz   (transferred from the previous machine, float32, key m)
  out/large/unw_L{L}_D{D}_s{s}.npy          (if this is the previous machine)
  otherwise regenerated as unw_L{L}_D{D}_s{s}_regen (same command as L1: tmax 2e6, chunk 1e4, plateau 2e5)."""
import argparse, itertools, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, "../../out/large"))
LOGS = os.path.join(OUT, "logs"); FIELDS = os.path.join(OUT, "fields")
TASK_ORDER = ("fo", "frozen", "ti", "fo1", "seeds", "split", "fo1024")

# ---------------------------------------------------------------- job definitions
def phase(L, k, T, start, seed, eq, meas, every, eevery=0):
    return dict(kind="phase", L=L, kappa=k, T=T, start=start, seed=seed, eq=eq, meas=meas, every=every, eevery=eevery, tag="_h2", after=None)

def unwind(L, D, seed, tag, tmax, chunk=10000, T=0.0, init="", plateau=0, after=None):
    return dict(kind="unwind", L=L, D=D, seed=seed, tag=tag, tmax=tmax, chunk=chunk, T=T, init=init, plateau=plateau, after=after)

T_FO = (0.474, 0.475, 0.476, 0.477, 0.478, 0.479, 0.48)
def jobs_fo(Ls=(256, 512), seeds=(0,), Ts=T_FO):
    return [phase(L, 0.0, T, st, s, 400000, 800000, 4000, 100) for L in Ls for s in seeds for T in Ts for st in ("stripes", "quench")]

TI = {0.1: (0.33, 0.34, 0.345, 0.35, 0.355, 0.36), 0.2: (0.078, 0.082, 0.084, 0.086, 0.088, 0.092)}
def jobs_ti():
    return [phase(L, k, T, st, s, 800000, 400000, 2000) for L in (128, 256, 512) for s in (0, 1)
            for k, Ts in TI.items() for T in Ts for st in ("stripes", "stripes_mixed")]

SEEDS = {0.1: (0.52, 0.567, 0.61, 0.617, 0.625), 0.2: (0.72, 0.75, 0.785, 0.791, 0.80), 0.3: (0.846, 0.908, 0.965, 0.971, 0.98)}
def jobs_seeds():   # "existing settings" of the L2/L3 runs: eq 2e5, meas 2e5, every 2000
    return [phase(L, k, T, "stripes", s, 200000, 200000, 2000) for L in (256, 512) for s in (1, 2) for k, Ts in SEEDS.items() for T in Ts]

def jobs_split():
    return [unwind(L, D, s, "_h2", 2000000, plateau=200000) for D in (0.0011, 0.0012, 0.0013, 0.0014)
            for L in (384, 320, 256, 224) for s in (0, 1, 2)]

def init_field(L, D, s):
    """path of the final L1 field, or None (then a _regen job is scheduled)."""
    for p in (os.path.join(FIELDS, f"unw_L{L}_D{D}_s{s}.npz"), os.path.join(OUT, f"unw_L{L}_D{D}_s{s}.npy")):
        if os.path.exists(p) and (not p.endswith(".npy") or os.path.exists(p[:-4] + ".done")): return p
    return None

def jobs_frozen():
    J = []
    for L, s, D in itertools.product((224, 320), (0, 1), (0.0, 0.002)):
        src = init_field(L, D, s); pre = None
        if src is None:   # regenerate the L1 final state under a new name
            pre = unwind(L, D, s, "_regen", 2000000, plateau=200000); J.append(pre)
            src = os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_regen.npy")
        for T in (0.0005, 0.001, 0.002, 0.005):
            noisy = unwind(L, D, s, f"_h2_T{T}", 500000, T=T, init=src, after=pre)
            quench = unwind(L, D, s, f"_h2_T{T}_q", 20000, T=0.0, init=os.path.join(OUT, f"unw_L{L}_D{D}_s{s}_h2_T{T}.npy"), after=noisy)
            J += [noisy, quench]
    return J

def all_jobs(T_only=None):
    fo_T = tuple(T_only) if T_only else T_FO
    return dict(fo=jobs_fo(), fo1=jobs_fo(seeds=(1,), Ts=fo_T), fo1024=jobs_fo(Ls=(1024,)), frozen=jobs_frozen(),
                ti=jobs_ti(), seeds=jobs_seeds(), split=jobs_split())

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
    else:
        c = ["large_unwind.py", "--L", j["L"], "--D", j["D"], "--seed", j["seed"], "--tmax", j["tmax"], "--chunk", j["chunk"],
             "--tag", j["tag"], "--out", OUT]
        if j["T"]: c += ["--T", j["T"]]
        if j["init"]: c += ["--init", j["init"]]
        if j["plateau"]: c += ["--plateau", j["plateau"]]
    if gpu: c.append("--gpu")
    return [sys.executable] + [str(x) for x in c]

def run(j, gpu, device):
    if done(j): return True
    if j["after"] is not None:   # dependency (frozen task): wait until the predecessor finished
        while not done(j["after"]): time.sleep(30)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"), OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS", "1"))
    if device is not None: env["CUDA_VISIBLE_DEVICES"] = str(device)
    for attempt in range(3):
        with open(os.path.join(LOGS, stem(j) + ".log"), "a") as fh:
            rc = subprocess.run(cmd(j, gpu), cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0: break
        print(time.strftime("%F %T"), "FAILED rc", rc, stem(j), "attempt", attempt, flush=True)
    if rc == 0 and j["kind"] == "unwind": open(os.path.join(OUT, stem(j) + ".done"), "w").close()
    print(time.strftime("%F %T"), "finished" if rc == 0 else "GAVE UP", stem(j), flush=True)
    return rc == 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(t for t in TASK_ORDER if t not in ("fo1024",)))
    ap.add_argument("--nproc", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--devices", default="", help="comma list of GPU ids, round-robin")
    ap.add_argument("--T_only", default="", help="comma list of temperatures for fo1 (seed-1 boundary repeats)")
    ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    J = all_jobs([float(x) for x in a.T_only.split(",")] if a.T_only else None)
    tasks = [t for t in TASK_ORDER if t in a.tasks.split(",")]
    queue = [j for t in tasks for j in J[t]]
    if a.list:
        for t in tasks:
            n = len(J[t]); d = sum(done(j) for j in J[t]); print(f"{t:<8}{d}/{n} done")
            for j in J[t]: print("   ", "x" if done(j) else " ", stem(j), "(after " + stem(j["after"]) + ")" if j["after"] else "")
        return
    # dependents last inside the queue so their predecessors get workers first (avoids all workers waiting)
    queue = [j for j in queue if j["after"] is None] + [j for j in queue if j["after"] is not None]
    todo = [j for j in queue if not done(j)]
    devs = [d for d in a.devices.split(",") if d] or [None]
    print(time.strftime("%F %T"), f"{len(todo)}/{len(queue)} jobs to run, tasks {tasks}, nproc {a.nproc}, gpu {a.gpu}", flush=True)
    with ThreadPoolExecutor(a.nproc) as ex:
        list(ex.map(lambda ij: run(ij[1], a.gpu, devs[ij[0] % len(devs)]), enumerate(todo)))
    print(time.strftime("%F %T"), "queue complete", flush=True)

if __name__ == "__main__":
    main()
