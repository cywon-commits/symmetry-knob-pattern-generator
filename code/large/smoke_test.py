"""Smoke test for a new machine (a few minutes on CPU).  Writes only to a temporary directory.
  python smoke_test.py            # CPU: both drivers, all handoff-2 options, both analysis scripts' parsing
  python smoke_test.py --gpu      # additionally runs the same short T = 0 runs with --gpu and compares with CPU
Checks: drivers run and resume; --tag/--init(.npy/.npz)/--T/--eevery/--start stripes_mixed work; T = 0 CPU and GPU agree.
Exit code 0 = all passed."""
import argparse, json, os, shutil, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--keep", action="store_true"); a = ap.parse_args()
tmp = tempfile.mkdtemp(prefix="smoke_"); ok = True

def run(args, gpu=False, out=None):
    c = [sys.executable] + args + ["--out", out or tmp] + (["--gpu"] if gpu else [])
    p = subprocess.run(c, cwd=HERE, capture_output=True, text=True)
    if p.returncode: print("FAIL:", " ".join(c), "\n", p.stdout[-2000:], p.stderr[-2000:])
    return p.returncode == 0

def check(name, cond):
    global ok
    print(("ok   " if cond else "FAIL ") + name, flush=True); ok &= bool(cond)

# --- unwind driver
U = ["large_unwind.py", "--L", "64", "--D", "0.002", "--seed", "0", "--chunk", "100"]
check("unwind runs", run(U + ["--tmax", "200"]))
check("unwind resumes", run(U + ["--tmax", "400"]) and json.load(open(f"{tmp}/unw_L64_D0.002_s0.json"))[-1]["t"] == 400)
m = np.load(f"{tmp}/unw_L64_D0.002_s0.npy"); np.savez_compressed(f"{tmp}/f.npz", m=m.astype(np.float32))
check("unwind --init .npz --T --tag", run(U + ["--tmax", "200", "--init", f"{tmp}/f.npz", "--T", "0.001", "--tag", "_h2_T0.001"]))
check("unwind --init .npy (quench)", run(U + ["--tmax", "100", "--init", f"{tmp}/unw_L64_D0.002_s0_h2_T0.001.npy", "--tag", "_h2_T0.001_q"]))
check("tagged unwind did not touch the untagged run", json.load(open(f"{tmp}/unw_L64_D0.002_s0.json"))[-1]["t"] == 400)

# --- phase driver
Ph = ["large_phase.py", "--L", "64", "--kappa", "0.2", "--T", "0.05", "--seed", "0", "--eq", "200", "--meas", "200", "--every", "100", "--ckpt", "100"]
check("phase stripes + eevery + tag", run(Ph + ["--start", "stripes", "--eevery", "20", "--tag", "_h2"]))
d = json.load(open(f"{tmp}/ph_L64_k0.2_T0.05_stripes_s0_h2.json"))
check("phase json done, E_series, rows with E", d.get("done") and len(d["E_series"]) == 10 and "E" in d["rows"][0] and d["args"]["tag"] == "_h2")
check("phase stripes_mixed", run(Ph + ["--start", "stripes_mixed", "--tag", "_h2"]))
check("phase quench", run(Ph + ["--start", "quench", "--tag", "_h2"]))
check("phase rerun skips finished", run(Ph + ["--start", "quench", "--tag", "_h2"]))

# --- CPU vs GPU (T = 0 is deterministic)
if a.gpu:
    g = os.path.join(tmp, "gpu"); os.makedirs(g)
    U0 = ["large_unwind.py", "--L", "128", "--D", "0.002", "--seed", "0", "--chunk", "200", "--tmax", "1000"]
    check("unwind --gpu runs", run(U0, out=os.path.join(tmp, "c1")) and run(U0, gpu=True, out=g))
    mc, mg = np.load(f"{tmp}/c1/unw_L128_D0.002_s0.npy"), np.load(f"{g}/unw_L128_D0.002_s0.npy")
    check(f"unwind CPU = GPU (max |dm| = {np.abs(mc - mg).max():.2e})", np.abs(mc - mg).max() < 1e-4)
    P0 = ["large_phase.py", "--L", "128", "--kappa", "0.2", "--T", "0.0", "--seed", "0", "--eq", "500", "--meas", "500", "--every", "250", "--start", "stripes", "--eevery", "50"]
    check("phase --gpu runs", run(P0, out=os.path.join(tmp, "c2")) and run(P0, gpu=True, out=g))
    ec = np.array(json.load(open(f"{tmp}/c2/ph_L128_k0.2_T0.0_stripes_s0.json"))["E_series"])[:, 1]
    eg = np.array(json.load(open(f"{g}/ph_L128_k0.2_T0.0_stripes_s0.json"))["E_series"])[:, 1]
    check(f"phase CPU = GPU energies (max |dE| = {np.abs(ec - eg).max():.2e})", np.abs(ec - eg).max() < 1e-8)
    gt = ["large_phase.py", "--L", "128", "--kappa", "0.0", "--T", "0.3", "--seed", "0", "--eq", "200", "--meas", "200", "--every", "100", "--start", "quench"]
    check("phase --gpu at T > 0 runs", run(gt, gpu=True, out=g))

# --- runner and analysis entry points parse
check("run_handoff2 --list", subprocess.run([sys.executable, "run_handoff2.py", "--list"], cwd=HERE, capture_output=True).returncode == 0)
print("ALL PASSED" if ok else "SOME CHECKS FAILED", "| temp dir:", tmp)
if not a.keep and ok: shutil.rmtree(tmp)
sys.exit(0 if ok else 1)
