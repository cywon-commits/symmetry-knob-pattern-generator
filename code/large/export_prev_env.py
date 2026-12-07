"""Run ONCE on the previous machine (the one that did handoff 1) before moving to a new machine.  See docs/migration_prev_env.md.
Writes only new files:
  out/large/prev_env.json          machine, software, BLAS, git state, local-only files, handoff-2 run inventory
  out/large/timing_prev_env.json   measured seconds per 1000 steps per (driver, L) from the run logs
  out/large/fields/*.npz           final L1 fields needed by handoff 2 section 5 (float32, key m) + manifest.json
and with --adopt renames handoff-2 runs started under the old naming to the _h2 naming (new names only; never overwrites).
  python export_prev_env.py --dry-run          # show what would be done
  python export_prev_env.py --adopt            # do it
  python export_prev_env.py --adopt --all-fields   # also pack the remaining L1 fields (about 60 MB) if wanted"""
import argparse, glob, hashlib, io, json, os, platform, re, shutil, subprocess, sys, contextlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "../..")); OUT = os.path.join(ROOT, "out/large")
ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--adopt", action="store_true")
ap.add_argument("--all-fields", action="store_true"); a = ap.parse_args()
sh = lambda c: subprocess.run(c, shell=True, cwd=ROOT, capture_output=True, text=True).stdout.strip()

# ---------------- machine and software
info = dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(), cpu_count=os.cpu_count(),
            python=sys.version, numpy=np.__version__)
try: import scipy; info["scipy"] = scipy.__version__
except ImportError: pass
for c in ("sysctl -n machdep.cpu.brand_string", "sysctl -n hw.memsize", "lscpu | head -20", "free -g", "nvidia-smi -L", "sw_vers", "uname -a"):
    v = sh(c + " 2>/dev/null")
    if v: info[c] = v
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try: np.show_config()
    except Exception as e: print(e)
info["numpy_config"] = buf.getvalue()[-4000:]
info["pip_freeze"] = sh(f"{sys.executable} -m pip freeze 2>/dev/null").splitlines()

# ---------------- git state and local-only files
info["git_head"] = sh("git rev-parse HEAD"); info["git_status"] = sh("git status --porcelain").splitlines()
info["git_unpushed"] = sh("git log --oneline @{u}..HEAD 2>/dev/null").splitlines()
info["git_stash"] = sh("git stash list").splitlines()
info["untracked_code_docs"] = [l for l in sh("git ls-files --others --exclude-standard code docs").splitlines()]
ign = sh("git ls-files --others --ignored --exclude-standard out").splitlines()
by_kind = {}
for f in ign:
    k = ("logs" if "/logs/" in f else "ckpt" if "_ckpt" in f else os.path.splitext(f)[1] or "other")
    s = os.path.getsize(os.path.join(ROOT, f)) if os.path.exists(os.path.join(ROOT, f)) else 0
    e = by_kind.setdefault(k, [0, 0]); e[0] += 1; e[1] += s
info["local_only_out_files"] = {k: dict(n=n, MB=round(s/2**20, 1)) for k, (n, s) in by_kind.items()}

# ---------------- timing from logs
timing = {}
for f in glob.glob(os.path.join(OUT, "unw_L*_D*_s*.json")):
    L = int(re.search(r"unw_L(\d+)_", f).group(1))
    try: R = json.load(open(f))
    except ValueError: continue
    for r0, r1 in zip(R, R[1:]):
        dw, dt = r1["wall"] - r0["wall"], r1["t"] - r0["t"]
        if dw > 0 and dt > 0: timing.setdefault(("unwind", L), []).append(dw/dt*1000)
for f in glob.glob(os.path.join(OUT, "logs", "ph_L*.log")):
    L = int(re.search(r"ph_L(\d+)_", f).group(1)); prev = None
    for line in open(f, errors="ignore"):
        m = re.match(r"(\d+) \{.*wall=(\d+)s", line)
        if not m: prev = None; continue
        it, w = int(m[1]), int(m[2])
        if prev and it > prev[0] and w > prev[1]: timing.setdefault(("phase", L), []).append((w - prev[1])/(it - prev[0])*1000)
        prev = (it, w)
tim = {f"{k}_L{L}": dict(n=len(v), median_s_per_1k=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
       for (k, L), v in sorted(timing.items())}
tim["_note"] = "wall time per 1000 steps while the queue ran NPROC processes concurrently (see run_L1_queue.sh / run_L23_pipeline.py --nproc); phase includes measurements"

# ---------------- handoff-2 inventory and adoption (old naming -> _h2)
def phase_is_h2(args):
    k, T, L, st = args["kappa"], args["T"], args["L"], args["start"]
    if args.get("eevery") or st == "stripes_mixed": return True
    if k == 0.0 and args["eq"] == 400000 and args["meas"] == 800000: return True
    if args["eq"] == 800000 and args["meas"] == 400000: return True
    if k in (0.1, 0.2, 0.3) and L in (256, 512) and args["seed"] in (1, 2) and st == "stripes": return True   # seed repeats
    return False
renames = []
for f in glob.glob(os.path.join(OUT, "ph_L*.json")):
    stem = f[:-5]
    if stem.endswith("_h2") or "_ckpt" in stem: continue
    try: args = json.load(open(f))["args"]
    except (ValueError, KeyError): continue
    if phase_is_h2(args): renames.append((stem, stem + "_h2"))
for f in glob.glob(os.path.join(OUT, "unw_L*_D*_s*.json")):
    m = re.search(r"(unw_L\d+_D([\d.e-]+?)_s\d+)(.*)\.json$", f); base, D, tag = os.path.join(OUT, m[1]), float(m[2]), m[3]
    if tag.startswith("_h2") or tag == "_regen": continue
    if tag == "" and D in (0.0011, 0.0012, 0.0013, 0.0014): renames.append((base, base + "_h2"))
    elif re.fullmatch(r"_T[\d.e-]+(_q)?", tag): renames.append((base + tag, base + "_h2" + tag))
inv = []
for old, new in renames:
    files = [p for p in glob.glob(glob.escape(old) + "*") if re.fullmatch(re.escape(old) + r"(\.json|\.npy|\.done|_ckpt\.npz)", p)]
    files += [p for p in glob.glob(os.path.join(OUT, "logs", glob.escape(os.path.basename(old)) + ".log"))]
    try: d = json.load(open(old + ".json")); done = (d.get("done") if isinstance(d, dict) else os.path.exists(old + ".done"))
    except ValueError: done = False
    inv.append(dict(old=os.path.basename(old), new=os.path.basename(new), done=bool(done), files=[os.path.basename(p) for p in files]))
    if a.adopt and not a.dry_run:
        for p in files:
            q = p.replace(os.path.basename(old), os.path.basename(new), 1)
            if os.path.exists(q): print("exists, not renamed:", q); continue
            os.rename(p, q)
info["handoff2_runs_found"] = inv

# ---------------- fields for handoff 2 section 5
need = [(L, D, s) for L in (224, 320) for s in (0, 1) for D in (0.0, 0.002)]
if a.all_fields:
    need += [tuple(int(x) if i != 1 else float(x) for i, x in enumerate(re.search(r"unw_L(\d+)_D([\d.e-]+?)_s(\d+)\.npy$", p).groups()))
             for p in glob.glob(os.path.join(OUT, "unw_L*_D*_s*.npy")) if re.search(r"_s\d+\.npy$", p)]
man, missing = {}, []
os.makedirs(os.path.join(OUT, "fields"), exist_ok=True)
for L, D, s in sorted(set(need)):
    src = os.path.join(OUT, f"unw_L{L}_D{D}_s{s}.npy"); dst = os.path.join(OUT, "fields", f"unw_L{L}_D{D}_s{s}.npz")
    if not os.path.exists(src): missing.append(os.path.basename(src)); continue
    m = np.load(src); log = json.load(open(src[:-4] + ".json"))
    man[os.path.basename(dst)] = dict(L=L, D=D, seed=s, t_last=log[-1]["t"], E_ring_last=log[-1]["E_ring"], done=os.path.exists(src[:-4] + ".done"),
                                     sha256_src=hashlib.sha256(open(src, "rb").read()).hexdigest())
    if not a.dry_run and not os.path.exists(dst): np.savez_compressed(dst, m=m.astype(np.float32))
info["fields_packed"] = sorted(man); info["fields_missing"] = missing

# ---------------- write
def wnew(p, obj):
    if os.path.exists(p): p = p.replace(".json", "_2.json")
    json.dump(obj, open(p, "w"), indent=1); print("wrote", os.path.relpath(p, ROOT))
if a.dry_run:
    print(json.dumps({k: v for k, v in info.items() if k not in ("numpy_config", "pip_freeze")}, indent=1)); print(json.dumps(tim, indent=1))
else:
    wnew(os.path.join(OUT, "prev_env.json"), info); wnew(os.path.join(OUT, "timing_prev_env.json"), tim)
    if man: wnew(os.path.join(OUT, "fields", "manifest.json"), man)
    tot = sum(os.path.getsize(p) for p in glob.glob(os.path.join(OUT, "fields", "*.npz")))
    print(f"fields: {len(man)} packed ({tot/2**20:.1f} MB), missing {missing}")
    print(f"handoff-2 runs found: {len(inv)} ({sum(r['done'] for r in inv)} finished)" + (", renamed to _h2" if a.adopt else " (use --adopt to rename)"))
