"""Summarize L1 runs in out/large/unw_*.json (+ final .npy).
Besides the handoff criterion (tau = first E_ring < 3), classify the final state by counting localized ring-energy blobs:
  b2 = blobs with E > 5 (intact b = 2 core, ~7.5-10), b1 = blobs with 1.5 < E <= 5 (split-off b = 1 dislocation, ~3-4).
State: 'intact' (b2 > 0, b1 == 0), 'split' (b1 > 0), 'clean' (no blobs / E < 3).
For D > 0 (spiral plane ~ xy, <m_z^2> < 0.1) the energy classification is replaced by the Burgers count: winding of
atan2(m_y, m_x) on circles r = 16, 20 around each blob -> |b| = 2 intact core, 1 split-off dislocation, 0 non-topological
residue (left after a +/- annihilation).  For D = 0 the plane tilts globally and only the blob energies are used."""
import argparse, json, glob, re, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vec import ring_op
P, K, CAP = 16.0, 0.19, 10.0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")

def blobs(m):
    L = m.shape[-1]; KX, KY = np.meshgrid(2*np.pi*np.fft.fftfreq(L), 2*np.pi*np.fft.rfftfreq(L), indexing="ij")
    Lk = ring_op(KX, KY, P, K, CAP); e = sum(c*np.fft.irfft2(Lk*np.fft.rfft2(c), s=(L, L)) for c in m)/2
    es = ndimage.uniform_filter(e, 9, mode="wrap"); lab, n = ndimage.label(es > 0.1*es.max())
    E = np.array(ndimage.sum(e, lab, range(1, n + 1))) if n else np.zeros(0)
    out = []
    th = np.arctan2(m[1], m[0])
    for i in range(1, n + 1):
        cx, cy = ndimage.center_of_mass(lab == i)
        out.append((round(float(E[i-1]), 2), int(round(np.mean([wind(th, cx, cy, r) for r in (16, 20)])))))
    return sorted(out, reverse=True)

def wind(th, cx, cy, r):
    a = np.linspace(0, 2*np.pi, 400, endpoint=False); L = th.shape[0]
    x = np.round(cx + r*np.cos(a)).astype(int) % L; y = np.round(cy + r*np.sin(a)).astype(int) % L
    d = np.diff(np.r_[th[x, y], th[x[0], y[0]]]); return ((d + np.pi) % (2*np.pi) - np.pi).sum()/(2*np.pi)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="", help="analyse only runs whose name suffix after _s<seed> matches this regex exactly ('' = untagged L1 runs)")
ap.add_argument("--summary", default="L1_summary.json", help="output file name in out/large (never reuse an existing summary name for new data)")
args = ap.parse_args()
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "unw_L*_D*_s*.json"))):
    mm = re.search(r"unw_L(\d+)_D([\d.e-]+?)_s(\d+)(.*)\.json$", os.path.basename(f))
    if not mm or not re.fullmatch(args.tag, mm.group(4)): continue
    L, D, s = int(mm.group(1)), float(mm.group(2)), int(mm.group(3)); tag = mm.group(4)
    log = json.load(open(f)); t = [r["t"] for r in log]; E = np.array([r["E_ring"] for r in log]); tv = np.array([r["tilt_volume"] for r in log])
    k = np.where(E < 3)[0]; tau = t[k[0]] if len(k) else None
    fld = f[:-5] + ".npy"
    if not os.path.exists(fld):   # transferred float32 copy (docs/migration_prev_env.md)
        fld = os.path.join(OUT, "fields", os.path.basename(f)[:-5] + ".npz")
    if not os.path.exists(fld): print("no final field, skipped:", os.path.basename(f)); continue
    load = (lambda p: np.load(p)["m"]) if fld.endswith(".npz") else np.load
    bl = blobs(load(fld).astype(float)) if E[-1] >= 3 else []
    m_last = load(fld); mz2 = float((m_last[2].astype(float)**2).mean()); bl = [x for x in bl if x[0] > 1.5]
    if D > 0 and mz2 < 0.1:   # Burgers count
        nb2 = sum(abs(w) == 2 for _, w in bl); nb1 = sum(abs(w) == 1 for _, w in bl); nb0 = sum(w == 0 for _, w in bl); method = "burgers"
    else:                      # energy only
        nb2 = sum(e > 5 for e, _ in bl); nb1 = sum(e <= 5 for e, _ in bl); nb0 = 0; method = "energy"
    if E[-1] < 3 or nb1 + nb2 == 0: state = "clean" if nb0 == 0 else "annihil"
    elif nb1: state = "split"
    elif nb2 < 4: state = "intact*"   # surviving cores intact, some +/- pairs annihilated
    else: state = "intact"
    # split time: first t where E_ring is within 0.5 of its final plateau (meaningful only if state != intact)
    t_plat = t[int(np.argmax(np.abs(E - E[-1]) < 0.5))]
    rows.append(dict(L=L, D=D, seed=s, tag=tag, t_last=t[-1], tau=tau, E_last=float(E[-1]), tilt_max=float(tv.max()), tilt_last=float(tv[-1]),
                     n_b2=int(nb2), n_b1=int(nb1), n_b0=int(nb0), method=method, mz2_last=mz2, blobs=bl[:10], state=state, t_plateau=t_plat, done=os.path.exists(f[:-5] + ".done")))
rows.sort(key=lambda r: (r["tag"], r["D"], r["L"], r["seed"]))
print(f"{'tag':<14}{'L':<5}{'D':<8}{'s':<3}{'t_last':<9}{'tau':<8}{'E_last':<8}{'n_b2':<5}{'n_b1':<5}{'n_b0':<5}{'state':<9}{'t_plat':<8}{'tilt_max':<9}done")
for r in rows:
    print(f"{r['tag']:<14}{r['L']:<5}{r['D']:<8}{r['seed']:<3}{r['t_last']:<9}{str(r['tau']):<8}{r['E_last']:<8.2f}{r['n_b2']:<5}{r['n_b1']:<5}{r['n_b0']:<5}{r['state']:<9}{r['t_plateau']:<8}{r['tilt_max']:<9.0f}{r['done']}")
json.dump(rows, open(os.path.join(OUT, args.summary), "w"), indent=1)
