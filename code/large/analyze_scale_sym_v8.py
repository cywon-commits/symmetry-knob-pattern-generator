"""Handoff 8, supplement to analyze_scale_v8.py (same runs, CPU only):
  dv      theta-vortex distance of the two b = 1 of a core (half box, +- pairs closer than 9.5 removed, only if exactly two of the own sign
          and none of the other are left).  Needed because in the 256 box a core is a single energy blob, so db is undefined.
  sym     are two seeds the same state up to symmetry?  Final m_z^2 maps compared after the best translation, for the four reflections
          (x -> -x, y -> -y); m_z^2 does not see the global in-plane rotation nor m_z -> -m_z.
          value = rms difference / rms of the deviation from the mean (0 = same, ~ 1.4 = unrelated).
Writes out/large/<--summary> (refuses to overwrite).
Usage (code/large):  python analyze_scale_sym_v8.py --boxes 256,576 --summary scale_v8_stage1_sym.json [--nproc 6]"""
import argparse, glob, itertools, json, os, re
import numpy as np
from multiprocessing import Pool
from analyze_pair_v7 import OUT, PAIR, centers, dist, find, load, mi, strip_pairs, vortices

def dv(job):
    p, Lx, Ly = job; box = (Lx, Ly); v = strip_pairs(vortices(load(p)), box, PAIR); o = []
    for _, s, c0 in centers(box):
        h = [q for q in v if abs(mi(q[0] - c0[0], Lx)) < Lx/4]; o.append(round(dist(h[0], h[1], box), 1) if len(h) == 2 and h[0][2] == h[1][2] == s else None)
    return o

def sym(job):
    key, pa, pb = job; A, B = (load(p)[2]**2 for p in (pa, pb)); A = A - A.mean(); B = B - B.mean(); FA = np.fft.rfft2(A); best = 9
    for fx, fy in itertools.product((1, -1), (1, -1)):
        c = np.fft.irfft2(FA*np.conj(np.fft.rfft2(B[::fx, ::fy])), s=A.shape).max()
        best = min(best, float(np.sqrt(max((A*A).sum() + (B*B).sum() - 2*c, 0)/np.sqrt((A*A).sum()*(B*B).sum()))))
    return key, round(best, 3)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--boxes", default="256,576"); ap.add_argument("--summary", required=True)
    ap.add_argument("--nproc", type=int, default=6); a = ap.parse_args(); dst = os.path.join(OUT, a.summary); assert not os.path.exists(dst), dst
    J = [j for j in find("unw_L*_h8_scale_Ly*.done", r"unw_L(?P<Lx>\d+)_D(?P<D>[\d.e-]+)_s(?P<s>\d+)(?P<tag>_h8_scale)_Ly(?P<Ly>\d+)\.done$") if str(j[0]) in a.boxes.split(",")]
    T = lambda p: int(re.search(r"_snap(\d+)\.npz$", p).group(1)); F, S = [], []
    for j in J: F += [((j[0], j[2], j[3], T(p)), (p, j[0], j[1])) for p in sorted(glob.glob(j[5] + "_snap*.npz"), key=T)]
    for x, y in itertools.combinations(J, 2):
        if x[0] == y[0] and x[2] == y[2]: S.append(((x[0], x[2], f"{x[3]}-{y[3]}"), x[5] + ".npy", y[5] + ".npy"))
    with Pool(a.nproc) as pool: d = pool.map(dv, [f[1] for f in F], chunksize=8); s = pool.map(sym, S, chunksize=2)
    out = dict(dv=[dict(Lx=k[0], D=k[1], seed=k[2], t=k[3], dv=q) for (k, _), q in zip(F, d)], sym=[dict(Lx=k[0], D=k[1], pair=k[2], rel_diff=q) for k, q in s])
    for (Lx, D), g in itertools.groupby(out["sym"], key=lambda q: (q["Lx"], q["D"])): print(Lx, D, round(D*Lx*Lx), {q["pair"]: q["rel_diff"] for q in g})
    json.dump(out, open(dst, "w"), indent=0); print("wrote", dst)
