"""Summarize L2+L3 runs (out/large/ph_*.json): measurement-window averages per (L, kappa, T, start, seed).
Binder cumulant of the chirality order: U = 1 - <m^4>/(3 <m^2>^2) over the measurement samples (stripes start only).
eta2/eta1 are averaged over samples where defined (L >= 256; for L = 128 the fit window [2P, L/4] is empty).

Rotation-invariant columns (rows that carry m_chi_x, m_chi_abs, S_q_max, q_angle; n_inv = number of such rows):
  S_q_max    strongest +-k pair on the Fourier ring;  q_dir (deg, mod 180) and q_R = |<exp(2i q_angle)>|: its mean direction
             and how steady it is over the measurement window (1 = fixed direction, 0 = wandering)
  m_vec      <|<J>|/<|J|>>: magnitude of the mean-current vector.  AUXILIARY: a magnitude is positive and its fourth-order
             ratio is not the Ising Binder cumulant; binder_vec = 1 - <|m|^4>/(2 <|m|^2>^2) (two-component normalisation,
             0 disordered, 1/2 ordered) is listed only for reference and must not be compared with Ising crossing values
  m_par      mean current projected on the strongest-peak direction, m_x cos(q) + m_y sin(q): the signed chirality along
             the actual stripe normal.  binder_par = 1 - <m_par^4>/(3 <m_par^2>^2) is the Ising Binder cumulant to use;
             it equals the old one when the stripes stay along y.  Trust it only where S_q_max is not small (a direction exists)."""
import argparse, json, glob, os, re, sys
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")

def summarize(f):
    d = json.load(open(f)); a = d["args"]; R = d["rows"]
    mt = re.search(r"_s\d+(.*)\.json$", os.path.basename(f)); tag = mt.group(1) if mt else ""   # tag from the file name (renamed runs too)
    if not R: return None
    m = np.array([r["m_chi"] for r in R]); g = lambda k: float(np.nanmean([r[k] for r in R])) if any(np.isfinite(r[k]) for r in R) else None
    m2, m4 = float((m**2).mean()), float((m**4).mean())
    inv = dict(n_inv=0)
    Ri = [r for r in R if "S_q_max" in r]
    if Ri:
        mx, my = np.array([r["m_chi_x"] for r in Ri]), np.array([r["m_chi"] for r in Ri]); q = np.array([r["q_angle"] for r in Ri])
        mv = np.hypot(mx, my); mp = mx*np.cos(q) + my*np.sin(q); z = np.exp(2j*q).mean()
        v2, v4, p2, p4 = float((mv**2).mean()), float((mv**4).mean()), float((mp**2).mean()), float((mp**4).mean())
        inv = dict(n_inv=len(Ri), S_q_max=float(np.mean([r["S_q_max"] for r in Ri])), q_dir=float(np.degrees(np.angle(z)/2) % 180), q_R=float(abs(z)),
                   m_vec=float(mv.mean()), binder_vec=(1 - v4/(2*v2**2) if v2 > 0 else None),
                   m_par_abs=float(np.abs(mp).mean()), binder_par=(1 - p4/(3*p2**2) if p2 > 0 else None))
    return dict(L=a["L"], kappa=a["kappa"], T=a["T"], start=a["start"], seed=a["seed"], tag=tag, eq=a["eq"], meas=a["meas"], dt=a.get("dt"), n=len(R), done=bool(d.get("done")),
                m_chi=float(m.mean()), m_abs=float(np.abs(m).mean()), m2=m2, m4=m4, binder=1 - m4/(3*m2**2) if m2 > 0 else None,
                S_q=g("S_q"), n_half=g("n_half"), n_one=g("n_one"), eta2=g("eta2"), eta1=g("eta1"), E=(g("E") if "E" in R[0] else None), **inv)

def table(rows, fh=sys.stdout):
    print(f"{'L':<5}{'kappa':<7}{'T':<8}{'start':<14}{'n':<5}{'m_abs':<7}{'U':<7}{'S_q':<7}| {'m_par':<7}{'U_par':<7}{'m_vec':<7}{'S_max':<7}{'q_dir':<7}{'q_R':<6}| {'n_half':<8}{'n_one':<7}{'eta2':<7}{'eta1':<7}", file=fh)
    f = lambda v, w=7, p=3: (f"{v:<{w}.{p}f}" if isinstance(v, float) else f"{'-':<{w}}")
    for r in rows:
        print(f"{r['L']:<5}{r['kappa']:<7}{r['T']:<8}{r['start']:<14}{r['n']:<5}{f(r['m_abs'])}{f(r['binder'])}{f(r['S_q'])}| "
              f"{f(r.get('m_par_abs'))}{f(r.get('binder_par'))}{f(r.get('m_vec'))}{f(r.get('S_q_max'))}{f(r.get('q_dir'), 7, 1)}{f(r.get('q_R'), 6, 2)}| "
              f"{f(r['n_half'], 8, 1)}{f(r['n_one'], 7, 1)}{f(r['eta2'])}{f(r['eta1'])}", file=fh)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="regex the run tag must fully match ('' = untagged earlier runs, '_h2' = handoff 2)")
    ap.add_argument("--summary", default="L23_summary.json", help="output name in out/large; use a new name for new data")
    ap.add_argument("--out", default=OUT, help="directory with the ph_*.json files (default out/large)")
    A = ap.parse_args(); OUT = A.out
    rows = [s for s in (summarize(f) for f in glob.glob(os.path.join(OUT, "ph_*.json")) if not f.endswith(".tmp")) if s and re.fullmatch(A.tag, s["tag"])]
    rows.sort(key=lambda r: (r["kappa"], r["start"], r["L"], r["T"], r["seed"]))
    json.dump(rows, open(os.path.join(OUT, A.summary), "w"), indent=1)
    table(rows)
