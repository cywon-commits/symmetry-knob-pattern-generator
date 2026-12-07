"""Summarize L2+L3 runs (out/large/ph_*.json): measurement-window averages per (L, kappa, T, start, seed).
Binder cumulant of the chirality order: U = 1 - <m^4>/(3 <m^2>^2) over the measurement samples (stripes start only).
eta2/eta1 are averaged over samples where defined (L >= 256; for L = 128 the fit window [2P, L/4] is empty)."""
import argparse, json, glob, os, re, sys
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large")

def summarize(f):
    d = json.load(open(f)); a = d["args"]; R = d["rows"]
    mt = re.search(r"_s\d+(.*)\.json$", os.path.basename(f)); tag = mt.group(1) if mt else ""   # tag from the file name (renamed runs too)
    if not R: return None
    m = np.array([r["m_chi"] for r in R]); g = lambda k: float(np.nanmean([r[k] for r in R])) if any(np.isfinite(r[k]) for r in R) else None
    m2, m4 = float((m**2).mean()), float((m**4).mean())
    return dict(L=a["L"], kappa=a["kappa"], T=a["T"], start=a["start"], seed=a["seed"], tag=tag, eq=a["eq"], meas=a["meas"], n=len(R), done=bool(d.get("done")),
                m_chi=float(m.mean()), m_abs=float(np.abs(m).mean()), m2=m2, m4=m4, binder=1 - m4/(3*m2**2) if m2 > 0 else None,
                S_q=g("S_q"), n_half=g("n_half"), n_one=g("n_one"), eta2=g("eta2"), eta1=g("eta1"))

def table(rows, fh=sys.stdout):
    print(f"{'L':<5}{'kappa':<7}{'T':<8}{'start':<9}{'n':<5}{'m_abs':<7}{'U':<7}{'S_q':<7}{'n_half':<8}{'n_one':<7}{'eta2':<7}{'eta1':<7}", file=fh)
    f = lambda v, w=7, p=3: (f"{v:<{w}.{p}f}" if isinstance(v, float) else f"{'-':<{w}}")
    for r in rows:
        print(f"{r['L']:<5}{r['kappa']:<7}{r['T']:<8}{r['start']:<9}{r['n']:<5}{f(r['m_abs'])}{f(r['binder'])}{f(r['S_q'])}"
              f"{f(r['n_half'], 8, 1)}{f(r['n_one'], 7, 1)}{f(r['eta2'])}{f(r['eta1'])}", file=fh)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="regex the run tag must fully match ('' = untagged earlier runs, '_h2' = handoff 2)")
    ap.add_argument("--summary", default="L23_summary.json", help="output name in out/large; use a new name for new data")
    A = ap.parse_args()
    rows = [s for s in (summarize(f) for f in glob.glob(os.path.join(OUT, "ph_*.json")) if not f.endswith(".tmp")) if s and re.fullmatch(A.tag, s["tag"])]
    rows.sort(key=lambda r: (r["kappa"], r["start"], r["L"], r["T"], r["seed"]))
    json.dump(rows, open(os.path.join(OUT, A.summary), "w"), indent=1)
    table(rows)
