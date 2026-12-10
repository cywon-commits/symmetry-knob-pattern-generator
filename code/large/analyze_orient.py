"""Did the stripes melt, or only turn?  m_chi (y component of the mean current) and S_q ((0, +-Q) peak) vanish for a perfectly
ordered helix whose wavevector is not along y.  This script recomputes, from the saved final fields out/large/ph_*.npy, the
rotation-invariant versions: |<J>|/<|J|> and the strongest +-k pair on the Fourier ring with its direction.
  python analyze_orient.py [--tag REGEX] [--summary orient_summary.json]
Rows flagged 'turned' have S_q < 0.5 S_q_max and S_q_max > 0.1, or |m_chi| < 0.5 m_chi_abs and m_chi_abs > 0.1."""
import argparse, glob, json, os, re
import numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../out/large"); P = 16.0; Q = 2*np.pi/P
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=".*"); ap.add_argument("--summary", default="orient_summary.json"); a = ap.parse_args()

def invariants(psi):
    L = psi.shape[0]; k = 2*np.pi*np.fft.fftfreq(L); KX, KY = np.meshgrid(k, k, indexing="ij")
    A, B = psi.real.astype(float), psi.imag.astype(float); Fa, Fb = np.fft.fft2(A), np.fft.fft2(B)
    d = lambda F, K: np.real(np.fft.ifft2(1j*K*F))
    Jx, Jy = A*d(Fb, KX) - B*d(Fa, KX), A*d(Fb, KY) - B*d(Fa, KY); Jabs = np.hypot(Jx, Jy).mean()
    pw = np.abs(Fa)**2; ring = np.abs(np.hypot(KX, KY) - Q) < 0.25*Q; pr = np.where(ring, pw, 0.0); im = pr.argmax()
    peak = (np.abs(KX) < 1e-9) & (np.abs(np.abs(KY) - Q) < 1e-9)
    return dict(m_chi=float(Jy.mean()/Jabs), m_chi_x=float(Jx.mean()/Jabs), m_chi_abs=float(np.hypot(Jx.mean(), Jy.mean())/Jabs),
                S_q=float(pw[peak].sum()/pr.sum()), S_q_max=float(2*pr.ravel()[im]/pr.sum()),
                q_angle_deg=float(np.degrees(np.arctan2(KY.ravel()[im], KX.ravel()[im]) % np.pi)))

if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "ph_L*.npy"))):
        m = re.search(r"ph_L(\d+)_k([\d.]+)_T([\d.]+)_([a-z_]+)_s(\d+)(.*)\.npy$", os.path.basename(f))
        if not m or not re.fullmatch(a.tag, m[6]): continue
        r = dict(L=int(m[1]), kappa=float(m[2]), T=float(m[3]), start=m[4], seed=int(m[5]), tag=m[6], **invariants(np.load(f)))
        r["turned"] = bool((r["S_q_max"] > 0.1 and r["S_q"] < 0.5*r["S_q_max"]) or (r["m_chi_abs"] > 0.1 and abs(r["m_chi"]) < 0.5*r["m_chi_abs"]))
        rows.append(r)
    json.dump(rows, open(os.path.join(OUT, a.summary), "w"), indent=1)
    print(f"{len(rows)} fields, {sum(r['turned'] for r in rows)} turned")
    for r in rows:
        if r["turned"]: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
