"""Direct Burgers-number measurement: phase winding of the helix around a square loop enclosing one initial core site."""
import numpy as np, json
from burgers import *

def loop_winding(a, bcomp, c=(L//4, L//4), h=30):
    x0, x1, y0, y1 = c[0]-h, c[0]+h, c[1]-h, c[1]+h
    path = [(x, y0) for x in range(x0, x1)] + [(x1, y) for y in range(y0, y1)] + [(x, y1) for x in range(x1, x0, -1)] + [(x0, y) for y in range(y1, y0, -1)]
    z = np.array([a[p] + 1j * bcomp[p] for p in path]); z = np.append(z, z[0])
    return float(np.angle(z[1:] / z[:-1]).sum() / (2 * np.pi))

res = {}
rng = np.random.default_rng(0)
for n in (2, 3):
    for b in (1, 2):
        th, _, _ = phase(b); m = np.zeros((n, 1, L, L)); m[0, 0] = np.cos(th); m[1, 0] = np.sin(th)
        m = normalize(m + 1e-3 * rng.standard_normal(m.shape)); w0 = loop_winding(m[0, 0], m[1, 0])
        m = run(m, [0.0] * 30000, period=P, K=K, cap=CAP)
        res[f"ring_n{n}_b{b}"] = (w0, loop_winding(m[0, 0], m[1, 0])); print("ring", n, b, res[f"ring_n{n}_b{b}"], flush=True)
J = 1.0; D = spin.d_of_period(P, J)
for b in (1, 2):
    for sgn in (+1, -1):
        th, gx, gy = phase(b); g = np.hypot(gx, gy)
        S = np.stack([-sgn * gy / g * np.sin(th), sgn * gx / g * np.sin(th), np.cos(th)])
        E0 = -0.5 * (S * spin.eff_field(S, J, D, 0.0)).sum()
        if sgn == 1: best = (E0, S)
        elif E0 < best[0]: best = (E0, S)
    S = best[1] + 1e-3 * rng.standard_normal(best[1].shape); S /= np.sqrt((S * S).sum(0))
    w0 = loop_winding(S[2], S[1]); S = spin.langevin(S, [0.0] * 40000, J, D, 0.0, 0.1, rng)
    res[f"dmi_b{b}"] = (w0, loop_winding(S[2], S[1])); print("dmi", b, res[f"dmi_b{b}"], flush=True)
json.dump(res, open("out/burgers_loop.json", "w"))
