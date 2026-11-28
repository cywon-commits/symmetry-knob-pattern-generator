"""Fig TM1: magnet vs Turing-class coarsening at equal eps (prediction P8)."""
import json, numpy as np
from style import *
A = json.load(open("out/tm.json")) + json.load(open("out/tm_turing.json"))
TT = [s["tt"] for s in A[0]["series"]]
fig = plt.figure(figsize=(10, 6.4))
ax = fig.add_axes([0.07, 0.56, 0.38, 0.38])
for e, a in [(0.1, 1.0), (0.3, 0.7), (1.0, 0.45), (3.0, 0.25)]:
    for m, c, ls in [("magnet", "#257de0", "-"), ("turing", "#666666", "--")]:
        xi = np.mean([[s["xi"] for s in r["series"]] for r in A if r["eps"] == e and r["model"] == m], 0)
        ax.plot(TT, xi, ls, color=c, alpha=a, marker="o", ms=3)
    ax.text(TT[-1] * 1.05, xi[-1], f"ε = {e}", fontsize=8, va="center", color="#666666")
ax.set_xscale("log"); ax.set_xlabel("t̃ = εt"); ax.set_ylabel("ξ / P")
ax.set_title("(a) 방향 상관 길이: 자성체(실선) 대 Turing(점선)", fontsize=9.5, loc="left")
ax.set_xlim(15, 1100)
for j, (m, e, lab) in enumerate([("magnet", 0.3, "자성체 m_z, ε = 0.3"), ("turing", 0.3, "Turing ψ, ε = 0.3"),
                                 ("magnet", 3.0, "자성체 m_z, ε = 3"), ("turing", 3.0, "Turing ψ, ε = 3")]):
    f = np.load(f"out/tm_{m}_e{e}.npy").astype(float)
    f = f[2] if m == "magnet" else f
    axi = fig.add_axes([0.52 + 0.24 * (j % 2), 0.53 - 0.47 * (j // 2), 0.22, 0.42])
    axi.imshow(f[:160, :160], cmap="RdBu_r", interpolation="nearest"); axi.set_xticks([]); axi.set_yticks([])
    axi.set_title(lab, fontsize=9)
ax2 = fig.add_axes([0.07, 0.08, 0.38, 0.36])
eps = sorted(set(r["eps"] for r in A))
for m, c in [("magnet", "#257de0"), ("turing", "#666666")]:
    ax2.plot(eps, [np.mean([r["series"][-1]["rho_half"] for r in A if r["eps"] == e and r["model"] == m]) for e in eps], "o-", color=c, label={"magnet": "자성체", "turing": "Turing"}[m])
ax2.axvline(3, color="#999999", ls=":"); ax2.set_xscale("log"); ax2.set_xlabel("ε"); ax2.set_ylabel("±1/2 회위 / 주기²")
ax2.set_title("(b) t̃ = 640의 반정수 회위 밀도", fontsize=9.5, loc="left"); ax2.legend(frameon=False, fontsize=8)
fig.savefig("out/figTM1_magnet_turing.png", dpi=150)
