import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for f in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc"):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
    "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.titlesize": 10.5,
    "axes.titleweight": "regular", "legend.frameon": False, "figure.facecolor": "white",
    "savefig.dpi": 150, "lines.linewidth": 2, "lines.markersize": 6,
})
BLUES = {3: ["#6aabf1", "#257de0", "#0f4a96"], 4: ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"],
         5: ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]}
INK = "#191919"; SUB = "#666666"
def show(ax, img, title=None, vmax=None):
    vmax = vmax or abs(img).max()
    ax.imshow(img.T, cmap="gray", vmin=-vmax, vmax=vmax, interpolation="nearest", origin="lower")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=9.5, color=INK, pad=3)
