"""Show paired resident VRAM measurements and the verified model-weight floor."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator
import numpy as np
from paper_data import DATA

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
SOURCE = DATA / "paired_memory.csv"
rows = [r for r in csv.DictReader(SOURCE.open()) if float(r["percentage"]) == 1]
rows.sort(key=lambda r: int(r["n_outer_train"]))
assert len(rows) == len({r["task_id"] for r in rows}) == 38
x = np.array([int(r["n_outer_train"]) for r in rows], dtype=float)
full = np.array([float(r["full_gb"]) for r in rows])
pics = np.array([float(r["pics_gb"]) for r in rows])
assert np.all(x > 0) and np.all(full > 0) and np.all(pics > 0)
BLUE, GRAY = "#174c80", "#555b61"
plt.rcParams.update({"font.family": "serif", "font.size": 12,
                     "axes.labelsize": 12, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12,
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 3.85))
ax.scatter(x, full, s=32, color=GRAY, zorder=3)
ax.scatter(x, pics, s=36, marker="^", color=BLUE, zorder=3)
ax.vlines(x, pics, full, color="#aaaaaa", linewidth=0.4, zorder=1)
# Identical model weight allocation in all full and reduced measurements.
weights_gb = 212632580 / 1e9
ax.axhline(weights_gb, color="#888888", linestyle="--", linewidth=1.4, zorder=2)
reduction = 100 * (full[-1] - pics[-1]) / full[-1]
assert np.isclose(reduction, float(rows[-1]["saving_pct"]))
ax.annotate("", xy=(x[-1], full[-1]), xytext=(x[-1], pics[-1]),
            arrowprops={"arrowstyle": "<->", "color": "#111827", "lw": 1.5,
                        "shrinkA": 6, "shrinkB": 6}, zorder=4)
ax.text(x[-1] * 1.075, (full[-1] + pics[-1]) / 2, f"{reduction:.1f}% VRAM reduction",
        rotation=90, va="center", ha="center", fontsize=12, color="#111827",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
ax.set_xlim(0, x.max() * 1.15)
ax.set_ylim(0, max(full.max(), pics.max()) * 1.08)
ax.xaxis.set_major_locator(FixedLocator([0, 50000, 100000]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:,.0f}"))
ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 3]))
ax.set_xlabel(r"Training instances ($N_{\mathrm{train}}$)", labelpad=8)
ax.set_ylabel("Resident VRAM (GB)", labelpad=8)
ax.grid(color="#dddddd", linewidth=0.7)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
handles = [Line2D([], [], color=GRAY, linestyle="none", marker="o", markersize=5.7,
                  linewidth=1.8, label="Full training\ncontext"),
           Line2D([], [], color=BLUE, linestyle="none", marker="^", markersize=6,
                  linewidth=1.8, label="PICS 1%"),
           Line2D([], [], color="#888888", linestyle="--", linewidth=1.4,
                  label=f"Model weights\n{weights_gb:.3f} GB".replace("Model weights", "Model\nweights"))]
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
          ncol=1, frameon=False, handlelength=1.6, handletextpad=0.6,
          borderaxespad=0, labelspacing=1.0)
fig.subplots_adjust(left=0.11, right=0.76, bottom=0.18, top=0.96)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for artist in (ax.xaxis.label, ax.yaxis.label, ax.get_legend()):
    bounds = artist.get_window_extent(renderer)
    assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max), artist
fig.savefig(args.output, metadata={"CreationDate": None})
plt.close(fig)
