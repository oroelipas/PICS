"""Plot mean AUC recovery across datasets."""

import argparse
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from paper_data import plotting_data


BUDGETS = (1, 2, 4, 8)
RECOVERY_YLIM = (84.5, 100.5)
RECOVERY_YTICKS = (85, 90, 95, 100)
FULL = "full_context (100%)"
CURVES = (
    ("SFLSDE-KD (OOF 5-fold)", "PICS (ours)", "#174c80", "o", 2.2, 10),
    ("ICD-CE (train CE / val AUC)", "ICD", "#62a8d1", "s", 1.8, 3),
    ("KNN retrieval", "k-NN retrieval", "#bd7847", "^", 1.8, 3),
    ("Random balanced", "Random", "#55575b", "D", 1.8, 3),
)

methods = {key for key, *_ in CURVES} | {FULL}
scores = {}
means, _ = plotting_data()
for (method, budget, dataset), auc in means.items():
    scores.setdefault((method, budget), {})[dataset] = auc

full_scores = scores[FULL, BUDGETS[0]]
assert len(full_scores) == 38
assert all(scores[FULL, budget] == full_scores for budget in BUDGETS)
assert set(scores) == {(method, budget) for method in methods for budget in BUDGETS}
assert all(group.keys() == full_scores.keys() for group in scores.values())
assert all(auc > 0 for auc in full_scores.values())

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "pdf.fonttype": 42,
    }
)


def samples_for(datasets):
    return {
        key: tuple(100 * (auc / full_scores[dataset])
                   for dataset, auc in group.items() if dataset in datasets)
        for key, group in scores.items() if key[0] != FULL
    }


def plot_recovery(ax, samples):
    positions = range(len(BUDGETS))
    lines = []
    for key, label, color, marker, linewidth, zorder in CURVES:
        means = [fmean(samples[key, budget]) for budget in BUDGETS]
        line, = ax.plot(positions, means, label=label, color=color, marker=marker,
                        markersize=5.4, linewidth=linewidth, zorder=zorder)
        lines.append(line)
    return lines


def render(samples, output, preview=None):
    fig, ax = plt.subplots(figsize=(7.3, 4.25))
    positions = range(len(BUDGETS))
    lines = plot_recovery(ax, samples)

    ax.set_xlabel("Context budget (% of training set)")
    ax.set_ylabel("Mean AUC recovery")
    ax.set_xticks(positions, [f"{budget}%" for budget in BUDGETS])
    ax.set_xlim(-0.37, 3.37)
    ax.set_yticks(RECOVERY_YTICKS)
    ax.set_ylim(*RECOVERY_YLIM)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=lines,
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        frameon=False,
        borderaxespad=0,
        fontsize=11.5,
        labelspacing=0.55,
        handlelength=2.1,
        handletextpad=0.6,
    )
    fig.subplots_adjust(left=0.15, right=0.67, bottom=0.17, top=0.97)
    fig.canvas.draw()
    for artist in (ax.yaxis.label, ax.xaxis.label, ax.get_legend()):
        bounds = artist.get_window_extent(fig.canvas.get_renderer())
        assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max), artist
    assert all(RECOVERY_YLIM[0] < y < RECOVERY_YLIM[1] for line in lines for y in line.get_ydata())
    fig.savefig(output, metadata={"CreationDate": None})
    if preview:
        fig.savefig(preview, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", action="append", default=[], metavar="DATASET")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, help="Optional PNG preview")
    args = parser.parse_args()
    excluded = set(args.exclude)
    unknown = excluded - full_scores.keys()
    if unknown:
        parser.error(f"Unknown datasets: {', '.join(sorted(unknown))}")
    if not full_scores.keys() - excluded:
        parser.error("At least one dataset must be retained")
    render(samples_for(full_scores.keys() - excluded), args.output, args.preview)


if __name__ == "__main__":
    main()
