"""Plot aggregate and large-dataset recovery after excluding the focal failures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


import main_recovery as aggregate
from by_size import read

from paper_data import DATA
EXCLUDED = {"Diabetes130US", "Amazon_employee_access"}


def render(output, preview):
    size_rows = read(DATA / "training_size_groups.csv")
    names = {row["dataset"] for row in size_rows}
    assert names == aggregate.full_scores.keys()
    all_large = {row["dataset"] for row in size_rows if row["size_group"] == "Large"}
    assert EXCLUDED <= all_large
    retained = names - EXCLUDED
    large = sorted(all_large - EXCLUDED)
    assert len(retained) == 36 and len(large) == 6

    budgets = aggregate.BUDGETS
    fig, (overall, large_panel) = plt.subplots(1, 2, figsize=(10.5, 4.30), sharey=True)
    samples_for = aggregate.samples_for
    plot_recovery = aggregate.plot_recovery
    lines = plot_recovery(overall, samples_for(retained))
    large_lines = plot_recovery(large_panel, samples_for(set(large)))
    overall.set_title(f"(a) All retained datasets ($n={len(retained)}$)", pad=9)
    large_panel.set_title(f"(b) Large datasets ($n={len(large)}$)", pad=9)
    overall.set_ylabel("Mean AUC recovery")
    overall.set_xticks(range(len(budgets)), [f"{budget}%" for budget in budgets])
    large_panel.set_xticks(range(len(budgets)), [f"{budget}%" for budget in budgets])
    limits = aggregate.RECOVERY_YLIM
    for ax in (overall, large_panel):
        ax.set_xlim(-0.37, 3.37)
        ax.set_yticks(aggregate.RECOVERY_YTICKS)
        ax.set_ylim(*limits)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    assert all(limits[0] < y < limits[1] for line in lines + large_lines for y in line.get_ydata())
    xlabel = fig.supxlabel("Context budget (% of training set)", y=0.112, fontsize=15)
    legend = fig.legend(handles=lines, loc="lower center", ncols=4, frameon=False,
                        fontsize=12, bbox_to_anchor=(.5, .012))
    fig.subplots_adjust(left=.105, right=.98, bottom=.24, top=.885, wspace=.16)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in (overall.yaxis.label, overall.title, large_panel.title, xlabel, legend):
        bounds = artist.get_window_extent(renderer)
        assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max)
    fig.savefig(output, metadata={"CreationDate": None})
    if preview:
        fig.savefig(preview, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    render(args.output, args.preview)
