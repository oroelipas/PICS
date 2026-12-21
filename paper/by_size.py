"""Plot mean dataset-wise AUC recovery by outer-training-set size."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from paper_data import DATA, plotting_data

METHODS = [
    ("SFLSDE-KD (OOF 5-fold)", "PICS (ours)", "#174c80", "o"),
    ("ICD-CE (train CE / val AUC)", "ICD", "#62a8d1", "s"),
    ("KNN retrieval", "k-NN retrieval", "#bd7847", "^"),
    ("Random balanced", "Random", "#55575b", "D"),
]
FULL = "full_context (100%)"
BUDGETS = (1, 2, 4, 8)

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def load_context_sizes(path, methods):
    observed_context = defaultdict(lambda: defaultdict(list))
    for row in read(path):
        series = row['series']
        if series in methods:
            budget = int(float(row['axis_value']))
            observed_context[series, budget][row['dataset']].append(float(row['context_size']))
    return observed_context

def context_tick_labels(observed_context, names):
    labels = []
    for budget in BUDGETS:
        per_dataset = [
            fmean(observed_context[key, budget][name])
            for key, *_ in METHODS
            for name in names if observed_context[key, budget].get(name)
        ]
        count = round(fmean(per_dataset))
        formatted = f"{count:,}".replace(",", "{,}") if count >= 10000 else str(count)
        labels.append(f'{budget}%\n$\\approx {formatted}$')
    return labels

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--means", type=Path, help="Legacy aggregate CSV; defaults to consolidated measurements")
    p.add_argument("--groups", type=Path, default=DATA / "training_size_groups.csv")
    p.add_argument("--output", type=Path, required=True, help="Output PDF path")
    p.add_argument("--preview", type=Path, help="Optional PNG preview")
    p.add_argument("--exclude", action="append", default=[], metavar="DATASET")
    args = p.parse_args()
    groups = read(args.groups)
    assert len(groups) == 38 and len({r['dataset'] for r in groups}) == 38
    groups = sorted(groups, key=lambda r: (int(r['outer_train_rows']), int(r['task_id'])))
    subsets = {name: [] for name in ('Small', 'Medium', 'Large')}
    for row in groups:
        n = int(row['outer_train_rows'])
        expected_group = 'Small' if n < 2000 else 'Medium' if n <= 20000 else 'Large'
        assert row['size_group'] == expected_group
        subsets[expected_group].append(row)
    assert [len(group) for group in subsets.values()] == [13, 17, 8]
    data = {}
    methods = {key for key, *_ in METHODS}
    if args.means:
        for r in read(args.means):
            if r['series'] not in methods | {FULL}:
                continue
            key = (r['series'], int(float(r['axis_value'])), r['dataset'])
            assert key not in data
            data[key] = float(r['mean_auc'])
        observed_context = load_context_sizes(args.means.parent / 'context_sizes.csv', methods)
    else:
        data, observed_context = plotting_data()
    expected = {(key, budget, r['dataset']) for key in methods | {FULL} for budget in BUDGETS for r in groups}
    assert set(data) == expected, 'Expected the complete matched 38-dataset cohort for each method and budget'
    for method in methods:
        for budget in BUDGETS:
            for row in groups:
                sizes = observed_context[method, budget][row["dataset"]]
                assert len(sizes) == (5 if method == "Random balanced" else 1)
    full_auc = {r['dataset']: data[FULL, BUDGETS[0], r['dataset']] for r in groups}
    assert all(0 < auc <= 1 for auc in full_auc.values())
    assert all(data[FULL, budget, name] == auc
               for name, auc in full_auc.items() for budget in BUDGETS)
    excluded = set(args.exclude)
    unknown = excluded - full_auc.keys()
    if unknown:
        p.error(f"Unknown datasets: {', '.join(sorted(unknown))}")
    retained = {title: [row for row in subset if row['dataset'] not in excluded]
                for title, subset in subsets.items()}
    if not all(retained.values()):
        p.error("Every size group needs at least one retained dataset")
    plt.rcParams.update({'font.family':'serif', 'font.size':15.5, 'axes.labelsize':18,
                         'xtick.labelsize':15.5, 'ytick.labelsize':15.5, 'legend.fontsize':15.5, 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.05), sharey=True)
    handles = {}
    for ax, title in zip(axes, ('Small', 'Medium', 'Large')):
        subset = retained[title]
        names = [r['dataset'] for r in subset]
        for key, label, color, marker in METHODS:
            recovery = [
                100 * fmean(data[key, budget, name] / full_auc[name] for name in names)
                for budget in BUDGETS
            ]
            assert all(75 < value < 100 for value in recovery), (title, key, recovery)
            handles[label], = ax.plot(range(4), recovery, color=color, marker=marker,
                markersize=6.2, linewidth=2.2 if label == 'PICS (ours)' else 1.8,
                label=label, zorder=10 if label == 'PICS (ours)' else 3,
                clip_on=not excluded)
        bounds = {'Small': r'$N_{\mathrm{train}} < 2000$', 'Medium': r'$2000 \leq N_{\mathrm{train}} \leq 20{,}000$', 'Large': r'$N_{\mathrm{train}} > 20{,}000$'}
        ax.set_title(f'{title}\n{bounds[title]}\ndatasets: {len(subset)}', fontsize=16)

        ax.set_xticks(range(4), context_tick_labels(observed_context, names))
        ax.set_xlim(-0.08, 3.08)
        ax.set_yticks([75, 80, 85, 90, 95, 100])
        ax.set_ylim(75, 100)
        ax.grid(axis='y', color='#dddddd', linewidth=0.7)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Mean AUC recovery')
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    xlabel = fig.text(0.53, 0.135, 'Context budget (% of training set), with mean context size below',
                      ha='center', fontsize=18.5)
    legend = fig.legend(handles=list(handles.values()), loc='lower center', ncols=4,
                        frameon=False, fontsize=15.5, bbox_to_anchor=(0.53, 0.015))
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.32, top=0.77, wspace=0.18)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in (axes[0].yaxis.label, axes[0].title, axes[1].title, axes[2].title, xlabel, legend):
        bounds = artist.get_window_extent(renderer)
        assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max), artist
    for ax in axes:
        for tick in ax.get_xticklabels():
            bounds = tick.get_window_extent(renderer)
            assert bounds.x0 >= 5 and bounds.x1 <= fig.bbox.x1 - 5, tick
    for left, right in zip(axes[:-1], axes[1:]):
        last_tick = left.get_xticklabels()[-1].get_window_extent(renderer)
        first_tick = right.get_xticklabels()[0].get_window_extent(renderer)
        assert first_tick.x0 - last_tick.x1 >= 8
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"CreationDate": None})
    if args.preview: fig.savefig(args.preview, dpi=180)

if __name__ == '__main__': main()
