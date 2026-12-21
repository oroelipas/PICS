"""Reproduce the six paper tables from the consolidated observations."""

import argparse
import csv
import json
import shutil
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, quantiles

from paper_data import BUDGETS, DATA, FULL, METHODS, load_classification, read


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main_comparison(output):
    import numpy as np
    from scipy.stats import friedmanchisquare, rankdata, wilcoxon

    scores, _ = load_classification()
    datasets = sorted({key[2] for key in scores})
    full = [scores[FULL, 100, d] for d in datasets]
    comparison, tests = [], []
    for budget in BUDGETS:
        aucs = np.array([[scores[m, budget, d] for m in METHODS] for d in datasets])
        for i, method in enumerate(METHODS):
            comparison.append(dict(method=method, budget_pct=budget,
                                   mean_auc=fmean(aucs[:, i]), recovery_pct=100 * fmean(aucs[:, i] / full)))
        ranks = rankdata(-aucs, axis=1, method="average").mean(axis=0)
        p = float(friedmanchisquare(*aucs.T).pvalue)
        adjusted = {}
        if p < 0.05:
            raw = [(i, float(wilcoxon(np.round(aucs[:, 0] - aucs[:, i], 12),
                                     alternative="two-sided", zero_method="wilcox",
                                     correction=False, method="asymptotic").pvalue))
                   for i in range(1, len(METHODS))]
            previous = 0.0
            for step, (i, value) in enumerate(sorted(raw, key=lambda pair: pair[1])):
                previous = min(1.0, max(previous, (len(raw) - step) * value))
                adjusted[i] = previous
        for i, method in enumerate(METHODS):
            tests.append(dict(method=method, budget_pct=budget, mean_rank=ranks[i],
                              friedman_p=p, wilcoxon_holm_p=adjusted.get(i, "")))
    write(output / "table_3_main_comparison.csv", comparison)
    write(output / "table_4_statistical_tests.csv", tests)
    print(f"Reference full-context mean AUC: {fmean(full):.3f}")


def transfer_comparison(output):
    observations = defaultdict(list)
    seen = set()
    for row in read(DATA / "transfer.csv"):
        source, target, budget = row["backbone"], row["target"], int(row["budget_pct"])
        key = source, target, budget, int(row["task_id"])
        assert key not in seen and row["estimators"] == "8" and row["random_draws"] == "5"
        seen.add(key)
        auc, full, random = map(float, (row["test_auc"], row["full_auc"], row["random_mean_auc"]))
        assert 0 <= auc <= 1 and 0 < full <= 1 and 0 <= random <= 1
        observations[source, target, budget].append((auc, 100 * auc / full, 100 * (auc - random)))
    assert len(observations) == 48 and all(len(v) == 38 for v in observations.values())

    def average(values):
        return tuple(fmean(column) for column in zip(*values, strict=True))

    def record(source, target, budget, values):
        return dict(backbone=source, target=target, budget_pct=budget,
                    mean_auc=values[0], recovery_pct=values[1], delta_random_points=values[2])

    means = {key: average(values) for key, values in observations.items()}
    all_pairs = [record(*key, values) for key, values in sorted(means.items())]
    diagonal = [row for row in all_pairs if row["backbone"] == row["target"]]
    for budget in BUDGETS:
        diagonal.append(record("Average", "same model", budget, average(
            [values for (s, t, b), values in means.items() if s == t and b == budget])))
        all_pairs.append(record("Transfer average", "cross model", budget, average(
            [values for (s, t, b), values in means.items() if s != t and b == budget])))
    write(output / "table_2_backbone_selection.csv", diagonal)
    write(output / "table_5_cross_model_transfer.csv", all_pairs)


def prediction_seconds(queries, batches):
    sizes, times = zip(*batches, strict=True)
    full, remainder = divmod(queries, 8192)
    if not remainder:
        return full * times[-1]
    right = bisect_left(sizes, remainder)
    if sizes[right] == remainder:
        return full * times[-1] + times[right]
    left = right - 1
    fraction = (remainder - sizes[left]) / (sizes[right] - sizes[left])
    return full * times[-1] + times[left] + fraction * (times[right] - times[left])


def runtime_comparison(output):
    rows = json.loads((DATA / "runtime.json").read_text())
    assert len(rows) == len({row["task_id"] for row in rows}) == 38
    workloads = (1000, 5000, 10000, 50000)
    observations = defaultdict(list)
    cutoffs = []
    for row in rows:
        batches = row["warm_batches"]
        fixed = (row["search_seconds"] + row["teacher_seconds"] + row["fit_seconds"]
                 + row["first_batch_seconds"] - batches[-1][1])
        rate = row["knn_query_seconds"]
        for queries in workloads:
            observations[queries].append((queries * rate, fixed + prediction_seconds(queries, batches)))
        low, high = 1, 100000
        assert fixed + prediction_seconds(high, batches) < high * rate
        while low < high:
            middle = (low + high) // 2
            if fixed + prediction_seconds(middle, batches) < middle * rate:
                high = middle
            else:
                low = middle + 1
        cutoffs.append(low)
    summary = []
    for queries, values in observations.items():
        knn, pics = zip(*values, strict=True)
        k25, k50, k75 = quantiles([v / 60 for v in knn], n=4, method="inclusive")
        p25, p50, p75 = quantiles([v / 60 for v in pics], n=4, method="inclusive")
        summary.append(dict(queries=queries, knn_median=k50, knn_p25=k25, knn_p75=k75,
                            pics_median=p50, pics_p25=p25, pics_p75=p75,
                            pics_faster=sum(p < k for k, p in values),
                            median_paired_speedup=median(k / p for k, p in values)))
    write(output / "table_6_projected_runtime.csv", summary)
    print(f"Median individual break-even workload: {median(cutoffs):g} queries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pics_tables"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / "hyperparameters.csv", args.output / "table_1_hyperparameters.csv")
    main_comparison(args.output)
    transfer_comparison(args.output)
    runtime_comparison(args.output)


if __name__ == "__main__":
    main()
