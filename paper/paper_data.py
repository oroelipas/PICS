"""Read the consolidated paper measurements for figures and tables."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
DATA = HERE / "data" if (HERE / "data").is_dir() else HERE.parent / "results"
BUDGETS = (1, 2, 4, 8)
FULL = "Full context"
METHODS = ("PICS", "ICD", "k-NN", "Random")
LEGACY_NAMES = {
    FULL: "full_context (100%)",
    "PICS": "SFLSDE-KD (OOF 5-fold)",
    "ICD": "ICD-CE (train CE / val AUC)",
    "k-NN": "KNN retrieval",
    "Random": "Random balanced",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_classification(path=DATA / "classification.csv"):
    datasets = {int(row["task_id"]): row["dataset"] for row in read(DATA / "training_size_groups.csv")}
    scores = defaultdict(list)
    sizes = defaultdict(list)
    seen = set()
    for row in read(path):
        task = int(row["task_id"])
        key = row["method"], int(row["budget_pct"]), datasets[task]
        observation = (*key, row["repeat"], row["fold"], row["sample"], row["seed"])
        assert observation not in seen, observation
        seen.add(observation)
        auc = float(row["test_auc"])
        assert 0 <= auc <= 1
        scores[key].append(auc)
        sizes[key].append(int(row["context_rows"]))
    expected = {(m, b, d) for m in METHODS for b in BUDGETS for d in datasets.values()}
    expected |= {(FULL, 100, d) for d in datasets.values()}
    assert len(datasets) == 38 and scores.keys() == expected
    for key, values in scores.items():
        assert len(values) == (5 if key[0] == "Random" else 1)
        if key[0] == FULL:
            assert values[0] > 0
    return {key: fmean(values) for key, values in scores.items()}, sizes


def plotting_data(path=DATA / "classification.csv"):
    scores, sizes = load_classification(path)
    means = {}
    observations = defaultdict(dict)
    for (method, budget, dataset), auc in scores.items():
        for b in BUDGETS if method == FULL else (budget,):
            means[LEGACY_NAMES[method], b, dataset] = auc
        observations[LEGACY_NAMES[method], budget][dataset] = sizes[method, budget, dataset]
    return means, observations
