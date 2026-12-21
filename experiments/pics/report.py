"""Report mean paired AUC for complete PICS campaigns with a full control."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def summarize(directory):
    config = json.loads((directory / "campaign.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    settings = config["configuration"]
    expected = math.prod(len(values) for values in (
        config["resolved_tasks"], settings["folds"], settings["repeats"], settings["seeds"]
    ))
    completed = set(summary["completed"])
    if (summary["failed"] or summary["skipped"] or not expected
            or len(completed) != expected or len(summary["completed"]) != expected):
        raise ValueError("Incomplete campaign or duplicate run IDs")
    budgets = set(map(float, settings["percentages"]))
    scores = {run: {} for run in completed}
    with (directory / "evaluation_results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evaluator"] != "tabpfn" or row["method"] not in {"sflsde", "full"}:
                continue
            run = row["run_id"]
            budget = None if row["method"] == "full" else float(row["percentage"])
            auc = float(row["auc"])
            if (row["status"] != "complete" or run not in scores or budget in scores[run]
                    or not 0 <= auc <= 1):
                raise ValueError(f"Invalid or duplicate evaluation for {run}, {budget}")
            scores[run][budget] = auc
    if not budgets or any(set(row) != budgets | {None} for row in scores.values()):
        raise ValueError("Expected one full control and every budget per run")
    return [
        (budget, expected, mean(row[budget] for row in scores.values()),
         mean(row[None] for row in scores.values()))
        for budget in sorted(budgets)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("budget_percent,runs,pics_auc,full_auc")
    for budget, count, pics, full in summarize(args.directory):
        print(f"{budget:g},{count},{pics:.8f},{full:.8f}")
