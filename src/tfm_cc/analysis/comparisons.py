"""Validated paired comparisons for context-selection result tables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairedMetricSummary:
    n_pairs: int
    reference_mean: float
    candidate_mean: float
    difference_mean: float
    difference_std: float
    reference_wins: int
    candidate_wins: int
    ties: int


def _winner(reference, candidate, tolerance):
    if not np.isfinite(reference) or not np.isfinite(candidate):
        return None
    difference = candidate - reference
    if difference > tolerance:
        return "candidate"
    if difference < -tolerance:
        return "reference"
    return "tie"


def compare_result_spaces(
    reference,
    candidate,
    *,
    keys=("dataset", "fold", "budget_iC"),
    metrics=("auc_1nn", "acc_1nn", "auc_tabpfn", "acc_tabpfn", "seconds"),
    primary_metric="auc_1nn",
    fallback_metric="acc_1nn",
    tolerance=0.001,
    require_complete=True,
):
    """Pair result rows by keys and calculate candidate-minus-reference deltas."""
    reference = pd.DataFrame(reference).copy()
    candidate = pd.DataFrame(candidate).copy()
    keys, metrics = tuple(keys), tuple(metrics)
    tolerance = float(tolerance)
    if not keys or not metrics:
        raise ValueError("keys and metrics cannot be empty")
    if primary_metric not in metrics or (
        fallback_metric is not None and fallback_metric not in metrics
    ):
        raise ValueError("primary and fallback metrics must be included in metrics")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    required = set(keys) | set(metrics)
    for name, table in (("reference", reference), ("candidate", candidate)):
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"{name} table is missing columns: {sorted(missing)}")
        if table.duplicated(list(keys)).any():
            raise ValueError(f"{name} table contains duplicate comparison keys")
        for metric in metrics:
            table[metric] = pd.to_numeric(table[metric], errors="coerce")

    merged = reference[list(keys) + list(metrics)].merge(
        candidate[list(keys) + list(metrics)],
        on=list(keys),
        how="outer" if require_complete else "inner",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
        indicator=True,
        sort=True,
    )
    if require_complete and not (merged["_merge"] == "both").all():
        missing_reference = int((merged["_merge"] == "right_only").sum())
        missing_candidate = int((merged["_merge"] == "left_only").sum())
        raise ValueError(
            "result keys are incomplete: "
            f"{missing_reference} missing from reference, "
            f"{missing_candidate} missing from candidate"
        )
    merged = merged[merged["_merge"] == "both"].drop(columns="_merge")
    for metric in metrics:
        merged[f"{metric}_difference"] = (
            merged[f"{metric}_candidate"] - merged[f"{metric}_reference"]
        )

    winners = []
    for _, row in merged.iterrows():
        winner = _winner(
            row[f"{primary_metric}_reference"],
            row[f"{primary_metric}_candidate"],
            tolerance,
        )
        if winner is None and fallback_metric is not None:
            winner = _winner(
                row[f"{fallback_metric}_reference"],
                row[f"{fallback_metric}_candidate"],
                tolerance,
            )
        winners.append("unavailable" if winner is None else winner)
    merged["winner"] = winners
    return merged.reset_index(drop=True)


def summarize_paired_metric(comparison, metric, *, tolerance=0.001):
    """Summarize finite paired values for one metric."""
    comparison = pd.DataFrame(comparison)
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    reference_column = f"{metric}_reference"
    candidate_column = f"{metric}_candidate"
    if reference_column not in comparison or candidate_column not in comparison:
        raise ValueError(f"comparison does not contain paired metric {metric!r}")
    reference = pd.to_numeric(comparison[reference_column], errors="coerce").to_numpy()
    candidate = pd.to_numeric(comparison[candidate_column], errors="coerce").to_numpy()
    valid = np.isfinite(reference) & np.isfinite(candidate)
    if not np.any(valid):
        raise ValueError("comparison has no finite metric pairs")
    reference, candidate = reference[valid], candidate[valid]
    differences = candidate - reference
    return PairedMetricSummary(
        n_pairs=len(differences),
        reference_mean=float(reference.mean()),
        candidate_mean=float(candidate.mean()),
        difference_mean=float(differences.mean()),
        difference_std=float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
        reference_wins=int(np.sum(differences < -tolerance)),
        candidate_wins=int(np.sum(differences > tolerance)),
        ties=int(np.sum(np.abs(differences) <= tolerance)),
    )


def summarize_metric_by(comparison, group_column, metric, *, tolerance=0.001):
    """Return paired summaries for every sorted group value."""
    comparison = pd.DataFrame(comparison)
    if group_column not in comparison:
        raise ValueError(f"comparison does not contain {group_column!r}")
    return {
        group: summarize_paired_metric(rows, metric, tolerance=tolerance)
        for group, rows in comparison.groupby(group_column, sort=True, dropna=False)
    }


def average_method_ranks(
    results,
    *,
    block_columns=(),
    dataset_column="dataset",
    method_column="method",
    metric_column="auc",
    higher_is_better=True,
):
    """Compute complete-case average ranks after averaging repeated folds."""
    results = pd.DataFrame(results).copy()
    block_columns = tuple(block_columns)
    required = set(block_columns) | {dataset_column, method_column, metric_column}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"results are missing columns: {sorted(missing)}")
    results[metric_column] = pd.to_numeric(results[metric_column], errors="coerce")
    results = results.dropna(subset=[metric_column])
    if results.empty:
        raise ValueError("results contain no finite metric values")

    averaged = (
        results.groupby(
            list(block_columns) + [dataset_column, method_column],
            observed=True,
            dropna=False,
        )[metric_column]
        .mean()
        .reset_index()
    )
    grouped = (
        averaged.groupby(list(block_columns), observed=True, dropna=False)
        if block_columns
        else [((), averaged)]
    )
    rows = []
    for block_key, block in grouped:
        if block_columns and len(block_columns) == 1:
            block_key = (block_key,)
        pivot = block.pivot(index=dataset_column, columns=method_column, values=metric_column)
        complete = pivot.dropna(axis=0, how="any")
        if complete.empty:
            continue
        ranks = complete.rank(
            axis=1, ascending=not bool(higher_is_better), method="average"
        )
        block_values = dict(zip(block_columns, block_key))
        for method in ranks.columns:
            rows.append(
                {
                    **block_values,
                    method_column: method,
                    "average_rank": float(ranks[method].mean()),
                    "n_datasets": int(len(ranks)),
                }
            )
    return pd.DataFrame(rows)


def fold_coverage(
    results,
    *,
    block_columns=(),
    dataset_column="dataset",
    fold_column="fold",
):
    """Summarize unique dataset and fold coverage within result blocks."""
    results = pd.DataFrame(results)
    block_columns = tuple(block_columns)
    required = set(block_columns) | {dataset_column, fold_column}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"results are missing columns: {sorted(missing)}")
    if results.empty:
        raise ValueError("results cannot be empty")
    per_dataset = (
        results.groupby(
            list(block_columns) + [dataset_column], observed=True, dropna=False
        )[fold_column]
        .nunique()
        .rename("n_folds")
        .reset_index()
    )
    if block_columns:
        return (
            per_dataset.groupby(list(block_columns), observed=True, dropna=False)
            .agg(
                n_datasets=(dataset_column, "nunique"),
                min_folds=("n_folds", "min"),
                max_folds=("n_folds", "max"),
            )
            .reset_index()
        )
    return pd.DataFrame(
        [
            {
                "n_datasets": int(per_dataset[dataset_column].nunique()),
                "min_folds": int(per_dataset["n_folds"].min()),
                "max_folds": int(per_dataset["n_folds"].max()),
            }
        ]
    )
