#!/usr/bin/env python3
"""Evaluate query-specific K-nearest-neighbour contexts on TabArena tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tfm_cc.supervised_context_selection.benchmark_data import load_openml_benchmark
from tfm_cc.supervised_context_selection.campaign import (
    atomic_json,
    environment_manifest,
    file_sha256,
    resolve_checkpoint,
)
from tfm_cc.supervised_context_selection.retrieval import (
    query_knn_retrieval_metrics,
)
from tfm_cc.supervised_context_selection.synthetic_campaign import (
    _final_evaluator,
    resolve_percentage_budgets,
)


SUPPORTED_EVALUATORS = ("tabpfn", "tabdpt")


def _atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _indices_sha256(values):
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def evaluate(
    root,
    task_id,
    evaluator_name,
    *,
    repeat=0,
    fold=0,
    sample=0,
    seed=0,
    validation_size=0.0,
    budget_denominator="outer_train",
    percentages=(1, 2, 4, 8, 16),
    query_batch_size=128,
    model=None,
    resume=False,
):
    """Evaluate query-specific retrieval for one task and evaluator backend."""
    evaluator_name = str(evaluator_name).lower()
    if evaluator_name not in SUPPORTED_EVALUATORS:
        raise ValueError(f"Unsupported retrieval evaluator: {evaluator_name}")
    if float(validation_size) != 0.0:
        raise ValueError("KNN retrieval uses full outer train; validation_size must be 0.")
    root = Path(root).resolve()
    if budget_denominator not in {"outer_train", "inner_train"}:
        raise ValueError("budget_denominator must be outer_train or inner_train.")
    data = load_openml_benchmark(
        int(task_id),
        repeat=int(repeat),
        fold=int(fold),
        sample=int(sample),
        seed=int(seed),
        validation_size=0.0,
        preprocessing_fit="outer_train",
    )
    X_train, y_train = data.subset(data.train_indices)
    X_test, y_test = data.subset(data.test_indices)
    n_reference = (len(data.train_indices) + len(data.validation_indices)
                   if budget_denominator == "outer_train" else len(y_train))
    budgets = [
        {
            "percentage": budget.percentage,
            "effective_percentage": budget.effective_percentage,
            "budget": budget.rows,
        }
        for budget in resolve_percentage_budgets(
            n_reference, len(np.unique(y_train)), percentages, n_available=len(y_train)
        )
    ]
    protocol_identity = {
        "protocol_version": 3,
        "budget_denominator": budget_denominator,
        "budget_reference_rows": n_reference,
        "context_source_pool": "outer_train",
        "protocol": "query-specific K-nearest-neighbour retrieval from full outer train",
        "distance": "euclidean_on_train_fitted_benchmark_representation",
        "dataset": data.metadata,
        "seed": int(seed),
        "validation_size": float(validation_size),
        "budgets": budgets,
        "train_indices_sha256": _indices_sha256(data.train_indices),
        "validation_indices_sha256": _indices_sha256(data.validation_indices),
        "test_indices_sha256": _indices_sha256(data.test_indices),
    }
    run_id = hashlib.sha256(
        json.dumps(protocol_identity, sort_keys=True).encode()
    ).hexdigest()[:20]
    run_dir = root / "knn_retrieval" / run_id
    evaluator_dir = run_dir / "evaluations" / evaluator_name
    evaluator_dir.mkdir(parents=True, exist_ok=True)

    model = dict(model or {})
    if evaluator_name == "tabpfn":
        model.setdefault("reuse_model", True)
    checkpoint = None
    if evaluator_name == "tabdpt":
        checkpoint = resolve_checkpoint(model)
        model.setdefault("model_weight_path", checkpoint["path"])
    identity = {
        **protocol_identity,
        "method": "knn-retrieval",
        "evaluator": evaluator_name,
        "model": model,
        "tabdpt_checkpoint": checkpoint,
        "query_batch_size": int(query_batch_size),
        "environment": environment_manifest(),
    }
    manifest_path = evaluator_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if json.dumps(existing, sort_keys=True) != json.dumps(identity, sort_keys=True):
            completed_units = list(evaluator_dir.glob("pct_*_knn_retrieval.json"))
            if completed_units:
                raise ValueError(f"Evaluation identity collision at {evaluator_dir}.")
            atomic_json(manifest_path, identity)
    else:
        atomic_json(manifest_path, identity)

    evaluator = _final_evaluator(
        evaluator_name, X_test, y_test, model, data.metadata
    )
    rows = []
    for budget in budgets:
        label = f"pct_{budget['percentage']:g}".replace(".", "p")
        unit_path = evaluator_dir / f"{label}_knn_retrieval.json"
        probability_path = evaluator_dir / f"{label}_probabilities.npz"
        if unit_path.exists() and probability_path.exists():
            unit = json.loads(unit_path.read_text())
            valid = (
                unit.get("status") == "complete"
                and file_sha256(probability_path)
                == unit.get("probabilities_sha256")
            )
            if not valid:
                raise ValueError(f"Incomplete or corrupt evaluation unit: {unit_path}.")
            if not resume:
                raise FileExistsError(
                    f"Completed unit exists: {unit_path}; use --resume."
                )
            rows.append(unit)
            continue

        started = time.perf_counter()
        metrics, probabilities, diagnostics = query_knn_retrieval_metrics(
            evaluator,
            X_train,
            y_train,
            budget["budget"],
            query_batch_size=query_batch_size,
        )
        elapsed = time.perf_counter() - started
        _atomic_npz(probability_path, probabilities=probabilities, y_test=y_test)
        unit = {
            "status": "complete",
            "budget_denominator": budget_denominator,
            "budget_reference_rows": n_reference,
            "method": "knn-retrieval",
            "context_scope": "query_specific",
            "context_source": "K_nearest_outer_train_rows_per_test_query",
            "evaluator": evaluator_name,
            **budget,
            **metrics,
            **diagnostics,
            "evaluation_seconds": elapsed,
            "n_test_queries": len(y_test),
            "probabilities_file": str(probability_path.relative_to(run_dir)),
            "probabilities_sha256": file_sha256(probability_path),
        }
        atomic_json(unit_path, unit)
        rows.append(unit)

    result = {
        "status": "complete",
        "run_id": run_id,
        "dataset": data.metadata,
        "method": "knn-retrieval",
        "evaluator": evaluator_name,
        "manifest": str(manifest_path.resolve()),
        "evaluation_rows": rows,
    }
    result_path = evaluator_dir / "result.json"
    atomic_json(result_path, result)
    print(json.dumps({"status": "complete", "result": str(result_path)}, indent=2))
    return result


def _models(args):
    return {
        "tabpfn": {
            "device": args.device,
            "n_estimators": args.tabpfn_n_estimators,
            "model_version": args.tabpfn_version,
            "reuse_model": args.tabpfn_reuse_model,
        },
        "tabdpt": {
            "device": args.device,
            "n_ensembles": args.tabdpt_n_ensembles,
            "batch_size": args.tabdpt_batch_size,
            "context_size": None,
            "context_reduction": "subsample",
            "random_state": args.seed,
            "compile": False,
            "use_flash": False,
            "model_weight_path": args.model_weight_path,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Shared experiment artifact root")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--evaluator", choices=SUPPORTED_EVALUATORS, default="tabpfn")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-size", type=float, default=0.0,
                        help="Must be 0: KNN uses full outer train without a validation holdout.")
    parser.add_argument("--budget-denominator", choices=("outer_train", "inner_train"), default="outer_train")
    parser.add_argument(
        "--percentages", nargs="+", type=float, default=[1, 2, 4, 8, 16]
    )
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tabpfn-version", choices=("2.5", "3"), default="3")
    parser.add_argument("--tabpfn-n-estimators", type=int, default=8)
    parser.add_argument(
        "--tabpfn-reuse-model", action=argparse.BooleanOptionalAction, default=True,
        help="Reuse TabPFN network weights across query contexts and budgets.",
    )
    parser.add_argument("--tabdpt-n-ensembles", type=int, default=8)
    parser.add_argument("--tabdpt-batch-size", type=int, default=4096)
    parser.add_argument("--model-weight-path")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.validation_size != 0:
        parser.error("KNN retrieval uses full outer train; validation-size must be 0.")
    if any(value <= 0 or value > 100 for value in args.percentages):
        parser.error("percentages must lie in (0, 100].")
    if args.query_batch_size < 1:
        parser.error("query-batch-size must be positive.")
    return evaluate(
        args.root,
        args.task_id,
        args.evaluator,
        repeat=args.repeat,
        fold=args.fold,
        sample=args.sample,
        seed=args.seed,
        validation_size=args.validation_size,
        budget_denominator=args.budget_denominator,
        percentages=args.percentages,
        query_batch_size=args.query_batch_size,
        model=_models(args)[args.evaluator],
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
