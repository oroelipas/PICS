#!/usr/bin/env python3
"""Evaluate deterministic class-balanced random contexts on held-out test data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tfm_cc.supervised_context_selection.resource_monitor import ResourceMonitor

from tfm_cc.supervised_context_selection.benchmark_data import load_openml_benchmark
from tfm_cc.supervised_context_selection.campaign import (
    atomic_json,
    environment_manifest,
    file_sha256,
    resolve_checkpoint,
)
from tfm_cc.supervised_context_selection.evaluators import (
    context_classification_metrics,
    evaluation_model_identity,
    evaluation_execution_metadata,
    positive_prediction_batch_size,
)
from tfm_cc.supervised_context_selection.heuristics import balanced_random_context
from tfm_cc.supervised_context_selection.synthetic_campaign import (
    SUPPORTED_EVALUATORS,
    _final_evaluator,
    resolve_percentage_budgets,
)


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
    validation_size=0.2,
    validation_seed=None,
    preprocessing="modern",
    preprocessing_fit="inner_train",
    budget_denominator="outer_train",
    percentages=(1, 2, 4, 8, 16),
    model=None,
    resume=False,
    resource_monitor=None,
):
    """Evaluate one TabArena task/evaluator without requiring SFLSDE artifacts."""
    root = Path(root).resolve()
    if budget_denominator not in {"outer_train", "inner_train"}:
        raise ValueError("budget_denominator must be outer_train or inner_train.")
    # No model selection is performed by random sampling: use all outer train.
    validation_size = 0.0 if budget_denominator == "outer_train" else float(validation_size)
    data = load_openml_benchmark(
        int(task_id),
        repeat=int(repeat),
        fold=int(fold),
        sample=int(sample),
        seed=int(seed),
        validation_size=float(validation_size),
        validation_seed=(None if validation_seed is None else int(validation_seed)),
        preprocessing=preprocessing,
        preprocessing_fit=preprocessing_fit,
    )
    X_train, y_train = data.subset(data.train_indices)
    X_test, y_test = data.subset(data.test_indices)
    budgets = [
        {
            "percentage": budget.percentage,
            "effective_percentage": budget.effective_percentage,
            "budget": budget.rows,
        }
        for budget in resolve_percentage_budgets(
            len(y_train), len(np.unique(y_train)), percentages
        )
    ]
    protocol_identity = {
        "protocol_version": 3,
        "budget_denominator": budget_denominator,
        "budget_reference_rows": len(y_train),
        "context_source_pool": budget_denominator,
        "n_outer_train": len(data.train_indices) + len(data.validation_indices),
        "n_inner_train": len(data.train_indices),
        "preprocessing_fit": data.metadata.get("preprocessing_fit"),
        "protocol": (
            "class-balanced random real-row contexts evaluated on untouched test data"
        ),
        "dataset": data.metadata,
        "seed": int(seed),
        "validation_size": float(validation_size),
        "validation_seed": (None if validation_seed is None else int(validation_seed)),
        "preprocessing": preprocessing,
        "budgets": budgets,
        "train_indices_sha256": _indices_sha256(data.train_indices),
        "validation_indices_sha256": _indices_sha256(data.validation_indices),
        "test_indices_sha256": _indices_sha256(data.test_indices),
    }
    run_id = hashlib.sha256(
        json.dumps(protocol_identity, sort_keys=True).encode()
    ).hexdigest()[:20]
    run_dir = root / "random_balanced" / run_id
    evaluator_dir = run_dir / "evaluations" / evaluator_name
    evaluator_dir.mkdir(parents=True, exist_ok=True)

    model = dict(model or {})
    if evaluator_name in {"tabpfn", "tabfm"}:
        model.setdefault("prediction_batch_size", 4096)
    checkpoint = None
    if evaluator_name == "tabdpt":
        checkpoint = resolve_checkpoint(model)
        model.setdefault("model_weight_path", checkpoint["path"])
    identity = {
        **protocol_identity,
        "evaluator": evaluator_name,
        "model": evaluation_model_identity(evaluator_name, model),
        "tabdpt_checkpoint": checkpoint,
        "environment": environment_manifest(),
    }
    manifest_path = evaluator_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        existing["model"] = evaluation_model_identity(evaluator_name, existing["model"])
        if json.dumps(existing, sort_keys=True) != json.dumps(identity, sort_keys=True):
            raise ValueError(f"Evaluation identity collision at {evaluator_dir}.")
    else:
        atomic_json(manifest_path, identity)

    evaluator = _final_evaluator(
        evaluator_name, X_test, y_test, model, data.metadata
    )
    rows = []
    for budget in budgets:
        label = f"pct_{budget['percentage']:g}".replace(".", "p")
        unit_path = evaluator_dir / f"{label}_random_balanced.json"
        context_path = evaluator_dir / f"{label}_context.npz"
        probability_path = evaluator_dir / f"{label}_probabilities.npz"
        if unit_path.exists() and context_path.exists() and probability_path.exists():
            unit = json.loads(unit_path.read_text())
            valid = (
                unit.get("status") == "complete"
                and file_sha256(context_path) == unit.get("context_sha256")
                and file_sha256(probability_path) == unit.get("probabilities_sha256")
            )
            if not valid:
                raise ValueError(f"Incomplete or corrupt evaluation unit: {unit_path}.")
            if not resume:
                raise FileExistsError(
                    f"Completed unit exists: {unit_path}; use --resume."
                )
            rows.append(unit)
            continue

        X_context, y_context, local_indices = balanced_random_context(
            X_train, y_train, budget["budget"], random_state=int(seed)
        )
        _atomic_npz(
            context_path,
            X_context=X_context,
            y_context=y_context,
            train_indices=data.train_indices[local_indices],
        )
        if resource_monitor is not None:
            resource_monitor.set_phase(f"evaluation:{label}")
        started = time.perf_counter()
        metrics, probabilities = context_classification_metrics(
            evaluator, X_context, y_context
        )
        elapsed = time.perf_counter() - started
        _atomic_npz(probability_path, probabilities=probabilities, y_test=y_test)
        labels, counts = np.unique(y_context, return_counts=True)
        unit = {
            "status": "complete",
            "method": "random_balanced",
            "context_source": (
                f"{budget_denominator}_class_balanced_random_without_replacement"
            ),
            "budget_denominator": budget_denominator,
            "budget_reference_rows": len(y_train),
            "n_outer_train": len(data.train_indices) + len(data.validation_indices),
            "n_inner_train": len(data.train_indices),
            "preprocessing_fit": data.metadata.get("preprocessing_fit"),
            "evaluator": evaluator_name,
            **budget,
            "seed": int(seed),
            "class_counts": {
                str(label_value): int(count)
                for label_value, count in zip(labels.tolist(), counts.tolist())
            },
            **evaluation_execution_metadata(evaluator_name, model),
            **metrics,
            "evaluation_seconds": elapsed,
            "context_file": str(context_path.relative_to(run_dir)),
            "context_sha256": file_sha256(context_path),
            "probabilities_file": str(probability_path.relative_to(run_dir)),
            "probabilities_sha256": file_sha256(probability_path),
        }
        atomic_json(unit_path, unit)
        rows.append(unit)

    result = {
        "status": "complete",
        "run_id": run_id,
        "dataset": data.metadata,
        "evaluator": evaluator_name,
        "manifest": str(manifest_path.resolve()),
        "evaluation_rows": rows,
    }
    result_path = evaluator_dir / "result.json"
    atomic_json(result_path, result)
    print(json.dumps({"status": "complete", "result": str(result_path)}, indent=2))
    return result


def _models(args):
    models = {
        "tabpfn": {
            "device": args.device,
            "n_estimators": args.tabpfn_n_estimators,
            "model_version": args.tabpfn_version,
            "prediction_batch_size": args.prediction_batch_size,
        },
        "tabfm": {
            "device": args.device,
            "n_estimators": args.tabfm_n_estimators,
            "random_state": args.seed,
            "backend": args.tabfm_backend,
            "prediction_batch_size": args.prediction_batch_size,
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
    if args.tabfm_prediction_batch_size is not None:
        models["tabfm"]["prediction_batch_size"] = args.tabfm_prediction_batch_size
    if getattr(args, "tabfm_checkpoint", None):
        models["tabfm"]["model_checkpoint_path"] = args.tabfm_checkpoint
    if getattr(args, "evaluator", None) == "tabicl":
        models["tabicl"] = {
            "device": args.device,
            "n_estimators": args.tabicl_n_estimators,
            "checkpoint_path": args.tabicl_checkpoint,
            "checkpoint_sha256": args.tabicl_checkpoint_sha256,
            "random_state": args.seed,
            "prediction_batch_size": args.prediction_batch_size,
        }
    return models


def parse_ensemble(value):
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected auto or a positive integer") from error
    if count <= 0:
        raise argparse.ArgumentTypeError("Expected auto or a positive integer")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Random-baseline artifact root")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--evaluator", choices=SUPPORTED_EVALUATORS, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--validation-seed", type=int, default=None)
    parser.add_argument("--preprocessing", choices=("legacy", "modern"), default="modern")
    parser.add_argument("--preprocessing-fit", choices=("inner_train", "outer_train"), default="inner_train")
    parser.add_argument("--budget-denominator", choices=("outer_train", "inner_train"), default="outer_train",
                        help="outer_train uses all official training rows without a validation holdout.")
    parser.add_argument(
        "--percentages", nargs="+", type=float, default=[1, 2, 4, 8, 16]
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prediction-batch-size", type=int, default=4096,
                        help="Test query batch for TabPFN/TabFM; every test row is evaluated.")
    parser.add_argument("--tabpfn-version", choices=("2.5", "3"), default="3")
    parser.add_argument("--tabpfn-n-estimators", type=parse_ensemble, default="auto")
    parser.add_argument("--resource-sample-interval", type=float, default=2.0)
    parser.add_argument("--tabfm-prediction-batch-size", type=positive_prediction_batch_size,
                        help="Maximum test rows per TabFM prediction call; default is unbatched.")
    parser.add_argument("--tabfm-n-estimators", type=int, default=8)
    parser.add_argument("--tabfm-checkpoint")
    parser.add_argument(
        "--tabfm-backend", choices=("pytorch", "jax"), default="pytorch"
    )
    parser.add_argument("--tabdpt-n-ensembles", type=int, default=8)
    parser.add_argument("--tabdpt-batch-size", type=int, default=4096)
    parser.add_argument("--tabicl-checkpoint")
    parser.add_argument("--tabicl-checkpoint-sha256")
    parser.add_argument("--tabicl-n-estimators", type=int, default=8)
    parser.add_argument("--model-weight-path")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.evaluator == "tabicl" and (
        not args.tabicl_checkpoint or not args.tabicl_checkpoint_sha256 or args.tabicl_n_estimators < 1
    ):
        parser.error("TabICL requires a local checkpoint, its SHA-256, and a positive estimator count.")
    if args.prediction_batch_size < 1:
        parser.error("prediction-batch-size must be positive.")
    if not 0 <= args.validation_size < 1 or (
        args.budget_denominator == "inner_train" and args.validation_size == 0
    ):
        parser.error("validation-size must lie in [0, 1); historical inner mode requires a holdout.")
    if any(value <= 0 or value > 100 for value in args.percentages):
        parser.error("percentages must lie in (0, 100].")
    monitor = ResourceMonitor(
        Path(args.root) / "resources" / f"task_{args.task_id}_seed_{args.seed}",
        {"task_id": args.task_id, "seed": args.seed, "repeat": args.repeat,
         "fold": args.fold, "sample": args.sample, "evaluator": args.evaluator},
        interval_seconds=args.resource_sample_interval,
    )
    monitor.start()
    try:
        result = evaluate(
            args.root,
            args.task_id,
            args.evaluator,
            repeat=args.repeat,
            fold=args.fold,
            sample=args.sample,
            seed=args.seed,
            validation_size=args.validation_size,
            validation_seed=args.validation_seed,
            preprocessing=args.preprocessing,
            preprocessing_fit=args.preprocessing_fit,
            budget_denominator=args.budget_denominator,
            percentages=args.percentages,
            model=_models(args)[args.evaluator],
            resume=args.resume,
            resource_monitor=monitor,
        )
    except BaseException as error:
        monitor.finish(status="failed", error=error)
        raise
    monitor.finish(status="complete")
    return result



if __name__ == "__main__":
    main()
