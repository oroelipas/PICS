#!/usr/bin/env python3
"""Evaluate frozen SFLSDE contexts on another model, preserving source artifacts."""
from __future__ import annotations
from contextlib import nullcontext
from tfm_cc.supervised_context_selection.evaluators import tabfm_classification_config

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from tfm_cc.supervised_context_selection.benchmark_data import load_openml_benchmark
from tfm_cc.supervised_context_selection.campaign import atomic_json, file_sha256
from tfm_cc.supervised_context_selection.evaluators import (
    ClassifierEvaluator, TabDPTEvaluator, TabPFNEvaluator, context_classification_metrics,
    positive_prediction_batch_size,
)
from tfm_cc.supervised_context_selection.synthetic_campaign import _atomic_npz


class PredictionBlocks:
    """Fit once and retain row order while bounding prediction memory."""
    def __init__(self, classifier, batch_size):
        if batch_size < 1:
            raise ValueError("Prediction batch size must be positive")
        self.classifier, self.batch_size = classifier, batch_size

    def fit(self, X, y):
        self.classifier.fit(X, y)
        self.classes_ = self.classifier.classes_
        return self

    def predict_proba(self, X):
        session = (self.classifier.prediction_session()
                   if len(X) > self.batch_size and hasattr(self.classifier, "prediction_session")
                   else nullcontext())
        with session:
            return self._predict_blocks(X)

    def _predict_blocks(self, X):
        return np.concatenate([
            self.classifier.predict_proba(X[start:start + self.batch_size])
            for start in range(0, len(X), self.batch_size)
        ], axis=0)


def check_file(path, expected):
    if not path.is_file() or file_sha256(path) != expected:
        raise ValueError(f"Missing or modified artifact: {path}")


def load_source(task):
    path = Path(task["source_result"])
    check_file(path, task["source_result_sha256"])
    result = json.loads(path.read_text())
    source_manifest = path.parent / "manifest.json"
    check_file(source_manifest, task["source_manifest_sha256"])
    manifest = json.loads(source_manifest.read_text())
    dataset, config = result["dataset"], result["config"]
    if result["status"] != "complete" or dataset["task_id"] != task["task_id"]:
        raise ValueError("Source status/task mismatch")
    rows = result["search_rows"]
    if len(rows) != len(config["percentages"]) or any(r["status"] != "complete" for r in rows):
        raise ValueError("Source budgets incomplete or duplicated")
    if sorted(r["percentage"] for r in rows) != sorted(config["percentages"]):
        raise ValueError("Source budget mismatch")
    for row in rows:
        check_file(path.parent / row["context_file"], row["context_sha256"])
    data = load_openml_benchmark(
        dataset["task_id"], repeat=dataset.get("repeat", 0), fold=dataset.get("fold", 0),
        sample=dataset.get("sample", 0), seed=config["seed"],
        validation_size=dataset["validation_size"], validation_seed=dataset["validation_seed"],
        preprocessing=dataset["preprocessing_mode"],
        preprocessing_fit="outer_train" if dataset["preprocessing_fit"] == "outer_train" else "inner_train",
    )
    for key in ("data_sha256", "preprocessing"):
        if data.metadata[key] != dataset[key]:
            raise ValueError(f"Source reconstruction differs: {key}")
    for key in ("train_indices", "validation_indices", "test_indices"):
        if getattr(data, key).tolist() != manifest[key]:
            raise ValueError(f"Source reconstruction differs: {key}")
    return path, result, data


def _target_evaluator(backend, X_test, y_test, model, metadata=None):
    if backend == "tabpfn":
        import os
        checkpoint = Path(model["checkpoint_path"]).resolve()
        if checkpoint.name != "tabpfn-v3-classifier-v3_default.ckpt":
            raise ValueError("Expected the default TabPFNv3 classifier checkpoint")
        os.environ["TABPFN_MODEL_CACHE_DIR"] = str(checkpoint.parent)
        return TabPFNEvaluator(
            X_test, y_test, device="cuda", model_version="3", n_estimators=8,
            random_state=0, auto_scale_n_estimators=False,
            categorical_features=(metadata or {}).get("categorical_indices", ()),
            prediction_batch_size=model["prediction_batch_size"],
        )
    if backend == "tabfm":
        def factory():
            from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch as tabfm_model
            from safetensors.torch import load_file
            native = tabfm_model.TabFM(**tabfm_classification_config(tabfm_model))
            native.load_state_dict(load_file(model["checkpoint_path"], device="cpu"), strict=True)
            native.to("cuda").eval()
            return TabFMClassifier(model=native, n_estimators=8, random_state=0)
        evaluator = ClassifierEvaluator(X_test, y_test, factory, strict=True, name="TabFM1.0")
    elif backend == "tabicl":
        def factory():
            from tabicl import TabICLClassifier
            return TabICLClassifier(n_estimators=8, random_state=0, device="cuda",
                checkpoint_version=model["checkpoint_version"], model_path=model["checkpoint_path"],
                allow_auto_download=False, batch_size=1, kv_cache=True, n_jobs=4)
        evaluator = ClassifierEvaluator(X_test, y_test, factory, strict=True, name="TabICLv2")
    elif backend == "tabdpt":
        # Use the label-safe pinned TabDPT adapter and its native query batching.
        # context_size=None explicitly retains every supplied optimized row.
        return TabDPTEvaluator(X_test, y_test, model_weight_path=model["checkpoint_path"],
            device=model["device"], n_ensembles=model["n_ensembles"],
            random_state=model["random_state"], context_size=None,
            batch_size=model["prediction_batch_size"], use_flash=model["use_flash"],
            compile=model["compile"])
    else:
        raise ValueError(f"Unsupported transfer target: {backend}")
    evaluator._classifier = PredictionBlocks(evaluator.classifier, model["prediction_batch_size"])
    return evaluator


def evaluate(manifest_path, index, *, verify_only=False):
    campaign = json.loads(Path(manifest_path).read_text())
    task = campaign["tasks"][index]
    backend = task["target"]
    if backend not in ("tabicl", "tabfm", "tabdpt", "tabpfn"):
        raise ValueError(f"Unsupported transfer target: {backend}")
    source, result, data = load_source(task)
    model = dict(campaign["models"][backend])
    if backend == "tabdpt":
        if version("tabdpt") != "1.2.0":
            raise RuntimeError("This adapter requires tabdpt==1.2.0")
        defaults = {"device": "cuda", "n_ensembles": 8, "random_state": 0,
                    "prediction_batch_size": 4096, "context_size": None,
                    "use_flash": False, "compile": False}
        model = {**defaults, **model}
        if model["context_size"] is not None:
            raise ValueError("Transfer must use the complete saved context")
    model["prediction_batch_size"] = positive_prediction_batch_size(model["prediction_batch_size"])
    if model["prediction_batch_size"] is None:
        raise ValueError("Transfer prediction batch size must be positive")
    check_file(Path(model["checkpoint_path"]), model["checkpoint_sha256"])
    X_test, y_test = data.subset(data.test_indices)
    output_root = Path(campaign["output_root"]).resolve()
    if output_root.is_relative_to(source.parent.resolve()):
        raise ValueError("Transfer output must belong to a separate campaign, outside the source run")
    directory = output_root / "data" / str(task["task_id"]) / backend
    packages = ("tabicl", "tabfm", "torch", "numpy", "scikit-learn")
    if backend == "tabdpt":
        packages = ("tabdpt", "torch", "numpy", "scikit-learn")
    elif backend == "tabpfn":
        packages = ("tabpfn", "torch", "numpy", "scikit-learn")
    identity = {"protocol": "unchanged-source-context-transfer-v1", "task": task,
                "model": model, "source_config": result["config"],
                "source_dataset": result["dataset"], "code_commit": campaign["code_commit"],
                "packages": {p: version(p) for p in packages}}
    root = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
    actual_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual_commit != campaign["code_commit"]:
        raise ValueError("Evaluation checkout commit differs from frozen campaign")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Evaluation checkout has modified tracked files")
    if verify_only:
        print(json.dumps({"task_id": task["task_id"], "target": backend, "source_verified": True,
                          "test_rows": len(y_test), "context_budgets": [r["budget"] for r in result["search_rows"]]}))
        return
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "manifest.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Output identity collision")
    lock = directory / "running.lock"
    with lock.open("x") as stream:
        stream.write(json.dumps({"pid_start": time.time()}))
    started = time.perf_counter()
    units = []
    try:
        atomic_json(identity_path, identity)
        evaluator = _target_evaluator(backend, X_test, y_test, model, data.metadata)
        for row in sorted(result["search_rows"], key=lambda row: row["percentage"]):
            label = f"pct_{row['percentage']:g}"
            unit_path = directory / f"{label}.json"
            probability_path = directory / f"{label}_probabilities.npz"
            if unit_path.exists():
                unit = json.loads(unit_path.read_text())
                check_file(probability_path, unit["probabilities_sha256"])
                if unit["context_sha256"] != row["context_sha256"] or unit["status"] != "complete":
                    raise ValueError("Saved unit/source mismatch")
                units.append(unit)
                continue
            context_path = source.parent / row["context_file"]
            with np.load(context_path, allow_pickle=False) as context:
                X_context, y_context = context["X_context"], context["y_context"]
            if len(y_context) != row["budget"] or not np.array_equal(np.unique(y_context), np.unique(y_test)):
                raise ValueError("Context budget/classes mismatch")
            before = time.perf_counter()
            metrics, probabilities = context_classification_metrics(evaluator, X_context, y_context)
            elapsed = time.perf_counter() - before
            _atomic_npz(probability_path, probabilities=probabilities, y_test=y_test,
                        classes=np.asarray(evaluator.classifier.classes_), test_indices=data.test_indices)
            import torch
            unit = {"status": "complete", "task_id": task["task_id"],
                    "dataset_name": result["dataset"]["dataset_name"], "evaluator": backend,
                    "method": "sflsde", "percentage": row["percentage"], "budget": row["budget"],
                    "effective_percentage": row["effective_percentage"], "context_sha256": row["context_sha256"],
                    "source_result_sha256": task["source_result_sha256"], "n_test": len(y_test),
                    "evaluation_seconds": elapsed, "probabilities_file": probability_path.name,
                    "probabilities_sha256": file_sha256(probability_path), "classes": evaluator.classifier.classes_.tolist(),
                    "gpu": torch.cuda.get_device_name(0), "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
                    **metrics}
            atomic_json(unit_path, unit)
            print(json.dumps(unit), flush=True)
            units.append(unit)
        atomic_json(directory / "result.json", {"status": "complete", "task": task,
                    "rows": units, "elapsed_seconds": time.perf_counter() - started})
        check_file(source, task["source_result_sha256"])
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    evaluate(args.manifest, args.index, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
