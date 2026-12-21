"""Independent full-outer-training controls with explicit, uncapped provenance."""
from __future__ import annotations
from tfm_cc.supervised_context_selection.evaluators import tabfm_classification_config

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import accuracy_score, log_loss

from .benchmark_data import load_openml_benchmark
from .campaign import atomic_json, environment_manifest, file_sha256
from .evaluators import tabfm_classification_config, classification_auc, TabDPTClassifierAdapter, load_tabfm_pytorch


def _indices_sha256(values):
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def _atomic_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _cuda_memory_tracking(device):
    if not str(device).startswith("cuda"):
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda


_CHECKPOINT_DIGESTS = {}


def checkpoint_sha256(path):
    """Cache verified immutable weights by file identity; detect real file updates."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if key not in _CHECKPOINT_DIGESTS:
        _CHECKPOINT_DIGESTS[key] = file_sha256(path)
    return _CHECKPOINT_DIGESTS[key]


SUPPORTED_MODELS = ("tabpfn", "tabdpt", "tabicl", "tabfm")


def _classifier(model):
    backend = model.get("backend", "tabpfn")
    if model.get("optimize_inference", False):
        from .adaptive_inference import PredictionBlocks
        if backend in ("tabfm", "tabicl"):
            from .inference_acceleration import make_classifier
            classifier = make_classifier(
                backend, model, ensemble_batch_size=model["ensemble_batch_size"],
                cache_context=backend == "tabfm", stream_test=backend == "tabfm",
                prediction_batch_size=model["prediction_batch_size"],
                power_workers=model["preprocessing_jobs"])
        elif backend == "tabdpt":
            classifier = TabDPTClassifierAdapter(
                device=model["device"], n_ensembles=model["n_estimators"],
                random_state=model["random_state"], context_size=None,
                batch_size=model["prediction_batch_size"],
                model_weight_path=model["checkpoint_path"], use_flash=False, compile=False)
        else:
            raise ValueError(f"Unsupported optimized backend: {backend}")
        if backend == "tabfm" and not model.get("cache_context", True):
            classifier._disable_context_cache = True
        wrapped = PredictionBlocks(classifier, model["prediction_batch_size"], adaptive=True)
        wrapped.safe_tabfm_memory = backend == "tabfm"
        wrapped.max_test_rows = model["n_test_rows"]
        return wrapped
    if backend == "tabdpt":
        return TabDPTClassifierAdapter(
            device=model["device"], n_ensembles=model["n_estimators"],
            random_state=model["random_state"], context_size=None,
            batch_size=model["prediction_batch_size"],
            model_weight_path=model["checkpoint_path"], use_flash=False, compile=False,
        )
    if backend == "tabicl":
        from tabicl import TabICLClassifier
        return TabICLClassifier(
            device=model["device"], n_estimators=model["n_estimators"],
            random_state=model["random_state"], model_path=model["checkpoint_path"],
            checkpoint_version=model["checkpoint_version"],
            allow_auto_download=model["checkpoint_path"] is None,
            batch_size=1, kv_cache=True, n_jobs=1,
        )
    if backend == "tabfm":
        from tabfm import TabFMClassifier, tabfm_v1_0_0_pytorch
        checkpoint = model["checkpoint_path"]
        if checkpoint is not None:
            # Explicit TabFM checkpoints use the safetensors format, including
            # Hugging Face blob paths whose resolved filenames have no suffix.
            # Match the existing transfer loader without pickle deserialization.
            from safetensors.torch import load_file
            native = tabfm_v1_0_0_pytorch.TabFM(
                **tabfm_classification_config(tabfm_v1_0_0_pytorch))
            native.load_state_dict(load_file(checkpoint, device="cpu"), strict=True)
            native.to(model["device"]).eval()
        else:
            native = load_tabfm_pytorch(tabfm_v1_0_0_pytorch,
                                       checkpoint, model["device"], True)
        return TabFMClassifier(model=native, n_estimators=model["n_estimators"],
                               random_state=model["random_state"])
    if backend != "tabpfn":
        raise ValueError(f"Unsupported model: {backend}")
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    version = {"2.5": ModelVersion.V2_5, "3": ModelVersion.V3}[model["model_version"]]
    return TabPFNClassifier.create_default_for_version(
        version, device=model["device"], n_estimators=model["n_estimators"],
        random_state=model["random_state"], ignore_pretraining_limits=True,
        fit_mode=model["fit_mode"], memory_saving_mode="auto",
        n_preprocessing_jobs=1, inference_config={"SUBSAMPLE_SAMPLES": None},
    )


def evaluate(root, task_id, *, repeat=0, fold=0, sample=0, seed=0,
             preprocessing="legacy", model_version="3", n_estimators=8,
             backend="tabpfn", checkpoint_path=None,
             optimize_inference=False, ensemble_batch_size=None, preprocessing_jobs=4,
             cache_context=True, precision="float32",
             device="cuda", prediction_batch_size=4096, fit_mode="fit_with_cache", resume=False,
             resource_monitor=None, data_loader=None, classifier_factory=None):
    """Fit every official outer-training row and evaluate untouched outer test.

    Prediction batching bounds test-query memory only; every batch uses the same
    complete training context. No context cap, selection, artificial validation
    holdout, optimization, or resource-error subsampling is permitted.
    """
    if precision not in ("float32", "bfloat16") or (precision != "float32" and backend != "tabfm"):
        raise ValueError("BF16 precision is supported only for TabFM")
    if precision == "bfloat16" and not optimize_inference:
        raise ValueError("BF16 requires the optimized TabFM adapter")
    if preprocessing_jobs < 1 or (ensemble_batch_size is not None and ensemble_batch_size < 1):
        raise ValueError("Preprocessing jobs and ensemble batch size must be positive")
    if backend not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {backend}")
    if backend == "tabpfn" and checkpoint_path is not None:
        raise ValueError("checkpoint_path is supported for TabDPT, TabICL and TabFM only")
    if fit_mode not in ("fit_with_cache", "fit_preprocessors"):
        raise ValueError("Unsupported fit mode")
    if n_estimators < 1 or prediction_batch_size < 1:
        raise ValueError("Ensemble count and prediction batch size must be positive")
    if model_version not in ("2.5", "3") or preprocessing not in ("legacy", "modern"):
        raise ValueError("Unsupported model version or preprocessing")
    if resource_monitor is not None:
        resource_monitor.set_phase("prepare_outer_train")
    loader = data_loader or load_openml_benchmark
    data = loader(int(task_id), repeat=int(repeat), fold=int(fold), sample=int(sample),
                  seed=int(seed), validation_size=0., validation_seed=None,
                  preprocessing=preprocessing, preprocessing_fit="outer_train")
    outer = np.asarray(data.outer_train_indices)
    test = np.asarray(data.test_indices)
    if len(data.validation_indices) or not np.array_equal(outer, data.train_indices):
        raise ValueError("Full-outer baseline must have no validation holdout")
    if len(np.unique(outer)) != len(outer) or np.intersect1d(outer, test).size:
        raise ValueError("Invalid or overlapping outer-training/test indices")
    X_context, y_context = data.subset(outer)
    X_test, y_test = data.subset(test)
    if len(y_context) != data.metadata["n_outer_train"]:
        raise ValueError("Context must contain every outer-training row")
    model = {"model_version": model_version, "n_estimators": int(n_estimators),
             "random_state": int(seed), "device": device,
             "ignore_pretraining_limits": True, "fit_mode": fit_mode,
             "memory_saving_mode": "auto", "n_preprocessing_jobs": 1,
             "inference_config": {"SUBSAMPLE_SAMPLES": None}}
    if backend != "tabpfn":
        checkpoint = None
        checkpoint_hash = None
        if checkpoint_path is not None:
            path = Path(checkpoint_path).expanduser().resolve()
            if backend == "tabfm" and path.is_dir():
                candidates = (path / "classification/model.safetensors", path / "model.safetensors")
                path = next((candidate for candidate in candidates if candidate.is_file()), path)
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {path}")
            checkpoint, checkpoint_hash = str(path), checkpoint_sha256(path)
        model = {"backend": backend, "n_estimators": int(n_estimators),
                 "random_state": int(seed), "device": device,
                 "checkpoint_path": checkpoint, "checkpoint_sha256": checkpoint_hash}
        if backend == "tabdpt":
            model.update(context_size=None, prediction_batch_size=int(prediction_batch_size),
                         use_flash=False, compile=False)
        elif backend == "tabicl":
            model.update(checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
                         batch_size=1, kv_cache=True, n_jobs=1)
        else:
            model.update(model_version="1.0", implementation="pytorch")
        if optimize_inference:
            group = ensemble_batch_size or {"tabicl": 4, "tabfm": 2, "tabdpt": 1}[backend]
            model.update(optimize_inference=True, ensemble_batch_size=group,
                         prediction_batch_size=int(prediction_batch_size),
                         preprocessing_jobs=int(preprocessing_jobs), n_test_rows=len(y_test),
                         adaptive_memory=True)
            if backend == "tabicl":
                model.update(batch_size=group, n_jobs=int(preprocessing_jobs))
            elif backend == "tabfm":
                model.update(cache_context=bool(cache_context), stream_test=bool(cache_context), precision=precision,
                             power_workers=int(preprocessing_jobs))
                if precision == "bfloat16":
                    model["precision_policy"] = "BF16 large weights/activations/KV; FP32 Fourier inputs/coefficients, RMSNorm/scales, final norm/decoder; FP32 efficient SDPA on pre-Ampere CUDA"
    environment = environment_manifest()
    identity = {"protocol_version": 1, "method": "full", "evaluator": backend,
                "protocol": "Uncapped full official outer train; held-out outer-test evaluation",
                "dataset": data.metadata, "seed": int(seed), "model": model,
                "validation_size": 0., "context_source_pool": "outer_train",
                "budget_denominator": "outer_train", "context_cap": None,
                "prediction_batch_size": int(prediction_batch_size),
                "outer_train_indices_sha256": _indices_sha256(outer),
                "test_indices_sha256": _indices_sha256(test),
                "source_sha256": environment["source_sha256"]}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = Path(root).resolve() / "full_context" / run_id / "evaluations" / backend
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    result_path = directory / "result.json"
    probability_path = directory / "full_probabilities.npz"
    split_path = directory / "split_indices.npz"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["identity"] != identity:
        raise ValueError(f"Baseline identity collision at {directory}")
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        row = saved["evaluation_rows"][0]
        if (saved.get("status") != "complete" or row["budget"] != len(outer)
            or not probability_path.exists() or not split_path.exists()
            or file_sha256(probability_path) != row["probabilities_sha256"]
            or file_sha256(split_path) != saved["split_indices_sha256"]):
            raise ValueError("Incomplete or corrupt saved full-context result")
        if not resume:
            raise FileExistsError(f"Completed baseline exists: {result_path}; use --resume")
        return saved
    lock = directory / "RUNNING.lock"
    with lock.open("x") as stream:
        stream.write(f"pid={os.getpid()}\n")
    started = time.perf_counter()
    try:
        atomic_json(manifest_path, {"identity": identity, "environment": environment})
        _atomic_npz(split_path, outer_train_indices=outer, test_indices=test,
                    validation_indices=data.validation_indices)
        factory = classifier_factory or _classifier
        cuda_tracker = _cuda_memory_tracking(device)
        classifier = factory(model)
        if resource_monitor is not None:
            resource_monitor.set_phase("fit_full_outer_train")
        fit_started = time.perf_counter()
        classifier.fit(X_context, y_context)
        if cuda_tracker is not None:
            cuda_tracker.synchronize()
        fit_seconds = time.perf_counter() - fit_started
        if resource_monitor is not None:
            resource_monitor.set_phase("predict_outer_test")
        predict_started = time.perf_counter()
        if model.get("optimize_inference", False):
            # Streaming TabFM must see all queries in one call so each group's
            # full training K/V is prefetched once and reused over all blocks.
            probabilities = np.asarray(classifier.predict_proba(X_test), dtype=float)
        else:
            chunks = []
            for offset in range(0, len(y_test), prediction_batch_size):
                chunks.append(np.asarray(classifier.predict_proba(X_test[offset:offset + prediction_batch_size]), dtype=float))
            probabilities = np.vstack(chunks)
        classes = np.asarray(classifier.classes_)
        if (probabilities.shape != (len(y_test), len(classes))
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid held-out probabilities")
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        if cuda_tracker is not None:
            cuda_tracker.synchronize()
        predict_seconds = time.perf_counter() - predict_started
        cuda_memory = {} if cuda_tracker is None else {
            "torch_peak_allocated_bytes": cuda_tracker.max_memory_allocated(),
            "torch_peak_reserved_bytes": cuda_tracker.max_memory_reserved(),
        }
        metrics = {"auc": float(classification_auc(y_test, probabilities, classes)),
                   "accuracy": float(accuracy_score(y_test, classes[probabilities.argmax(axis=1)])),
                   "log_loss": float(log_loss(y_test, probabilities, labels=classes))}
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("Nonfinite held-out metric")
        _atomic_npz(probability_path, probabilities=probabilities, y_test=y_test, classes=classes)
        row = {"status": "complete", "method": "full", "evaluator": backend,
               "percentage": 100., "budget": len(y_context), "context_size": len(y_context),
               "context_source_pool": "outer_train", "budget_denominator": "outer_train",
               "budget_reference_rows": len(outer), "n_outer_train": len(outer),
               "n_inner_train": len(outer), "context_cap": None, "capped": False,
               "effective_percentage": 100., "evaluation_split": "test", "seed": int(seed),
               "preprocessing_fit": data.metadata["preprocessing_fit"],
               "preprocessing_mode": preprocessing, **metrics,
               "fit_seconds": fit_seconds, "prediction_seconds": predict_seconds,
               "evaluation_seconds": fit_seconds + predict_seconds, **cuda_memory,
               "probabilities_file": probability_path.name,
               "probabilities_sha256": file_sha256(probability_path)}
        if backend == "tabfm":
            row["precision"] = model.get("precision", "float32")
        if model.get("optimize_inference", False) and hasattr(classifier, "execution_settings"):
            row["inference_execution"] = classifier.execution_settings()
            row["memory_fallbacks"] = list(classifier.fallbacks)
        result = {"status": "complete", "run_id": run_id, "dataset": data.metadata,
                  "config": {**identity, "evaluation_models": {backend: model}},
                  "seed": int(seed), "budget_denominator": "outer_train",
                  "preprocessing_fit": data.metadata["preprocessing_fit"],
                  "n_outer_train": len(outer), "n_inner_train": len(outer),
                  "manifest": str(manifest_path), "split_indices_file": split_path.name,
                  "split_indices_sha256": file_sha256(split_path), "evaluation_rows": [row],
                  "total_seconds": time.perf_counter() - started}
        atomic_json(result_path, result)
        print(json.dumps({"status": "complete", "task_id": task_id,
                          "outer_rows": len(outer), "auc": row["auc"], "result": str(result_path)}), flush=True)
        return result
    except BaseException as error:
        atomic_json(directory / "failure.json", {"status": "failed", "type": type(error).__name__,
                    "message": str(error), "context_cap": None,
                    "n_outer_train": len(outer), "seed": int(seed)})
        raise
    finally:
        lock.unlink(missing_ok=True)
