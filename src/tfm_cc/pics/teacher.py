"""Five-fold out-of-fold PICS predictions and their provenance."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from tfm_cc.context_compression.artifacts import atomic_npz as _atomic_npz
from tfm_cc.models.factories import make_search_evaluator
from tfm_cc.data.features import FoldPreparedClassifier
from tfm_cc.models import stage_timing
from tfm_cc.data.benchmark import UnsupportedTaskError
from tfm_cc.data.artifacts import atomic_json, file_sha256
from tfm_cc.models.evaluators import TabPFNEvaluator
from .teacher_cache import teacher_identity


TABPFN_TEACHER_ESTIMATORS = 8

def validate_tabpfn_teacher_estimators(value):
    if int(value) == 2:
        raise ValueError("PICS reserves the two-estimator TabPFN configuration for student search.")

def _five_fold_targets_locked(raw, y, indices, model, output, *, seed=0, resume=False,
                      categorical_indices=(), preprocessing="legacy", environment=None,
                      classifier_factory=None, _identity=None):
    """Generate exactly one out-of-fold target per training row, without test access."""
    started = time.perf_counter()
    raw = pd.DataFrame(raw).reset_index(drop=True)
    y, indices = np.asarray(y), np.asarray(indices)
    classes, counts = np.unique(y, return_counts=True)
    if len(raw) != len(y) or len(indices) != len(y) or len(np.unique(indices)) != len(y):
        raise ValueError("Training rows, labels and unique indices must align.")
    if len(classes) < 2 or counts.min() < 5:
        raise UnsupportedTaskError("Five-fold stratification requires five rows per class.")
    identity = _identity
    cache=Path(output)/hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    manifest, state=cache/"manifest.json", cache/"state.json"
    if manifest.exists():
        stored_identity = json.loads(manifest.read_text())
        stored_identity.pop("source_references", None)
        if stored_identity != identity:
            raise ValueError("Teacher cache identity collision.")
    else:
        atomic_json(manifest,identity)
    probabilities=np.zeros((len(y),len(classes)),dtype=float)
    assignments=np.full(len(y),-1,dtype=int)
    completed=0; previous_seconds=0.0
    fold_timings=[]
    fold_query_batches=[]
    if state.exists():
        saved=json.loads(state.read_text())
        if file_sha256(cache/saved["file"]) != saved["sha256"]:
            raise ValueError("Corrupt teacher cache.")
        with np.load(cache/saved["file"],allow_pickle=False) as arrays:
            probabilities=arrays["probabilities"]; assignments=arrays["fold_assignments"]
            if not np.array_equal(arrays["classes"], classes):
                raise ValueError("Teacher cached class order mismatch")
            if not np.array_equal(arrays["train_indices"],indices):
                raise ValueError("Teacher row order mismatch.")
        completed=saved["completed_folds"]; previous_seconds=saved["compute_seconds"]
        fold_timings=saved.get("fold_timings", [])
        fold_query_batches=saved.get("fold_query_batches", [])
        if probabilities.shape != (len(y),len(classes)) or assignments.shape != (len(y),) or not 0 <= completed <= 5:
            raise ValueError("Invalid cache dimensions.")
        mask=assignments>=0
        if not np.isfinite(probabilities).all() or (probabilities<0).any() or not np.allclose(probabilities[mask].sum(axis=1),1):
            raise ValueError("Invalid cached probabilities.")
    compute_started=time.perf_counter()
    classifier=None
    for fold,(train,query) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(raw,y)):
        if fold < completed:
            if not np.all(assignments[query]==fold):
                raise ValueError("Cached fold assignment mismatch.")
            continue
        # Raw teacher inputs: native preprocessing fits exclusively on four folds.
        if classifier is None:
            if classifier_factory:
                classifier = classifier_factory()
            else:
                classifier = TabPFNEvaluator(np.zeros((len(y), raw.shape[1])), y,
                                            categorical_features=categorical_indices,
                                            **model).classifier_factory()
        fold_started=time.perf_counter()
        before=stage_timing.snapshot(classifier)
        if hasattr(classifier, 'set_prediction_rows'):
            classifier.set_prediction_rows(len(query))
        stage_timing.fit(classifier, raw.iloc[train], y[train])
        batch_size = model.get("prediction_batch_size", 4096)
        if batch_size == "api":
            from tfm_cc.context_compression.prior_labs import api_query_batch_size
            batch_size = api_query_batch_size(model["model_path"], len(train), raw.iloc[query])
        predicted = np.concatenate([
            np.asarray(stage_timing.predict(classifier, raw.iloc[query[start:start+batch_size]]), dtype=float)
            for start in range(0, len(query), batch_size)
        ], axis=0)
        fitted=np.asarray(classifier.classes_)
        if not np.array_equal(np.sort(fitted),classes):
            raise ValueError("Teacher lost a class.")
        positions=[int(np.flatnonzero(fitted==c)[0]) for c in classes]
        if predicted.shape != (len(query),len(classes)) or not np.isfinite(predicted).all() or (predicted<0).any() or (predicted.sum(axis=1)<=0).any():
            raise ValueError("Invalid teacher probabilities.")
        probabilities[query]=predicted[:,positions]/predicted.sum(axis=1,keepdims=True)
        assignments[query]=fold
        fold_query_batches.append(dict(fold=fold, requested=model.get("prediction_batch_size", 4096),
            actual=[min(batch_size, len(query)-start) for start in range(0, len(query), batch_size)]))
        if stage_timing.enabled():
            fold_timings.append(dict(fold=fold, train_rows=len(train), query_rows=len(query),
                fold_seconds=time.perf_counter()-fold_started,
                **stage_timing.difference(classifier, before)))
        filename=f"probabilities_{fold%2}.npz"
        _atomic_npz(cache/filename,probabilities=probabilities,train_indices=indices,
                    classes=classes,fold_assignments=assignments)
        atomic_json(state,dict(completed_folds=fold+1,file=filename,sha256=file_sha256(cache/filename),
                               compute_seconds=previous_seconds+time.perf_counter()-compute_started,
                               status="complete" if fold==4 else "partial",
                               fold_timings=fold_timings, fold_query_batches=fold_query_batches))
        print(f"Teacher OOF: {fold+1}/5 folds; {len(query)} queries",flush=True)
    saved=json.loads(state.read_text())
    if (assignments<0).any():
        raise ValueError("Missing out-of-fold targets.")
    timing=dict(teacher_seconds=saved["compute_seconds"],
                teacher_compute_seconds=time.perf_counter()-compute_started,
                teacher_invocation_seconds=time.perf_counter()-started, teacher_reused=completed==5,
                teacher_timed_rows=len(y),teacher_total_rows=len(y),
                teacher_completed_rows_before=len(y) if completed==5 else 0,
                teacher_protocol="stratified_5fold_oof_tabpfn", teacher_query_batches=fold_query_batches)
    if stage_timing.enabled():
        timing["teacher_fold_timings"]=fold_timings
        timing["teacher_timing_complete"]=len(fold_timings)==5
        timing["teacher_folds_computed_this_invocation"]=5-completed
        for key in ("fit_seconds", "fit_non_kv_seconds", "kv_build_seconds", "predict_seconds"):
            # A fused KV build is inside first-batch prediction and cannot be separated.
            separable = key != "kv_build_seconds" or all(row.get("prediction_strategy") != "fused_kv" for row in fold_timings)
            timing["teacher_"+key]=(sum(row[key] for row in fold_timings)
                if separable and len(fold_timings)==5 and all(key in row for row in fold_timings) else None)
        timing["teacher_fused_kv_first_batch_seconds"] = sum(row.get("fused_kv_first_batch_seconds", 0.0) for row in fold_timings)
    return probabilities,dict(directory=str(cache.resolve()),identity=identity,
                             probabilities_file=saved["file"],probabilities_sha256=saved["sha256"],timing=timing)


def five_fold_targets(raw, y, indices, model, output=None, *, seed=0, resume=True,
                      categorical_indices=(), preprocessing="legacy", environment=None,
                      classifier_factory=None, backend="tabpfn", descriptor=None, provenance=None):
    """Always persist/reuse OOF predictions; resume is retained for older callers."""
    from .teacher_cache import cached_targets
    if backend == "tabpfn" and "n_estimators" in model:
        validate_tabpfn_teacher_estimators(model["n_estimators"])
    return cached_targets(_five_fold_targets_locked, raw, y, indices, model, output,
        seed=seed, categorical_indices=categorical_indices, preprocessing=preprocessing,
        environment=environment, classifier_factory=classifier_factory, backend=backend, descriptor=descriptor, provenance=provenance)


def prepare_teacher_probabilities(raw, y, *, backend="tabpfn-api-3.5-plus", model=None,
                                  seed=0, cache_directory=None, preprocessing="legacy",
                                  classifier_factory=None, cache_identity=None,
                                  data_metadata=None, train_indices=None):
    """Generate/reuse teacher OOF probabilities without constructing any student."""
    raw = pd.DataFrame(raw)
    categorical = [i for i, dtype in enumerate(raw.dtypes) if not pd.api.types.is_numeric_dtype(dtype)]
    if backend.startswith("tabpfn-api-"):
        from tfm_cc.context_compression.prior_labs import teacher_settings
        model = teacher_settings(backend, model)
    else:
        model = dict(model or {})
        if backend == "tabpfn":
            model.setdefault("n_estimators", TABPFN_TEACHER_ESTIMATORS)
            validate_tabpfn_teacher_estimators(model["n_estimators"])
    def configured_teacher():
        if backend.startswith("tabpfn-api-"):
            from tfm_cc.context_compression.prior_labs import make_teacher
            return make_teacher(backend, model, categorical)
        factory = make_search_evaluator(backend, np.zeros(raw.shape), y,
            dict(model, metric="logloss"), {"categorical_indices": categorical}).classifier_factory
        if backend == "tabpfn":
            return factory()
        return FoldPreparedClassifier(factory, preprocessing)
    descriptor = teacher_identity(backend, model, factory=classifier_factory,
        preprocessing="native_tabpfn" if backend == "tabpfn" or backend.startswith("tabpfn-api-") else preprocessing,
        explicit=cache_identity)
    return five_fold_targets(raw, y, np.arange(len(y)), model, cache_directory, seed=seed,
        classifier_factory=classifier_factory or configured_teacher, categorical_indices=categorical,
        backend=backend, descriptor=descriptor,
        provenance=dict(data_metadata=data_metadata or {}, original_train_indices=train_indices))
