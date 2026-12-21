"""PICS method entry point for generating a context from training data."""

import hashlib

import numpy as np
import pandas as pd

from tfm_cc.context_compression.api import CompressionResult
from tfm_cc.models.factories import make_search_evaluator
from tfm_cc.context_compression.preprocessing import prepare_for_method, with_preparation
from tfm_cc.models.evaluators import ClassifierEvaluator
from tfm_cc.baselines.heuristics import balanced_random_context, ratio_stratified_context

from .search import search_context
from .teacher import (
    TABPFN_TEACHER_ESTIMATORS,
    prepare_teacher_probabilities,
    validate_tabpfn_teacher_estimators,
)


class PICSCompressor:
    def __init__(self, *, backend="tabpfn", student_model=None, teacher_model=None,
                 teacher_backend=None, initialization="balanced", preprocessing="legacy", cache_directory=None,
                 classifier_factory=None, teacher_factory=None, teacher_cache_identity=None, **search_options):
        self.teacher_cache_identity = teacher_cache_identity
        if initialization not in {"balanced", "proportional"}:
            raise ValueError("PICS initialization must be balanced or proportional")
        if {"objective", "metric", "lambda_ce", "teacher_folds", "random_state", "bounds", "column_grid"} & search_options.keys():
            raise ValueError("PICS owns KL+0.1CE, five-fold OOF, domains and request seed")
        self.backend, self.student_model, self.teacher_model = backend, student_model, teacher_model
        self.teacher_backend = teacher_backend or backend
        if self.teacher_backend == "tabpfn" and teacher_model is not None:
            validate_tabpfn_teacher_estimators(teacher_model.get("n_estimators", TABPFN_TEACHER_ESTIMATORS))
        self.initialization, self.preprocessing, self.cache_directory = initialization, preprocessing, cache_directory
        self.classifier_factory, self.teacher_factory = classifier_factory, teacher_factory
        self.options = search_options

    def compress(self, request):
        prepared, transform = prepare_for_method(request, policy=self.preprocessing)
        raw = request.X_train
        categorical = [i for i, column in enumerate(pd.DataFrame(raw).dtypes) if not pd.api.types.is_numeric_dtype(column)]
        # Explicit low-level numeric factories are test/backend dependencies, not objectives.
        injected = self.classifier_factory or getattr(request, "classifier_factory", None)
        def defaults(backend, estimators):
            if backend == "tabpfn":
                return dict(model_version="3", n_estimators=estimators, prediction_batch_size=4096,
                    fit_mode="fit_with_cache", reuse_model=True, cache_validation=False,
                    first_batch_policy=True, auto_scale_n_estimators=False)
            if backend == "tabicl":
                return dict(n_estimators=estimators, prediction_batch_size=4096)
            return dict(n_ensembles=estimators, batch_size=4096)
        student_model = {**defaults(self.backend, 2 if self.backend != "tabdpt" else 1), **(self.student_model or {})}
        if self.teacher_backend.startswith("tabpfn-api-"):
            from tfm_cc.context_compression.prior_labs import teacher_settings
            teacher_model = teacher_settings(self.teacher_backend, self.teacher_model)
        else:
            teacher_model = dict(student_model if self.teacher_backend == self.backend else
                                 defaults(self.teacher_backend, 8))
            if self.teacher_backend == "tabpfn":
                teacher_model["n_estimators"] = TABPFN_TEACHER_ESTIMATORS
            teacher_model.update(self.teacher_model or {})
        if injected is None:
            student = make_search_evaluator(self.backend, prepared.X_train, prepared.y_train,
                                            dict(student_model, metric="logloss"), {"categorical_indices": categorical})
        else:
            student = ClassifierEvaluator(prepared.X_train, prepared.y_train, injected, metric="logloss", strict=True)
        student.prediction_batch_size = 4096
        custom_teacher = self.teacher_factory or (injected if self.teacher_backend == self.backend else None)
        targets, evidence = prepare_teacher_probabilities(raw, prepared.y_train,
            backend=self.teacher_backend, model=teacher_model, seed=request.seed,
            cache_directory=self.cache_directory, preprocessing=self.preprocessing,
            classifier_factory=custom_teacher, cache_identity=self.teacher_cache_identity,
            data_metadata=getattr(request, "data_metadata", {}),
            train_indices=getattr(request, "train_indices", None))
        X, y = prepared.X_train, prepared.y_train
        if self.initialization == "balanced":
            Xi, yi, indices = balanced_random_context(X, y, request.budget, random_state=request.seed, preserve_draw_order=True)
        else:
            classes, counts = np.unique(y, return_counts=True)
            Xi, yi, indices = ratio_stratified_context(X, y, request.budget, dict(zip(classes, counts / counts.sum())), random_state=request.seed)
        if transform is None:
            bounds, grid = (0., 1.), None
        else:
            low, high, grid = transform.constraints()
            bounds = (low, high)
        result, recorder, _ = search_context(
            (Xi, yi), (X, y), student, teacher_probabilities=targets, lambda_ce=.1,
            bounds=bounds, column_grid=grid, seed=request.seed, optimizer_options=self.options,
        )
        metadata = dict(result.metadata, objective="kl_plus_balanced_ce", lambda_ce=.1, teacher_folds=5,
            initialization=self.initialization, initial_indices=indices.tolist(),
            initial_context_sha256=hashlib.sha256(np.ascontiguousarray(Xi).tobytes()).hexdigest(),
            teacher_probabilities_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
            teacher_backend=self.teacher_backend, student_backend=self.backend,
            teacher_model=teacher_model, student_model=student_model,
            teacher_timing=evidence["timing"], teacher_cache=dict(directory=evidence["directory"],
                key=evidence["cache_key"], persistent=True, probabilities_file=evidence["probabilities_file"],
                probabilities_sha256=evidence["probabilities_sha256"],
                source_reference=evidence.get("source_reference")), prediction_batch_size=4096,
            fitness=result.fitness, n_evaluations=result.n_evaluations,
            history=[dict(evaluation=row.evaluation, seconds=row.elapsed_seconds, score=row.score) for row in recorder.history])
        return with_preparation(CompressionResult(result.X_context, result.y_context, "pics", request.budget,
                                                  metadata=metadata), transform)
