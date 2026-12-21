"""Supervised objectives for selecting and generating tabular contexts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier


from tfm_cc.models.tabfm import load_tabfm_pytorch, tabfm_classification_config

from . import stage_timing


Metric = Literal["acc", "auc", "logloss", "balanced_logloss"]


def classification_auc(y_true, probabilities, classes) -> float:
    """Return binary or multiclass OVR AUC using explicit class ordering."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    classes = np.asarray(classes)
    try:
        if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
            return 0.0
        if len(classes) == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                labels=classes,
            )
        )
    except (ValueError, IndexError):
        return 0.0


class OneNNEvaluator:
    """Evaluate a candidate context with the native SSMA/SFLSDE 1-NN model."""

    def __init__(self, X_eval, y_eval, metric: Literal["acc", "auc"] = "acc"):
        if metric not in ("acc", "auc"):
            raise ValueError("OneNNEvaluator metric must be 'acc' or 'auc'.")
        self.X_eval = np.asarray(X_eval, dtype=float)
        self.y_eval = np.asarray(y_eval)
        if self.X_eval.ndim != 2 or self.y_eval.ndim != 1:
            raise ValueError("Evaluation features must be 2D and labels must be 1D.")
        if len(self.X_eval) != len(self.y_eval):
            raise ValueError("Evaluation features and labels must have equal length.")
        self.metric = metric
        self.required_classes = np.unique(self.y_eval)
        self.name = f"1NN-{metric}"

    def score(self, X_context, y_context) -> float:
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if (
            X_context.ndim != 2
            or y_context.ndim != 1
            or len(X_context) != len(y_context)
            or len(X_context) == 0
            or not np.array_equal(np.unique(y_context), self.required_classes)
        ):
            return 0.0
        classifier = KNeighborsClassifier(n_neighbors=1).fit(X_context, y_context)
        if self.metric == "acc":
            return float(accuracy_score(self.y_eval, classifier.predict(self.X_eval)))
        return classification_auc(
            self.y_eval,
            classifier.predict_proba(self.X_eval),
            classifier.classes_,
        )


def _predict_evaluation_probabilities(evaluator, classifier):
    """Predict every query in order, reusing this candidate's single fitted context."""
    batch_size = getattr(evaluator, "prediction_batch_size", None)
    X = evaluator.X_eval
    if batch_size is None or len(X) <= batch_size:
        return np.asarray(stage_timing.predict(classifier, X), dtype=float)
    return np.concatenate([
        np.asarray(stage_timing.predict(classifier, X[start:start + batch_size]), dtype=float)
        for start in range(0, len(X), batch_size)
    ], axis=0)


class ClassifierEvaluator:
    """Lazy evaluator for any sklearn-like probabilistic classifier factory."""

    def __init__(
        self,
        X_eval,
        y_eval,
        classifier_factory: Callable[[], Any],
        *,
        metric: Metric = "auc",
        name: str = "classifier",
        strict: bool = False,
    ):
        if metric not in ("acc", "auc", "logloss", "balanced_logloss"):
            raise ValueError(
                "metric must be 'acc', 'auc', 'logloss', or 'balanced_logloss'."
            )
        self.X_eval = np.asarray(X_eval, dtype=float)
        self.y_eval = np.asarray(y_eval)
        self.required_classes = np.unique(self.y_eval)
        self.classifier_factory = classifier_factory
        self.metric = metric
        self.name = name
        self.strict = strict
        self._classifier = None

    @property
    def classifier(self):
        if self._classifier is None:
            self._classifier = self.classifier_factory()
        return self._classifier

    def _invalid_score(self) -> float:
        return -1.0e9 if self.metric in {"logloss", "balanced_logloss"} else 0.0

    def score(self, X_context, y_context) -> float:
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if (
            X_context.ndim != 2
            or y_context.ndim != 1
            or len(X_context) != len(y_context)
            or len(X_context) < 2
            or not np.array_equal(np.unique(y_context), self.required_classes)
        ):
            return self._invalid_score()
        try:
            classifier = self.classifier
            if hasattr(classifier, 'set_prediction_rows'):
                classifier.set_prediction_rows(len(self.X_eval))
            classifier = stage_timing.fit(classifier, X_context, y_context)
            probabilities = _predict_evaluation_probabilities(self, classifier)
            classes = np.asarray(classifier.classes_)
            positions = [int(np.flatnonzero(classes == label)[0]) for label in self.required_classes]
            probabilities = probabilities[:, positions]
            row_sums = probabilities.sum(axis=1, keepdims=True)
            if (
                probabilities.shape != (len(self.y_eval), len(self.required_classes))
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or np.any(row_sums <= 0)
            ):
                raise ValueError("Classifier returned invalid probabilities.")
            # Foundation models commonly return float32 probabilities whose rows
            # differ from one by a few ULPs. Normalize in float64 before log loss.
            probabilities = probabilities / row_sums
        except (ValueError, IndexError, RuntimeError):
            if self.strict:
                raise
            return self._invalid_score()

        if self.metric == "acc":
            predictions = self.required_classes[np.argmax(probabilities, axis=1)]
            return float(accuracy_score(self.y_eval, predictions))
        if self.metric in {"logloss", "balanced_logloss"}:
            sample_weight = None
            if self.metric == "balanced_logloss":
                _, counts = np.unique(self.y_eval, return_counts=True)
                weights = {
                    label: len(self.y_eval) / (len(self.required_classes) * count)
                    for label, count in zip(self.required_classes, counts)
                }
                sample_weight = np.asarray([weights[label] for label in self.y_eval])
            return -float(log_loss(
                self.y_eval,
                probabilities,
                labels=self.required_classes,
                sample_weight=sample_weight,
            ))
        return classification_auc(self.y_eval, probabilities, self.required_classes)


class KLDivergenceEvaluator:
    """Score candidate contexts by fidelity to cached teacher probabilities."""

    def __init__(self, student, teacher_probabilities, *, epsilon=1.0e-12,
                 lambda_ce=0.0):
        self.student = student
        self.X_eval = student.X_eval
        self.y_eval = student.y_eval
        self.required_classes = student.required_classes
        self.epsilon = float(epsilon)
        if not np.isfinite(lambda_ce) or lambda_ce < 0:
            raise ValueError("lambda_ce must be finite and non-negative.")
        self.lambda_ce = float(lambda_ce)
        teacher = np.asarray(teacher_probabilities, dtype=float)
        if teacher.shape != (len(self.y_eval), len(self.required_classes)):
            raise ValueError("Teacher probabilities do not match validation rows/classes.")
        if (
            not np.isfinite(teacher).all()
            or np.any(teacher < 0)
            or np.any(teacher.sum(axis=1) <= 0)
        ):
            raise ValueError("Teacher returned invalid probabilities.")
        self.teacher_probabilities = teacher / teacher.sum(axis=1, keepdims=True)
        self.name = f"{student.name}-KL"

    def score(self, X_context, y_context) -> float:
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if (
            X_context.ndim != 2
            or y_context.ndim != 1
            or len(X_context) != len(y_context)
            or len(X_context) < 2
            or not np.array_equal(np.unique(y_context), self.required_classes)
        ):
            return -1.0e9
        try:
            classifier = self.student.classifier
            if hasattr(classifier, 'set_prediction_rows'):
                classifier.set_prediction_rows(len(self.student.X_eval))
            classifier = stage_timing.fit(classifier, X_context, y_context)
            classes = np.asarray(classifier.classes_)
            positions = [
                int(np.flatnonzero(classes == label)[0])
                for label in self.required_classes
            ]
            probabilities = _predict_evaluation_probabilities(
                self.student, classifier
            )[:, positions]
            row_sums = probabilities.sum(axis=1, keepdims=True)
            if (
                probabilities.shape != self.teacher_probabilities.shape
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or np.any(row_sums <= 0)
            ):
                raise ValueError("Student returned invalid probabilities.")
            probabilities = probabilities / row_sums
        except (ValueError, IndexError, RuntimeError):
            if self.student.strict:
                raise
            return -1.0e9
        teacher = self.teacher_probabilities
        positive = teacher > 0
        divergence = np.sum(
            np.where(
                positive,
                teacher * (
                    np.log(np.clip(teacher, self.epsilon, 1.0))
                    - np.log(np.clip(probabilities, self.epsilon, 1.0))
                ),
                0.0,
            ),
            axis=1,
        )
        loss = float(np.mean(divergence))
        if self.lambda_ce:
            positions = np.searchsorted(self.required_classes, self.y_eval)
            counts = np.bincount(positions, minlength=len(self.required_classes))
            weights = len(self.y_eval) / (len(self.required_classes) * counts[positions])
            ce = -float(np.average(
                np.log(np.clip(probabilities[np.arange(len(positions)), positions],
                               self.epsilon, 1.0)),
                weights=weights,
            ))
            loss += self.lambda_ce * ce
        return -loss


class TabPFNEvaluator(ClassifierEvaluator):
    """Lazy TabPFN evaluator; importing this module does not load TabPFN."""

    def __init__(
        self,
        X_eval,
        y_eval,
        *,
        device: str = "cuda",
        n_estimators: int | Literal["auto"] = 8,
        metric: Metric = "auc",
        categorical_features=None,
        model_version: str = "3",
        random_state: int | None = None,
        reuse_model: bool = True,
        cache_validation: bool = False,
        auto_scale_n_estimators: bool = True,
        prediction_batch_size: int | None = None,
        fit_mode: str = "fit_with_cache",
        first_batch_policy: bool = False,
        inference_precision=None,
    ):
        if fit_mode not in {"fit_with_cache", "fit_preprocessors"}:
            raise ValueError("Unsupported TabPFN fit_mode")
        if str(model_version) not in {"2.5", "3"}:
            raise ValueError("model_version must be '2.5' or '3'.")

        def factory():
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion

            version = {"2.5": ModelVersion.V2_5, "3": ModelVersion.V3}[str(model_version)]
            # Older TabPFN uses 8 + automatic feature-coverage scaling;
            # newer versions expose that default as "auto". Omit the override
            # to preserve the installed version's native automatic behavior.
            kwargs = {} if n_estimators == "auto" else {"n_estimators": n_estimators}
            if random_state is not None:
                kwargs["random_state"] = int(random_state)
            if inference_precision is not None:
                import torch
                precision = {"float32": torch.float32, "float64": torch.float64}.get(
                    inference_precision, inference_precision)
                kwargs["inference_precision"] = precision
            if not auto_scale_n_estimators:
                kwargs["auto_scale_n_estimators"] = False
            if categorical_features is not None:
                kwargs["categorical_features_indices"] = list(categorical_features)
            classifier = TabPFNClassifier
            if fit_mode == "fit_with_cache" and str(model_version) == "3" and first_batch_policy:
                from .tabpfn_first_batch_policy import FirstBatchPolicyTabPFN
                return FirstBatchPolicyTabPFN(
                    batch_size=prediction_batch_size or 4096,
                    reuse_model=reuse_model,
                    classifier_kwargs=dict(device=device, ignore_pretraining_limits=True,
                                           inference_config={"SUBSAMPLE_SAMPLES": None}, **kwargs),
                )
            elif fit_mode == "fit_with_cache" and str(model_version) == "3":
                from .tabpfn_native_kv import native_kv_tabpfn_classifier
                classifier = native_kv_tabpfn_classifier(reuse_model)
            elif cache_validation:
                from .tabpfn_validation_cache import caching_tabpfn_classifier
                classifier = caching_tabpfn_classifier(reuse_model)
            elif reuse_model:
                from .tabpfn_model_reuse import reusing_tabpfn_classifier
                classifier = reusing_tabpfn_classifier()
            return classifier.create_default_for_version(
                version,
                device=device,
                ignore_pretraining_limits=True,
                fit_mode=fit_mode,
                inference_config={"SUBSAMPLE_SAMPLES": None},
                **kwargs,
            )

        if prediction_batch_size is not None and prediction_batch_size < 1:
            raise ValueError("prediction_batch_size must be positive or None.")
        self.prediction_batch_size = prediction_batch_size
        self.model_version = str(model_version)
        self.reuse_model = bool(reuse_model)
        self.cache_validation = bool(cache_validation)
        super().__init__(
            X_eval,
            y_eval,
            factory,
            metric=metric,
            name=f"TabPFN{model_version}-{metric}",
        )


def positive_prediction_batch_size(value):
    """Validate an optional test-row limit without silently truncating floats."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Prediction batch size must be a positive integer.")
    try:
        size = int(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Prediction batch size must be a positive integer.") from error
    if size < 1 or (not isinstance(value, str) and size != value):
        raise ValueError("Prediction batch size must be a positive integer.")
    return size


def evaluation_model_identity(backend, model):
    """Keep row batching out of scientific identity; record it per new unit."""
    identity = dict(model)
    if backend == "tabfm":
        positive_prediction_batch_size(identity.pop("prediction_batch_size", None))
    return identity


def evaluation_execution_metadata(backend, model):
    """Describe the execution strategy without relabeling historical units."""
    if backend != "tabfm":
        return {}
    return {"prediction_batch_size": positive_prediction_batch_size(
        model.get("prediction_batch_size")
    )}


class PredictionBatchedClassifier:
    """Reuse one fitted classifier and predict contiguous test-row batches.

    Intended for row-independent classifiers such as the pinned TabFM adapter.
    Context preprocessing, ensemble generation and class ordering are fitted
    once per context. No context rows are removed and no model is refitted.
    """

    def __init__(self, classifier, batch_size):
        self.classifier = classifier
        self.batch_size = positive_prediction_batch_size(batch_size)
        if self.batch_size is None:
            raise ValueError("Prediction batch size is required.")

    def fit(self, X, y):
        self.classifier.fit(X, y)
        return self

    @property
    def classes_(self):
        return self.classifier.classes_

    def predict_proba(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("Prediction features must be a two-dimensional array.")
        if not len(X):
            return np.empty((0, len(self.classes_)), dtype=float)
        probabilities = None
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            block = np.asarray(self.classifier.predict_proba(X[start:stop]), dtype=float)
            if block.shape != (stop - start, len(self.classes_)):
                raise ValueError("Classifier returned an invalid prediction batch shape.")
            if probabilities is None:
                probabilities = np.empty((len(X), len(self.classes_)), dtype=float)
            probabilities[start:stop] = block
        return probabilities


class TabFMEvaluator(ClassifierEvaluator):
    """Lazy TabFM 1.0 evaluator using the repository's pinned public API."""

    def __init__(
        self,
        X_eval,
        y_eval,
        *,
        device: str = "cuda",
        n_estimators: int = 8,
        metric: Metric = "auc",
        random_state: int = 0,
        backend: str = "pytorch",
        model_checkpoint_path=None,
        model_use_cache: bool = True,
        prediction_batch_size: int | None = None,
    ):
        prediction_batch_size = positive_prediction_batch_size(prediction_batch_size)
        backend = str(backend).lower()
        if backend not in {"pytorch", "jax"}:
            raise ValueError("TabFM backend must be 'pytorch' or 'jax'.")

        def factory():
            from tabfm import TabFMClassifier

            if backend == "pytorch":
                from tabfm import tabfm_v1_0_0_pytorch as tabfm_model

                model = load_tabfm_pytorch(
                    tabfm_model,
                    model_checkpoint_path,
                    device,
                    model_use_cache,
                )
            else:
                from tabfm import tabfm_v1_0_0_jax as tabfm_model

                model = tabfm_model.load(
                    model_type="classification",
                    checkpoint_path=model_checkpoint_path,
                    use_cache=model_use_cache,
                )
            classifier = TabFMClassifier(
                model=model,
                n_estimators=n_estimators,
                random_state=random_state,
            )
            if prediction_batch_size is not None:
                return PredictionBatchedClassifier(classifier, prediction_batch_size)
            return classifier

        if prediction_batch_size is not None and prediction_batch_size < 1:
            raise ValueError("prediction_batch_size must be positive or None.")
        self.prediction_batch_size = prediction_batch_size
        self.backend = backend
        super().__init__(
            X_eval,
            y_eval,
            factory,
            metric=metric,
            name=f"TabFM1.0-{metric}",
            strict=True,
        )


def eval_cap_from_cost(
    n_pool: int,
    n_features: int,
    *,
    cell_budget: int = 40_000,
    minimum: int = 200,
    maximum: int = 2_000,
) -> int:
    """Bound expensive fitness evaluation by an approximate cell budget."""
    n_pool = int(n_pool)
    n_features = max(1, int(n_features))
    if n_pool < 0:
        raise ValueError("n_pool cannot be negative.")
    if not cell_budget:
        return n_pool
    return int(
        min(
            n_pool,
            max(min(int(minimum), n_pool), min(int(maximum), int(cell_budget) // n_features)),
        )
    )


class TabDPTClassifierAdapter:
    """Sklearn-shaped, label-safe adapter for the pinned TabDPT-Turbo API.

    None context_size uses every supplied row. A finite cap explicitly enables
    model-internal reduction; this is distinct from the external SSMA budget.
    """

    def __init__(self, *, device="cuda", n_ensembles=1, context_size=None,
                 batch_size=4096, random_state=0, context_reduction="subsample",
                 use_flash=False, compile=False, model_weight_path=None,
                 prediction_policy='direct_single_fused_multi_v1'):
        if prediction_policy != 'direct_single_fused_multi_v1':
            raise ValueError('Unsupported prediction policy')
        if n_ensembles < 1 or batch_size < 1 or (context_size is not None and context_size < 1):
            raise ValueError("Ensemble, batch and context sizes must be positive.")
        if context_reduction not in {"subsample", "subsample-balanced", "retrieval"}:
            raise ValueError("Unsupported context reduction.")
        self.model_kwargs = dict(device=device, context_reduction=context_reduction,
                                 use_flash=use_flash, compile=compile, verbose=False,
                                 model_weight_path=model_weight_path)
        self.prediction_kwargs = dict(n_ensembles=n_ensembles, context_size=context_size,
                                      batch_size=batch_size, seed=random_state)
        self.model = None

    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder
        encoder = LabelEncoder().fit(y)
        self.classes_ = encoder.classes_
        if self.model is None:
            self.model = self._create_model()
        # Upstream fit returns None, not self.
        self.model.fit(np.asarray(X, dtype=float), encoder.transform(y))
        return self

    def _create_model(self):
        """Lazy construction hook; diagnostics can measure weight loading separately."""
        from .tabdpt_kv_cache import CachedTabDPTClassifier
        return CachedTabDPTClassifier(**self.model_kwargs)

    def prediction_session(self):
        # fit() has already established the model/context before any query loop.
        return self.model.prediction_session()

    def predict_proba(self, X):
        probabilities = np.asarray(
            self.model.ensemble_predict_proba(np.asarray(X, dtype=float), **self.prediction_kwargs),
            dtype=float,
        )
        if (probabilities.shape != (len(X), len(self.classes_))
                or not np.all(np.isfinite(probabilities))
                or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("TabDPT returned invalid probabilities.")
        # Upcast float32 output and normalize in float64 for sklearn log-loss.
        return probabilities / probabilities.sum(axis=1, keepdims=True)


class TabDPTEvaluator(ClassifierEvaluator):
    """Supervised TabDPT-Turbo fitness; backend failures propagate by default."""

    def __init__(self, X_eval, y_eval, *, metric="auc", strict=True, **model_kwargs):
        super().__init__(X_eval, y_eval, lambda: TabDPTClassifierAdapter(**model_kwargs),
                         metric=metric, name="TabDPT-Turbo", strict=strict)


def context_classification_metrics(evaluator, X_context, y_context):
    """Fit once and report held-out metrics with explicit probability ordering.

    Unlike fitness penalties, invalid held-out predictions fail the run.
    Log loss here is the ordinary unweighted reporting metric.
    """
    classifier = (KNeighborsClassifier(n_neighbors=1) if isinstance(evaluator, OneNNEvaluator)
                  else evaluator.classifier)
    if hasattr(classifier, 'set_prediction_rows'):
        classifier.set_prediction_rows(len(evaluator.X_eval))
    timing_before = stage_timing.snapshot(classifier)
    stage_timing.fit(classifier, X_context, y_context)
    classes = np.asarray(classifier.classes_)
    probabilities = _predict_evaluation_probabilities(evaluator, classifier)
    if (probabilities.shape != (len(evaluator.y_eval), len(classes))
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid held-out probabilities.")
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = classes[probabilities.argmax(axis=1)]
    auc = (roc_auc_score(evaluator.y_eval, probabilities[:, 1]) if len(classes) == 2
           else roc_auc_score(evaluator.y_eval, probabilities, multi_class="ovr", labels=classes))
    metrics = {"accuracy": float(accuracy_score(evaluator.y_eval, predictions)), "auc": float(auc),
               "log_loss": float(log_loss(evaluator.y_eval, probabilities, labels=classes))}
    if stage_timing.enabled():
        metrics["stage_timing"] = stage_timing.difference(classifier, timing_before)
    return metrics, probabilities
