"""Small, configurable objectives for synthetic-context generation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from tfm_cc.synthetic_context_generation.contracts import FeatureMatrix, LabelVector
from tfm_cc.synthetic_context_generation.probability_utils import (
    align_probability_columns,
    mean_kl_divergence,
    temperature_scale,
)


@runtime_checkable
class ProbabilityPredictor(Protocol):
    """Minimal classifier interface needed by distillation objectives."""

    classes_: np.ndarray

    def fit(self, X: FeatureMatrix, y: LabelVector) -> ProbabilityPredictor:
        """Fit the predictor on one candidate context."""

    def predict_proba(self, X: FeatureMatrix) -> np.ndarray:
        """Return class probabilities for evaluation rows."""


PredictorFactory = Callable[[], ProbabilityPredictor]


class OneNNObjective:
    """Maximise validation accuracy of a 1-nearest-neighbour context."""

    def __init__(self, X_evaluation: FeatureMatrix, y_evaluation: LabelVector):
        self.X_evaluation = np.asarray(X_evaluation, dtype=float).copy()
        self.y_evaluation = np.asarray(y_evaluation).copy()
        if self.X_evaluation.ndim != 2 or self.y_evaluation.ndim != 1:
            raise ValueError("Evaluation features must be 2-D and labels 1-D.")
        if len(self.X_evaluation) != len(self.y_evaluation) or not len(self.y_evaluation):
            raise ValueError("Evaluation features and labels must be non-empty and aligned.")
        if not np.all(np.isfinite(self.X_evaluation)):
            raise ValueError("Evaluation features must be finite.")
        self.classes_ = np.unique(self.y_evaluation)

    def score(self, X_context: FeatureMatrix, y_context: LabelVector) -> float:
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if (
            X_context.ndim != 2
            or y_context.ndim != 1
            or len(X_context) != len(y_context)
            or X_context.shape[1] != self.X_evaluation.shape[1]
            or not len(X_context)
            or not np.all(np.isfinite(X_context))
            or not np.array_equal(np.unique(y_context), self.classes_)
        ):
            return 0.0
        try:
            predictor = KNeighborsClassifier(n_neighbors=1).fit(X_context, y_context)
            return float(np.mean(predictor.predict(self.X_evaluation) == self.y_evaluation))
        except (TypeError, ValueError):
            return 0.0


def tabpfn_v3_factory(
    *,
    device: str = "cuda",
    n_estimators: int = 2,
    categorical_features: Sequence[int] | None = None,
) -> PredictorFactory:
    """Build a lazy TabPFN-v3 predictor factory for an objective.

    Importing this function does not import TabPFN or allocate a model; a fresh
    classifier is constructed only for an actual objective evaluation.
    """
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive.")
    categorical_features = (
        None if categorical_features is None else tuple(int(index) for index in categorical_features)
    )

    def build() -> ProbabilityPredictor:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        kwargs = (
            {}
            if categorical_features is None
            else {"categorical_features_indices": list(categorical_features)}
        )
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3,
            device=device,
            n_estimators=n_estimators,
            ignore_pretraining_limits=True,
            **kwargs,
        )

    return build


def taco_classifier_factory(*, context_size, n_train, device="cuda"):
    """Return a lazy TACO classifier factory and its compression percentage."""
    context_size, n_train = int(context_size), int(n_train)
    if context_size < 1 or n_train < 1 or context_size > n_train:
        raise ValueError("context_size must lie between one and n_train")
    compression_percentage = min(100.0, 100.0 * context_size / n_train)

    def build():
        from taco.model.tabpfn_arch.taco_classifier import TACOClassifier

        return TACOClassifier(
            device=device,
            use_compressor=True,
            row_compression_percentage=compression_percentage,
            ignore_pretraining_limits=True,
        )

    return build, compression_percentage


class TabPFNDistillationObjective:
    """Maximise agreement between a candidate-context predictor and a teacher.

    The teacher can be a full-context TabPFN posterior or any aligned posterior
    matrix. ``predictor_factory`` keeps the objective testable without a GPU and
    makes the in-loop TabPFN configuration explicit at the call site.
    """

    def __init__(
        self,
        X_evaluation: FeatureMatrix,
        y_evaluation: LabelVector,
        teacher_probabilities: np.ndarray,
        predictor_factory: PredictorFactory,
        *,
        teacher_classes: LabelVector | None = None,
        temperature: float = 1.0,
        cross_entropy_weight: float = 0.1,
    ):
        self.X_evaluation = np.asarray(X_evaluation, dtype=float).copy()
        self.y_evaluation = np.asarray(y_evaluation).copy()
        if self.X_evaluation.ndim != 2 or self.y_evaluation.ndim != 1:
            raise ValueError("Evaluation features must be 2-D and labels 1-D.")
        if len(self.X_evaluation) != len(self.y_evaluation) or not len(self.y_evaluation):
            raise ValueError("Evaluation features and labels must be non-empty and aligned.")
        if not np.all(np.isfinite(self.X_evaluation)):
            raise ValueError("Evaluation features must be finite.")
        if temperature <= 0 or cross_entropy_weight < 0:
            raise ValueError("temperature must be positive and cross_entropy_weight non-negative.")
        self.classes_ = np.unique(self.y_evaluation)
        self.predictor_factory = predictor_factory
        self.temperature = float(temperature)
        self.cross_entropy_weight = float(cross_entropy_weight)
        self.teacher_probabilities = self._align_probabilities(
            teacher_probabilities,
            self.classes_ if teacher_classes is None else np.asarray(teacher_classes),
        )
        self.teacher_probabilities = self._soften(self.teacher_probabilities)

    def _align_probabilities(self, probabilities: np.ndarray, source_classes: LabelVector) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[0] != len(self.y_evaluation):
            raise ValueError("Probability rows must match the evaluation rows.")
        return align_probability_columns(probabilities, source_classes, self.classes_)

    def _soften(self, probabilities: np.ndarray) -> np.ndarray:
        return temperature_scale(probabilities, self.temperature)

    def loss(self, X_context: FeatureMatrix, y_context: LabelVector) -> float:
        X_context = np.asarray(X_context, dtype=float)
        y_context = np.asarray(y_context)
        if (
            X_context.ndim != 2
            or y_context.ndim != 1
            or len(X_context) != len(y_context)
            or X_context.shape[1] != self.X_evaluation.shape[1]
            or not len(X_context)
            or not np.all(np.isfinite(X_context))
            or not np.array_equal(np.unique(y_context), self.classes_)
        ):
            return float("inf")
        try:
            predictor = self.predictor_factory()
            predictor.fit(X_context, y_context)
            student = self._align_probabilities(predictor.predict_proba(self.X_evaluation), predictor.classes_)
        except (AttributeError, TypeError, ValueError):
            return float("inf")
        student = self._soften(student)
        kl = mean_kl_divergence(self.teacher_probabilities, student)
        positions = np.searchsorted(self.classes_, self.y_evaluation)
        _, counts = np.unique(self.y_evaluation, return_counts=True)
        class_weights = {
            label: len(self.y_evaluation) / (len(self.classes_) * count)
            for label, count in zip(self.classes_, counts)
        }
        sample_weights = np.asarray(
            [class_weights[label] for label in self.y_evaluation], dtype=float
        )
        cross_entropy = -float(np.average(
            np.log(student[np.arange(len(student)), positions]), weights=sample_weights
        ))
        return kl + self.cross_entropy_weight * cross_entropy

    def score(self, X_context: FeatureMatrix, y_context: LabelVector) -> float:
        loss = self.loss(X_context, y_context)
        return 0.0 if not np.isfinite(loss) else float(1.0 / (1.0 + loss))


class ResampledDistillationObjective(TabPFNDistillationObjective):
    """Distillation objective with a rotating stratified evaluation subset."""

    def __init__(
        self,
        X_evaluation,
        y_evaluation,
        teacher_probabilities,
        predictor_factory,
        *,
        teacher_classes=None,
        evaluation_cap=None,
        random_state=0,
        temperature=1.0,
        cross_entropy_weight=0.1,
    ):
        X_pool = np.asarray(X_evaluation, dtype=float)
        y_pool = np.asarray(y_evaluation)
        if X_pool.ndim != 2 or y_pool.ndim != 1 or len(X_pool) != len(y_pool) or len(y_pool) == 0:
            raise ValueError("evaluation features and labels must be non-empty and aligned")
        classes = np.unique(y_pool)
        cap = len(y_pool) if evaluation_cap is None else int(evaluation_cap)
        if cap < len(classes):
            raise ValueError("evaluation_cap must represent every evaluation class")
        self.X_evaluation_pool = X_pool.copy()
        self.y_evaluation_pool = y_pool.copy()
        self.evaluation_cap = min(cap, len(y_pool))
        self._resample_rng = np.random.default_rng(random_state)
        self.n_resamples = 0
        source_classes = classes if teacher_classes is None else np.asarray(teacher_classes)
        self.teacher_probabilities_pool = align_probability_columns(
            teacher_probabilities, source_classes, classes
        )
        initial = self._stratified_indices(classes)
        super().__init__(
            self.X_evaluation_pool[initial],
            self.y_evaluation_pool[initial],
            self.teacher_probabilities_pool[initial],
            predictor_factory,
            teacher_classes=classes,
            temperature=temperature,
            cross_entropy_weight=cross_entropy_weight,
        )

    def _stratified_indices(self, classes=None):
        classes = self.classes_ if classes is None else np.asarray(classes)
        if self.evaluation_cap >= len(self.y_evaluation_pool):
            return np.arange(len(self.y_evaluation_pool))
        per_class = [np.flatnonzero(self.y_evaluation_pool == label) for label in classes]
        counts = np.asarray([len(indices) for indices in per_class])
        quotas = np.ones(len(classes), dtype=int)
        desired = counts / counts.sum() * self.evaluation_cap
        while quotas.sum() < self.evaluation_cap:
            available = quotas < counts
            deficits = np.where(available, desired - quotas, -np.inf)
            quotas[int(np.argmax(deficits))] += 1
        return np.concatenate(
            [
                self._resample_rng.choice(indices, quota, replace=False)
                for indices, quota in zip(per_class, quotas)
            ]
        )

    def resample(self):
        """Select a fresh active subset; return false when the full pool is active."""
        if self.evaluation_cap >= len(self.y_evaluation_pool):
            return False
        indices = self._stratified_indices()
        self.X_evaluation = self.X_evaluation_pool[indices].copy()
        self.y_evaluation = self.y_evaluation_pool[indices].copy()
        self.teacher_probabilities = temperature_scale(
            self.teacher_probabilities_pool[indices], self.temperature
        )
        self.n_resamples += 1
        return True
