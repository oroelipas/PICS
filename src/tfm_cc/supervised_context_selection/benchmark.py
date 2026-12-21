"""Reusable fold preparation and scoring for supervised context experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

from tfm_cc.supervised_context_selection.pipeline import run_supervised_pipeline


@dataclass(frozen=True)
class SupervisedFold:
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    X_pool: np.ndarray
    y_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler


@dataclass(frozen=True)
class SeedEvaluationSplit:
    """Disjoint pools for context initialization and fitness evaluation."""

    X_seed: np.ndarray
    y_seed: np.ndarray
    X_evaluation: np.ndarray
    y_evaluation: np.ndarray
    seed_indices: np.ndarray
    evaluation_indices: np.ndarray


def split_seed_evaluation_pool(
    X,
    y,
    context_size,
    *,
    seed_fraction=0.5,
    random_state=0,
):
    """Create non-overlapping class-covering seed and evaluation pools."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    context_size = int(context_size)
    seed_fraction = float(seed_fraction)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays with compatible shapes")
    if not np.all(np.isfinite(X)) or not 0.0 < seed_fraction < 1.0:
        raise ValueError("X must be finite and seed_fraction must lie in (0, 1)")
    classes, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        raise ValueError("every class needs at least two rows for a disjoint split")
    if not len(classes) <= context_size <= len(y) - len(classes):
        raise ValueError("context_size must leave at least one evaluation row per class")

    minimum_fraction = max(context_size / len(y), len(classes) / len(y))
    maximum_fraction = 1.0 - len(classes) / len(y)
    fraction = min(max(seed_fraction, minimum_fraction), maximum_fraction)
    seed_indices, evaluation_indices = train_test_split(
        np.arange(len(y)),
        train_size=fraction,
        stratify=y,
        random_state=random_state,
    )
    if len(seed_indices) < context_size:
        raise ValueError("seed pool is too small for the requested context")
    if (
        len(np.unique(y[seed_indices])) != len(classes)
        or len(np.unique(y[evaluation_indices])) != len(classes)
    ):
        raise ValueError("both disjoint pools must retain every class")
    return SeedEvaluationSplit(
        X_seed=X[seed_indices].copy(),
        y_seed=y[seed_indices].copy(),
        X_evaluation=X[evaluation_indices].copy(),
        y_evaluation=y[evaluation_indices].copy(),
        seed_indices=np.asarray(seed_indices, dtype=int),
        evaluation_indices=np.asarray(evaluation_indices, dtype=int),
    )


def prepare_supervised_fold(X_pool, y_pool, X_test, y_test, *, random_state=42, validation_size=0.2):
    X_pool = np.asarray(X_pool, dtype=float)
    y_pool = np.asarray(y_pool)
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test)
    train_idx, validation_idx = train_test_split(
        np.arange(len(y_pool)), test_size=validation_size,
        random_state=random_state, shuffle=True, stratify=y_pool,
    )
    scaler = MinMaxScaler().fit(X_pool[train_idx])
    X_pool_scaled = scaler.transform(X_pool)
    X_test_scaled = scaler.transform(X_test)
    X_train, X_validation = X_pool_scaled[train_idx], X_pool_scaled[validation_idx]
    y_train, y_validation = y_pool[train_idx], y_pool[validation_idx]
    return SupervisedFold(
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_pool_scaled,
        y_pool.copy(),
        X_test_scaled,
        y_test.copy(),
        scaler,
    )


def iter_stratified_folds(X, y, folds=(0,), *, n_splits=5, random_state=0):
    """Yield reproducible scaled train/validation/test fold objects."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    requested = set(int(fold) for fold in folds)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold, (train_indices, test_indices) in enumerate(splitter.split(X, y)):
        if fold in requested:
            yield fold, prepare_supervised_fold(
                X[train_indices],
                y[train_indices],
                X[test_indices],
                y[test_indices],
                random_state=random_state,
            )


def evaluate_fold(fold, search_evaluator, test_evaluator, **pipeline_kwargs):
    """Run the migrated pipeline and report validation and held-out scores."""
    result = run_supervised_pipeline(
        fold.X_train,
        fold.y_train,
        search_evaluator,
        **pipeline_kwargs,
    )
    scores = {
        "selection_validation_score": result.selection_score,
        "selection_test_score": float(test_evaluator.score(result.X_selected, result.y_selected)),
        "full_test_score": float(test_evaluator.score(fold.X_pool, fold.y_pool)),
    }
    if result.X_generated is not None:
        scores["generation_validation_score"] = result.generation_score
        scores["generation_test_score"] = float(
            test_evaluator.score(result.X_generated, result.y_generated)
        )
    return result, scores
