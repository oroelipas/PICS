"""Model-agnostic distillation of a context-trained teacher into CART trees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from tfm_cc.supervised_context_selection.evaluators import classification_auc


@dataclass(frozen=True)
class TreeDistillationResult:
    """One point on a distilled tree's fidelity-complexity curve."""

    max_leaf_nodes: int
    leaves: int
    depth: int
    n_features_used: int
    fidelity: float
    test_auc: float
    test_accuracy: float
    teacher_test_auc: float


def make_transfer_set(X_pool, size, *, random_state=0, jitter=0.05):
    """Create pool, locally jittered, and uniform rows up to an exact size."""
    X_pool = np.asarray(X_pool, dtype=float)
    size = int(size)
    jitter = float(jitter)
    if X_pool.ndim != 2 or len(X_pool) == 0 or not np.all(np.isfinite(X_pool)):
        raise ValueError("X_pool must be a non-empty finite two-dimensional array")
    if size < 1:
        raise ValueError("size must be positive")
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and non-negative")

    rng = np.random.default_rng(random_state)
    low, high = X_pool.min(axis=0), X_pool.max(axis=0)
    scale = (high - low) * jitter + 1e-12
    if size <= len(X_pool):
        indices = rng.choice(len(X_pool), size=size, replace=False)
        return X_pool[indices].copy()

    needed = size - len(X_pool)
    n_jittered = needed // 2
    parts = [X_pool]
    if n_jittered:
        indices = rng.integers(0, len(X_pool), size=n_jittered)
        noise = rng.normal(size=(n_jittered, X_pool.shape[1])) * scale
        parts.append(X_pool[indices] + noise)
    n_uniform = needed - n_jittered
    if n_uniform:
        parts.append(rng.uniform(low, high, size=(n_uniform, X_pool.shape[1])))
    return np.vstack(parts)


def distill_classifier_to_trees(
    teacher_factory,
    X_context,
    y_context,
    X_pool,
    X_test,
    y_test,
    *,
    transfer_size=20_000,
    leaf_grid=(2, 4, 8, 16, 32, 64),
    confidence_weighted=False,
    jitter=0.05,
    random_state=0,
):
    """Fit one teacher and distill it into trees over ``leaf_grid``.

    ``teacher_factory`` must return a sklearn-like probabilistic classifier.
    Labels are mapped through ``teacher.classes_`` instead of assuming zero-based
    integer classes.
    """
    X_context = np.asarray(X_context, dtype=float)
    y_context = np.asarray(y_context)
    X_pool = np.asarray(X_pool, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test)
    matrices = (X_context, X_pool, X_test)
    if any(matrix.ndim != 2 for matrix in matrices):
        raise ValueError("context, pool and test features must be two-dimensional")
    if len(X_context) != len(y_context) or len(X_test) != len(y_test):
        raise ValueError("feature matrices must match their label vectors")
    if len(X_context) == 0 or len(X_test) == 0:
        raise ValueError("context and test sets cannot be empty")
    if len({matrix.shape[1] for matrix in matrices}) != 1:
        raise ValueError("context, pool and test sets must have equal feature counts")
    if any(not np.all(np.isfinite(matrix)) for matrix in matrices):
        raise ValueError("feature matrices must contain only finite values")
    leaf_grid = tuple(int(value) for value in leaf_grid)
    if not leaf_grid or any(value < 2 for value in leaf_grid):
        raise ValueError("leaf_grid must contain integers of at least two")

    teacher = teacher_factory()
    teacher.fit(X_context, y_context)
    classes = np.asarray(teacher.classes_)
    transfer = make_transfer_set(
        X_pool, transfer_size, random_state=random_state, jitter=jitter
    )
    transfer_probabilities = np.asarray(teacher.predict_proba(transfer), dtype=float)
    test_probabilities = np.asarray(teacher.predict_proba(X_test), dtype=float)
    if (
        transfer_probabilities.shape != (len(transfer), len(classes))
        or test_probabilities.shape != (len(X_test), len(classes))
        or not np.all(np.isfinite(transfer_probabilities))
        or not np.all(np.isfinite(test_probabilities))
    ):
        raise ValueError("teacher probabilities have an invalid shape or values")

    transfer_labels = classes[np.argmax(transfer_probabilities, axis=1)]
    teacher_test_labels = classes[np.argmax(test_probabilities, axis=1)]
    teacher_auc = classification_auc(y_test, test_probabilities, classes)
    sample_weight = (
        transfer_probabilities.max(axis=1) if confidence_weighted else None
    )
    results = []
    for max_leaf_nodes in leaf_grid:
        tree = DecisionTreeClassifier(
            max_leaf_nodes=max_leaf_nodes, random_state=random_state
        ).fit(transfer, transfer_labels, sample_weight=sample_weight)
        predictions = tree.predict(X_test)
        probabilities = tree.predict_proba(X_test)
        results.append(
            TreeDistillationResult(
                max_leaf_nodes=max_leaf_nodes,
                leaves=int(tree.get_n_leaves()),
                depth=int(tree.get_depth()),
                n_features_used=int(np.count_nonzero(tree.feature_importances_)),
                fidelity=float(np.mean(predictions == teacher_test_labels)),
                test_auc=classification_auc(y_test, probabilities, tree.classes_),
                test_accuracy=float(accuracy_score(y_test, predictions)),
                teacher_test_auc=teacher_auc,
            )
        )
    return tuple(results)
