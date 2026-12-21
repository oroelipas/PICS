"""Query-specific retrieval for tabular in-context classifiers."""

from __future__ import annotations

import hashlib
import time

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors


def _classification_metrics(y_true, probabilities, classes):
    """Compute held-out metrics from probabilities in explicit class order."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    classes = np.asarray(classes)
    predictions = classes[np.argmax(probabilities, axis=1)]
    if len(classes) == 2:
        auc = roc_auc_score(y_true, probabilities[:, 1])
    else:
        auc = roc_auc_score(
            y_true, probabilities, multi_class="ovr", labels=classes
        )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "auc": float(auc),
        "log_loss": float(log_loss(y_true, probabilities, labels=classes)),
    }


def query_knn_retrieval_metrics(
    evaluator,
    X_pool,
    y_pool,
    n_neighbors,
    *,
    query_batch_size=128,
):
    """Evaluate one independently retrieved context per held-out query.

    Neighbours are selected with Euclidean distance from ``X_pool`` only. The
    evaluator model is reused, but it is fitted anew on each query's retrieved
    context. A single-class context produces its mathematically equivalent
    one-hot prediction without calling a classifier that cannot fit one class.
    """
    X_pool = np.asarray(X_pool, dtype=float)
    y_pool = np.asarray(y_pool)
    X_query = np.asarray(evaluator.X_eval, dtype=float)
    y_query = np.asarray(evaluator.y_eval)
    classes = np.asarray(evaluator.required_classes)
    n_neighbors = int(n_neighbors)
    query_batch_size = int(query_batch_size)
    if X_pool.ndim != 2 or X_query.ndim != 2 or y_pool.ndim != 1:
        raise ValueError("Pool and query features must be 2D and labels must be 1D.")
    if len(X_pool) != len(y_pool) or X_pool.shape[1] != X_query.shape[1]:
        raise ValueError("Pool/query arrays are not aligned.")
    if not 1 <= n_neighbors <= len(X_pool):
        raise ValueError("n_neighbors must lie in [1, len(X_pool)].")
    if query_batch_size < 1:
        raise ValueError("query_batch_size must be positive.")
    if not set(np.unique(y_pool)).issubset(set(classes.tolist())):
        raise ValueError("Pool labels must be a subset of held-out classes.")

    neighbour_model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1,
    ).fit(X_pool)
    probabilities = np.zeros((len(X_query), len(classes)), dtype=float)
    class_positions = {label: index for index, label in enumerate(classes.tolist())}
    fingerprint = hashlib.sha256()
    single_class_queries = 0
    constant_feature_queries = 0
    retrieval_seconds = 0.0
    inference_seconds = 0.0
    classifier = None

    for start in range(0, len(X_query), query_batch_size):
        stop = min(len(X_query), start + query_batch_size)
        retrieval_started = time.perf_counter()
        indices = neighbour_model.kneighbors(
            X_query[start:stop], return_distance=False
        )
        retrieval_seconds += time.perf_counter() - retrieval_started
        fingerprint.update(np.asarray(indices, dtype="<i8").tobytes())
        for local_query, pool_indices in enumerate(indices):
            output_row = start + local_query
            context_y = y_pool[pool_indices]
            context_classes = np.unique(context_y)
            if len(context_classes) == 1:
                probabilities[output_row, class_positions[context_classes[0]]] = 1.0
                single_class_queries += 1
                continue
            context_X = X_pool[pool_indices]
            if np.all(context_X == context_X[0]):
                labels, counts = np.unique(context_y, return_counts=True)
                for label, count in zip(labels.tolist(), counts.tolist()):
                    probabilities[output_row, class_positions[label]] = (
                        count / len(context_y)
                    )
                constant_feature_queries += 1
                continue
            if classifier is None:
                classifier = evaluator.classifier
            inference_started = time.perf_counter()
            fitted = classifier.fit(context_X, context_y)
            local_probabilities = np.asarray(
                fitted.predict_proba(X_query[output_row : output_row + 1]),
                dtype=float,
            )
            inference_seconds += time.perf_counter() - inference_started
            local_classes = np.asarray(fitted.classes_)
            if local_probabilities.shape != (1, len(local_classes)):
                raise ValueError("Evaluator returned probabilities with invalid shape.")
            for local_column, label in enumerate(local_classes.tolist()):
                probabilities[output_row, class_positions[label]] = local_probabilities[
                    0, local_column
                ]

    row_sums = probabilities.sum(axis=1, keepdims=True)
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(row_sums <= 0)
    ):
        raise ValueError("Evaluator returned invalid query probabilities.")
    probabilities /= row_sums
    metrics = _classification_metrics(y_query, probabilities, classes)
    diagnostics = {
        "retrieval_seconds": retrieval_seconds,
        "inference_seconds": inference_seconds,
        "single_class_queries": single_class_queries,
        "constant_feature_queries": constant_feature_queries,
        "neighbor_indices_sha256": fingerprint.hexdigest(),
    }
    return metrics, probabilities, diagnostics
