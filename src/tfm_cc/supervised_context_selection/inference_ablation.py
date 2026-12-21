"""Controlled TabPFNv3 timing: fixed contexts versus per-query retrieval.

Only GPU allocations may execute the real classifier. Core routines accept fake
classifiers and a synchronizer for lightweight protocol tests.
"""
from __future__ import annotations

import time
import numpy as np


def timed(call, synchronize):
    synchronize()
    started = time.perf_counter()
    value = call()
    synchronize()
    return value, time.perf_counter() - started


def predict_fixed(classifier, queries, synchronize, *, streaming=False):
    def predict():
        if streaming:
            return np.concatenate([classifier.predict_proba(q[None]) for q in queries])
        # One public call containing every query. No external splitting.
        return classifier.predict_proba(queries)
    return timed(predict, synchronize)


def predict_retrieved(classifier, neighbours, X_pool, y_pool, queries, synchronize):
    """Preserve the current retrieval algorithm: retrieve/refit for EACH query.

    Even identical queries do not reuse retrieved contexts or predictions.
    Single-class and constant-feature shortcuts mirror retrieval.py and are
    counted explicitly. Classifier weights, not fitted contexts, are reusable.
    """
    classes = np.unique(y_pool)
    positions = {label: i for i, label in enumerate(classes)}
    probabilities = np.zeros((len(queries), len(classes)))
    phases = dict(retrieval_seconds=0., fit_seconds=0., predict_seconds=0.,
                  single_class_queries=0, constant_feature_queries=0,
                  classifier_fit_calls=0, classifier_predict_calls=0)
    synchronize()
    started = time.perf_counter()
    for i, query in enumerate(queries):
        indices, elapsed = timed(lambda: neighbours.kneighbors(query[None], return_distance=False)[0], synchronize)
        phases['retrieval_seconds'] += elapsed
        X, y = X_pool[indices], y_pool[indices]
        local_classes = np.unique(y)
        if len(local_classes) == 1:
            probabilities[i, positions[local_classes[0]]] = 1.
            phases['single_class_queries'] += 1
            continue
        if np.all(X == X[0]):
            labels, counts = np.unique(y, return_counts=True)
            for label, count in zip(labels, counts):
                probabilities[i, positions[label]] = count / len(y)
            phases['constant_feature_queries'] += 1
            continue
        _, elapsed = timed(lambda: classifier.fit(X, y), synchronize)
        phases['fit_seconds'] += elapsed
        phases['classifier_fit_calls'] += 1
        local, elapsed = timed(lambda: classifier.predict_proba(query[None]), synchronize)
        phases['predict_seconds'] += elapsed
        phases['classifier_predict_calls'] += 1
        for col, label in enumerate(classifier.classes_):
            probabilities[i, positions[label]] = local[0, col]
    synchronize()
    return probabilities, time.perf_counter() - started, phases


def reference_query(neighbours, X_pool, y_pool, X_test):
    """First test row that actually exercises TabPFN for this matched K.

    Query choice is outside timing; no test labels are accessed. Falling back
    to row zero retains honest shortcut diagnostics when no eligible row exists.
    """
    for start in range(0, len(X_test), 128):
        indices = neighbours.kneighbors(X_test[start:start + 128], return_distance=False)
        for offset, ids in enumerate(indices):
            if len(np.unique(y_pool[ids])) > 1 and not np.all(X_pool[ids] == X_pool[ids][0]):
                return start + offset, True
    return 0, False


def validate_probabilities(probabilities, n_queries):
    probabilities = np.asarray(probabilities)
    if (probabilities.ndim != 2 or len(probabilities) != n_queries
        or not np.isfinite(probabilities).all() or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1., atol=1e-4)):
        raise ValueError('Invalid query probabilities')


def scenarios(streaming=False, knn_bulk_queries=4096):
    if not 1 < knn_bulk_queries <= 4096:
        raise ValueError('KNN bulk query count must lie in [2, 4096]')
    rows = [(method, n, 'batch') for method in ('sflsde_kv', 'sflsde_no_kv') for n in (1, 4096)]
    rows += [('knn', n, 'batch') for n in (1, knn_bulk_queries)]
    if streaming:
        rows += [(method, 4096, 'stream') for method in ('sflsde_kv', 'sflsde_no_kv')]
    return rows
