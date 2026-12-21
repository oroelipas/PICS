"""Deterministic supervised context baselines extracted from legacy runners."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def _validate(X, y, budget):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Features and labels have incompatible shapes.")
    classes = np.unique(y)
    budget = int(budget)
    if budget < len(classes):
        raise ValueError("budget must be at least the number of classes.")
    return X, y, min(budget, len(y)), classes


def stratified_random_context(X, y, budget, *, random_state=0):
    """Sample exactly ``budget`` real rows while retaining every class."""
    X, y, budget, classes = _validate(X, y, budget)
    rng = np.random.default_rng(random_state)
    selected = [int(rng.choice(np.flatnonzero(y == label))) for label in classes]
    remaining = np.setdiff1d(np.arange(len(y)), selected, assume_unique=False)
    if len(selected) < budget:
        selected.extend(rng.choice(remaining, budget - len(selected), replace=False).tolist())
    indices = np.asarray(selected, dtype=int)
    return X[indices], y[indices], indices


def kmeans_context(X, y, budget, *, random_state=0):
    """Allocate class-wise centroids proportionally and return nearest real rows."""
    X, y, budget, classes = _validate(X, y, budget)
    counts = np.asarray([np.sum(y == label) for label in classes], dtype=int)
    allocation = np.ones(len(classes), dtype=int)
    for _ in range(budget - len(classes)):
        capacity = counts - allocation
        score = np.divide(counts, allocation, out=np.zeros_like(counts, dtype=float), where=capacity > 0)
        allocation[int(np.argmax(score))] += 1

    selected = []
    for label, n_clusters in zip(classes, allocation):
        class_indices = np.flatnonzero(y == label)
        model = KMeans(n_clusters=int(n_clusters), n_init=10, random_state=random_state).fit(X[class_indices])
        distances = model.transform(X[class_indices])
        unused = set(range(len(class_indices)))
        for cluster in range(int(n_clusters)):
            local = min(unused, key=lambda index: distances[index, cluster])
            unused.remove(local)
            selected.append(int(class_indices[local]))
    indices = np.asarray(selected, dtype=int)
    return X[indices], y[indices], indices
