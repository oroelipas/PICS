"""Dataset-normalized instance features for learned context selection."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors


INSTANCE_META_FEATURE_NAMES = (
    "within_class_distance_rank",
    "opposing_class_margin_rank",
    "own_centroid_distance_rank",
    "global_centroid_distance_rank",
    "class_frequency_rank",
    "margin_density_ratio_rank",
    "class_count",
)


def _validate_dataset(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays with compatible shapes")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("instance meta-features require at least two classes")
    return X, y, classes


def instance_meta_features(X, y):
    """Return seven cross-dataset-comparable features for every input row.

    Six geometric quantities are rank-normalized within the dataset; the final
    column records the number of classes. Lower within-class-distance ranks
    indicate denser points, while lower margin ranks indicate boundary points.
    """
    X, y, classes = _validate_dataset(X, y)
    n_rows = len(y)
    global_centroid = X.mean(axis=0)
    global_distance = np.linalg.norm(X - global_centroid, axis=1)
    within_distance = np.zeros(n_rows)
    opposing_margin = np.zeros(n_rows)
    own_centroid_distance = np.zeros(n_rows)
    class_frequency = np.zeros(n_rows)

    for label in classes:
        indices = np.flatnonzero(y == label)
        class_rows = X[indices]
        neighbors = min(6, len(indices))
        distances = NearestNeighbors(n_neighbors=neighbors).fit(class_rows).kneighbors(class_rows)[0]
        within_distance[indices] = (
            0.0 if neighbors == 1 else distances[:, 1:].mean(axis=1)
        )
        own_centroid_distance[indices] = np.linalg.norm(
            class_rows - class_rows.mean(axis=0), axis=1
        )
        opposing_margin[indices] = (
            NearestNeighbors(n_neighbors=1)
            .fit(X[y != label])
            .kneighbors(class_rows)[0][:, 0]
        )
        class_frequency[indices] = len(indices) / n_rows

    raw = np.column_stack(
        [
            within_distance,
            opposing_margin,
            own_centroid_distance,
            global_distance,
            class_frequency,
            opposing_margin / (within_distance + 1e-12),
        ]
    )
    rank_columns = []
    for column in range(raw.shape[1]):
        values = raw[:, column]
        scale = max(float(np.max(np.abs(values))), 1e-12)
        stable_values = np.round(values / scale, decimals=12)
        rank_columns.append(rankdata(stable_values, method="average") / n_rows)
    normalized = np.column_stack(rank_columns)
    return np.column_stack([normalized, np.full(n_rows, len(classes), dtype=float)])


def select_by_meta_scores(scores, y, budget):
    """Select the highest-scoring rows while retaining at least one per class."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    if scores.ndim != 1 or y.ndim != 1 or len(scores) != len(y) or len(y) == 0:
        raise ValueError("scores and y must be compatible one-dimensional arrays")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must contain only finite values")
    classes = np.unique(y)
    budget = int(budget)
    if not len(classes) <= budget <= len(y):
        raise ValueError("budget must lie between the class count and sample count")

    selected = []
    for label in classes:
        candidates = np.flatnonzero(y == label)
        best = min(candidates, key=lambda index: (-scores[index], int(index)))
        selected.append(int(best))
    selected_set = set(selected)
    ranking = sorted(range(len(y)), key=lambda index: (-scores[index], index))
    for index in ranking:
        if len(selected) == budget:
            break
        if index not in selected_set:
            selected.append(index)
            selected_set.add(index)
    return np.asarray(sorted(selected), dtype=int)


def selection_targets(n_rows, selected_indices):
    """Encode selected row indices as a binary target vector for meta-learning."""
    n_rows = int(n_rows)
    indices = np.asarray(selected_indices, dtype=int)
    if n_rows < 1 or indices.ndim != 1:
        raise ValueError("n_rows must be positive and selected_indices one-dimensional")
    if len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= n_rows):
        raise ValueError("selected_indices must contain unique valid row indices")
    targets = np.zeros(n_rows, dtype=int)
    targets[indices] = 1
    return targets
