"""Fast supervised selectors extracted from historical experiment runners."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from tfm_cc.models.evaluators import classification_auc


def _validate(X, y, budget):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays with compatible shapes")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    classes = np.unique(y)
    budget = int(budget)
    if budget < len(classes):
        raise ValueError("budget must represent every class")
    if budget > len(y):
        raise ValueError("budget cannot exceed the number of rows")
    return X, y, budget, classes


def allocate_class_budget(y, budget):
    """Allocate an exact class-covering budget without exceeding class sizes."""
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y must be a non-empty one-dimensional array")
    classes, counts = np.unique(y, return_counts=True)
    budget = int(budget)
    if not len(classes) <= budget <= len(y):
        raise ValueError("budget must lie between the class count and sample count")

    allocation = np.ones(len(classes), dtype=int)
    ideal = counts / counts.sum() * budget
    while allocation.sum() < budget:
        available = allocation < counts
        deficits = np.where(available, ideal - allocation, -np.inf)
        allocation[int(np.argmax(deficits))] += 1
    return {label: int(amount) for label, amount in zip(classes, allocation)}


def density_margin_context(X, y, budget, *, typical_fraction=0.5):
    """Mix class-typical and nearest-opposing-class real rows."""
    X, y, budget, classes = _validate(X, y, budget)
    typical_fraction = float(typical_fraction)
    if not 0.0 <= typical_fraction <= 1.0:
        raise ValueError("typical_fraction must be in [0, 1]")
    allocation = allocate_class_budget(y, budget)
    selected = []

    for label in classes:
        class_indices = np.flatnonzero(y == label)
        amount = allocation[label]
        if amount == len(class_indices):
            selected.extend(class_indices.tolist())
            continue
        class_rows = X[class_indices]
        neighbors = min(6, len(class_rows))
        distances = NearestNeighbors(n_neighbors=neighbors).fit(class_rows).kneighbors(class_rows)[0]
        density = (
            np.full(len(class_rows), np.inf)
            if neighbors == 1
            else 1.0 / (distances[:, 1:].mean(axis=1) + 1e-12)
        )
        opposing_rows = X[y != label]
        margin = NearestNeighbors(n_neighbors=1).fit(opposing_rows).kneighbors(class_rows)[0][:, 0]

        typical_count = int(round(amount * typical_fraction))
        typical = np.argsort(-density, kind="stable")[:typical_count].tolist()
        typical_set = set(typical)
        remaining = [index for index in range(len(class_rows)) if index not in typical_set]
        boundary = sorted(remaining, key=lambda index: (margin[index], index))[
            : amount - typical_count
        ]
        selected.extend(class_indices[typical + boundary].tolist())

    indices = np.asarray(sorted(selected), dtype=int)
    return X[indices], y[indices], indices


def balanced_random_context(X, y, budget, *, random_state=0,
                            preserve_draw_order=False):
    """Sample real rows with class quotas differing by at most one when feasible."""
    X, y, budget, classes = _validate(X, y, budget)
    rng = np.random.default_rng(random_state)
    counts = np.asarray([np.count_nonzero(y == label) for label in classes])
    quotas = np.ones(len(classes), dtype=int)
    remaining = budget - len(classes)
    while remaining:
        progressed = False
        for position in rng.permutation(len(classes)):
            if remaining and quotas[position] < counts[position]:
                quotas[position] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise ValueError("available class rows cannot satisfy the budget")
    indices = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == label), quota, replace=False)
            for label, quota in zip(classes, quotas)
        ]
    ).astype(int)
    if not preserve_draw_order:
        indices.sort()
    return X[indices], y[indices], indices


def ratio_stratified_context(X, y, budget, class_ratios, *, random_state=0):
    """Sample real rows using desired class ratios with coverage and capacity bounds."""
    X, y, budget, classes = _validate(X, y, budget)
    rng = np.random.default_rng(random_state)
    counts = np.asarray([np.count_nonzero(y == label) for label in classes])
    ratios = np.asarray(
        [class_ratios.get(label, 1.0 / len(classes)) for label in classes], dtype=float
    )
    if not np.all(np.isfinite(ratios)) or np.any(ratios < 0) or ratios.sum() <= 0:
        raise ValueError("class_ratios must provide finite non-negative mass")
    ratios /= ratios.sum()
    desired = ratios * budget
    quotas = np.ones(len(classes), dtype=int)
    while quotas.sum() < budget:
        available = quotas < counts
        deficits = np.where(available, desired - quotas, -np.inf)
        best_deficit = np.max(deficits)
        candidates = np.flatnonzero(np.isclose(deficits, best_deficit))
        if not len(candidates):
            raise ValueError("available class rows cannot satisfy the budget")
        quotas[int(rng.choice(candidates))] += 1
    indices = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == label), quota, replace=False)
            for label, quota in zip(classes, quotas)
        ]
    ).astype(int)
    indices.sort()
    return X[indices], y[indices], indices


def embedding_coreset_context(X, y, embeddings, budget, *, random_state=0):
    """Select class-wise k-means representatives as unique real rows."""
    X, y, budget, classes = _validate(X, y, budget)
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim < 2 or len(embeddings) != len(X):
        raise ValueError("embeddings must have one row per input sample")
    embeddings = embeddings.reshape(len(X), -1)
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("embeddings must contain only finite values")
    allocation = allocate_class_budget(y, budget)
    selected = []

    for label in classes:
        class_indices = np.flatnonzero(y == label)
        amount = allocation[label]
        if amount == len(class_indices):
            selected.extend(class_indices.tolist())
            continue
        class_embeddings = embeddings[class_indices]
        model = KMeans(
            n_clusters=amount, n_init=10, random_state=random_state
        ).fit(class_embeddings)
        distances = model.transform(class_embeddings)
        unused = set(range(len(class_indices)))
        for cluster in range(amount):
            local_index = min(
                unused, key=lambda index: (distances[index, cluster], index)
            )
            unused.remove(local_index)
            selected.append(int(class_indices[local_index]))

    indices = np.asarray(sorted(selected), dtype=int)
    return X[indices], y[indices], indices


def marginal_utility_scores(
    classifier,
    X,
    y,
    X_validation,
    y_validation,
    *,
    candidate_cap=350,
    random_state=0,
):
    """Measure one-at-a-time validation-AUC gains from a density-peak seed."""
    X, y, _, classes = _validate(X, y, len(np.unique(y)))
    X_validation = np.asarray(X_validation, dtype=float)
    y_validation = np.asarray(y_validation)
    if X_validation.ndim != 2 or y_validation.ndim != 1:
        raise ValueError("validation features and labels must be 2-D and 1-D")
    if len(X_validation) != len(y_validation) or X_validation.shape[1] != X.shape[1]:
        raise ValueError("validation arrays have incompatible shapes")
    if int(candidate_cap) < 0:
        raise ValueError("candidate_cap cannot be negative")

    seed = []
    for label in classes:
        class_indices = np.flatnonzero(y == label)
        class_rows = X[class_indices]
        neighbors = min(6, len(class_rows))
        distances = NearestNeighbors(n_neighbors=neighbors).fit(class_rows).kneighbors(class_rows)[0]
        density = (
            np.ones(len(class_rows))
            if neighbors == 1
            else 1.0 / (distances[:, 1:].mean(axis=1) + 1e-12)
        )
        seed.append(int(class_indices[np.argmax(density)]))
    seed = np.asarray(sorted(seed), dtype=int)

    classifier.fit(X[seed], y[seed])
    base = classification_auc(
        y_validation, classifier.predict_proba(X_validation), classifier.classes_
    )
    candidates = np.setdiff1d(np.arange(len(y)), seed)
    if len(candidates) > int(candidate_cap):
        rng = np.random.default_rng(random_state)
        candidates = np.sort(rng.choice(candidates, int(candidate_cap), replace=False))

    utilities = {}
    for index in candidates:
        context = np.append(seed, index)
        classifier.fit(X[context], y[context])
        score = classification_auc(
            y_validation, classifier.predict_proba(X_validation), classifier.classes_
        )
        utilities[int(index)] = float(score - base)
    return seed, utilities


def utility_context(X, y, seed, utilities: Mapping[int, float], budget):
    """Build a real-row context from a seed and ranked marginal utilities."""
    X, y, budget, _ = _validate(X, y, budget)
    selected = [int(index) for index in np.asarray(seed).ravel()]
    if len(set(selected)) != len(selected) or any(not 0 <= index < len(y) for index in selected):
        raise ValueError("seed must contain unique valid row indices")
    if len(selected) > budget or len(np.unique(y[selected])) != len(np.unique(y)):
        raise ValueError("seed must fit the budget and represent every class")
    normalized_utilities = {}
    for index, value in utilities.items():
        index, value = int(index), float(value)
        if not 0 <= index < len(y) or not np.isfinite(value):
            raise ValueError("utilities must map valid row indices to finite scores")
        normalized_utilities[index] = value
    ranked = sorted(normalized_utilities.items(), key=lambda item: (-item[1], item[0]))
    for index, _ in ranked:
        index = int(index)
        if index not in selected:
            selected.append(index)
        if len(selected) == budget:
            break
    if len(selected) != budget:
        raise ValueError("utilities do not contain enough candidates for the budget")
    indices = np.asarray(sorted(selected), dtype=int)
    return X[indices], y[indices], indices
