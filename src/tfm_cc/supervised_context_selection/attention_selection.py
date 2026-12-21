"""Model-independent selection from attention-derived instance scores.

The model-specific extraction hooks remain outside the stable API.  This module
only consumes already captured dummy-to-training attention blocks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def aggregate_attention_scores(
    attention_layers: Sequence[np.ndarray],
    *,
    aggregation: str = "last_layer",
    source_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Aggregate ``(batch, query, training_row, head)`` attention blocks.

    ``source_indices`` optionally removes circular attention from each query to
    the training row from which it originated before re-normalising each head.
    The returned values are heuristic routing scores, not causal importance.
    """
    layers = [np.asarray(layer, dtype=float).copy() for layer in attention_layers]
    if not layers:
        raise ValueError("attention_layers must not be empty")
    shape = layers[0].shape
    if len(shape) != 4 or shape[1] == 0 or shape[2] == 0:
        raise ValueError("attention blocks must have shape (batch, query, row, head)")
    if any(layer.shape != shape for layer in layers):
        raise ValueError("all attention blocks must have the same shape")
    if any(not np.all(np.isfinite(layer)) or np.any(layer < 0) for layer in layers):
        raise ValueError("attention values must be finite and non-negative")

    if source_indices is not None:
        sources = np.asarray(source_indices, dtype=int)
        if sources.shape != (shape[1],):
            raise ValueError("source_indices must contain one row per query")
        if np.any((sources < 0) | (sources >= shape[2])):
            raise ValueError("source_indices contains an invalid training-row index")
        for layer in layers:
            layer[:, np.arange(shape[1]), sources, :] = 0.0
            totals = layer.sum(axis=2, keepdims=True)
            if np.any(totals == 0):
                raise ValueError("source removal left an attention distribution empty")
            layer /= totals

    per_layer = np.stack([layer.mean(axis=(0, 1, 3)) for layer in layers])
    if aggregation == "last_layer":
        return per_layer[-1]
    if aggregation == "mean_layers":
        return per_layer.mean(axis=0)
    if aggregation == "weighted_layers":
        weights = np.exp(np.linspace(0.0, 2.0, len(layers)))
        return np.average(per_layer, axis=0, weights=weights)
    raise ValueError("aggregation must be last_layer, mean_layers, or weighted_layers")


def attention_context(X, y, scores, budget):
    """Select an exact-size, class-covering context using descending scores."""
    X = np.asarray(X)
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays with compatible shapes")
    if scores.shape != (len(y),) or not np.all(np.isfinite(scores)):
        raise ValueError("scores must contain one finite value per row")
    classes = np.unique(y)
    budget = int(budget)
    if not len(classes) <= budget <= len(y):
        raise ValueError("budget must lie between the class count and sample count")

    order = np.argsort(-scores, kind="stable")
    selected = order[:budget].tolist()
    represented = set(y[selected].tolist())
    for label in classes:
        if label in represented:
            continue
        addition = next(index for index in order if y[index] == label)
        counts = {value: int(np.count_nonzero(y[selected] == value)) for value in classes}
        removable = [index for index in selected if counts[y[index]] > 1]
        if not removable:
            raise RuntimeError("class coverage cannot be achieved at the requested budget")
        removal = min(removable, key=lambda index: (scores[index], -index))
        selected[selected.index(removal)] = int(addition)
        represented.add(label)

    indices = np.asarray(sorted(selected), dtype=int)
    return X[indices], y[indices], indices
