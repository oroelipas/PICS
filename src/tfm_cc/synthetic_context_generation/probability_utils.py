"""Validated probability operations shared by context-distillation workflows."""

from __future__ import annotations

import numpy as np


def one_hot(labels, classes):
    """Encode labels using the explicit order supplied by ``classes``."""
    labels = np.asarray(labels)
    classes = np.asarray(classes)
    if labels.ndim != 1 or classes.ndim != 1 or len(classes) == 0:
        raise ValueError("labels and non-empty classes must be one-dimensional")
    if len(np.unique(classes)) != len(classes):
        raise ValueError("classes must contain unique labels")
    positions = {label: index for index, label in enumerate(classes.tolist())}
    try:
        encoded = np.asarray([positions[label] for label in labels.tolist()], dtype=int)
    except (KeyError, TypeError) as error:
        raise ValueError("every label must occur exactly once in classes") from error
    result = np.zeros((len(labels), len(classes)), dtype=float)
    result[np.arange(len(labels)), encoded] = 1.0
    return result


def align_probability_columns(
    probabilities,
    source_classes,
    target_classes,
    *,
    normalize=True,
):
    """Reorder probability columns from source to target class order."""
    probabilities = np.asarray(probabilities, dtype=float)
    source_classes = np.asarray(source_classes)
    target_classes = np.asarray(target_classes)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be two-dimensional")
    if source_classes.ndim != 1 or target_classes.ndim != 1:
        raise ValueError("class arrays must be one-dimensional")
    if probabilities.shape[1] != len(source_classes):
        raise ValueError("probability columns must match source_classes")
    if len(np.unique(source_classes)) != len(source_classes):
        raise ValueError("source_classes must be unique")
    if len(np.unique(target_classes)) != len(target_classes):
        raise ValueError("target_classes must be unique")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and non-negative")

    positions = []
    for label in target_classes:
        found = np.flatnonzero(source_classes == label)
        if len(found) != 1:
            raise ValueError("every target class must occur exactly once in source_classes")
        positions.append(int(found[0]))
    aligned = probabilities[:, positions].copy()
    if normalize:
        mass = aligned.sum(axis=1, keepdims=True)
        if np.any(mass <= 0):
            raise ValueError("every probability row must retain positive mass")
        aligned /= mass
    return aligned


def temperature_scale(probabilities, temperature=1.0):
    """Apply probability-space temperature scaling and renormalize rows."""
    probabilities = np.asarray(probabilities, dtype=float)
    temperature = float(temperature)
    if probabilities.ndim != 2 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("probabilities must be 2-D and temperature positive")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and non-negative")
    softened = np.power(np.clip(probabilities, 1e-12, None), 1.0 / temperature)
    mass = softened.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("every probability row must have positive mass")
    return softened / mass


def mean_kl_divergence(target, prediction):
    """Return mean row-wise ``KL(target || prediction)`` after normalization."""
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.ndim != 2 or target.shape != prediction.shape or len(target) == 0:
        raise ValueError("target and prediction must be equal non-empty 2-D matrices")
    if (
        not np.all(np.isfinite(target))
        or not np.all(np.isfinite(prediction))
        or np.any(target < 0)
        or np.any(prediction < 0)
    ):
        raise ValueError("probability matrices must be finite and non-negative")
    target_mass = target.sum(axis=1, keepdims=True)
    prediction_mass = prediction.sum(axis=1, keepdims=True)
    if np.any(target_mass <= 0) or np.any(prediction_mass <= 0):
        raise ValueError("every probability row must have positive mass")
    target = target / target_mass
    prediction = prediction / prediction_mass
    target_safe = np.clip(target, 1e-12, 1.0)
    prediction_safe = np.clip(prediction, 1e-12, 1.0)
    value = float(
        np.mean(np.sum(target * (np.log(target_safe) - np.log(prediction_safe)), axis=1))
    )
    return max(0.0, value)
