"""Helpers for budget-explicit ensembles of generated context sets."""

from __future__ import annotations

import numpy as np


def select_diverse_members(population, fitness, n_members, *, min_mean_l1=0.0):
    """Greedily select the fittest members subject to pairwise mean-L1 distance.

    The returned indices are ordered by decreasing fitness.  Fewer than
    ``n_members`` may be returned when the diversity constraint excludes all
    remaining candidates.
    """
    population = np.asarray(population, dtype=float)
    fitness = np.asarray(fitness, dtype=float)
    if population.ndim < 2 or len(population) == 0:
        raise ValueError("population must contain at least one non-scalar member")
    if fitness.shape != (len(population),) or not np.all(np.isfinite(fitness)):
        raise ValueError("fitness must contain one finite score per member")
    if not np.all(np.isfinite(population)):
        raise ValueError("population must contain only finite values")
    n_members = int(n_members)
    min_mean_l1 = float(min_mean_l1)
    if not 1 <= n_members <= len(population):
        raise ValueError("n_members must lie between one and the population size")
    if not np.isfinite(min_mean_l1) or min_mean_l1 < 0:
        raise ValueError("min_mean_l1 must be finite and non-negative")

    order = np.argsort(-fitness, kind="stable")
    selected = []
    for candidate in order:
        candidate = int(candidate)
        if selected and min_mean_l1 > 0:
            distances = [
                float(np.mean(np.abs(population[candidate] - population[chosen])))
                for chosen in selected
            ]
            if min(distances) < min_mean_l1:
                continue
        selected.append(candidate)
        if len(selected) == n_members:
            break
    return np.asarray(selected, dtype=int)


def ensemble_mean_probabilities(probabilities):
    """Average aligned class probabilities and validate the resulting rows."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 3 or probabilities.shape[0] == 0:
        raise ValueError("probabilities must have shape (member, sample, class)")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and non-negative")
    row_sums = probabilities.sum(axis=2)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("each member probability row must sum to one")
    mean = probabilities.mean(axis=0)
    return mean / mean.sum(axis=1, keepdims=True)


def ensemble_storage_size(context_size, n_members):
    """Return the honest number of stored instances for a context ensemble."""
    context_size, n_members = int(context_size), int(n_members)
    if context_size < 1 or n_members < 1:
        raise ValueError("context_size and n_members must be positive")
    return context_size * n_members
