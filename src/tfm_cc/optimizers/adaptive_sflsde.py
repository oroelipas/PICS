"""Variable-length SFLSDE for jointly optimizing context rows and size."""

from __future__ import annotations

import numpy as np

from .contracts import SyntheticContextResult
from .sflsde import SFLSDE


class AdaptiveSFLSDE(SFLSDE):
    """Extend SFLSDE with class-preserving ADD and REMOVE operations.

    Fitness combines the supplied objective with a normalized reduction reward.
    The positional operator follows the historical adaptive implementation's
    rand-to-best/1 step within cohorts that have equal label multisets.
    """

    def __init__(
        self,
        *,
        alpha=0.5,
        max_context_size=None,
        structural_probability=0.1,
        jitter=0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.max_context_size = (
            None if max_context_size is None else int(max_context_size)
        )
        self.structural_probability = float(structural_probability)
        self.jitter = float(jitter)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 <= self.structural_probability <= 1.0:
            raise ValueError("structural_probability must be in [0, 1]")
        if not np.isfinite(self.jitter) or self.jitter < 0:
            raise ValueError("jitter must be finite and non-negative")
        if self.max_context_size is not None and self.max_context_size < 1:
            raise ValueError("max_context_size must be positive")

    @staticmethod
    def _signature(labels):
        classes, counts = np.unique(labels, return_counts=True)
        return tuple(zip(classes.tolist(), counts.tolist()))

    @staticmethod
    def _sorted(individual):
        X, y = individual
        order = np.argsort(y, kind="stable")
        return X[order], y[order]

    def generate(
        self,
        X_initial,
        y_context,
        X_pool,
        y_pool,
        objective,
        *,
        on_generation=None,
    ):
        X_initial, y_context, X_pool, y_pool = self._validate_inputs(
            X_initial, y_context, X_pool, y_pool
        )
        low, high, grid = self._resolved_constraints(X_initial.shape[1])
        classes = np.unique(y_pool)
        if not set(classes.tolist()).issubset(set(np.unique(y_context).tolist())):
            raise ValueError("the initial context must represent every pool class")
        minimum_size = len(classes)
        maximum_size = len(X_pool) if self.max_context_size is None else self.max_context_size
        if maximum_size < len(X_initial) or maximum_size < minimum_size:
            raise ValueError("max_context_size cannot be smaller than the initial context or class count")

        rng = np.random.default_rng(self.random_state)
        pool_by_class = {label: np.flatnonzero(y_pool == label) for label in classes}
        n_evaluations = 0

        def raw_score(X, y):
            nonlocal n_evaluations
            X = self._format(X, low, high, grid)
            value = float(objective.score(X.copy(), np.asarray(y).copy()))
            n_evaluations += 1
            if not np.isfinite(value):
                raise ValueError("ContextObjective.score must return a finite value")
            return value

        def blended_score(X, y):
            raw = raw_score(X, y)
            if maximum_size <= minimum_size:
                return raw, raw
            reduction = (maximum_size - len(y)) / (maximum_size - minimum_size)
            return self.alpha * raw + (1.0 - self.alpha) * reduction, raw

        population = [(X_initial.copy(), y_context.copy())]
        for _ in range(1, self.population_size):
            X = np.empty_like(X_initial)
            for row, label in enumerate(y_context):
                X[row] = X_pool[rng.choice(pool_by_class[label])]
            population.append((self._format(X, low, high, grid), y_context.copy()))

        scored = [blended_score(X, y) for X, y in population]
        fitness = np.array([value[0] for value in scored])
        raw_fitness = np.array([value[1] for value in scored])
        scale_factors = self.scale_factor_low + self.scale_factor_width * rng.random(
            self.population_size
        )
        crossover_rates = rng.random(self.population_size)

        for generation in range(self.max_iterations):
            if on_generation is not None:
                on_generation(generation)
            best_index = int(np.argmax(fitness))
            for target_index in range(self.population_size):
                X, y = population[target_index]
                if rng.random() < self.adaptation_probabilities[0]:
                    scale_factors[target_index] = (
                        self.scale_factor_low + self.scale_factor_width * rng.random()
                    )
                if rng.random() < self.adaptation_probabilities[1]:
                    crossover_rates[target_index] = rng.random()

                if rng.random() < self.structural_probability and maximum_size > minimum_size:
                    can_add = len(y) < maximum_size
                    removable = np.flatnonzero(
                        np.array([np.count_nonzero(y == label) > 1 for label in y])
                    )
                    can_remove = len(removable) > 0
                    if can_add and (not can_remove or rng.random() < 0.5):
                        label = classes[rng.integers(len(classes))]
                        row = X_pool[rng.choice(pool_by_class[label])]
                        trial_X = np.vstack([X, row])
                        trial_y = np.append(y, label)
                    elif can_remove:
                        remove_at = rng.choice(removable)
                        trial_X = np.delete(X, remove_at, axis=0)
                        trial_y = np.delete(y, remove_at)
                    else:
                        continue
                else:
                    sorted_X, sorted_y = self._sorted((X, y))
                    signature = self._signature(y)
                    mates = [
                        index for index, (_, labels) in enumerate(population)
                        if index != target_index and self._signature(labels) == signature
                    ]
                    if len(mates) >= 2:
                        r1, r2 = rng.choice(mates, size=2, replace=False)
                        first = self._sorted(population[r1])[0]
                        second = self._sorted(population[r2])[0]
                        compatible = mates + [target_index]
                        cohort_best = max(compatible, key=lambda index: fitness[index])
                        best_X = (
                            sorted_X if cohort_best == target_index
                            else self._sorted(population[cohort_best])[0]
                        )
                        factor = scale_factors[target_index]
                        mutant = sorted_X + factor * (first - second) + factor * (best_X - sorted_X)
                        mutant = np.clip(mutant, low, high)
                        trial_X = self._crossover(
                            sorted_X, mutant, crossover_rates[target_index], rng
                        )
                    else:
                        trial_X = sorted_X + rng.normal(0.0, self.jitter, sorted_X.shape)
                    trial_X = self._format(trial_X, low, high, grid)
                    trial_y = sorted_y

                trial_fitness, trial_raw = blended_score(trial_X, trial_y)
                if trial_fitness > fitness[target_index]:
                    population[target_index] = (trial_X, trial_y)
                    fitness[target_index] = trial_fitness
                    raw_fitness[target_index] = trial_raw

        best_index = int(np.argmax(fitness))
        best_X, best_y = population[best_index]
        return SyntheticContextResult(
            X_context=self._format(best_X, low, high, grid),
            y_context=best_y,
            fitness=float(fitness[best_index]),
            n_evaluations=n_evaluations,
            n_generations=self.max_iterations,
            metadata={
                "algorithm": self.__class__.__name__,
                "population_size": self.population_size,
                "random_state": self.random_state,
                "alpha": self.alpha,
                "raw_fitness": float(raw_fitness[best_index]),
                "context_size": len(best_y),
                "max_context_size": maximum_size,
            },
        )
