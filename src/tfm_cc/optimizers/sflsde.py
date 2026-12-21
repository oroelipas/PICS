"""Scale-factor local-search differential evolution for context generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from .contracts import (
    ContextObjective,
    FeatureMatrix,
    GenerationCallback,
    LabelVector,
    SyntheticContextResult,
)


class SFLSDE:
    """Optimize synthetic context positions with fixed context labels.

    The implementation is model agnostic. Predictive models, data loading and
    scientific metrics belong in ``ContextObjective`` implementations.
    """

    def __init__(
        self,
        *,
        population_size: int = 40,
        max_iterations: int = 500,
        strategy: int = 3,
        scale_factor_low: float = 0.1,
        scale_factor_width: float = 0.9,
        adaptation_probabilities: Sequence[float] = (0.1, 0.1, 0.03, 0.07),
        sfgss_iterations: int = 8,
        sfhc_iterations: int = 20,
        bounds: tuple[ArrayLike, ArrayLike] = (0.0, 1.0),
        column_grid: ArrayLike | None = None,
        random_state: int | None = None,
        legacy_initial_scale_factors: bool = False,
    ):
        if population_size < 6:
            raise ValueError("population_size must be at least 6.")
        if max_iterations < 0:
            raise ValueError("max_iterations cannot be negative.")
        if strategy not in range(1, 7):
            raise ValueError("strategy must be an integer from 1 to 6.")
        if len(adaptation_probabilities) != 4:
            raise ValueError("adaptation_probabilities must contain four values.")
        if any(not 0.0 <= value <= 1.0 for value in adaptation_probabilities):
            raise ValueError("adaptation probabilities must lie in [0, 1].")
        if sfgss_iterations < 0 or sfhc_iterations < 0:
            raise ValueError("local-search iteration counts cannot be negative.")
        if scale_factor_low < 0 or scale_factor_width <= 0:
            raise ValueError("scale_factor_low must be non-negative and scale_factor_width positive.")
        if scale_factor_low + scale_factor_width > 1:
            raise ValueError("scale_factor_low + scale_factor_width must be at most 1.")

        self.population_size = int(population_size)
        self.max_iterations = int(max_iterations)
        self.strategy = int(strategy)
        self.scale_factor_low = float(scale_factor_low)
        self.scale_factor_width = float(scale_factor_width)
        self.adaptation_probabilities = tuple(float(value) for value in adaptation_probabilities)
        self.sfgss_iterations = int(sfgss_iterations)
        self.sfhc_iterations = int(sfhc_iterations)
        self.bounds = bounds
        self.column_grid = None if column_grid is None else np.asarray(column_grid, dtype=float)
        self.random_state = random_state
        self.legacy_initial_scale_factors = bool(legacy_initial_scale_factors)

    @staticmethod
    def _validate_inputs(X_initial, y_context, X_pool, y_pool):
        X_initial = np.array(X_initial, dtype=float, copy=True)
        y_context = np.array(y_context, copy=True)
        X_pool = np.array(X_pool, dtype=float, copy=True)
        y_pool = np.array(y_pool, copy=True)

        if X_initial.ndim != 2 or X_pool.ndim != 2:
            raise ValueError("X_initial and X_pool must be two-dimensional arrays.")
        if y_context.ndim != 1 or y_pool.ndim != 1:
            raise ValueError("y_context and y_pool must be one-dimensional arrays.")
        if len(X_initial) != len(y_context) or len(X_pool) != len(y_pool):
            raise ValueError("Each feature matrix must match its label vector.")
        if X_initial.shape[1] != X_pool.shape[1]:
            raise ValueError("Initial context and pool must have the same feature count.")
        if len(X_initial) == 0 or len(X_pool) == 0:
            raise ValueError("Initial context and pool cannot be empty.")
        if not np.all(np.isfinite(X_initial)) or not np.all(np.isfinite(X_pool)):
            raise ValueError("Feature matrices must contain only finite values.")
        return X_initial, y_context, X_pool, y_pool

    def _resolved_constraints(self, n_features: int):
        try:
            low = np.broadcast_to(np.asarray(self.bounds[0], dtype=float), (n_features,)).copy()
            high = np.broadcast_to(np.asarray(self.bounds[1], dtype=float), (n_features,)).copy()
        except ValueError as error:
            raise ValueError("bounds must be scalar or contain one value per feature.") from error
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError("bounds must be finite.")
        if np.any(low > high):
            raise ValueError("Every lower bound must be <= its upper bound.")

        if self.column_grid is None:
            grid = np.zeros(n_features, dtype=float)
        else:
            try:
                grid = np.broadcast_to(self.column_grid, (n_features,)).astype(float, copy=True)
            except ValueError as error:
                raise ValueError("column_grid must contain one value per feature.") from error
            if not np.all(np.isfinite(grid)) or np.any(grid < 0):
                raise ValueError("column_grid values must be finite and non-negative.")
        return low, high, grid

    @staticmethod
    def _format(candidate, low, high, grid):
        formatted = np.clip(np.asarray(candidate, dtype=float), low, high).copy()
        discrete = grid > 0
        varying = high > low
        mask = discrete & varying
        if np.any(mask):
            scaled = (formatted[:, mask] - low[mask]) / (high[mask] - low[mask])
            scaled = np.round(scaled * grid[mask]) / grid[mask]
            formatted[:, mask] = low[mask] + scaled * (high[mask] - low[mask])
        return np.clip(formatted, low, high)

    @staticmethod
    def _five_distinct(rng, population_size, target_index):
        choices = np.delete(np.arange(population_size), target_index)
        rng.shuffle(choices)
        return choices[:5]

    def _mutant(self, population, target_index, best_index, scale_factor, rng, low, high):
        r1, r2, r3, r4, r5 = (
            population[index]
            for index in self._five_distinct(rng, self.population_size, target_index)
        )
        target = population[target_index]
        best = population[best_index]
        if self.strategy == 1:
            mutant = r1 + scale_factor * (r2 - r3)
        elif self.strategy == 2:
            mutant = best + scale_factor * (r2 - r3)
        elif self.strategy == 3:
            mutant = target + scale_factor * (r1 - r2) + scale_factor * (best - target)
        elif self.strategy == 4:
            mutant = best + scale_factor * (r1 - r2) + scale_factor * (r3 - r4)
        elif self.strategy == 5:
            mutant = r1 + scale_factor * (r2 - r3) + scale_factor * (r4 - r5)
        else:
            mutant = target + scale_factor * (r1 - r2) + scale_factor * (r3 - r4) + scale_factor * (best - target)
        return np.clip(mutant, low, high)

    @staticmethod
    def _crossover(target, mutant, crossover_rate, rng):
        child = target.copy()
        row_mask = rng.random(target.shape[0]) < crossover_rate
        child[row_mask] = mutant[row_mask]
        return child

    def generate(
        self,
        X_initial: FeatureMatrix,
        y_context: LabelVector,
        X_pool: FeatureMatrix,
        y_pool: LabelVector,
        objective: ContextObjective,
        *,
        on_generation: GenerationCallback | None = None,
    ) -> SyntheticContextResult:
        X_initial, y_context, X_pool, y_pool = self._validate_inputs(
            X_initial, y_context, X_pool, y_pool
        )
        low, high, grid = self._resolved_constraints(X_initial.shape[1])
        rng = np.random.default_rng(self.random_state)
        n_evaluations = 0

        def score(candidate):
            nonlocal n_evaluations
            value = float(
                objective.score(
                    self._format(candidate, low, high, grid).copy(),
                    y_context.copy(),
                )
            )
            n_evaluations += 1
            if not np.isfinite(value):
                raise ValueError("ContextObjective.score must return a finite value.")
            return value

        pool_by_class = {label: np.flatnonzero(y_pool == label) for label in np.unique(y_pool)}
        population = [np.clip(X_initial.copy(), low, high)]
        for _ in range(1, self.population_size):
            individual = np.empty_like(X_initial, dtype=float)
            for row_index, label in enumerate(y_context):
                matching_rows = pool_by_class.get(label)
                if matching_rows is None or len(matching_rows) == 0:
                    individual[row_index] = X_initial[row_index]
                else:
                    individual[row_index] = X_pool[rng.choice(matching_rows)]
            population.append(np.clip(individual, low, high))

        fitness = np.asarray([score(individual) for individual in population], dtype=float)
        best_index = int(np.argmax(fitness))
        initial_factors = rng.random(self.population_size)
        scale_factors = (
            initial_factors if self.legacy_initial_scale_factors
            else self.scale_factor_low + self.scale_factor_width * initial_factors
        )
        crossover_rates = rng.random(self.population_size)

        def local_search_score(scale_factor, target_index, crossover_rate):
            mutant = self._mutant(
                population, target_index, best_index, scale_factor, rng, low, high
            )
            trial = self._crossover(
                population[target_index], mutant, crossover_rate, rng
            )
            return score(trial)

        for generation in range(self.max_iterations):
            if on_generation is not None:
                on_generation(generation)

            for target_index in range(self.population_size):
                draws = rng.random(5)
                if target_index == best_index and draws[4] < self.adaptation_probabilities[2]:
                    left = self.scale_factor_low
                    right = self.scale_factor_low + self.scale_factor_width
                    phi = (1.0 + np.sqrt(5.0)) / 2.0
                    scale_factor = scale_factors[target_index]
                    first = second = scale_factor
                    first_score = second_score = -np.inf
                    for _ in range(self.sfgss_iterations):
                        first = right - (right - left) / phi
                        second = left + (right - left) / phi
                        first_score = local_search_score(first, target_index, crossover_rates[target_index])
                        second_score = local_search_score(second, target_index, crossover_rates[target_index])
                        if first_score > second_score:
                            right = second
                        else:
                            left = first
                    scale_factor = first if first_score > second_score else second
                elif (
                    target_index == best_index
                    and draws[4] < self.adaptation_probabilities[3]
                ):
                    scale_factor = scale_factors[target_index]
                    step = self.scale_factor_width / 2.0
                    for _ in range(self.sfhc_iterations):
                        candidates = tuple(
                            np.clip(
                                (scale_factor - step, scale_factor, scale_factor + step),
                                self.scale_factor_low,
                                self.scale_factor_low + self.scale_factor_width,
                            )
                        )
                        scores = [
                            local_search_score(value, target_index, crossover_rates[target_index])
                            for value in candidates
                        ]
                        winner = int(np.argmax(scores))
                        scale_factor = candidates[winner]
                        if winner == 1:
                            step /= 2.0
                else:
                    if draws[1] < self.adaptation_probabilities[0]:
                        scale_factors[target_index] = (
                            self.scale_factor_low + self.scale_factor_width * draws[0]
                        )
                    if draws[3] < self.adaptation_probabilities[1]:
                        crossover_rates[target_index] = draws[2]
                    scale_factor = scale_factors[target_index]

                mutant = self._mutant(
                    population, target_index, best_index, scale_factor, rng, low, high
                )
                trial = self._crossover(
                    population[target_index], mutant, crossover_rates[target_index], rng
                )
                trial_fitness = score(trial)
                if trial_fitness > fitness[target_index]:
                    population[target_index] = trial
                    fitness[target_index] = trial_fitness
                    if trial_fitness > fitness[best_index]:
                        best_index = target_index

        best_context = self._format(population[best_index], low, high, grid)
        return SyntheticContextResult(
            X_context=best_context,
            y_context=y_context,
            fitness=float(fitness[best_index]),
            n_evaluations=n_evaluations,
            n_generations=self.max_iterations,
            metadata={
                "algorithm": self.__class__.__name__,
                "population_size": self.population_size,
                "strategy": self.strategy,
                "random_state": self.random_state,
            },
        )
