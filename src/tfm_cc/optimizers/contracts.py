"""Typed contracts shared by synthetic-context generation algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


FeatureMatrix = NDArray[np.float64]
LabelVector = NDArray[Any]
GenerationCallback = Callable[[int], None]


@runtime_checkable
class ContextObjective(Protocol):
    """Score a candidate context; larger finite values are better."""

    def score(self, X_context: FeatureMatrix, y_context: LabelVector) -> float:
        """Return a finite scalar fitness for one candidate context."""


@dataclass(frozen=True)
class SyntheticContextResult:
    """Immutable result returned by a synthetic-context generator."""

    X_context: FeatureMatrix
    y_context: LabelVector
    fitness: float
    n_evaluations: int
    n_generations: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        X_context = np.array(self.X_context, dtype=float, copy=True)
        y_context = np.array(self.y_context, copy=True)
        fitness = float(self.fitness)

        if X_context.ndim != 2:
            raise ValueError("X_context must be a two-dimensional array.")
        if y_context.ndim != 1:
            raise ValueError("y_context must be a one-dimensional array.")
        if len(X_context) != len(y_context):
            raise ValueError("X_context and y_context must contain the same number of rows.")
        if not np.all(np.isfinite(X_context)):
            raise ValueError("X_context must contain only finite values.")
        if not np.isfinite(fitness):
            raise ValueError("fitness must be finite.")
        if int(self.n_evaluations) < 1:
            raise ValueError("n_evaluations must be positive.")
        if int(self.n_generations) < 0:
            raise ValueError("n_generations cannot be negative.")

        X_context.setflags(write=False)
        y_context.setflags(write=False)
        object.__setattr__(self, "X_context", X_context)
        object.__setattr__(self, "y_context", y_context)
        object.__setattr__(self, "fitness", fitness)
        object.__setattr__(self, "n_evaluations", int(self.n_evaluations))
        object.__setattr__(self, "n_generations", int(self.n_generations))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@runtime_checkable
class SyntheticContextGenerator(Protocol):
    """Generate synthetic feature rows while keeping context labels explicit."""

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
        """Generate and score a synthetic context without mutating the inputs.

        ``on_generation`` is an observer called once at the start of each
        zero-based generation. Its return value is ignored and it never triggers
        additional objective evaluations.
        """
