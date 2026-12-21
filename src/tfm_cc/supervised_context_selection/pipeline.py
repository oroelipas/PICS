"""Supervised real-row selection followed by optional synthetic generation."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from tfm_cc.synthetic_context_generation import SFLSDE, SyntheticContextResult
from tfm_cc.SSMA.prototype_selection import SSMA_PR_Selector


@dataclass(frozen=True)
class SupervisedContextResult:
    X_selected: np.ndarray
    y_selected: np.ndarray
    selection_score: float
    reduction_pct: float
    per_class: Mapping[Any, int]
    X_generated: np.ndarray | None = None
    y_generated: np.ndarray | None = None
    generation_score: float | None = None
    generation: SyntheticContextResult | None = None
    selector: Any | None = None

    def __post_init__(self):
        X_selected = np.array(self.X_selected, dtype=float, copy=True)
        y_selected = np.array(self.y_selected, copy=True)
        if X_selected.ndim != 2 or y_selected.ndim != 1 or len(X_selected) != len(y_selected):
            raise ValueError("Selected context has incompatible feature and label shapes.")
        X_selected.setflags(write=False)
        y_selected.setflags(write=False)
        object.__setattr__(self, "X_selected", X_selected)
        object.__setattr__(self, "y_selected", y_selected)
        object.__setattr__(self, "per_class", MappingProxyType(dict(self.per_class)))
        if self.X_generated is not None or self.y_generated is not None:
            if self.X_generated is None or self.y_generated is None:
                raise ValueError("Generated features and labels must be supplied together.")
            X_generated = np.array(self.X_generated, dtype=float, copy=True)
            y_generated = np.array(self.y_generated, copy=True)
            if X_generated.shape != X_selected.shape or y_generated.shape != y_selected.shape:
                raise ValueError("Generated context must preserve selected context shape.")
            X_generated.setflags(write=False)
            y_generated.setflags(write=False)
            object.__setattr__(self, "X_generated", X_generated)
            object.__setattr__(self, "y_generated", y_generated)


def generate_from_selected(
    X_selected,
    y_selected,
    X_pool,
    y_pool,
    evaluator,
    *,
    population_size: int = 40,
    max_iterations: int = 300,
    random_state: int | None = 0,
    bounds=(0.0, 1.0),
    column_grid=None,
) -> SyntheticContextResult:
    generator = SFLSDE(
        population_size=population_size,
        max_iterations=max_iterations,
        bounds=bounds,
        random_state=random_state,
        column_grid=column_grid,
    )
    return generator.generate(X_selected, y_selected, X_pool, y_pool, evaluator)


def run_supervised_pipeline(
    X_train,
    y_train,
    evaluator,
    *,
    generate: bool = True,
    alpha: float = 0.5,
    selection_steps: int = 300,
    generation_iterations: int = 300,
    epsilon: float | None = None,
    random_state: int | None = 0,
    bounds=(0.0, 1.0),
    selector: SSMA_PR_Selector | None = None,
    column_grid=None,
    population_size: int = 40,
) -> SupervisedContextResult:
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or y_train.ndim != 1 or len(X_train) != len(y_train):
        raise ValueError("Training features and labels have incompatible shapes.")
    if len(X_train) == 0:
        raise ValueError("Training data cannot be empty.")

    if selector is None:
        selector = SSMA_PR_Selector(
            evaluator,
            alpha=alpha,
            steps=selection_steps,
            random_state=random_state,
        ).fit(X_train, y_train)
    chosen = selector.pick_smallest_within(epsilon) if epsilon is not None else selector.best_solution
    X_selected, y_selected = selector.prototypes(chosen)
    classes, counts = np.unique(y_selected, return_counts=True)
    per_class = {label.item() if hasattr(label, "item") else label: int(count) for label, count in zip(classes, counts)}
    selection_score = float(evaluator.score(X_selected, y_selected))

    generation_result = None
    generation_score = None
    X_generated = y_generated = None
    if generate:
        generation_result = generate_from_selected(
            X_selected,
            y_selected,
            X_train,
            y_train,
            evaluator,
            population_size=population_size,
            max_iterations=generation_iterations,
            random_state=random_state,
            bounds=bounds,
            column_grid=column_grid,
        )
        X_generated = generation_result.X_context
        y_generated = generation_result.y_context
        generation_score = float(evaluator.score(X_generated, y_generated))

    return SupervisedContextResult(
        X_selected=X_selected,
        y_selected=y_selected,
        selection_score=selection_score,
        reduction_pct=100.0 * (1.0 - len(y_selected) / len(y_train)),
        per_class=per_class,
        X_generated=X_generated,
        y_generated=y_generated,
        generation_score=generation_score,
        generation=generation_result,
        selector=selector,
    )


def run_sflsde(
    X_proto,
    y_proto,
    X_pool,
    y_pool,
    evaluator,
    population_size=40,
    max_iter=300,
    random_state=0,
    bounds=(0.0, 1.0),
    col_grid=None,
):
    """Compatibility adapter for the historical tuple-returning entry point."""
    result = generate_from_selected(
        X_proto,
        y_proto,
        X_pool,
        y_pool,
        evaluator,
        population_size=population_size,
        max_iterations=max_iter,
        random_state=random_state,
        bounds=bounds,
        column_grid=col_grid,
    )
    return result.X_context, result.y_context, result.fitness


def run_ssma_sflsde(
    X_train,
    y_train,
    evaluator,
    use_sflsde=True,
    alpha=0.5,
    steps=300,
    sflsde_iter=300,
    eps=None,
    random_state=0,
    bounds=(0.0, 1.0),
    selector=None,
    col_grid=None,
):
    """Compatibility adapter for historical scripts while using the new API."""
    result = run_supervised_pipeline(
        X_train,
        y_train,
        evaluator,
        generate=use_sflsde,
        alpha=alpha,
        selection_steps=steps,
        generation_iterations=sflsde_iter,
        epsilon=eps,
        random_state=random_state,
        bounds=bounds,
        selector=selector,
        column_grid=col_grid,
    )
    output = {
        "selector": result.selector,
        "X_sel": result.X_selected,
        "y_sel": result.y_selected,
        "sel_size": len(result.y_selected),
        "sel_per_class": dict(result.per_class),
        "sel_score": result.selection_score,
        "reduction_pct": result.reduction_pct,
    }
    if result.X_generated is not None:
        output.update(
            {
                "X_gen": result.X_generated,
                "y_gen": result.y_generated,
                "gen_score": result.generation_score,
            }
        )
    return output
