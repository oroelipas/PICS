"""Single-budget SFLSDE search over an explicitly prepared context and pool."""

import time

from tfm_cc.optimizers import SFLSDE
from tfm_cc.optimizers.tracking import ObjectiveRecorder


def search_context(
    initial_context,
    training_pool,
    student,
    *,
    teacher_probabilities,
    lambda_ce,
    bounds,
    column_grid,
    seed,
    optimizer_options,
    on_generation=None,
):
    """Return the result, evaluation recorder and elapsed optimizer time."""
    objective = student
    if teacher_probabilities is not None:
        from tfm_cc.models.evaluators import KLDivergenceEvaluator

        objective = KLDivergenceEvaluator(student, teacher_probabilities, lambda_ce=lambda_ce)
    recorder = ObjectiveRecorder(objective)
    optimizer = SFLSDE(
        bounds=bounds,
        column_grid=column_grid,
        random_state=seed,
        **optimizer_options,
    )

    def record_generation(generation):
        on_generation(generation, recorder.n_evaluations)

    started = time.perf_counter()
    result = optimizer.generate(
        *initial_context,
        *training_pool,
        recorder,
        on_generation=record_generation if on_generation is not None else None,
    )
    return result, recorder, time.perf_counter() - started
