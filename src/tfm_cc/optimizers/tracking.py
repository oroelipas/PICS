"""Model-independent convergence tracking for context objectives."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class EvaluationRecord:
    evaluation: int
    elapsed_seconds: float
    score: float


@dataclass(frozen=True)
class ImprovementSnapshot(EvaluationRecord):
    X_context: np.ndarray
    y_context: np.ndarray

    def __post_init__(self):
        X_context = np.array(self.X_context, dtype=float, copy=True)
        y_context = np.array(self.y_context, copy=True)
        X_context.setflags(write=False)
        y_context.setflags(write=False)
        object.__setattr__(self, "X_context", X_context)
        object.__setattr__(self, "y_context", y_context)


@dataclass(frozen=True)
class ScoredImprovement:
    evaluation: int
    elapsed_seconds: float
    search_score: float
    external_score: float
    context_size: int


class ObjectiveRecorder:
    """Wrap a context objective and retain evaluations plus improvement snapshots."""

    def __init__(self, objective, *, improvement_tolerance=0.0, clock=perf_counter):
        self.objective = objective
        self.improvement_tolerance = float(improvement_tolerance)
        if not np.isfinite(self.improvement_tolerance) or self.improvement_tolerance < 0:
            raise ValueError("improvement_tolerance must be finite and non-negative")
        self._clock = clock
        self._started_at = float(clock())
        self._history = []
        self._improvements = []
        self._best_score = -np.inf

    @property
    def history(self):
        return tuple(self._history)

    @property
    def improvements(self):
        return tuple(self._improvements)

    @property
    def n_evaluations(self):
        return len(self._history)

    @property
    def best_score(self):
        return float(self._best_score)

    @property
    def best_snapshot(self):
        return None if not self._improvements else self._improvements[-1]

    def score(self, X_context, y_context):
        score = float(self.objective.score(X_context, y_context))
        if not np.isfinite(score):
            raise ValueError("recorded objective must return a finite score")
        evaluation = self.n_evaluations + 1
        elapsed = float(self._clock()) - self._started_at
        self._history.append(EvaluationRecord(evaluation, elapsed, score))
        if score > self._best_score + self.improvement_tolerance:
            self._best_score = score
            self._improvements.append(
                ImprovementSnapshot(evaluation, elapsed, score, X_context, y_context)
            )
        return score


def running_best(scores):
    """Return the monotonically non-decreasing best-so-far sequence."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be a finite one-dimensional sequence")
    return np.maximum.accumulate(scores)


def score_improvements(recorder, objective):
    """Score only improvement snapshots with a common external objective."""
    if not isinstance(recorder, ObjectiveRecorder):
        raise TypeError("recorder must be an ObjectiveRecorder")
    results = []
    for snapshot in recorder.improvements:
        score = float(objective.score(snapshot.X_context, snapshot.y_context))
        if not np.isfinite(score):
            raise ValueError("external objective must return a finite score")
        results.append(
            ScoredImprovement(
                snapshot.evaluation,
                snapshot.elapsed_seconds,
                snapshot.score,
                score,
                len(snapshot.y_context),
            )
        )
    return tuple(results)
