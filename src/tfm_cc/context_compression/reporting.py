"""Shared class alignment and fitted-context reporting for comparison and transfer."""
from contextlib import ExitStack
import numpy as np
from tfm_cc.supervised_context_selection.evaluators import context_classification_metrics


class _ClassAlignedClassifier:
    """Report missing selected classes with zero probability, without adding rows."""
    def __init__(self, classifier, classes, sessions):
        self.classifier = classifier
        self.classes_ = np.asarray(classes)
        self.sessions = sessions

    def __getattr__(self, name):
        return getattr(self.classifier, name)

    def fit(self, X, y):
        self.classifier.fit(X, y)
        if hasattr(self.classifier, "prediction_session"):
            self.sessions.enter_context(self.classifier.prediction_session())
        return self

    def predict_proba(self, X):
        p = np.asarray(self.classifier.predict_proba(X))
        result = np.zeros((len(p), len(self.classes_)))
        positions = np.searchsorted(self.classes_, self.classifier.classes_)
        result[:, positions] = p
        return result


def evaluate_context(context, classes, evaluator):
    """Use the shared reporting metrics, one fit and one cache session per pair."""
    if getattr(evaluator, "prediction_batch_size", None) is None:
        evaluator.prediction_batch_size = 4096
    with ExitStack() as sessions:
        evaluator._classifier = _ClassAlignedClassifier(evaluator.classifier, classes, sessions)
        return context_classification_metrics(evaluator, context.X_context, context.y_context)
