"""Shared model construction utilities; methods own when and why they use them."""

def make_search_evaluator(backend, X, y, model, metadata):
    from tfm_cc.models.evaluators import TabDPTEvaluator, TabPFNEvaluator, TabFMEvaluator
    model = dict(model)
    metric = model.pop("metric")
    # The KD wrapper computes KL itself; the student wrapper still needs a
    # supported label metric for its classifier adapter.
    if metric == "kl":
        metric = "logloss"
    if backend == "tabicl":
        from tfm_cc.models.tabicl_evaluator import TabICLEvaluator
        return TabICLEvaluator(X, y, metric=metric, **model)
    if backend == "tabdpt":
        return TabDPTEvaluator(X, y, metric=metric, **model)
    if backend == "tabpfn":
        model.setdefault("categorical_features", metadata.get("categorical_indices", ()))
        return TabPFNEvaluator(X, y, metric=metric, **model)
    if backend == "tabfm":
        return TabFMEvaluator(X, y, metric=metric, **model)
    raise ValueError(f"Unsupported search backend: {backend}")


def make_evaluator(backend, X, y, model, metadata):
    from tfm_cc.models.evaluators import TabDPTEvaluator, TabPFNEvaluator, TabFMEvaluator
    model = dict(model)
    if backend.startswith("tabpfn-api-"):
        import numpy as np
        from tfm_cc.context_compression.prior_labs import PriorLabsClassifier
        from tfm_cc.models.evaluators import ClassifierEvaluator
        evaluator = ClassifierEvaluator(np.zeros((len(X), X.shape[1])), y,
            lambda: PriorLabsClassifier(backend, model, metadata.get("categorical_indices", ())),
            metric="auc", strict=True, name=backend)
        evaluator.X_eval = X
        evaluator.prediction_batch_size = max(1, len(X))
        return evaluator
    if backend == "tabicl":
        from tfm_cc.models.tabicl_evaluator import TabICLEvaluator
        return TabICLEvaluator(X, y, metric="auc", **model)
    if backend == "tabpfn":
        model.setdefault("categorical_features", metadata.get("categorical_indices", ()))
        return TabPFNEvaluator(X, y, metric="auc", **model)
    if backend == "tabfm":
        return TabFMEvaluator(X, y, metric="auc", **model)
    if backend == "tabdpt":
        return TabDPTEvaluator(X, y, metric="auc", **model)
    raise ValueError(f"Unsupported evaluator: {backend}")



class EvaluationTarget:
    """Build a target with generic representation metadata, independent of producer."""
    def __init__(self, backend, model=None, data_metadata=None, *, evaluator_factory=make_evaluator, cache_directory=None, cache_identity=None, require_cached=False):
        self.backend, self.model, self.metadata = backend, model or {}, data_metadata or {}
        self.factory = evaluator_factory
        self.cache_directory, self.cache_identity = cache_directory, cache_identity
        self.require_cached = require_cached

    def build(self, X, y, *, representation=None):
        metadata = dict(self.metadata)
        if representation is not None:
            metadata.setdefault("categorical_indices", [i for i, spec in enumerate(representation["columns"])
                                                       if spec["type"] == "categorical"])
        return self.factory(self.backend, X, y, self.model, metadata)

    def __call__(self, X, y):
        return self.build(X, y)
